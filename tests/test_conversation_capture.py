"""Tests for cognit.ingestion.conversation."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch

from cognit.ingestion import ConversationCapture, Turn
from cognit.model.hybrid import Cognit, CognitConfig
from cognit.training import FineTuneConfig, OnlineFineTuner


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _tiny_model() -> Cognit:
    cfg = CognitConfig(
        vocab_size=64,
        d_model=32,
        n_layers=4,
        attn_every=4,
        mamba_d_state=8,
        mamba_d_conv=3,
        mamba_expand=2,
        attn_n_heads=4,
        attn_mlp_ratio=2.0,
    )
    torch.manual_seed(0)
    return Cognit(cfg)


class _CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 64 for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


# ----------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------


def test_add_turn_persists_to_disk() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "turns.jsonl"
        cap = ConversationCapture(path)
        cap.add_turn("hello", "world")
        cap.add_turn("foo", "bar", mark="positive")

        assert path.exists()
        with open(path) as f:
            lines = [json.loads(line) for line in f if line.strip()]
        assert len(lines) == 2
        assert lines[0]["prompt"] == "hello"
        assert lines[0]["mark"] == "neutral"
        assert lines[1]["mark"] == "positive"


def test_reload_from_disk() -> None:
    """A new ConversationCapture pointing at an existing file should
    pick up the existing turns."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "turns.jsonl"
        cap = ConversationCapture(path)
        cap.add_turn("q1", "a1", mark="positive")
        cap.add_turn("q2", "a2")

        cap2 = ConversationCapture(path)
        assert len(cap2) == 2
        assert cap2.all_turns()[0].prompt == "q1"
        assert cap2.all_turns()[0].mark == "positive"
        assert cap2.all_turns()[1].mark == "neutral"


def test_clear_wipes_queue_and_file() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "turns.jsonl"
        cap = ConversationCapture(path)
        cap.add_turn("q", "a")
        assert path.exists()
        cap.clear()
        assert len(cap) == 0
        assert not path.exists()


# ----------------------------------------------------------------------
# Mark transitions
# ----------------------------------------------------------------------


def test_mark_last_updates_most_recent() -> None:
    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        cap.add_turn("q1", "a1")
        cap.add_turn("q2", "a2")
        cap.mark_last("positive")
        assert cap.all_turns()[0].mark == "neutral"
        assert cap.all_turns()[1].mark == "positive"


def test_correct_last_sets_mark_and_correction() -> None:
    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        cap.add_turn("what is 2+2?", "5")
        cap.correct_last("4")
        last = cap.all_turns()[-1]
        assert last.mark == "correction"
        assert last.correction == "4"


def test_mark_last_rejects_invalid() -> None:
    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        cap.add_turn("q", "a")
        with pytest.raises(ValueError, match="invalid mark"):
            cap.mark_last("definitely-not-a-mark")  # type: ignore[arg-type]


def test_mark_last_empty_queue_raises() -> None:
    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        with pytest.raises(RuntimeError, match="no turns to mark"):
            cap.mark_last("positive")
        with pytest.raises(RuntimeError, match="no turns to correct"):
            cap.correct_last("never")


# ----------------------------------------------------------------------
# Pending filter
# ----------------------------------------------------------------------


def test_pending_filters_to_trainable_marks() -> None:
    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        cap.add_turn("a", "1", mark="positive")
        cap.add_turn("b", "2", mark="neutral")
        cap.add_turn("c", "3", mark="negative")
        cap.add_turn("d", "4", mark="correction", correction="four")
        cap.add_turn("e", "5", mark="trained")

        pending = cap.pending()
        prompts = sorted(t.prompt for t in pending)
        assert prompts == ["a", "d"]


def test_training_pair_per_mark() -> None:
    pos = Turn.new("q", "ans", mark="positive")
    assert pos.training_pair() == ("q", "ans")

    cor = Turn.new("q", "wrong", mark="correction", correction="right")
    assert cor.training_pair() == ("q", "right")

    cor_no_text = Turn.new("q", "wrong", mark="correction", correction=None)
    assert cor_no_text.training_pair() is None

    neu = Turn.new("q", "ans", mark="neutral")
    assert neu.training_pair() is None


# ----------------------------------------------------------------------
# End-to-end: capture → train_pending → marks become "trained"
# ----------------------------------------------------------------------


def test_train_pending_no_pending_is_noop() -> None:
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok)

    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        cap.add_turn("q", "a")  # neutral — not trainable
        result = cap.train_pending(tuner)
        assert result == {"trained": 0, "replayed": 0, "skipped": 0, "loss": 0.0, "tokens": 0}
        # Mark unchanged
        assert cap.all_turns()[0].mark == "neutral"


def test_train_pending_trains_and_marks_trained() -> None:
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok, FineTuneConfig(learning_rate=1e-2))

    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        cap.add_turn("q1: foo? ", "answer one", mark="positive")
        cap.add_turn("q2: bar? ", "wrong", mark="correction", correction="right")
        cap.add_turn("q3: baz? ", "irrelevant", mark="neutral")  # not pending

        result = cap.train_pending(tuner)
        assert result["trained"] == 2
        assert result["loss"] > 0
        assert result["tokens"] > 0

        marks = [t.mark for t in cap.all_turns()]
        assert marks == ["trained", "trained", "neutral"]

        # Calling again should be a no-op (everything already trained)
        result2 = cap.train_pending(tuner)
        assert result2["trained"] == 0


def test_trained_state_persists_across_reload() -> None:
    """After train_pending, reload from disk; marks should be 'trained'."""
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok, FineTuneConfig(learning_rate=1e-2))

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "turns.jsonl"
        cap = ConversationCapture(path)
        cap.add_turn("q", "a", mark="positive")
        cap.train_pending(tuner)

        cap2 = ConversationCapture(path)
        assert cap2.all_turns()[0].mark == "trained"
        assert cap2.pending() == []


# ----------------------------------------------------------------------
# End-to-end with a Session: capture observes prompts and learns
# ----------------------------------------------------------------------


def test_capture_with_session_end_to_end() -> None:
    """Integration: drive prompts through a Session, capture turns,
    train_pending, verify the adapter learned (params changed)."""
    from cognit.inference import InferenceEngine
    from cognit.session import Session, SessionStore

    model = _tiny_model()
    tok = _CharTokenizer()
    engine = InferenceEngine(model, max_context_len=128, tokenizer=tok)
    tuner = OnlineFineTuner(model, tok, FineTuneConfig(learning_rate=1e-2))

    with tempfile.TemporaryDirectory() as td:
        store = SessionStore(td)
        cap = ConversationCapture(Path(td) / "turns.jsonl")

        # Drive a few prompts through a Session and record turns
        with Session(engine, store, namespace="my-proj") as s:
            for prompt in ("hello there ", "how are you "):
                response = s.prompt(prompt, max_new_tokens=4, temperature=0.0)
                cap.add_turn(prompt=prompt, response=response, mark="positive")
        assert len(cap.pending()) == 2

        # Snapshot adapter params, then train_pending
        before = [p.detach().clone() for p in tuner.adapter.parameters()]
        result = cap.train_pending(tuner)
        after = [p.detach().clone() for p in tuner.adapter.parameters()]

        assert result["trained"] == 2
        # At least one adapter param changed
        any_changed = any(
            (b - a).abs().max().item() > 0 for b, a in zip(before, after)
        )
        assert any_changed, "no adapter param updated after train_pending"

        # And all captured turns now "trained"
        assert all(t.mark == "trained" for t in cap.all_turns())
