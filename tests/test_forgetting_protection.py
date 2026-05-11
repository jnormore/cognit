"""Tests for catastrophic-forgetting protection in the LoRA training loop.

Two mechanisms validated:

1. Replay: ConversationCapture.train_pending samples already-trained
   captures and mixes them in alongside new ones.
2. Regularization: FineTuneConfig.regularization_strength adds an L2
   penalty pulling the adapter back toward its pre-pass weights.

Both are off by default (backward compatibility); turning them on should
demonstrably slow LoRA drift on a "old pattern then new pattern" sequence.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from cognit.ingestion import ConversationCapture
from cognit.model.hybrid import Cognit, CognitConfig
from cognit.training import FineTuneConfig, OnlineFineTuner


def _tiny_model() -> Cognit:
    cfg = CognitConfig(
        vocab_size=64, d_model=32, n_layers=4, attn_every=4,
        mamba_d_state=8, mamba_d_conv=3, mamba_expand=2,
        attn_n_heads=4, attn_mlp_ratio=2.0,
    )
    torch.manual_seed(0)
    return Cognit(cfg)


class _CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 64 for b in text.encode("utf-8")]

    def decode(self, ids) -> str:
        return "".join(chr(int(i)) for i in ids)


# ----------------------------------------------------------------------
# Regularization (L2 toward snapshot)
# ----------------------------------------------------------------------


def test_regularization_off_by_default() -> None:
    cfg = FineTuneConfig()
    assert cfg.regularization_strength == 0.0


def test_regularization_slows_adapter_drift() -> None:
    """With regularization > 0, the adapter should drift less per training pass."""
    text = "abcabcabcabcabcabcabcabcabcabcabcabcabcabc"
    n_steps = 20

    # No protection
    model_u = _tiny_model()
    tok = _CharTokenizer()
    tuner_u = OnlineFineTuner(
        model_u, tok,
        FineTuneConfig(learning_rate=1e-2, regularization_strength=0.0),
    )
    pre_u = [p.detach().clone() for p in tuner_u.adapter.parameters()]
    tuner_u.train_on_text(text, n_steps=n_steps)
    post_u = [p.detach().clone() for p in tuner_u.adapter.parameters()]
    drift_unprotected = sum((a - b).pow(2).sum().item() for a, b in zip(pre_u, post_u))

    # Strong protection
    model_p = _tiny_model()
    tuner_p = OnlineFineTuner(
        model_p, tok,
        FineTuneConfig(learning_rate=1e-2, regularization_strength=10.0),
    )
    pre_p = [p.detach().clone() for p in tuner_p.adapter.parameters()]
    tuner_p.train_on_text(text, n_steps=n_steps)
    post_p = [p.detach().clone() for p in tuner_p.adapter.parameters()]
    drift_protected = sum((a - b).pow(2).sum().item() for a, b in zip(pre_p, post_p))

    assert drift_protected < drift_unprotected, (
        f"regularization should reduce drift: protected={drift_protected:.4f}, "
        f"unprotected={drift_unprotected:.4f}"
    )


def test_regularization_doesnt_completely_block_learning() -> None:
    """With moderate regularization, model should still learn (loss decreases)."""
    text = "abcabcabcabcabcabcabcabcabcabc"
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(
        model, tok,
        FineTuneConfig(learning_rate=1e-2, regularization_strength=0.01),
    )
    losses = []
    for _ in range(6):
        m = tuner.train_on_text(text, n_steps=1)
        losses.append(m["loss"])
    assert losses[-1] < losses[0], (
        f"moderate regularization shouldn't block learning: {losses[0]:.3f} → {losses[-1]:.3f}"
    )


# ----------------------------------------------------------------------
# Replay (capture-queue sampling)
# ----------------------------------------------------------------------


def test_replay_size_zero_is_default() -> None:
    """train_pending without replay_size shouldn't sample from trained turns."""
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok, FineTuneConfig(learning_rate=1e-2))

    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        cap.add_turn("seed-prompt ", "seed-ans", mark="positive")
        r1 = cap.train_pending(tuner)
        assert r1["trained"] == 1
        assert r1.get("replayed", 0) == 0

        # Now add another positive and check that w/o replay_size, nothing replays
        cap.add_turn("new-prompt ", "new-ans", mark="positive")
        r2 = cap.train_pending(tuner)
        assert r2["trained"] == 1
        assert r2["replayed"] == 0


def test_replay_size_samples_trained_turns() -> None:
    """With replay_size > 0, train_pending samples already-trained turns."""
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok, FineTuneConfig(learning_rate=1e-2))

    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        # Seed 3 trained turns
        for i in range(3):
            cap.add_turn(f"seed-{i} ", f"seed-ans-{i}", mark="positive")
        cap.train_pending(tuner)
        assert all(t.mark == "trained" for t in cap.all_turns())

        # New positive turn + replay_size=2 should pull 2 trained as replay
        cap.add_turn("new ", "new-ans", mark="positive")
        result = cap.train_pending(tuner, replay_size=2)
        assert result["trained"] == 1
        assert result["replayed"] == 2


def test_replay_doesnt_remark_trained_turns() -> None:
    """Replayed turns stay marked 'trained' (not re-promoted)."""
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok, FineTuneConfig(learning_rate=1e-2))

    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        for i in range(2):
            cap.add_turn(f"q-{i} ", f"a-{i}", mark="positive")
        cap.train_pending(tuner)
        # Add new + replay
        cap.add_turn("new ", "ans", mark="positive")
        cap.train_pending(tuner, replay_size=2)
        # All turns should be "trained" (not e.g. some replayed → "positive" again)
        marks = [t.mark for t in cap.all_turns()]
        assert marks == ["trained", "trained", "trained"]


def test_replay_capped_at_available() -> None:
    """If fewer trained turns exist than replay_size, sample all of them."""
    model = _tiny_model()
    tok = _CharTokenizer()
    tuner = OnlineFineTuner(model, tok, FineTuneConfig(learning_rate=1e-2))

    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "turns.jsonl")
        cap.add_turn("one ", "ans", mark="positive")
        cap.train_pending(tuner)  # 1 trained now
        cap.add_turn("new ", "ans", mark="positive")
        result = cap.train_pending(tuner, replay_size=10)
        # Only 1 trained turn available to replay
        assert result["replayed"] == 1


# End-to-end retention demo lives in examples/08_forgetting_protection_demo.py
# (it needs a real base model and many training passes; not appropriate as
# a unit test on a tiny synthetic model where patterns confound each other).
