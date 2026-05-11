"""Tests for cognit.profile.Profile.

These tests cover:

- Auto-creation semantics (default + named profiles)
- Per-profile isolation (two profiles are fully independent)
- Per-session isolation within a profile (separate SSM states)
- Shared adapter within a profile (sessions feed same LoRA)
- Auto-capture + mark + auto-train on session exit
- Adapter persistence across Profile reloads
- list_profiles / list_sessions

Tests use a tiny model + tiny checkpoint so they run in <1s each.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from cognit.model.hybrid import Cognit, CognitConfig
from cognit.profile import Profile, ProfileConfig


class _CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 64 for b in text.encode("utf-8")]

    def decode(self, ids) -> str:
        return "".join(chr(int(i)) for i in ids)


def _save_tiny_base(path: Path) -> None:
    """Write a tiny Cognit checkpoint to ``path``."""
    cfg = CognitConfig(
        vocab_size=64, d_model=32, n_layers=4, attn_every=4,
        mamba_d_state=8, mamba_d_conv=3, mamba_expand=2,
        attn_n_heads=4, attn_mlp_ratio=2.0,
    )
    torch.manual_seed(0)
    model = Cognit(cfg)
    torch.save(
        {"model": model.state_dict(), "model_config": cfg},
        path,
    )


@pytest.fixture
def tmp_cognit_root(tmp_path):
    """Sandboxed cognit root + a base checkpoint at a fixed path."""
    base = tmp_path / "base.pt"
    _save_tiny_base(base)
    return tmp_path / "cognit_root", base


# ----------------------------------------------------------------------
# Auto-creation
# ----------------------------------------------------------------------


def test_default_profile_auto_creates_with_base(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    assert prof.exists()
    assert prof.config_path.exists()
    assert prof.config is not None
    assert prof.config.name == "default"
    # base_checkpoint is recorded as absolute path
    assert Path(prof.config.base_checkpoint) == base


def test_named_profile_auto_creates_with_base(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="work", root=root, base_checkpoint=base, tokenizer=tok)
    assert prof.exists()
    assert prof.config.name == "work"


def test_loading_missing_profile_without_base_errors(tmp_cognit_root) -> None:
    root, _ = tmp_cognit_root
    tok = _CharTokenizer()
    with pytest.raises(FileNotFoundError, match="not found"):
        Profile.load(name="nonexistent", root=root, tokenizer=tok)


def test_reload_does_not_require_base(tmp_cognit_root) -> None:
    """Once a profile exists, base path is read from profile.json."""
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    # Reload without passing base_checkpoint
    prof2 = Profile.load(name="default", root=root, tokenizer=tok)
    assert Path(prof2.config.base_checkpoint) == base


# ----------------------------------------------------------------------
# Profile config persistence
# ----------------------------------------------------------------------


def test_profile_config_json_roundtrip(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    # Mutate config in memory and persist
    prof.config.lora_rank = 16
    import json
    with open(prof.config_path, "w") as f:
        json.dump(prof.config.to_json(), f)
    # Reload
    prof2 = Profile.load(name="default", root=root, tokenizer=tok)
    assert prof2.config.lora_rank == 16


# ----------------------------------------------------------------------
# Per-profile isolation
# ----------------------------------------------------------------------


def test_two_profiles_have_independent_adapters(tmp_cognit_root) -> None:
    """Train adapter in profile A; profile B sees the unchanged base behavior."""
    root, base = tmp_cognit_root
    tok = _CharTokenizer()

    # Set up profile A and teach it something
    prof_a = Profile.load(name="profA", root=root, base_checkpoint=base, tokenizer=tok)
    with prof_a.session("default") as s:
        s.prompt("hello world ", max_new_tokens=4, temperature=0.0)
        s.mark_last("positive")
    # train_on_exit fires
    assert prof_a.adapter_path.exists()
    snapshot_a = [p.detach().clone() for p in prof_a.tuner.adapter.parameters()]

    # Load profile B fresh — should not see A's adapter
    prof_b = Profile.load(name="profB", root=root, base_checkpoint=base, tokenizer=tok)
    snapshot_b = [p.detach().clone() for p in prof_b.tuner.adapter.parameters()]

    # B's adapter is freshly initialized (B=0 everywhere); A's is not.
    # Specifically B's lora_B is all zero, A's should have some nonzero entries.
    # Concretely: A and B should differ.
    diffs = [(a - b).abs().max().item() for a, b in zip(snapshot_a, snapshot_b)]
    assert any(d > 0 for d in diffs), (
        "profile A and profile B have identical adapters — isolation broken"
    )


def test_per_profile_session_files_separate(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    pA = Profile.load(name="A", root=root, base_checkpoint=base, tokenizer=tok)
    pB = Profile.load(name="B", root=root, base_checkpoint=base, tokenizer=tok)
    assert pA.sessions_dir != pB.sessions_dir
    assert pA.captures_path != pB.captures_path
    assert pA.adapter_path != pB.adapter_path


def test_captures_isolated_across_profiles(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    pA = Profile.load(name="A", root=root, base_checkpoint=base, tokenizer=tok)
    with pA.session() as s:
        s.prompt("hello A", max_new_tokens=2, temperature=0.0)

    pB = Profile.load(name="B", root=root, base_checkpoint=base, tokenizer=tok)
    # B's capture queue should be empty — A's turn is in A's queue only
    assert len(pB.captures) == 0
    assert len(pA.captures) == 1


# ----------------------------------------------------------------------
# Per-session isolation WITHIN a profile
# ----------------------------------------------------------------------


def test_sessions_within_profile_have_separate_ssm_state(tmp_cognit_root) -> None:
    """Two named sessions in the same profile maintain separate SSM caches."""
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    with prof.session("thread-a") as s:
        s.prompt("topic A: trees are tall", max_new_tokens=2, temperature=0.0)
    with prof.session("thread-b") as s:
        s.prompt("topic B: rivers are wet", max_new_tokens=2, temperature=0.0)
    # Both session SSM-state files should exist
    sessions = prof.list_sessions()
    assert "thread-a" in sessions
    assert "thread-b" in sessions


def test_sessions_within_profile_share_adapter(tmp_cognit_root) -> None:
    """A capture in session X and a capture in session Y both feed the same adapter."""
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)

    initial_params = [p.detach().clone() for p in prof.tuner.adapter.parameters()]

    with prof.session("thread-x") as s:
        s.prompt("hello x ", max_new_tokens=2, temperature=0.0)
        s.mark_last("positive")
    after_x = [p.detach().clone() for p in prof.tuner.adapter.parameters()]
    diff_after_x = sum((a - b).abs().sum().item() for a, b in zip(initial_params, after_x))
    assert diff_after_x > 0, "adapter did not change after thread-x"

    with prof.session("thread-y") as s:
        s.prompt("hello y ", max_new_tokens=2, temperature=0.0)
        s.mark_last("positive")
    after_y = [p.detach().clone() for p in prof.tuner.adapter.parameters()]
    diff_after_y = sum((a - b).abs().sum().item() for a, b in zip(after_x, after_y))
    assert diff_after_y > 0, (
        "adapter did not change after thread-y — sessions are not sharing the adapter"
    )


# ----------------------------------------------------------------------
# Auto-behavior
# ----------------------------------------------------------------------


def test_auto_capture_records_neutral_turn(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    with prof.session() as s:
        s.prompt("hello there", max_new_tokens=2, temperature=0.0)
    # Without marking, training shouldn't have happened, but capture exists
    turns = prof.captures.all_turns()
    assert len(turns) == 1
    assert turns[0].mark == "neutral"


def test_mark_last_then_auto_train_updates_adapter(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    before = [p.detach().clone() for p in prof.tuner.adapter.parameters()]
    with prof.session() as s:
        s.prompt("greet ", max_new_tokens=2, temperature=0.0)
        s.mark_last("positive")
    after = [p.detach().clone() for p in prof.tuner.adapter.parameters()]
    any_changed = any((a - b).abs().max().item() > 0 for a, b in zip(before, after))
    assert any_changed
    # Adapter file written
    assert prof.adapter_path.exists()


def test_correct_last_trains_on_correction(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    with prof.session() as s:
        s.prompt("Q: what year ", max_new_tokens=2, temperature=0.0)
        s.correct_last("A: 2026.")
    last = prof.captures.all_turns()[-1]
    assert last.mark == "trained", f"expected trained after auto-train, got {last.mark}"
    assert last.correction == "A: 2026."


def test_auto_promote_on_exit_trains_all_neutrals(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    prof.config.auto_promote_on_exit = True

    with prof.session() as s:
        s.prompt("hello a ", max_new_tokens=2, temperature=0.0)
        s.prompt("hello b ", max_new_tokens=2, temperature=0.0)

    marks = [t.mark for t in prof.captures.all_turns()]
    # Both should have been promoted then trained
    assert marks == ["trained", "trained"], marks


def test_disable_auto_train_skips_training(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    prof.config.auto_train_on_exit = False
    before = [p.detach().clone() for p in prof.tuner.adapter.parameters()]
    with prof.session() as s:
        s.prompt("greet ", max_new_tokens=2, temperature=0.0)
        s.mark_last("positive")
    after = [p.detach().clone() for p in prof.tuner.adapter.parameters()]
    # No training fired; adapter unchanged
    diffs = [(a - b).abs().max().item() for a, b in zip(before, after)]
    assert max(diffs) == 0


# ----------------------------------------------------------------------
# Persistence across reloads
# ----------------------------------------------------------------------


def test_adapter_persists_across_profile_reload(tmp_cognit_root) -> None:
    """Train an adapter, drop the Profile object, reload — adapter should match."""
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    with prof.session() as s:
        s.prompt("a ", max_new_tokens=2, temperature=0.0)
        s.mark_last("positive")
    pre = [p.detach().clone() for p in prof.tuner.adapter.parameters()]

    # New Profile object, same name + root
    prof2 = Profile.load(name="default", root=root, tokenizer=tok)
    post = [p.detach().clone() for p in prof2.tuner.adapter.parameters()]
    diffs = [(a - b).abs().max().item() for a, b in zip(pre, post)]
    assert max(diffs) < 1e-5, f"adapter changed across reload; max diff {max(diffs)}"


def test_session_ssm_state_persists_across_reload(tmp_cognit_root) -> None:
    """Open thread X, persist state, reload Profile, open thread X again,
    state was loaded (validated by file existing)."""
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    with prof.session("threadX") as s:
        s.prompt("xxx ", max_new_tokens=2, temperature=0.0)
    state_file = prof.sessions_dir / "threadX.safetensors"
    assert state_file.exists()

    # Reload, the session file should still be there
    prof2 = Profile.load(name="default", root=root, tokenizer=tok)
    assert "threadX" in prof2.list_sessions()


# ----------------------------------------------------------------------
# Listing
# ----------------------------------------------------------------------


def test_list_profiles(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    Profile.load(name="work", root=root, base_checkpoint=base, tokenizer=tok)
    Profile.load(name="personal", root=root, base_checkpoint=base, tokenizer=tok)
    assert Profile.list_profiles(root=root) == ["default", "personal", "work"]


def test_list_sessions(tmp_cognit_root) -> None:
    root, base = tmp_cognit_root
    tok = _CharTokenizer()
    prof = Profile.load(name="default", root=root, base_checkpoint=base, tokenizer=tok)
    with prof.session("a") as s:
        s.prompt("hi ", max_new_tokens=2, temperature=0.0)
    with prof.session("b") as s:
        s.prompt("hi ", max_new_tokens=2, temperature=0.0)
    assert prof.list_sessions() == ["a", "b"]
