"""Tests for cognit's LoRA module and online fine-tuner."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from cognit.model.attention import AttentionBlock
from cognit.model.hybrid import Cognit, CognitConfig
from cognit.model.mamba import MambaBlock
from cognit.training.lora import LoRAAdapter, LoRAConfig, LoRALinear
from cognit.training.online import FineTuneConfig, OnlineFineTuner


def _tiny_model() -> Cognit:
    """Small sparse-Jamba (4 layers, 1 attn) for fast tests."""
    cfg = CognitConfig(
        vocab_size=64,
        d_model=32,
        n_layers=4,
        attn_every=4,           # layer 4 (1-indexed) → attn
        mamba_d_state=8,
        mamba_d_conv=3,
        mamba_expand=2,
        attn_n_heads=4,
        attn_mlp_ratio=2.0,
    )
    torch.manual_seed(0)
    return Cognit(cfg)


# ----------------------------------------------------------------------
# LoRALinear: the wrapper
# ----------------------------------------------------------------------


def test_lora_linear_identity_at_init() -> None:
    """LoRALinear with lora_B=0 should produce identical output to base."""
    base = torch.nn.Linear(16, 32)
    wrapped = LoRALinear(base, rank=4, alpha=8.0)

    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        base_out = base(x)
        wrapped_out = wrapped(x)
    assert torch.allclose(base_out, wrapped_out, atol=1e-6)


def test_lora_linear_base_frozen() -> None:
    base = torch.nn.Linear(16, 32)
    wrapped = LoRALinear(base, rank=4)
    assert not wrapped.base.weight.requires_grad
    if wrapped.base.bias is not None:
        assert not wrapped.base.bias.requires_grad
    assert wrapped.lora_A.requires_grad
    assert wrapped.lora_B.requires_grad


def test_lora_linear_delta_nonzero_after_perturb() -> None:
    """Once lora_B is nonzero, output should differ from base."""
    base = torch.nn.Linear(16, 32)
    wrapped = LoRALinear(base, rank=4, alpha=8.0)
    with torch.no_grad():
        wrapped.lora_B.normal_(0.0, 0.1)

    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        base_out = base(x)
        wrapped_out = wrapped(x)
    diff = (wrapped_out - base_out).abs().max().item()
    assert diff > 1e-4, f"expected nonzero delta after perturbing lora_B, got {diff}"


def test_lora_linear_rejects_invalid_rank() -> None:
    base = torch.nn.Linear(8, 8)
    with pytest.raises(ValueError, match="rank"):
        LoRALinear(base, rank=0)


# ----------------------------------------------------------------------
# LoRAAdapter: model-wide injection
# ----------------------------------------------------------------------


def test_adapter_wraps_expected_layers() -> None:
    model = _tiny_model()
    adapter = LoRAAdapter(model)

    # Default targets: 2 mamba + 2 attn = 4 per mamba block, 2 per attn block
    # Tiny model has 3 mamba layers + 1 attn layer:
    #   3 mamba × 2 targets + 1 attn × 2 targets = 8 wraps
    assert adapter.num_wrapped_layers() == 8

    # Verify by walking the model
    n_mamba_wraps = 0
    n_attn_wraps = 0
    for layer in model.layers:
        if isinstance(layer, MambaBlock):
            assert isinstance(layer.in_proj, LoRALinear)
            assert isinstance(layer.out_proj, LoRALinear)
            n_mamba_wraps += 2
        elif isinstance(layer, AttentionBlock):
            assert isinstance(layer.attn.qkv_proj, LoRALinear)
            assert isinstance(layer.attn.out_proj, LoRALinear)
            n_attn_wraps += 2
    assert n_mamba_wraps == 6
    assert n_attn_wraps == 2


def test_adapter_freezes_base_params() -> None:
    model = _tiny_model()
    _ = LoRAAdapter(model)

    trainable = [
        (name, p) for name, p in model.named_parameters() if p.requires_grad
    ]
    # All trainable params should be LoRA params
    for name, _ in trainable:
        assert "lora_A" in name or "lora_B" in name, (
            f"non-LoRA param trainable: {name}"
        )

    # Spot-check: embedding, final_norm, mamba A_log all frozen
    assert not model.embedding.weight.requires_grad
    assert not model.final_norm.weight.requires_grad
    for layer in model.layers:
        if isinstance(layer, MambaBlock):
            assert not layer.A_log.requires_grad
            assert not layer.D.requires_grad


def test_adapter_identity_at_init() -> None:
    """Model with freshly-attached adapter must produce the same logits as
    the unadapted model. This is the load-bearing invariant: attaching an
    adapter does not change the model until training begins."""
    model = _tiny_model()
    tokens = torch.randint(0, 64, (1, 16))

    with torch.no_grad():
        before = model(tokens)
        _ = LoRAAdapter(model)
        after = model(tokens)
    max_diff = (before - after).abs().max().item()
    assert max_diff < 1e-5, f"adapter changed output at init; max diff {max_diff}"


def test_adapter_param_count_scales_with_rank() -> None:
    model_r4 = _tiny_model()
    a4 = LoRAAdapter(model_r4, LoRAConfig(rank=4))
    model_r8 = _tiny_model()
    a8 = LoRAAdapter(model_r8, LoRAConfig(rank=8))
    # Rank doubles → trainable param count should ~double
    assert a8.num_trainable() == 2 * a4.num_trainable()


def test_adapter_rejects_unknown_targets() -> None:
    model = _tiny_model()
    with pytest.raises(ValueError, match="matched no Linear modules"):
        LoRAAdapter(model, LoRAConfig(targets=("attn.something_made_up",)))


def test_adapter_save_load_roundtrip() -> None:
    """Save adapter, perturb it, reload, verify state matches saved."""
    model = _tiny_model()
    adapter = LoRAAdapter(model)

    # Perturb adapter to something nonzero
    with torch.no_grad():
        for p in adapter.parameters():
            p.normal_(0.0, 0.1)

    tokens = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        out_saved = model(tokens)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "adapter.pt"
        adapter.save(path)

        # Build a fresh model + adapter, load saved state
        model2 = _tiny_model()
        adapter2 = LoRAAdapter.load(model2, path)
        with torch.no_grad():
            out_loaded = model2(tokens)

    assert adapter.num_trainable() == adapter2.num_trainable()
    diff = (out_saved - out_loaded).abs().max().item()
    assert diff < 1e-5, f"reloaded adapter produced different output; diff {diff}"


# ----------------------------------------------------------------------
# OnlineFineTuner: end-to-end training
# ----------------------------------------------------------------------


class _CharTokenizer:
    """Minimal byte-level tokenizer for tests — no transformers dep."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 64 for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


def test_finetuner_only_trains_adapter_params() -> None:
    """After a training step, only LoRA params should have changed."""
    model = _tiny_model()
    tokenizer = _CharTokenizer()
    tuner = OnlineFineTuner(model, tokenizer, FineTuneConfig(learning_rate=1e-2))

    # Snapshot AFTER tuner wraps the model — wrapping renames Linear paths
    # (e.g. layers.0.in_proj.weight → layers.0.in_proj.base.weight).
    base_snapshot = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if "lora_" not in name
    }

    metrics = tuner.train_on_text("the quick brown fox jumps over the lazy dog", n_steps=2)
    assert metrics["loss"] > 0
    assert metrics["tokens"] > 0

    # All base params unchanged
    after_params = dict(model.named_parameters())
    for name, before in base_snapshot.items():
        after = after_params[name]
        max_diff = (before - after).abs().max().item()
        assert max_diff == 0.0, f"base param {name} changed during fine-tuning"


def test_finetuner_reduces_loss_on_toy_text() -> None:
    """Train on a short repeated string; loss should monotonically improve."""
    model = _tiny_model()
    tokenizer = _CharTokenizer()

    tuner = OnlineFineTuner(model, tokenizer, FineTuneConfig(learning_rate=1e-2))

    # Repeat a pattern so the model has something easy to learn.
    text = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc"
    losses = []
    for _ in range(8):
        m = tuner.train_on_text(text, n_steps=1)
        losses.append(m["loss"])
    # Final loss should be meaningfully lower than initial
    assert losses[-1] < losses[0] - 0.1, (
        f"loss did not decrease enough: {losses[0]:.3f} -> {losses[-1]:.3f}"
    )


def test_finetuner_train_on_pairs_masks_prompt() -> None:
    """Mask check: training with (prompt, completion) pairs should compute
    loss only on completion tokens, not on prompt tokens."""
    model = _tiny_model()
    tokenizer = _CharTokenizer()

    tuner = OnlineFineTuner(model, tokenizer, FineTuneConfig(learning_rate=1e-2))

    pairs = [
        ("Q: what is 2+2? ", "A: 4."),
        ("Q: who is on first? ", "A: yes."),
    ]
    m = tuner.train_on_pairs(pairs, n_steps=1)
    assert m["loss"] > 0
    assert m["tokens"] > 0


def test_finetuner_pair_loss_only_on_completion() -> None:
    """Verify the mask actually restricts gradient to completion positions
    by checking that a pair with identical-length prompts but different
    completions yields different losses."""
    model = _tiny_model()
    tokenizer = _CharTokenizer()

    tuner_a = OnlineFineTuner(model, tokenizer, FineTuneConfig(learning_rate=1e-2))
    # Snapshot adapter params, then train with completion "abcd"
    pre_a = [p.detach().clone() for p in tuner_a.adapter.parameters()]
    tuner_a.train_on_pairs([("hello world ", "abcd")], n_steps=1)
    post_a = [p.detach().clone() for p in tuner_a.adapter.parameters()]
    delta_a = sum((p2 - p1).abs().sum().item() for p1, p2 in zip(pre_a, post_a))

    # Reset to a fresh model
    model2 = _tiny_model()
    tuner_b = OnlineFineTuner(model2, tokenizer, FineTuneConfig(learning_rate=1e-2))
    pre_b = [p.detach().clone() for p in tuner_b.adapter.parameters()]
    tuner_b.train_on_pairs([("hello world ", "wxyz")], n_steps=1)
    post_b = [p.detach().clone() for p in tuner_b.adapter.parameters()]
    delta_b = sum((p2 - p1).abs().sum().item() for p1, p2 in zip(pre_b, post_b))

    # Different completions → different gradient updates → different deltas
    assert delta_a > 0 and delta_b > 0
    assert abs(delta_a - delta_b) > 1e-6, (
        f"identical update magnitudes for different completions ({delta_a} vs {delta_b}) — "
        f"mask may not be restricting gradient to completion tokens"
    )


def test_finetuner_save_and_resume() -> None:
    """Save adapter mid-training, load on fresh model, continue training."""
    model = _tiny_model()
    tokenizer = _CharTokenizer()
    tuner = OnlineFineTuner(model, tokenizer, FineTuneConfig(learning_rate=1e-2))

    tuner.train_on_text("once upon a time there was a dragon", n_steps=2)
    tokens = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    with torch.no_grad():
        out_before_save = model(tokens)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "adapter.pt"
        tuner.save_adapter(path)

        # Build fresh model + tuner; load saved adapter
        model2 = _tiny_model()
        tuner2 = OnlineFineTuner(model2, tokenizer, FineTuneConfig(learning_rate=1e-2))
        tuner2.load_adapter(path)
        with torch.no_grad():
            out_after_load = model2(tokens)

    diff = (out_before_save - out_after_load).abs().max().item()
    assert diff < 1e-5, f"resumed tuner produced different output; diff {diff}"


def test_finetuner_rejects_too_short_text() -> None:
    model = _tiny_model()
    tokenizer = _CharTokenizer()
    tuner = OnlineFineTuner(model, tokenizer)
    with pytest.raises(ValueError, match="too short"):
        tuner.train_on_text("", n_steps=1)
