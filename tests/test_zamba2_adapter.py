"""Tests for cognit.model.zamba2.Zamba2Adapter.

Uses a tiny synthetic Zamba2 config (~thousands of params) so tests run
without downloading the real 2.7B checkpoint. We verify that the wrapper:

- Exposes the forward(tokens, caches) signature InferenceEngine expects
- Threads the cache correctly: step-by-step decode matches one-shot prefill
- Plays nicely with LoRAAdapter (suffix matching finds Zamba2 layers)
- Reports parameter counts sensibly
"""
from __future__ import annotations

import pytest
import torch

from cognit.model.zamba2 import Zamba2Adapter, Zamba2Cache
from cognit.training.lora import LoRAAdapter, LoRAConfig, ZAMBA2_TARGETS


@pytest.fixture
def tiny_zamba2() -> Zamba2Adapter:
    """Tiny Zamba2 for fast tests; ~tens of thousands of params."""
    from transformers import Zamba2Config
    cfg = Zamba2Config(
        vocab_size=128,
        hidden_size=64,
        attention_hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        attention_head_dim=16,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_headdim=16,
        n_mamba_heads=8,
        kv_channels=16,
        chunk_size=4,
        hybrid_layer_ids=[2, 5],
        layers_block_type=["mamba"] * 2 + ["hybrid"] + ["mamba"] * 2 + ["hybrid"],
        max_position_embeddings=128,
        use_mem_eff_path=False,
    )
    torch.manual_seed(0)
    return Zamba2Adapter.from_config(cfg)


# ----------------------------------------------------------------------
# Basic shape + structure
# ----------------------------------------------------------------------


def test_adapter_constructs_and_reports_layers(tiny_zamba2: Zamba2Adapter) -> None:
    assert tiny_zamba2.n_layers == 6
    assert tiny_zamba2.hybrid_layer_indices == [2, 5]
    n = tiny_zamba2.num_parameters()
    assert n > 0, f"expected nonzero param count, got {n}"


def test_forward_no_cache_returns_logits(tiny_zamba2: Zamba2Adapter) -> None:
    tokens = torch.randint(0, 128, (1, 8))
    logits = tiny_zamba2(tokens)
    assert logits.shape == (1, 8, 128)
    assert torch.isfinite(logits).all()


def test_forward_with_cache_returns_logits_and_updates(tiny_zamba2: Zamba2Adapter) -> None:
    cache = tiny_zamba2.create_cache(max_len=64)
    assert isinstance(cache, Zamba2Cache)
    assert cache.hf_cache is None
    assert cache.n_consumed == 0

    tokens = torch.randint(0, 128, (1, 5))
    logits = tiny_zamba2(tokens, caches=cache)
    assert logits.shape == (1, 5, 128)
    assert cache.hf_cache is not None
    assert cache.n_consumed == 5


def test_prefill_then_step_matches_full_prefill(tiny_zamba2: Zamba2Adapter) -> None:
    """Step-by-step decode (with cache) must match a single prefill at the
    last position. This is the load-bearing inference correctness property."""
    torch.manual_seed(42)
    tokens = torch.randint(0, 128, (1, 6))

    # Full prefill in one call
    with torch.no_grad():
        full_logits = tiny_zamba2(tokens)

        # Prefill first 5, then step the 6th
        cache = tiny_zamba2.create_cache(max_len=64)
        _ = tiny_zamba2(tokens[:, :5], caches=cache)
        step_logits = tiny_zamba2(tokens[:, 5:6], caches=cache)

    diff = (step_logits - full_logits[:, 5:6]).abs().max().item()
    # Zamba2 is somewhat looser at this match than pure transformers due
    # to the Mamba quantization path; 1e-2 covers fp32 numeric noise.
    assert diff < 1e-2, f"prefill+step != full prefill; max diff: {diff}"


def test_cache_reset(tiny_zamba2: Zamba2Adapter) -> None:
    cache = tiny_zamba2.create_cache(max_len=64)
    _ = tiny_zamba2(torch.randint(0, 128, (1, 4)), caches=cache)
    assert cache.hf_cache is not None
    cache.reset()
    assert cache.hf_cache is None
    assert cache.n_consumed == 0


# ----------------------------------------------------------------------
# LoRA integration — the critical check
# ----------------------------------------------------------------------


def test_lora_finds_zamba2_linear_layers(tiny_zamba2: Zamba2Adapter) -> None:
    """ZAMBA2_TARGETS should match all expected Mamba + attention Linears."""
    cfg = LoRAConfig(targets=ZAMBA2_TARGETS)
    adapter = LoRAAdapter(tiny_zamba2, cfg)

    n_wraps = adapter.num_wrapped_layers()
    assert n_wraps > 0, "no Linear modules matched ZAMBA2_TARGETS"

    # Expected: each mamba layer has in_proj+out_proj. Hybrid layers ALSO
    # have a shared_transformer.self_attn with q/k/v/o. In this synthetic
    # config: 6 mamba mixers (one per layer) × 2 + 1 shared attn × 4 = 16.
    # We don't assert the exact number (HF can change internals) but check
    # the count is in a sane range.
    assert n_wraps >= 10, f"expected at least 10 wraps, got {n_wraps}"


def test_lora_only_trains_adapter_params(tiny_zamba2: Zamba2Adapter) -> None:
    cfg = LoRAConfig(targets=ZAMBA2_TARGETS)
    adapter = LoRAAdapter(tiny_zamba2, cfg)

    trainable = [name for name, p in tiny_zamba2.named_parameters() if p.requires_grad]
    # All trainable params should be LoRA params
    for name in trainable:
        assert "lora_A" in name or "lora_B" in name, (
            f"non-LoRA param trainable: {name}"
        )
    # Base params frozen
    for name, p in tiny_zamba2.named_parameters():
        if "lora_" not in name:
            assert not p.requires_grad, f"base param {name} not frozen"


def test_lora_identity_at_init_on_zamba2(tiny_zamba2: Zamba2Adapter) -> None:
    """Adapter at init should not change model output (lora_B = 0)."""
    tokens = torch.randint(0, 128, (1, 8))
    with torch.no_grad():
        before = tiny_zamba2(tokens)
        _ = LoRAAdapter(tiny_zamba2, LoRAConfig(targets=ZAMBA2_TARGETS))
        after = tiny_zamba2(tokens)
    diff = (before - after).abs().max().item()
    assert diff < 1e-5, f"LoRA changed output at init on Zamba2; diff={diff}"


def test_lora_perturbed_changes_zamba2_output(tiny_zamba2: Zamba2Adapter) -> None:
    """Perturbing lora_B should change the model's output."""
    adapter = LoRAAdapter(tiny_zamba2, LoRAConfig(targets=ZAMBA2_TARGETS))
    tokens = torch.randint(0, 128, (1, 8))

    with torch.no_grad():
        before = tiny_zamba2(tokens)
        for _, lora in adapter._wrapped:
            lora.lora_B.normal_(0.0, 0.01)
        after = tiny_zamba2(tokens)

    diff = (before - after).abs().max().item()
    assert diff > 1e-4, f"perturbed LoRA produced no change; diff={diff}"


# ----------------------------------------------------------------------
# SSM session persistence — save / load / continue should match continuous
# ----------------------------------------------------------------------


def test_ssm_state_dict_extracts_per_layer(tiny_zamba2: Zamba2Adapter) -> None:
    cache = tiny_zamba2.create_cache(max_len=64)
    _ = tiny_zamba2(torch.randint(0, 128, (1, 6)), caches=cache)
    state = cache.ssm_state_dict()
    # Each layer should have both conv_states and recurrent_states keys
    assert len(state) > 0
    layer_ids = {key.split(".")[0] for key in state}
    assert len(layer_ids) == tiny_zamba2.n_layers
    for lid in layer_ids:
        assert f"{lid}.conv_states" in state
        assert f"{lid}.recurrent_states" in state


def test_ssm_state_dict_empty_on_fresh_cache(tiny_zamba2: Zamba2Adapter) -> None:
    cache = tiny_zamba2.create_cache(max_len=64)
    # No forward pass yet → cache.hf_cache is None
    assert cache.ssm_state_dict() == {}


def test_save_load_continue_produces_finite_logits(tiny_zamba2: Zamba2Adapter) -> None:
    """SSM save/load/continue should produce finite logits and not crash.

    The CONTRACT for hybrid models is intentionally weak: SSM tensors
    round-trip exactly (verified in test_session_store_round_trip_on_zamba2),
    but we DON'T promise that resumed sessions match continuous prefill —
    KV cache is deliberately discarded between sessions, which loses
    attention's exact-recall channel. On a hybrid model this means
    resumed inference has compressed (SSM) memory but no token-level
    recall of the previous session.

    This test exists to catch crashes / NaNs in the load path.
    """
    torch.manual_seed(7)
    tokens = torch.randint(0, 128, (1, 12))

    with torch.no_grad():
        cache_a = tiny_zamba2.create_cache(max_len=64)
        _ = tiny_zamba2(tokens[:, :8], caches=cache_a)
        saved = cache_a.ssm_state_dict()

        cache_b = tiny_zamba2.create_cache(max_len=64)
        cache_b.load_ssm_state_dict(saved, tiny_zamba2)
        resumed = tiny_zamba2(tokens[:, 8:], caches=cache_b)

    assert torch.isfinite(resumed).all(), "resumed inference produced NaN/Inf"
    assert resumed.shape[1] == 4, f"unexpected output length: {resumed.shape}"


def test_session_store_round_trip_on_zamba2(tiny_zamba2: Zamba2Adapter, tmp_path) -> None:
    """End-to-end SessionStore.save/load on a Zamba2Cache."""
    from cognit.session import SessionStore

    store = SessionStore(tmp_path)
    cache_a = tiny_zamba2.create_cache(max_len=64)
    _ = tiny_zamba2(torch.randint(0, 128, (1, 6)), caches=cache_a)
    saved_path = store.save("test", cache_a, model=tiny_zamba2)
    assert saved_path is not None and saved_path.exists()

    # Fresh cache, load back
    cache_b = tiny_zamba2.create_cache(max_len=64)
    loaded = store.load("test", cache_b, model=tiny_zamba2)
    assert loaded is True
    assert cache_b.hf_cache is not None

    # Round-trip preserves SSM tensors (within numeric tolerance)
    a_state = cache_a.ssm_state_dict()
    b_state = cache_b.ssm_state_dict()
    assert set(a_state.keys()) == set(b_state.keys())
    for k in a_state:
        diff = (a_state[k] - b_state[k]).abs().max().item()
        assert diff < 1e-4, f"{k}: round-trip diff {diff}"
