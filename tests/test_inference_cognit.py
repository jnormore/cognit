"""End-to-end inference correctness tests for Cognit with caches."""
import pytest
import torch

from cognit import Cognit, CognitConfig, TierConfig
from cognit.inference.state import KVCache, MambaCache


def test_create_cache_aligns_with_layers_for_flat_hybrid():
    cfg = CognitConfig(vocab_size=64, d_model=32, n_layers=6, attn_n_heads=4, attn_every=3)
    model = Cognit(cfg)
    cache = model.create_cache(max_len=128)

    # Cache list aligns with layer list
    assert len(cache.layers) == len(model.layers)

    # Mamba layers get MambaCache, attention layers get KVCache
    pattern = cfg.resolve_layer_pattern()
    for i, layer_type in enumerate(pattern):
        if layer_type == "mamba":
            assert isinstance(cache.layers[i], MambaCache)
        elif layer_type == "attn":
            assert isinstance(cache.layers[i], KVCache)


def test_create_cache_skips_stateless_layers():
    """Promotion gates are stateless; they should map to None cache slots."""
    cfg = CognitConfig(
        vocab_size=64,
        d_model=32,
        n_layers=6,
        attn_every=0,
        tiers=[
            TierConfig(n_layers=2, dt_min=0.01, dt_max=1.0),
            TierConfig(n_layers=2, dt_min=0.001, dt_max=0.1),
            TierConfig(n_layers=2, dt_min=0.0001, dt_max=0.01),
        ],
        use_promotion_gates=True,
    )
    model = Cognit(cfg)
    cache = model.create_cache(max_len=128)

    # 6 mamba layers + 2 promotion gates = 8 layer slots in self.layers
    assert len(cache.layers) == len(model.layers)
    n_none = sum(1 for c in cache.layers if c is None)
    n_mamba = sum(1 for c in cache.layers if isinstance(c, MambaCache))
    assert n_none == 2  # the two promotion gates
    assert n_mamba == 6


def test_create_cache_raises_for_bridged_models():
    cfg = CognitConfig(
        vocab_size=64,
        d_model=32,
        n_layers=6,
        attn_every=0,
        attn_n_heads=4,
        tiers=[
            TierConfig(n_layers=2, dt_min=0.01, dt_max=1.0),
            TierConfig(n_layers=2, dt_min=0.001, dt_max=0.1),
            TierConfig(n_layers=2, dt_min=0.0001, dt_max=0.01),
        ],
        use_cross_tier_bridges=True,
    )
    model = Cognit(cfg)
    with pytest.raises(NotImplementedError, match="bridges or parallel slow"):
        model.create_cache(max_len=128)


def test_cognit_prefill_then_step_matches_full_prefill_pure_mamba():
    """End-to-end correctness for a pure-Mamba model."""
    cfg = CognitConfig(
        vocab_size=64, d_model=32, n_layers=4, attn_n_heads=4, attn_every=0
    )
    model = Cognit(cfg).eval()

    torch.manual_seed(0)
    full_tokens = torch.randint(0, cfg.vocab_size, (1, 8))

    with torch.no_grad():
        full_logits = model(full_tokens)

        cache = model.create_cache(max_len=16)
        _ = model(full_tokens[:, :7], caches=cache)
        step_logits = model(full_tokens[:, 7:8], caches=cache)

    assert torch.allclose(step_logits, full_logits[:, 7:8], atol=1e-5), (
        f"pure-Mamba prefill+step != full prefill; "
        f"max diff: {(step_logits - full_logits[:, 7:8]).abs().max().item()}"
    )


def test_cognit_prefill_then_step_matches_full_prefill_sparse_jamba():
    """End-to-end correctness for a sparse hybrid (the production target)."""
    cfg = CognitConfig(
        vocab_size=64, d_model=32, n_layers=6, attn_n_heads=4, attn_every=3
    )
    model = Cognit(cfg).eval()

    torch.manual_seed(0)
    full_tokens = torch.randint(0, cfg.vocab_size, (1, 10))

    with torch.no_grad():
        full_logits = model(full_tokens)

        cache = model.create_cache(max_len=20)
        _ = model(full_tokens[:, :9], caches=cache)
        step_logits = model(full_tokens[:, 9:10], caches=cache)

    assert torch.allclose(step_logits, full_logits[:, 9:10], atol=1e-5), (
        f"sparse-jamba prefill+step != full prefill; "
        f"max diff: {(step_logits - full_logits[:, 9:10]).abs().max().item()}"
    )


def test_cognit_token_by_token_matches_full_prefill_sparse_jamba():
    """Generating token-by-token from scratch matches a single full prefill."""
    cfg = CognitConfig(
        vocab_size=64, d_model=32, n_layers=6, attn_n_heads=4, attn_every=3
    )
    model = Cognit(cfg).eval()

    torch.manual_seed(0)
    full_tokens = torch.randint(0, cfg.vocab_size, (1, 8))

    with torch.no_grad():
        full_logits = model(full_tokens)

        cache = model.create_cache(max_len=16)
        step_outs = []
        for t in range(8):
            step_outs.append(model(full_tokens[:, t : t + 1], caches=cache))
        step_full = torch.cat(step_outs, dim=1)

    assert torch.allclose(step_full, full_logits, atol=1e-5), (
        f"token-by-token != full prefill; "
        f"max diff: {(step_full - full_logits).abs().max().item()}"
    )


def test_cache_memory_bytes_matches_layer_breakdown():
    """Cache.memory_bytes() should sum its layer caches correctly."""
    cfg = CognitConfig(
        vocab_size=64, d_model=32, n_layers=6, attn_n_heads=4, attn_every=3
    )
    model = Cognit(cfg)
    cache = model.create_cache(max_len=128)

    direct_sum = sum(
        lc.memory_bytes() for lc in cache.layers if lc is not None
    )
    assert cache.memory_bytes() == direct_sum
    assert cache.memory_mb() == direct_sum / 1e6


def test_cognit_load_roundtrips_via_checkpoint(tmp_path):
    """Save a model via the standard checkpoint format, then load it back."""
    cfg = CognitConfig(
        vocab_size=64, d_model=32, n_layers=4, attn_n_heads=4, attn_every=2
    )
    original = Cognit(cfg).eval()

    # Save in the format trainer.py uses
    ckpt_path = tmp_path / "test.pt"
    torch.save({
        "step": 0,
        "model": original.state_dict(),
        "model_config": cfg,
    }, ckpt_path)

    loaded = Cognit.load(ckpt_path)
    assert loaded.config.vocab_size == cfg.vocab_size
    assert loaded.config.d_model == cfg.d_model

    # Outputs should match
    tokens = torch.randint(0, cfg.vocab_size, (1, 4))
    with torch.no_grad():
        original_out = original(tokens)
        loaded_out = loaded(tokens)
    assert torch.allclose(original_out, loaded_out, atol=1e-6)


def test_cognit_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Cognit.load(tmp_path / "does-not-exist.pt")


def test_cognit_load_bad_checkpoint_raises(tmp_path):
    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"only_step": 5}, bad_ckpt)
    with pytest.raises(ValueError, match="missing 'model' or 'model_config'"):
        Cognit.load(bad_ckpt)
