import pytest
import torch

from cognit import Cognit, CognitConfig


def _devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def _tiny_config(**overrides) -> CognitConfig:
    base = dict(
        vocab_size=128,
        d_model=64,
        n_layers=4,
        attn_every=2,
        attn_n_heads=4,
    )
    base.update(overrides)
    return CognitConfig(**base)


@pytest.mark.parametrize("device", _devices())
def test_cognit_forward_shape(device: str) -> None:
    cfg = _tiny_config()
    model = Cognit(cfg).to(device)

    b, l = 2, 16
    tokens = torch.randint(0, cfg.vocab_size, (b, l), device=device)
    logits = model(tokens)

    assert logits.shape == (b, l, cfg.vocab_size)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("device", _devices())
def test_cognit_backward(device: str) -> None:
    cfg = _tiny_config()
    model = Cognit(cfg).to(device)

    tokens = torch.randint(0, cfg.vocab_size, (2, 8), device=device)
    logits = model(tokens)
    loss = logits.sum()
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"


def test_layer_pattern_default_3_to_1() -> None:
    cfg = CognitConfig(d_model=64, n_layers=12, attn_every=4)
    pattern = cfg.resolve_layer_pattern()
    assert pattern == [
        "mamba", "mamba", "mamba", "attn",
        "mamba", "mamba", "mamba", "attn",
        "mamba", "mamba", "mamba", "attn",
    ]


def test_layer_pattern_explicit() -> None:
    explicit = ["attn", "mamba", "mamba", "attn"]
    cfg = CognitConfig(d_model=64, n_layers=4, layer_pattern=explicit)
    assert cfg.resolve_layer_pattern() == explicit


def test_layer_pattern_pure_mamba() -> None:
    cfg = CognitConfig(d_model=64, n_layers=4, attn_every=0)
    assert cfg.resolve_layer_pattern() == ["mamba"] * 4


def test_layer_pattern_length_mismatch_raises() -> None:
    cfg = CognitConfig(d_model=64, n_layers=4, layer_pattern=["mamba", "attn"])
    with pytest.raises(ValueError):
        cfg.resolve_layer_pattern()


def test_pure_transformer_variant() -> None:
    """Pluggable interface should produce a pure Transformer when all layers are attn."""
    cfg = CognitConfig(
        vocab_size=128,
        d_model=64,
        n_layers=4,
        layer_pattern=["attn", "attn", "attn", "attn"],
        attn_n_heads=4,
    )
    model = Cognit(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(tokens)
    assert logits.shape == (2, 8, cfg.vocab_size)


def test_pure_mamba_variant() -> None:
    cfg = CognitConfig(
        vocab_size=128,
        d_model=64,
        n_layers=4,
        attn_every=0,
    )
    model = Cognit(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(tokens)
    assert logits.shape == (2, 8, cfg.vocab_size)


def test_num_parameters_excludes_embeddings_correctly() -> None:
    cfg = _tiny_config()
    model = Cognit(cfg)
    n_with = model.num_parameters(exclude_embeddings=False)
    n_without = model.num_parameters(exclude_embeddings=True)
    assert n_without < n_with
    assert n_with - n_without == cfg.vocab_size * cfg.d_model


def test_initial_loss_near_log_vocab() -> None:
    """Untrained model with proper init should produce loss close to log(vocab_size)."""
    import math

    from torch.nn import functional as F

    cfg = CognitConfig(vocab_size=128, d_model=64, n_layers=2, attn_n_heads=4)
    model = Cognit(cfg)

    tokens = torch.randint(0, cfg.vocab_size, (8, 32))
    logits = model(tokens[:, :-1])
    targets = tokens[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))

    expected = math.log(cfg.vocab_size)
    # Init should put loss within 1.5x of log(V) — generous slack for a random model
    assert loss.item() < expected * 1.5, (
        f"initial loss {loss.item():.2f} is far from expected {expected:.2f} — "
        f"check initialization"
    )


# ---------------------------------------------------------------------------
# Hierarchical / multi-timescale tier tests
# ---------------------------------------------------------------------------


from cognit import TierConfig
from cognit.model.mamba import MambaBlock


def test_tier_layer_count_must_match_n_layers() -> None:
    with pytest.raises(ValueError, match="sum of tier"):
        CognitConfig(
            d_model=64,
            n_layers=6,
            tiers=[
                TierConfig(n_layers=2, dt_min=0.001, dt_max=0.1),
                TierConfig(n_layers=2, dt_min=0.01, dt_max=1.0),
                # missing 2 — total 4 != 6
            ],
        )


def test_resolve_tier_for_layer_returns_correct_tier() -> None:
    cfg = CognitConfig(
        d_model=64,
        n_layers=6,
        tiers=[
            TierConfig(n_layers=2, dt_min=0.001, dt_max=0.1),
            TierConfig(n_layers=2, dt_min=0.01, dt_max=1.0),
            TierConfig(n_layers=2, dt_min=0.1, dt_max=10.0),
        ],
    )
    assert cfg.resolve_tier_for_layer(0).dt_min == 0.001
    assert cfg.resolve_tier_for_layer(1).dt_min == 0.001
    assert cfg.resolve_tier_for_layer(2).dt_min == 0.01
    assert cfg.resolve_tier_for_layer(3).dt_min == 0.01
    assert cfg.resolve_tier_for_layer(4).dt_min == 0.1
    assert cfg.resolve_tier_for_layer(5).dt_min == 0.1


def test_resolve_tier_returns_none_for_flat() -> None:
    cfg = CognitConfig(d_model=64, n_layers=4)
    assert cfg.resolve_tier_for_layer(0) is None


def test_hierarchical_model_builds_and_forwards() -> None:
    cfg = CognitConfig(
        vocab_size=128,
        d_model=64,
        n_layers=6,
        attn_n_heads=4,
        attn_every=3,
        tiers=[
            TierConfig(n_layers=2, dt_min=0.001, dt_max=0.1),
            TierConfig(n_layers=2, dt_min=0.01, dt_max=1.0),
            TierConfig(n_layers=2, dt_min=0.1, dt_max=10.0),
        ],
    )
    model = Cognit(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(tokens)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_hierarchical_layers_have_separated_dt_distributions() -> None:
    """Mamba layers in different tiers should have different effective dt values.

    dt = softplus(dt_proj.bias). Initialized so dt is uniform on log-scale in
    [dt_min, dt_max]. Mean dt should roughly match the geometric mean of the
    range. With 100x-separated ranges across tiers, mean dt should be
    well-separated.
    """
    from torch.nn import functional as F

    cfg = CognitConfig(
        d_model=64,
        n_layers=6,
        attn_every=0,  # all Mamba, easier to indexed
        tiers=[
            TierConfig(n_layers=2, dt_min=0.001, dt_max=0.1),    # geom mean ≈ 0.01
            TierConfig(n_layers=2, dt_min=0.01, dt_max=1.0),     # geom mean ≈ 0.1
            TierConfig(n_layers=2, dt_min=0.1, dt_max=10.0),     # geom mean ≈ 1.0
        ],
    )
    model = Cognit(cfg)

    layer_dt_means = []
    for layer in model.layers:
        assert isinstance(layer, MambaBlock), "expected all Mamba layers in this config"
        dt_mean = F.softplus(layer.dt_proj.bias).mean().item()
        layer_dt_means.append(dt_mean)

    fast_mean = sum(layer_dt_means[:2]) / 2
    mid_mean = sum(layer_dt_means[2:4]) / 2
    slow_mean = sum(layer_dt_means[4:6]) / 2

    # 100x range separation; means should be at least 5x apart between adjacent tiers
    assert mid_mean > fast_mean * 5, f"mid {mid_mean:.4f} not > fast {fast_mean:.4f} * 5"
    assert slow_mean > mid_mean * 5, f"slow {slow_mean:.4f} not > mid {mid_mean:.4f} * 5"


def test_hierarchical_param_count_matches_flat_when_d_state_unchanged() -> None:
    """Hierarchy that overrides only dt ranges (not d_state) should have the
    same parameter count as the flat baseline."""
    flat_cfg = CognitConfig(
        vocab_size=128,
        d_model=64,
        n_layers=6,
        attn_every=3,
        attn_n_heads=4,
        mamba_d_state=16,
    )
    hier_cfg = CognitConfig(
        vocab_size=128,
        d_model=64,
        n_layers=6,
        attn_every=3,
        attn_n_heads=4,
        mamba_d_state=16,  # same default; tiers don't override d_state
        tiers=[
            TierConfig(n_layers=2, dt_min=0.001, dt_max=0.1),
            TierConfig(n_layers=2, dt_min=0.01, dt_max=1.0),
            TierConfig(n_layers=2, dt_min=0.1, dt_max=10.0),
        ],
    )

    flat_n = Cognit(flat_cfg).num_parameters()
    hier_n = Cognit(hier_cfg).num_parameters()
    assert flat_n == hier_n, (
        f"hier ({hier_n}) should match flat ({flat_n}) at same d_state — "
        f"only init differs"
    )


# ---------------------------------------------------------------------------
# Promotion gate tests
# ---------------------------------------------------------------------------


from cognit import PromotionGate


def test_promotion_gate_initially_near_identity() -> None:
    """With weight=0 and bias=2, gate output ≈ sigmoid(2) * x ≈ 0.88 * x."""
    gate = PromotionGate(d_model=32)
    x = torch.randn(2, 8, 32)
    y = gate(x)
    assert y.shape == x.shape
    # sigmoid(2) ≈ 0.8808
    expected = torch.sigmoid(torch.tensor(2.0)) * x
    assert torch.allclose(y, expected, atol=1e-5)


def test_promotion_gate_inserted_only_at_tier_boundaries() -> None:
    """A 3-tier model with use_promotion_gates=True should have 2 PromotionGate
    layers (one between fast↔mid, one between mid↔slow)."""
    cfg = CognitConfig(
        vocab_size=64,
        d_model=32,
        n_layers=6,
        attn_every=0,  # all Mamba
        tiers=[
            TierConfig(n_layers=2, dt_min=0.01, dt_max=1.0),
            TierConfig(n_layers=2, dt_min=0.001, dt_max=0.1),
            TierConfig(n_layers=2, dt_min=0.0001, dt_max=0.01),
        ],
        use_promotion_gates=True,
    )
    model = Cognit(cfg)
    n_gates = sum(1 for layer in model.layers if isinstance(layer, PromotionGate))
    assert n_gates == 2, f"expected 2 promotion gates at tier boundaries, got {n_gates}"


def test_no_promotion_gates_in_flat_model() -> None:
    cfg = CognitConfig(d_model=32, n_layers=6, attn_every=0)  # no tiers
    model = Cognit(cfg)
    n_gates = sum(1 for layer in model.layers if isinstance(layer, PromotionGate))
    assert n_gates == 0


def test_no_promotion_gates_when_flag_off_even_with_tiers() -> None:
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
        use_promotion_gates=False,
    )
    model = Cognit(cfg)
    n_gates = sum(1 for layer in model.layers if isinstance(layer, PromotionGate))
    assert n_gates == 0


def test_gated_hierarchical_model_forward_and_backward() -> None:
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
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(tokens)
    assert logits.shape == (2, 8, cfg.vocab_size)
    loss = logits.sum()
    loss.backward()
    # Gates should accumulate gradients
    for layer in model.layers:
        if isinstance(layer, PromotionGate):
            assert layer.gate_proj.weight.grad is not None
            assert layer.gate_proj.bias.grad is not None


# ---------------------------------------------------------------------------
# Cross-tier bridge tests
# ---------------------------------------------------------------------------


from cognit import CrossTierBridge


def test_cross_tier_bridge_initially_zero_contribution() -> None:
    """With out_proj zero-init, bridge output should equal main_x at init."""
    bridge = CrossTierBridge(d_model=32, n_heads=4)
    main_x = torch.randn(2, 8, 32)
    slow_x = torch.randn(2, 8, 32)
    out = bridge(main_x, slow_x)
    assert torch.allclose(out, main_x, atol=1e-5)


def test_cross_tier_bridge_requires_tiers() -> None:
    with pytest.raises(ValueError, match="requires tiers"):
        CognitConfig(d_model=32, n_layers=4, use_cross_tier_bridges=True)
        # ValueError raised during Cognit() construction, not config build
        cfg = CognitConfig(d_model=32, n_layers=4, use_cross_tier_bridges=True)
        Cognit(cfg)


def test_bridged_model_slow_pathway_holds_slow_tier_layers() -> None:
    """When bridges enabled, the slow tier's Mamba layers move out of self.layers."""
    cfg = CognitConfig(
        vocab_size=64,
        d_model=32,
        n_layers=6,
        attn_every=0,
        attn_n_heads=4,
        tiers=[
            TierConfig(n_layers=2, dt_min=0.01, dt_max=1.0),     # fast
            TierConfig(n_layers=2, dt_min=0.001, dt_max=0.1),    # mid
            TierConfig(n_layers=2, dt_min=0.0001, dt_max=0.01),  # slow
        ],
        use_cross_tier_bridges=True,
    )
    model = Cognit(cfg)
    # Slow pathway should hold the 2 slow-tier layers
    assert len(model.slow_pathway) == 2
    # Main self.layers should hold the 4 fast+mid layers (no gates here)
    assert len(model.layers) == 4
    assert model.bridge is not None


def test_bridged_model_forward_and_backward() -> None:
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
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(tokens)
    assert logits.shape == (2, 8, cfg.vocab_size)
    loss = logits.sum()
    loss.backward()
    # Slow pathway and bridge should accumulate gradients
    for layer in model.slow_pathway:
        for p in layer.parameters():
            assert p.grad is not None, "slow pathway param has no gradient"
    for p in model.bridge.parameters():
        assert p.grad is not None, "bridge param has no gradient"


def test_bridge_kv_source_embeddings_skips_slow_pathway() -> None:
    """With bridge_kv_source='embeddings', no slow_pathway should be built."""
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
        bridge_kv_source="embeddings",
    )
    model = Cognit(cfg)
    assert len(model.slow_pathway) == 0
    # Main pathway has only fast+mid tier layers
    assert len(model.layers) == 4
    assert model.bridge is not None


def test_bridge_to_embeddings_forward_and_backward() -> None:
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
        bridge_kv_source="embeddings",
    )
    model = Cognit(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(tokens)
    assert logits.shape == (2, 8, cfg.vocab_size)
    loss = logits.sum()
    loss.backward()
    for p in model.bridge.parameters():
        assert p.grad is not None


def test_bridged_model_output_unaffected_by_slow_pathway_at_init() -> None:
    """At init, ``out_proj.weight = 0`` means the bridge adds zero to the main
    pathway output. So changing the slow-pathway *inputs* (or even its weights)
    should not change the bridged model's logits at init."""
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
    tokens = torch.randint(0, 64, (1, 4))
    out_before = model(tokens)

    # Perturb slow pathway weights — output should be unchanged because the
    # bridge zeros out their contribution.
    with torch.no_grad():
        for p in model.slow_pathway.parameters():
            p.add_(torch.randn_like(p))
    out_after = model(tokens)
    assert torch.allclose(out_before, out_after, atol=1e-5), (
        f"slow pathway perturbation leaked to output through zero-init bridge "
        f"(max diff: {(out_before - out_after).abs().max().item()})"
    )
