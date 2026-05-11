import pytest
import torch

from cognit.model.attention import (
    AttentionBlock,
    AttentionConfig,
    CausalSelfAttention,
    SwiGLU,
)
from cognit.model.common import RMSNorm


def _devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


@pytest.mark.parametrize("device", _devices())
def test_attention_block_forward_shape(device: str) -> None:
    cfg = AttentionConfig(d_model=64, n_heads=4)
    block = AttentionBlock(cfg).to(device)

    b, l = 2, 32
    x = torch.randn(b, l, cfg.d_model, device=device)
    y = block(x)

    assert y.shape == (b, l, cfg.d_model)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("device", _devices())
def test_attention_block_backward(device: str) -> None:
    cfg = AttentionConfig(d_model=32, n_heads=4)
    block = AttentionBlock(cfg).to(device)
    x = torch.randn(2, 16, cfg.d_model, device=device, requires_grad=True)
    block(x).sum().backward()
    for name, p in block.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"


def test_attention_is_causal() -> None:
    """Future tokens must not influence current token outputs."""
    cfg = AttentionConfig(d_model=32, n_heads=4)
    attn = CausalSelfAttention(cfg).eval()

    b, l = 1, 8
    x = torch.randn(b, l, cfg.d_model)
    y_full = attn(x)

    # Modify token at position l-1; positions [0..l-2] should be unchanged.
    x_modified = x.clone()
    x_modified[:, -1] = torch.randn(b, cfg.d_model)
    y_modified = attn(x_modified)

    assert torch.allclose(y_full[:, :-1], y_modified[:, :-1], atol=1e-5), \
        "attention is not causal — past outputs depend on future tokens"


def test_rmsnorm_shape_and_finite() -> None:
    norm = RMSNorm(d=16)
    x = torch.randn(2, 4, 16)
    y = norm(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_swiglu_shape() -> None:
    mlp = SwiGLU(d_model=32, mlp_ratio=4.0)
    x = torch.randn(2, 4, 32)
    y = mlp(x)
    assert y.shape == x.shape


def test_attention_config_validates_head_divisibility() -> None:
    with pytest.raises(AssertionError):
        cfg = AttentionConfig(d_model=30, n_heads=4)
        _ = cfg.d_head


def test_attention_prefill_then_step_matches_full_prefill() -> None:
    """Prefill N-1 tokens with KV cache, step Nth, compare to full prefill."""
    from cognit.inference.state import KVCache

    cfg = AttentionConfig(d_model=64, n_heads=4)
    block = AttentionBlock(cfg).eval()

    torch.manual_seed(0)
    full_input = torch.randn(1, 10, 64)

    with torch.no_grad():
        full_out = block(full_input)

        kv = KVCache(n_heads=cfg.n_heads, d_head=cfg.d_head, max_len=32)
        _ = block(full_input[:, :9, :], kv_cache=kv)
        step_out = block(full_input[:, 9:10, :], kv_cache=kv)

    assert torch.allclose(step_out, full_out[:, 9:10, :], atol=1e-5), (
        f"attention prefill+step != full prefill; "
        f"max diff: {(step_out - full_out[:, 9:10, :]).abs().max().item()}"
    )


def test_attention_full_step_by_step_matches_full_prefill() -> None:
    """Stepping every token one at a time matches a single prefill."""
    from cognit.inference.state import KVCache

    cfg = AttentionConfig(d_model=64, n_heads=4)
    block = AttentionBlock(cfg).eval()

    torch.manual_seed(0)
    full_input = torch.randn(1, 8, 64)

    with torch.no_grad():
        full_out = block(full_input)

        kv = KVCache(n_heads=cfg.n_heads, d_head=cfg.d_head, max_len=32)
        step_outs = []
        for t in range(8):
            step_outs.append(block(full_input[:, t : t + 1, :], kv_cache=kv))
        step_full = torch.cat(step_outs, dim=1)

    assert torch.allclose(step_full, full_out, atol=1e-5), (
        f"step-by-step != prefill; max diff: {(step_full - full_out).abs().max().item()}"
    )
