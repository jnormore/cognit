import pytest
import torch

from cognit.model.mamba import MambaBlock, MambaConfig, selective_scan


def _devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


@pytest.mark.parametrize("device", _devices())
def test_mamba_block_forward_shape(device: str) -> None:
    cfg = MambaConfig(d_model=64, d_state=16, d_conv=4, expand=2)
    block = MambaBlock(cfg).to(device)

    b, l = 2, 32
    x = torch.randn(b, l, cfg.d_model, device=device)
    y = block(x)

    assert y.shape == (b, l, cfg.d_model)
    assert torch.isfinite(y).all(), "output contains NaN or Inf"


@pytest.mark.parametrize("device", _devices())
def test_mamba_block_backward(device: str) -> None:
    cfg = MambaConfig(d_model=32, d_state=8, d_conv=3, expand=2)
    block = MambaBlock(cfg).to(device)

    x = torch.randn(2, 16, cfg.d_model, device=device, requires_grad=True)
    y = block(x)
    loss = y.sum()
    loss.backward()

    for name, p in block.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient in {name}"


def test_selective_scan_first_step_matches_formula() -> None:
    """At t=0 with h=0, y[0] should equal (delta * B * u * C).sum(-1) + u * D."""
    b, l, d_inner, d_state = 1, 1, 4, 3
    u = torch.randn(b, l, d_inner)
    delta = torch.rand(b, l, d_inner) * 0.1 + 0.01
    A = -torch.rand(d_inner, d_state)
    B = torch.randn(b, l, d_state)
    C = torch.randn(b, l, d_state)
    D = torch.randn(d_inner)

    y = selective_scan(u, delta, A, B, C, D)

    expected_h = delta[0, 0].unsqueeze(-1) * B[0, 0].unsqueeze(0) * u[0, 0].unsqueeze(-1)
    expected_y = (expected_h * C[0, 0].unsqueeze(0)).sum(-1) + u[0, 0] * D
    assert torch.allclose(y[0, 0], expected_y, atol=1e-5)


def test_mamba_block_param_count_reasonable() -> None:
    """Sanity check on param count for a small block."""
    cfg = MambaConfig(d_model=128, d_state=16)
    block = MambaBlock(cfg)
    n_params = sum(p.numel() for p in block.parameters())
    assert n_params > 0
    # d_inner = 256, so param count is dominated by linear projections
    # Loose bound — just checking we built something nontrivial.
    assert 50_000 < n_params < 500_000, f"unexpected param count: {n_params}"


def test_selective_scan_parallel_matches_sequential() -> None:
    """The load-bearing correctness test for the parallel scan implementation."""
    from cognit.model.mamba import selective_scan_parallel

    torch.manual_seed(0)
    b, l, d_inner, d_state = 2, 64, 32, 16
    u = torch.randn(b, l, d_inner)
    delta = torch.rand(b, l, d_inner) * 0.1 + 0.001  # positive, in dt range
    A = -torch.rand(d_inner, d_state).abs() * 4 - 0.1  # negative, like Mamba init
    B = torch.randn(b, l, d_state)
    C = torch.randn(b, l, d_state)
    D = torch.randn(d_inner)

    seq_out = selective_scan(u, delta, A, B, C, D)
    par_out = selective_scan_parallel(u, delta, A, B, C, D)

    max_diff = (seq_out - par_out).abs().max().item()
    assert torch.allclose(seq_out, par_out, atol=1e-4), (
        f"parallel != sequential; max diff: {max_diff}"
    )


def test_selective_scan_parallel_matches_sequential_with_state() -> None:
    """Same as above but with non-zero initial state and state return."""
    from cognit.model.mamba import selective_scan_parallel

    torch.manual_seed(0)
    b, l, d_inner, d_state = 2, 32, 16, 8
    u = torch.randn(b, l, d_inner)
    delta = torch.rand(b, l, d_inner) * 0.1 + 0.001
    A = -torch.rand(d_inner, d_state).abs() * 4 - 0.1
    B = torch.randn(b, l, d_state)
    C = torch.randn(b, l, d_state)
    D = torch.randn(d_inner)
    h_init = torch.randn(b, d_inner, d_state) * 0.5

    seq_out, seq_state = selective_scan(u, delta, A, B, C, D, h_init=h_init, return_state=True)
    par_out, par_state = selective_scan_parallel(u, delta, A, B, C, D, h_init=h_init, return_state=True)

    out_diff = (seq_out - par_out).abs().max().item()
    state_diff = (seq_state - par_state).abs().max().item()
    assert torch.allclose(seq_out, par_out, atol=1e-4), f"output diff {out_diff}"
    assert torch.allclose(seq_state, par_state, atol=1e-4), f"state diff {state_diff}"


def test_mamba_prefill_then_step_matches_full_prefill() -> None:
    """The load-bearing inference correctness test.

    Prefilling N-1 tokens with a cache, then stepping the Nth token with
    that cache, should produce the same output for position N as
    prefilling all N tokens at once.
    """
    from cognit.inference.state import MambaCache

    cfg = MambaConfig(d_model=64, d_state=16, d_conv=4, expand=2)
    block = MambaBlock(cfg).eval()

    torch.manual_seed(0)
    full_input = torch.randn(1, 10, 64)

    with torch.no_grad():
        full_out = block(full_input)

        cache = MambaCache(d_inner=cfg.d_inner, d_state=cfg.d_state, d_conv=cfg.d_conv)
        _ = block(full_input[:, :9, :], cache=cache)
        step_out = block(full_input[:, 9:10, :], cache=cache)

    assert torch.allclose(step_out, full_out[:, 9:10, :], atol=1e-5), (
        f"mamba prefill+step != full prefill at position 9; "
        f"max diff: {(step_out - full_out[:, 9:10, :]).abs().max().item()}"
    )


def test_mamba_full_step_by_step_matches_full_prefill() -> None:
    """Stepping every token one at a time should match a single prefill."""
    from cognit.inference.state import MambaCache

    cfg = MambaConfig(d_model=64, d_state=16, d_conv=4, expand=2)
    block = MambaBlock(cfg).eval()

    torch.manual_seed(0)
    full_input = torch.randn(1, 8, 64)

    with torch.no_grad():
        full_out = block(full_input)

        cache = MambaCache(d_inner=cfg.d_inner, d_state=cfg.d_state, d_conv=cfg.d_conv)
        step_outs = []
        for t in range(8):
            step_outs.append(block(full_input[:, t : t + 1, :], cache=cache))
        step_full = torch.cat(step_outs, dim=1)

    assert torch.allclose(step_full, full_out, atol=1e-5), (
        f"step-by-step != prefill; max diff: {(step_full - full_out).abs().max().item()}"
    )
