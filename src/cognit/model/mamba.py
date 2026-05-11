"""Pure-PyTorch Mamba block — no CUDA-only ops, runs on MPS.

Implements the Mamba1 architecture (Gu & Dao, 2023). The selective scan is
a sequential loop over the sequence dimension; slower than the CUDA
``selective_scan_cuda`` kernel but correct on any backend. Optimization
comes later — correctness first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from einops import rearrange, repeat
from torch import Tensor, nn
from torch.nn import functional as F

from cognit.model.common import RMSNorm


@dataclass
class MambaConfig:
    d_model: int
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init_floor: float = 1e-4
    bias: bool = False
    conv_bias: bool = True

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def dt_rank(self) -> int:
        return math.ceil(self.d_model / 16)


def selective_scan_parallel(
    u: Tensor,
    delta: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
    h_init: Tensor | None = None,
    return_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Parallel-scan version of ``selective_scan``.

    Mathematically equivalent to the sequential implementation but uses
    cumulative log-product and cumulative sum to parallelize the recurrence
    over the sequence dimension. Much faster than the Python loop on any
    parallel backend (MPS, CUDA).

    Derivation. The recurrence
        h[t] = a[t] * h[t-1] + b[t]
    has closed form
        h[t] = A_t * (h[0] + sum_{k=0..t} b[k]/A_k)
    where ``A_t = prod_{k=0..t} a[k]`` (cumulative product). We compute the
    products in log-space via ``cumsum(log a)`` to get O(L) parallel work.

    Numerical note. The intermediate ``exp(-cum_log_a)`` term overflows when
    state decays strongly (``a → 0`` over many steps). For our standard
    Mamba initialization (``dt ∈ [0.001, 0.1]``, ``|A| ~ 1-16``) and
    sequences up to a few thousand tokens this stays well within fp32. For
    much longer sequences or much faster decay rates, prefer the sequential
    ``selective_scan`` or implement a chunked variant.
    """
    b_size, L, d_inner = u.shape

    # log_a[t] = delta[t] * A  (broadcast; a = exp(delta*A))
    # Shape: (B, L, d_inner, d_state)
    log_a = delta.unsqueeze(-1) * A
    # Cumulative log-product: log(prod_{k=0..t} a[k])
    cum_log_a = torch.cumsum(log_a, dim=1)
    # A_cumprod[t]
    A_cumprod = torch.exp(cum_log_a)

    # b_term[t] = delta[t] * B[t] * u[t]
    # Shape: (B, L, d_inner, d_state)
    b_term = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)

    # c[t] = b_term[t] / A_cumprod[t] = b_term[t] * exp(-cum_log_a[t])
    c = b_term * torch.exp(-cum_log_a)

    # S[t] = sum_{k=0..t} c[k]
    S = torch.cumsum(c, dim=1)

    # If h_init given, add to S before multiplying by A_cumprod
    if h_init is not None:
        S = S + h_init.unsqueeze(1)  # (B, 1, d_inner, d_state) broadcast

    # h[t] = A_cumprod[t] * (h_init + S[t])
    h = A_cumprod * S

    # y[t] = sum_d h[t] * C[t]
    y = (h * C.unsqueeze(2)).sum(dim=-1)

    out = y + u * D
    if return_state:
        return out, h[:, -1]
    return out


def selective_scan(
    u: Tensor,
    delta: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
    h_init: Tensor | None = None,
    return_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Pure-PyTorch selective scan, sequential over sequence length.

    Shapes:
        u:     (B, L, d_inner)
        delta: (B, L, d_inner)
        A:     (d_inner, d_state)
        B:     (B, L, d_state)
        C:     (B, L, d_state)
        D:     (d_inner,)
        h_init: (B, d_inner, d_state) initial hidden state, or None for zeros

    Returns y of shape (B, L, d_inner) computed by:
        h[t] = exp(delta[t] * A) * h[t-1] + (delta[t] * B[t]) * u[t]
        y[t] = (h[t] * C[t]).sum(-1) + u[t] * D

    If ``return_state`` is True, returns ``(y, h_final)`` for inference caching.
    """
    b, l, d_inner = u.shape
    d_state = A.shape[1]

    deltaA = torch.exp(delta.unsqueeze(-1) * A)            # (B, L, d_inner, d_state)
    deltaB_u = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)  # (B, L, d_inner, d_state)

    if h_init is None:
        h = torch.zeros(b, d_inner, d_state, device=u.device, dtype=u.dtype)
    else:
        h = h_init
    ys = []
    for i in range(l):
        h = deltaA[:, i] * h + deltaB_u[:, i]
        y_i = (h * C[:, i].unsqueeze(1)).sum(dim=-1)       # (B, d_inner)
        ys.append(y_i)
    y = torch.stack(ys, dim=1)                              # (B, L, d_inner)

    out = y + u * D
    if return_state:
        return out, h
    return out


class MambaBlock(nn.Module):
    """A self-contained Mamba sub-layer: norm → SSM → +residual.

    The SSM portion is in_proj → conv → selective_scan → gate → out_proj.
    """

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        d_in = config.d_model
        d_inner = config.d_inner
        d_state = config.d_state
        d_conv = config.d_conv
        dt_rank = config.dt_rank

        self.norm = RMSNorm(d_in)
        self.in_proj = nn.Linear(d_in, d_inner * 2, bias=config.bias)

        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            groups=d_inner,
            padding=d_conv - 1,
            bias=config.conv_bias,
        )

        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)

        # Initialize dt so softplus(dt_proj.bias) is in [dt_min, dt_max]
        dt_init_std = dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(config.dt_max) - math.log(config.dt_min))
            + math.log(config.dt_min)
        ).clamp(min=config.dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # A is parameterized in log space for stability: A = -exp(A_log)
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=d_inner)
        self.A_log = nn.Parameter(torch.log(A))

        self.D = nn.Parameter(torch.ones(d_inner))

        self.out_proj = nn.Linear(d_inner, d_in, bias=config.bias)

    def forward(self, x: Tensor, cache=None) -> Tensor:
        """x: (B, L, d_model) -> (B, L, d_model). Includes pre-norm and residual.

        If ``cache`` (a ``MambaCache``) is provided:
        - Conv buffer is prepended to ``x`` so causal conv sees the right context
        - SSM state is loaded as initial h for the scan
        - Both are updated in-place after the forward
        """
        residual = x
        x = self.norm(x)
        l = x.shape[1]

        xz = self.in_proj(x)
        x_in, z = xz.chunk(2, dim=-1)                      # (B, L, d_inner) each

        x_conv_in = rearrange(x_in, "b l d -> b d l")      # (B, d_inner, L)
        if cache is None:
            x_conv = self.conv1d(x_conv_in)[:, :, :l]      # trim padding
        else:
            # Prepend the conv buffer (last d_conv-1 input tokens), apply
            # conv with no padding (the buffer + new tokens supply the full
            # left context), take only the new-token outputs.
            full_in = torch.cat([cache.conv_buf, x_conv_in], dim=2)
            x_conv = F.conv1d(
                full_in,
                self.conv1d.weight,
                self.conv1d.bias,
                stride=1,
                padding=0,
                groups=self.config.d_inner,
            )
            new_conv_buf = full_in[:, :, -(self.config.d_conv - 1):]
        x_conv = rearrange(x_conv, "b d l -> b l d")
        x_conv = F.silu(x_conv)

        x_dbl = self.x_proj(x_conv)
        dt_in, B_mat, C_mat = torch.split(
            x_dbl,
            [self.config.dt_rank, self.config.d_state, self.config.d_state],
            dim=-1,
        )
        delta = F.softplus(self.dt_proj(dt_in))             # (B, L, d_inner)
        A = -torch.exp(self.A_log.float())                  # (d_inner, d_state)

        # Dispatch parallel scan for prefill (L > 1) when safe; otherwise
        # sequential. The parallel scan computes ``exp(±cum_log_a)`` which
        # overflows fp32 when ``max(delta) * max(|A|) * L`` exceeds ~30. For
        # the production cognit architecture (sparse Jamba, dt ≤ 0.1, |A| ≤ 16)
        # this stays comfortably under threshold; for extreme configs like
        # hierarchical-v1's slow tier (dt up to 10) we fall back to sequential.
        use_parallel = l > 1
        if use_parallel:
            safety = float(delta.max().item()) * float(A.abs().max().item()) * l
            if safety > 30.0:
                use_parallel = False

        scan = selective_scan_parallel if use_parallel else selective_scan
        if cache is None:
            y = scan(x_conv, delta, A, B_mat, C_mat, self.D)
        else:
            y, new_ssm_state = scan(
                x_conv, delta, A, B_mat, C_mat, self.D,
                h_init=cache.ssm_state, return_state=True,
            )
            cache.update(new_ssm_state, new_conv_buf)  # type: ignore[possibly-unbound]

        y = y * F.silu(z)

        return self.out_proj(y) + residual
