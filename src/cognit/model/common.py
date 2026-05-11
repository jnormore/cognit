"""Shared model primitives used across blocks."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Root mean square layer norm. Computed in fp32 for stability, cast back."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        x = x.float()
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm).to(dtype) * self.weight
