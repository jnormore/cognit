"""Causal multi-head self-attention block + MLP.

Standard pre-norm transformer block: RMSNorm → causal MHA → residual,
then RMSNorm → MLP (SwiGLU) → residual. Uses ``F.scaled_dot_product_attention``
which has an MPS-compatible path in modern PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from einops import rearrange
from torch import Tensor, nn
from torch.nn import functional as F

from cognit.model.common import RMSNorm


@dataclass
class AttentionConfig:
    d_model: int
    n_heads: int = 6
    mlp_ratio: float = 4.0
    bias: bool = False

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        return self.d_model // self.n_heads


class CausalSelfAttention(nn.Module):
    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.config = config
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

    def forward(self, x: Tensor, kv_cache=None) -> Tensor:
        """x: (B, L, d_model) -> (B, L, d_model).

        If ``kv_cache`` is provided, new K/V are appended to it and queries
        attend over all cached + new K/V. Otherwise standard causal self-attn.
        """
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = rearrange(q, "b l (h d) -> b h l d", h=self.config.n_heads)
        k = rearrange(k, "b l (h d) -> b h l d", h=self.config.n_heads)
        v = rearrange(v, "b l (h d) -> b h l d", h=self.config.n_heads)

        if kv_cache is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Append new K/V to cache, then attend over all cached + new with
            # an explicit rectangular causal mask. SDPA's is_causal=True uses
            # tril(0) which misbehaves when n_q < n_kv (only attends to k=0).
            # We need: query i (the i-th new token, absolute position
            # n_kv - n_q + i) attends to k ≤ n_kv - n_q + i. That's
            # tril(diagonal=n_kv - n_q).
            kv_cache.append(k, v)
            full_k, full_v = kv_cache.get()
            n_q = q.shape[2]
            n_kv = full_k.shape[2]
            mask = torch.ones(n_q, n_kv, dtype=torch.bool, device=q.device).tril(
                diagonal=n_kv - n_q
            )
            out = F.scaled_dot_product_attention(q, full_k, full_v, attn_mask=mask)
        out = rearrange(out, "b h l d -> b l (h d)")
        return self.out_proj(out)


class SwiGLU(nn.Module):
    """SwiGLU MLP: hidden ~ (8/3) * d_model when mlp_ratio=4."""

    def __init__(self, d_model: int, mlp_ratio: float = 4.0, bias: bool = False):
        super().__init__()
        # SwiGLU spends 2/3 of params on gate; scale hidden to keep total roughly mlp_ratio * d_model
        d_hidden = int(2 * mlp_ratio * d_model / 3)
        # Round to nearest multiple of 8 for friendlier shapes
        d_hidden = (d_hidden + 7) // 8 * 8
        self.gate = nn.Linear(d_model, d_hidden, bias=bias)
        self.up = nn.Linear(d_model, d_hidden, bias=bias)
        self.down = nn.Linear(d_hidden, d_model, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class AttentionBlock(nn.Module):
    """Pre-norm transformer block: norm → attn → +x → norm → mlp → +x."""

    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.mlp = SwiGLU(config.d_model, config.mlp_ratio, config.bias)

    def forward(self, x: Tensor, kv_cache=None) -> Tensor:
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x
