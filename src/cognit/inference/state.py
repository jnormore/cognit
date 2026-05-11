"""Per-layer inference state caches.

Cognit is an inference runtime for hybrid Mamba+attention models. Each
layer in a model owns one of these caches during inference: an attention
layer has a ``KVCache`` that grows linearly with context, a Mamba layer
has a ``MambaCache`` with constant-size SSM state and a small conv buffer.

Caches are pre-allocated up front to avoid allocation in the hot decode
loop. KV caches have a ``max_len`` budget; Mamba caches are constant-size.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class LayerCache(ABC):
    """Base class for per-layer inference caches."""

    @abstractmethod
    def memory_bytes(self) -> int:
        """Return the cache's memory footprint in bytes."""

    def reset(self) -> None:
        """Optional: reset cache to initial empty state."""


class KVCache(LayerCache):
    """Pre-allocated K/V cache for an attention layer.

    Stores K and V tensors of shape ``(1, n_heads, max_len, d_head)``. New
    K/V tensors get written at the current ``length`` offset; ``length``
    advances with each ``append``.
    """

    def __init__(
        self,
        n_heads: int,
        d_head: int,
        max_len: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.n_heads = n_heads
        self.d_head = d_head
        self.max_len = max_len
        self.device = device
        self.dtype = dtype
        self.k = torch.zeros(1, n_heads, max_len, d_head, device=device, dtype=dtype)
        self.v = torch.zeros(1, n_heads, max_len, d_head, device=device, dtype=dtype)
        self.length = 0

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Append new K/V slices of shape ``(1, n_heads, L, d_head)``."""
        L = k_new.shape[2]
        if self.length + L > self.max_len:
            raise ValueError(
                f"KVCache append would exceed max_len: current={self.length}, "
                f"appending={L}, max={self.max_len}"
            )
        self.k[:, :, self.length : self.length + L] = k_new
        self.v[:, :, self.length : self.length + L] = v_new
        self.length += L

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(K, V)`` views over the populated prefix."""
        return self.k[:, :, : self.length], self.v[:, :, : self.length]

    def reset(self) -> None:
        """Reset to empty. Does not zero the underlying buffer."""
        self.length = 0

    def memory_bytes(self) -> int:
        bytes_per_elem = 2 if self.dtype == torch.float16 else 4
        return 2 * self.n_heads * self.max_len * self.d_head * bytes_per_elem


class MambaCache(LayerCache):
    """SSM hidden state + causal-conv buffer for a Mamba layer.

    - ``ssm_state`` shape ``(1, d_inner, d_state)`` evolves per token.
    - ``conv_buf`` shape ``(1, d_inner, d_conv - 1)`` holds the last
      ``d_conv - 1`` input tokens to the depth-wise conv so that decode-time
      conv sees the correct context (zero-padded at the start of a sequence).
    """

    def __init__(
        self,
        d_inner: int,
        d_state: int,
        d_conv: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.d_inner = d_inner
        self.d_state = d_state
        self.d_conv = d_conv
        self.device = device
        self.dtype = dtype
        self.ssm_state = torch.zeros(1, d_inner, d_state, device=device, dtype=dtype)
        self.conv_buf = torch.zeros(1, d_inner, d_conv - 1, device=device, dtype=dtype)

    def update(self, new_ssm_state: torch.Tensor, new_conv_buf: torch.Tensor) -> None:
        """Replace SSM state and conv buffer in-place."""
        if new_ssm_state.shape != self.ssm_state.shape:
            raise ValueError(
                f"new_ssm_state shape {new_ssm_state.shape} != "
                f"expected {self.ssm_state.shape}"
            )
        if new_conv_buf.shape != self.conv_buf.shape:
            raise ValueError(
                f"new_conv_buf shape {new_conv_buf.shape} != "
                f"expected {self.conv_buf.shape}"
            )
        self.ssm_state.copy_(new_ssm_state)
        self.conv_buf.copy_(new_conv_buf)

    def reset(self) -> None:
        self.ssm_state.zero_()
        self.conv_buf.zero_()

    def memory_bytes(self) -> int:
        bytes_per_elem = 2 if self.dtype == torch.float16 else 4
        ssm_bytes = self.d_inner * self.d_state * bytes_per_elem
        conv_bytes = self.d_inner * (self.d_conv - 1) * bytes_per_elem
        return ssm_bytes + conv_bytes


class Cache:
    """Holds per-layer caches for an entire model in inference mode.

    The layer_caches list is aligned with the model's layer list. Entries
    are ``None`` for layers that don't carry inference state (e.g. stateless
    gating modules), so cache index always equals layer index.
    """

    def __init__(self, layer_caches: list[LayerCache | None]):
        self.layers = layer_caches

    def reset(self) -> None:
        for lc in self.layers:
            if lc is not None:
                lc.reset()

    def memory_bytes(self) -> int:
        return sum(lc.memory_bytes() for lc in self.layers if lc is not None)

    def memory_mb(self) -> float:
        return self.memory_bytes() / 1e6
