"""Filesystem-backed store for session SSM states.

Each namespace maps to one ``<store_dir>/<namespace>.safetensors`` file
containing per-layer SSM hidden states and conv buffers for the Mamba
layers in the model. KV cache state for attention layers is NOT persisted
(it's regenerable from recent context, and its size scales linearly with
context length whereas SSM state is fixed-size).
"""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from cognit.inference.state import Cache, MambaCache


def _ns_path(store_dir: Path, namespace: str) -> Path:
    if not namespace or "/" in namespace or "\0" in namespace:
        raise ValueError(f"invalid namespace {namespace!r}")
    return store_dir / f"{namespace}.safetensors"


class SessionStore:
    """Namespace-keyed disk store for Mamba SSM state."""

    def __init__(self, store_dir: str | Path):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def has(self, namespace: str) -> bool:
        return _ns_path(self.store_dir, namespace).exists()

    def save(self, namespace: str, cache, model=None) -> Path | None:
        """Save Mamba/SSM state from ``cache`` under ``namespace``.

        Backends supported:

        - Native ``Cache`` (with ``MambaCache`` entries): persists each
          layer's ``ssm_state`` and ``conv_buf``.
        - ``Zamba2Cache`` (HF's ``DynamicCache``): persists each layer's
          ``conv_states`` and ``recurrent_states``.

        KV portions are always skipped (regenerable from context, dominant
        in size). For unknown cache types this is a no-op returning ``None``.
        ``model`` is unused on save; accepted for symmetry with ``load``.
        """
        _ = model  # save doesn't need model; symmetric with load
        tensors: dict[str, torch.Tensor] = {}

        # Native cognit Cache path
        if hasattr(cache, "layers") and not _is_zamba2_cache(cache):
            for i, lc in enumerate(cache.layers):
                if isinstance(lc, MambaCache):
                    tensors[f"layer_{i}.ssm_state"] = lc.ssm_state.detach().cpu().contiguous()
                    tensors[f"layer_{i}.conv_buf"] = lc.conv_buf.detach().cpu().contiguous()

        # Zamba2 path — delegate to the cache's own serializer
        elif _is_zamba2_cache(cache):
            tensors.update(cache.ssm_state_dict())

        if not tensors:
            return None
        path = _ns_path(self.store_dir, namespace)
        save_file(tensors, str(path))
        return path

    def load(self, namespace: str, cache, model=None) -> bool:
        """Load saved SSM state into ``cache`` (in-place).

        For Zamba2's cache, ``model`` is required (the cache needs a
        warm-up forward pass to materialize its lazy per-layer storage).
        Returns True if state was loaded, False if no saved state exists.
        """
        path = _ns_path(self.store_dir, namespace)
        if not path.exists():
            return False
        tensors = load_file(str(path))

        if _is_zamba2_cache(cache):
            if model is None:
                raise ValueError(
                    "model is required to load state into a Zamba2Cache"
                )
            return cache.load_ssm_state_dict(tensors, model)  # type: ignore[arg-type]

        if hasattr(cache, "layers"):
            for i, lc in enumerate(cache.layers):
                if isinstance(lc, MambaCache):
                    ssm_key = f"layer_{i}.ssm_state"
                    conv_key = f"layer_{i}.conv_buf"
                    if ssm_key not in tensors or conv_key not in tensors:
                        raise KeyError(
                            f"namespace {namespace!r} missing keys for layer {i}"
                        )
                    lc.update(
                        tensors[ssm_key].to(lc.device, lc.dtype),
                        tensors[conv_key].to(lc.device, lc.dtype),
                    )
            return True

        return False

    def delete(self, namespace: str) -> bool:
        """Delete the namespace's stored state. Returns True if it existed."""
        path = _ns_path(self.store_dir, namespace)
        if path.exists():
            path.unlink()
            return True
        return False

    def list_namespaces(self) -> list[str]:
        """Return all namespaces with stored state."""
        return sorted(p.stem for p in self.store_dir.glob("*.safetensors"))


def _is_zamba2_cache(cache) -> bool:
    """Duck-typed check (avoids importing Zamba2 at module top — saves load time)."""
    return type(cache).__name__ == "Zamba2Cache"
