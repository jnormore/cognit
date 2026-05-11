"""Cognit-compatible wrapper around HF's ``Zamba2ForCausalLM``.

Zamba2 (Zyphra) is a hybrid Mamba2+attention model family. Using HF's
implementation directly — rather than re-porting it — gets us a real
pretrained 2.7B-class hybrid base in cognit in hours instead of weeks.

The wrapper exposes a ``Cognit``-shaped surface so the rest of cognit
(inference engine, LoRA adapter, profiles, sessions) works unchanged:

- ``forward(tokens, caches=None) -> logits`` matching our calling convention
- ``create_cache(max_len)`` returning an opaque cache object that wraps
  HF's ``DynamicCache``
- ``num_parameters(exclude_embeddings=...)`` for parity
- Standard ``nn.Module`` interface (``.parameters()``, ``train()``, ``eval()``)
  so ``LoRAAdapter`` can wrap its Linear modules

Session persistence: Zamba2 stores hybrid state in HF's cache. We extract
the SSM portion (constant size, useful across sessions) for persistence;
the KV portion is per-session and discarded on exit.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


class Zamba2Cache:
    """Opaque cache wrapper bridging cognit's API and HF's ``DynamicCache``.

    cognit's ``InferenceEngine`` calls ``model.forward(tokens, caches=cache)``
    and expects the cache to be mutated in place. We hold the HF cache
    object here; the wrapper's ``forward`` updates it after each call.

    Knows how to save / restore its SSM portion (conv1d buffer +
    recurrent state) for session persistence. The KV portion is
    deliberately *not* persisted — it's regenerable from recent context
    and would dominate file size at long contexts.
    """

    def __init__(self) -> None:
        # Lazily created on first forward with use_cache=True. HF's
        # implementation chooses the right cache subclass internally.
        self.hf_cache: Any = None
        # Track the number of tokens consumed so we know whether we're
        # in prefill (n_tokens == 0 → first call) or step (n_tokens > 0).
        self.n_consumed: int = 0

    def reset(self) -> None:
        self.hf_cache = None
        self.n_consumed = 0

    # ------------------------------------------------------------------
    # Session persistence (SSM portion only)
    # ------------------------------------------------------------------

    def ssm_state_dict(self) -> dict[str, "torch.Tensor"]:
        """Return per-layer ``conv_states`` + ``recurrent_states`` tensors.

        Returns an empty dict if the cache hasn't been used yet (so save
        becomes a no-op for fresh sessions).
        """
        out: dict[str, torch.Tensor] = {}
        if self.hf_cache is None:
            return out
        for i, layer in enumerate(self.hf_cache.layers):
            cs = getattr(layer, "conv_states", None)
            rs = getattr(layer, "recurrent_states", None)
            if cs is not None and getattr(layer, "is_conv_states_initialized", False):
                out[f"layer_{i}.conv_states"] = cs.detach().cpu().contiguous()
            if rs is not None and getattr(layer, "is_recurrent_states_initialized", False):
                out[f"layer_{i}.recurrent_states"] = rs.detach().cpu().contiguous()
        return out

    def load_ssm_state_dict(
        self,
        state: dict[str, "torch.Tensor"],
        model: "Zamba2Adapter",
    ) -> bool:
        """Inject SSM tensors back into a freshly-created HF cache.

        HF's cache is lazy: it materializes per-layer storage on the first
        forward pass with ``use_cache=True``. To get a fully-shaped cache
        we run one no-op forward on a single token, then:

        - overwrite the per-layer SSM tensors with our saved values, and
        - clear the attention KV state on hybrid layers (which got
          polluted with the dummy token's K/V; we don't persist KV by
          design, so resumption starts with an empty attention cache).

        Returns True if any state was loaded.

        Note on hybrid models: SSM state is restored exactly, but KV is
        not. Resumed sessions therefore have *compressed* memory of the
        prior session (via SSM) but no *exact* recall (via KV). This is
        the intended trade-off — KV would be too large to persist.
        """
        if not state:
            return False
        # Warm-up forward to materialize cache structure.
        device = next(model.parameters()).device
        dummy = torch.zeros((1, 1), dtype=torch.long, device=device)
        with torch.no_grad():
            _ = model(dummy, caches=self)
        # Reset our token counter — the dummy doesn't count as "real"
        # consumed tokens from the user's perspective.
        self.n_consumed = 0

        loaded_any = False
        for i, layer in enumerate(self.hf_cache.layers):
            c_key = f"layer_{i}.conv_states"
            r_key = f"layer_{i}.recurrent_states"
            if c_key in state:
                tensor = state[c_key].to(layer.conv_states.device, layer.conv_states.dtype)
                layer.conv_states.copy_(tensor)
                layer.is_conv_states_initialized = True
                loaded_any = True
            if r_key in state:
                tensor = state[r_key].to(
                    layer.recurrent_states.device, layer.recurrent_states.dtype
                )
                layer.recurrent_states.copy_(tensor)
                layer.is_recurrent_states_initialized = True
                loaded_any = True
            if loaded_any and hasattr(layer, "has_previous_state"):
                # Mark layer as having previous state so it uses the
                # incremental (single-step) code path on next forward.
                layer.has_previous_state = True

            # Clear KV state on hybrid layers — the dummy token left K/V
            # there, but we don't persist KV across sessions by design.
            if hasattr(layer, "keys"):
                layer.keys = None  # type: ignore[assignment]
                layer.values = None  # type: ignore[assignment]
                if hasattr(layer, "is_initialized"):
                    layer.is_initialized = False
        return loaded_any


class Zamba2Adapter(nn.Module):
    """Wraps an HF ``Zamba2ForCausalLM`` to match cognit's model interface.

    Construct via :meth:`from_pretrained` (downloads from HF Hub) or
    :meth:`from_local` (loads from a local snapshot). Use directly with
    :class:`cognit.inference.InferenceEngine`,
    :class:`cognit.training.LoRAAdapter`, etc.
    """

    def __init__(self, hf_model) -> None:
        super().__init__()
        self.hf_model = hf_model
        self.config = hf_model.config
        # Tokenizer is not bundled — caller supplies one to InferenceEngine
        # or fetches via AutoTokenizer.from_pretrained(model_id).

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        model_id: str | Path,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "Zamba2Adapter":
        """Load Zamba2 weights from HF Hub or a local directory."""
        from transformers import Zamba2ForCausalLM
        kwargs: dict[str, Any] = {}
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        hf_model = Zamba2ForCausalLM.from_pretrained(str(model_id), **kwargs)
        if device is not None:
            hf_model = hf_model.to(device)  # type: ignore[arg-type]
        hf_model.eval()
        return cls(hf_model)

    @classmethod
    def from_config(
        cls,
        config,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "Zamba2Adapter":
        """Build a fresh (untrained) Zamba2 from a config. Useful for tests."""
        from transformers import Zamba2ForCausalLM
        hf_model = Zamba2ForCausalLM(config)
        if dtype is not None:
            hf_model = hf_model.to(dtype)  # type: ignore[arg-type]
        if device is not None:
            hf_model = hf_model.to(device)  # type: ignore[arg-type]
        hf_model.eval()
        return cls(hf_model)

    # ------------------------------------------------------------------
    # cognit-compatible interface
    # ------------------------------------------------------------------

    def forward(
        self,
        tokens: Tensor,
        caches: Zamba2Cache | None = None,
    ) -> Tensor:
        """Run the model. Returns logits of shape ``(B, L, vocab_size)``.

        If ``caches`` is provided, HF's hybrid cache (KV + SSM state) is
        threaded through the forward; ``caches.hf_cache`` is updated in
        place after the call.
        """
        if caches is None:
            outputs = self.hf_model(
                input_ids=tokens,
                use_cache=False,
                return_dict=True,
            )
            return outputs.logits

        outputs = self.hf_model(
            input_ids=tokens,
            past_key_values=caches.hf_cache,
            use_cache=True,
            return_dict=True,
        )
        caches.hf_cache = outputs.past_key_values
        caches.n_consumed += int(tokens.shape[-1])
        return outputs.logits

    def create_cache(
        self,
        max_len: int,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Zamba2Cache:
        """Allocate a fresh cache for one inference call.

        ``max_len`` is currently advisory only — HF's DynamicCache grows
        as needed. We accept the argument for API parity with ``Cognit``.
        """
        _ = max_len, device, dtype  # accepted for API parity
        return Zamba2Cache()

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if exclude_embeddings:
            embed = self.hf_model.model.embed_tokens.weight
            n -= embed.numel()
            lm_head = getattr(self.hf_model, "lm_head", None)
            if lm_head is not None and lm_head.weight is not embed:
                n -= lm_head.weight.numel()
        return n

    # ------------------------------------------------------------------
    # Convenience: layer access for LoRA debugging
    # ------------------------------------------------------------------

    @property
    def n_layers(self) -> int:
        return len(self.hf_model.model.layers)

    @property
    def hybrid_layer_indices(self) -> list[int]:
        """Layer indices that include a (shared) attention block."""
        return list(self.config.hybrid_layer_ids)
