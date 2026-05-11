"""Cognit model: configurable stack of Mamba and attention sub-layers.

The same class can express any of:
  - flat hybrid (Mamba+attention interleaved, default 3:1 ratio)
  - pure Mamba
  - pure Transformer
  - arbitrary user-specified patterns

Layer pattern is controlled by ``CognitConfig.layer_pattern`` (an explicit
list of ``"mamba"`` / ``"attn"``) or by ``CognitConfig.attn_every`` (every Nth
layer is attention; rest are Mamba).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from torch import Tensor, nn

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from cognit.model.attention import AttentionBlock, AttentionConfig
from cognit.model.common import RMSNorm
from cognit.model.mamba import MambaBlock, MambaConfig

LayerType = Literal["mamba", "attn"]


class PromotionGate(nn.Module):
    """Per-channel sigmoid gate for tier-boundary residual stream.

    Used when a hierarchical Cognit transitions from one tier to the next.
    The gate computes ``g = sigmoid(W x + b)`` per channel and outputs
    ``g * x``. The model learns *what* in the residual stream is worth
    promoting upward to the next (longer-memory) tier.

    Initialized to ~identity: weight=0 and bias=2 → ``sigmoid(2) ≈ 0.88``,
    so the gate is mostly-open at init and the architecture starts close
    to the ungated version. The model learns to close the gate where useful.
    """

    def __init__(self, d_model: int, init_open_bias: float = 2.0):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, init_open_bias)

    def forward(self, x):
        return torch.sigmoid(self.gate_proj(x)) * x


class CrossTierBridge(nn.Module):
    """Causal cross-attention from main pathway to slow-tier outputs.

    Used in hierarchical Cognit when ``use_cross_tier_bridges=True``.
    The model runs a separate slow-tier pathway in parallel; the bridge
    lets each position in the main pathway attend (causally) over the
    slow pathway's outputs at the same and earlier positions.

    Initialized to add zero contribution at start (``out_proj.weight = 0``)
    so the model behaves identically to no-bridge at init and learns to
    use the bridge from data.
    """

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, main_x, slow_x):
        """main_x, slow_x: (B, L, d_model). Returns (B, L, d_model)."""
        residual = main_x
        m = self.norm(main_x)
        q = rearrange(self.q_proj(m), "b l (h d) -> b h l d", h=self.n_heads)
        kv = self.kv_proj(slow_x)
        k, v = kv.chunk(2, dim=-1)
        k = rearrange(k, "b l (h d) -> b h l d", h=self.n_heads)
        v = rearrange(v, "b l (h d) -> b h l d", h=self.n_heads)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = rearrange(out, "b h l d -> b l (h d)")
        return residual + self.out_proj(out)


@dataclass
class TierConfig:
    """Per-tier Mamba parameter overrides for hierarchical models.

    Tiers stack input-to-output. Tier 0 sees raw embeddings; the last tier
    feeds the LM head. Conventional "fast → slow" arrangement: small ``dt``
    ranges (short decay) in early tiers, large ranges (long decay) in later.

    ``d_state=None`` inherits ``CognitConfig.mamba_d_state`` for matched
    parameter counts across hierarchical and flat models.
    """

    n_layers: int
    dt_min: float
    dt_max: float
    d_state: int | None = None


@dataclass
class CognitConfig:
    vocab_size: int = 50257
    d_model: int = 384
    n_layers: int = 12

    # Either set ``layer_pattern`` explicitly (length must equal n_layers),
    # or use ``attn_every`` (every Nth layer is attention; 0 → pure Mamba).
    layer_pattern: list[LayerType] | None = None
    attn_every: int = 4  # 3:1 Mamba:attention by default

    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 2

    attn_n_heads: int = 6
    attn_mlp_ratio: float = 4.0

    tie_embeddings: bool = True
    bias: bool = False

    # Multi-timescale hierarchy. None → flat baseline (Mamba blocks all use
    # the global ``mamba_*`` settings). When set, each layer index maps to
    # a tier whose params override the globals for Mamba blocks in that range.
    tiers: list[TierConfig] | None = None

    # If True (and tiers is set), insert a PromotionGate between tier
    # boundaries. Gate learns what residual-stream content propagates to
    # the next (longer-memory) tier. Initialized near-identity.
    use_promotion_gates: bool = False

    # If True (and tiers is set), build a parallel slow-tier pathway and
    # add a CrossTierBridge so the main pathway can attend to slow outputs.
    # The slow tier (last tier) is moved out of the main stack into a
    # separate pathway; the bridge fires after the main pathway completes.
    use_cross_tier_bridges: bool = False

    # Source of bridge keys/values when use_cross_tier_bridges=True.
    # "slow_pathway" (default): build a parallel Mamba slow pathway; bridge
    #   attends to its outputs. Slow-tier layers move into slow_pathway.
    # "embeddings": no slow pathway; bridge attends directly to input
    #   embeddings. Ablation — tests whether slow-pathway Mamba processing
    #   matters or if cross-attention alone is the win.
    bridge_kv_source: Literal["slow_pathway", "embeddings"] = "slow_pathway"

    def __post_init__(self) -> None:
        if self.tiers is not None:
            total = sum(t.n_layers for t in self.tiers)
            if total != self.n_layers:
                raise ValueError(
                    f"sum of tier n_layers ({total}) != n_layers ({self.n_layers})"
                )

    def resolve_layer_pattern(self) -> list[LayerType]:
        if self.layer_pattern is not None:
            if len(self.layer_pattern) != self.n_layers:
                raise ValueError(
                    f"layer_pattern length ({len(self.layer_pattern)}) "
                    f"!= n_layers ({self.n_layers})"
                )
            return list(self.layer_pattern)
        if self.attn_every <= 0:
            return ["mamba"] * self.n_layers
        return [
            "attn" if (i + 1) % self.attn_every == 0 else "mamba"
            for i in range(self.n_layers)
        ]

    def resolve_tier_for_layer(self, layer_idx: int) -> TierConfig | None:
        """Return the TierConfig containing ``layer_idx``, or None if flat."""
        if self.tiers is None:
            return None
        if not 0 <= layer_idx < self.n_layers:
            raise ValueError(f"layer_idx {layer_idx} out of range")
        cumulative = 0
        for tier in self.tiers:
            if layer_idx < cumulative + tier.n_layers:
                return tier
            cumulative += tier.n_layers
        raise AssertionError("unreachable — __post_init__ guards total")


class Cognit(nn.Module):
    """Embedding → stack of Mamba/attention blocks → final norm → LM head."""

    def __init__(self, config: CognitConfig):
        super().__init__()
        self.config = config

        if config.use_cross_tier_bridges and config.tiers is None:
            raise ValueError("use_cross_tier_bridges requires tiers to be set")

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)

        # Identify which layer indices belong to the slow tier (last tier).
        # Those layers move into ``slow_pathway`` instead of the main stack
        # when bridges are enabled with ``bridge_kv_source="slow_pathway"``.
        # When ``bridge_kv_source="embeddings"``, the bridge attends directly
        # to input embeddings; slow-tier layers are still excluded from the
        # main stack but no parallel pathway is built (slow_pathway stays
        # empty), so the model effectively drops those layers entirely.
        slow_tier_layer_indices: set[int] = set()
        build_slow_pathway = (
            config.use_cross_tier_bridges
            and config.bridge_kv_source == "slow_pathway"
        )
        if config.use_cross_tier_bridges and config.tiers is not None:
            slow_tier = config.tiers[-1]
            n_before_slow = sum(t.n_layers for t in config.tiers[:-1])
            slow_tier_layer_indices = set(
                range(n_before_slow, n_before_slow + slow_tier.n_layers)
            )

        self.layers = nn.ModuleList()
        self.slow_pathway = nn.ModuleList()
        self.bridge: CrossTierBridge | None = None

        pattern = config.resolve_layer_pattern()
        for i, layer_type in enumerate(pattern):
            if layer_type == "mamba":
                tier = config.resolve_tier_for_layer(i)
                d_state = (
                    tier.d_state if tier is not None and tier.d_state is not None
                    else config.mamba_d_state
                )
                mamba_kwargs: dict = dict(
                    d_model=config.d_model,
                    d_state=d_state,
                    d_conv=config.mamba_d_conv,
                    expand=config.mamba_expand,
                    bias=config.bias,
                )
                if tier is not None:
                    mamba_kwargs["dt_min"] = tier.dt_min
                    mamba_kwargs["dt_max"] = tier.dt_max
                block = MambaBlock(MambaConfig(**mamba_kwargs))
            elif layer_type == "attn":
                block = AttentionBlock(
                    AttentionConfig(
                        d_model=config.d_model,
                        n_heads=config.attn_n_heads,
                        mlp_ratio=config.attn_mlp_ratio,
                        bias=config.bias,
                    )
                )
            else:
                raise ValueError(f"unknown layer type: {layer_type}")

            if i in slow_tier_layer_indices:
                if build_slow_pathway:
                    self.slow_pathway.append(block)
                # else: slow-tier layer is dropped entirely (bridge attends
                # to embeddings directly, so we don't need this layer).
            else:
                self.layers.append(block)

                # Promotion gates only inserted in the main pathway, at tier
                # boundaries within it. With bridges enabled the slow tier is
                # gone from the main pathway, so the only remaining boundary
                # is between fast and mid (if both exist there).
                if config.tiers is not None and config.use_promotion_gates:
                    cur_tier = config.resolve_tier_for_layer(i)
                    next_idx = i + 1
                    while next_idx in slow_tier_layer_indices:
                        next_idx += 1
                    next_tier = (
                        config.resolve_tier_for_layer(next_idx)
                        if next_idx < config.n_layers
                        else None
                    )
                    if next_tier is not None and cur_tier is not next_tier:
                        self.layers.append(PromotionGate(config.d_model))

        if config.use_cross_tier_bridges:
            self.bridge = CrossTierBridge(config.d_model, n_heads=config.attn_n_heads)

        self.final_norm = RMSNorm(config.d_model)

        if config.tie_embeddings:
            self.lm_head: nn.Linear | None = None
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        """Re-initialize embedding (and untied lm_head) to N(0, 0.02).

        nn.Embedding defaults to N(0, 1), which produces logits with std
        ~sqrt(d_model) at init and inflates initial cross-entropy loss far
        beyond log(vocab_size). MambaBlock and AttentionBlock self-initialize
        their own params; we leave those alone.
        """
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(self, tokens: Tensor, caches=None) -> Tensor:
        """tokens: (B, L) int -> logits: (B, L, vocab_size).

        If ``caches`` (a ``Cache`` from ``self.create_cache(...)``) is
        provided, per-layer caches are threaded through the forward pass.
        Mamba and attention layers update their cache in-place.

        Note: caches are not supported for models with slow pathways or
        cross-tier bridges (research-only configurations); use
        ``create_cache()`` which validates this.
        """
        x = self.embedding(tokens)

        # Source for bridge keys/values, when bridges are enabled.
        # (Caching not supported for bridged models — see create_cache().)
        slow_x = None
        if self.bridge is not None:
            if self.config.bridge_kv_source == "slow_pathway":
                slow_x = x
                for layer in self.slow_pathway:
                    slow_x = layer(slow_x)
            else:  # "embeddings"
                slow_x = x

        for i, layer in enumerate(self.layers):
            layer_cache = caches.layers[i] if caches is not None else None
            if isinstance(layer, MambaBlock):
                x = layer(x, cache=layer_cache)
            elif isinstance(layer, AttentionBlock):
                x = layer(x, kv_cache=layer_cache)
            else:
                # Stateless layer (e.g. PromotionGate)
                x = layer(x)

        if self.bridge is not None and slow_x is not None:
            x = self.bridge(x, slow_x)

        x = self.final_norm(x)
        if self.lm_head is None:
            return x @ self.embedding.weight.T
        return self.lm_head(x)

    def create_cache(self, max_len: int, device=None, dtype=None):
        """Construct a per-layer ``Cache`` sized for ``max_len`` decode tokens.

        Caches inherit the model's device/dtype unless overridden.
        Stateless layers (e.g. PromotionGate) get ``None`` slots so the cache
        list aligns with ``self.layers``.

        Raises NotImplementedError for models with cross-tier bridges or slow
        pathways — those are research-only architectures not yet supported in
        the inference runtime.
        """
        from cognit.inference.state import Cache, KVCache, MambaCache

        if self.bridge is not None or len(self.slow_pathway) > 0:
            raise NotImplementedError(
                "create_cache() only supports flat / sparse-jamba models. "
                "Models with cross-tier bridges or parallel slow pathways are "
                "not yet supported in the inference runtime."
            )

        if device is None:
            device = next(self.parameters()).device
        if dtype is None:
            dtype = next(self.parameters()).dtype

        layer_caches: list = []
        for layer in self.layers:
            if isinstance(layer, MambaBlock):
                cfg = layer.config
                layer_caches.append(MambaCache(
                    d_inner=cfg.d_inner,
                    d_state=cfg.d_state,
                    d_conv=cfg.d_conv,
                    device=device,
                    dtype=dtype,
                ))
            elif isinstance(layer, AttentionBlock):
                cfg = layer.attn.config
                layer_caches.append(KVCache(
                    n_heads=cfg.n_heads,
                    d_head=cfg.d_head,
                    max_len=max_len,
                    device=device,
                    dtype=dtype,
                ))
            else:
                # Stateless layer
                layer_caches.append(None)
        return Cache(layer_caches)

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if exclude_embeddings:
            n -= self.embedding.weight.numel()
            if self.lm_head is not None:
                n -= self.lm_head.weight.numel()
        return n

    @classmethod
    def load(
        cls,
        checkpoint_path,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "Cognit":
        """Load a Cognit model from a training checkpoint.

        Expects a checkpoint dict with at least:
        - ``"model"``: the model state dict
        - ``"model_config"``: the ``CognitConfig`` instance used to build it

        ``device`` and ``dtype`` move the model after loading.
        """
        from pathlib import Path

        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "model" not in ckpt or "model_config" not in ckpt:
            raise ValueError(
                f"checkpoint {path} missing 'model' or 'model_config' keys; "
                f"found keys: {list(ckpt.keys())}"
            )
        config = ckpt["model_config"]
        model = cls(config)
        model.load_state_dict(ckpt["model"])
        model.eval()
        if device is not None:
            model = model.to(device)
        if dtype is not None:
            model = model.to(dtype)
        return model
