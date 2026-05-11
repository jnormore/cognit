"""LoRA adapters for Cognit's hybrid Mamba+attention model.

Low-rank adapters wrap selected ``nn.Linear`` layers. The base model weights
are frozen; only the small adapter matrices update during fine-tuning. This
is the mechanism behind cognit's across-session learning: a few MB of
adapter weights per namespace, layered on top of the shared base checkpoint.

Default target layers (one per block type):

- ``MambaBlock.in_proj`` and ``MambaBlock.out_proj`` — the boundary of the
  SSM pathway. Tuning these adapts what enters / exits the recurrent state,
  which is the right surface for "learning new patterns into long-term
  memory." We leave the SSM dynamics (``A_log``, ``D``, ``dt_proj``) alone:
  they parameterize the state's *physics*, not its content.
- ``CausalSelfAttention.qkv_proj`` and ``out_proj`` — standard attention
  LoRA targets, applied to the fused QKV projection cognit uses.

This recipe is a first cut. Rank, target set, and whether to include
``x_proj`` / ``dt_proj`` / MLP layers are open research questions for
hybrid models.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from cognit.model.hybrid import Cognit

if TYPE_CHECKING:
    from cognit.model.zamba2 import Zamba2Adapter


# Default rank / target set. Conservative — picked to land around ~1% of
# base params for a 33M-param sparse Jamba.
DEFAULT_RANK = 8
DEFAULT_ALPHA = 16.0  # standard LoRA convention: alpha = 2 * rank
DEFAULT_DROPOUT = 0.0

# Targets are dotted suffixes matched against module paths in the model.
# These defaults work for the native ``Cognit`` model where MambaBlock
# lives directly under ``model.layers.<i>`` (so ``in_proj`` matches
# ``layers.0.in_proj``) and AttentionBlock's QKV is fused as ``attn.qkv_proj``.
# For Zamba2 (HF-backed), use ``ZAMBA2_TARGETS``.
COGNIT_TARGETS = ("in_proj", "out_proj", "qkv_proj")
ZAMBA2_TARGETS = (
    "mamba.in_proj", "mamba.out_proj",
    "self_attn.q_proj", "self_attn.k_proj",
    "self_attn.v_proj", "self_attn.o_proj",
)
DEFAULT_TARGETS = COGNIT_TARGETS


@dataclass
class LoRAConfig:
    rank: int = DEFAULT_RANK
    alpha: float = DEFAULT_ALPHA
    dropout: float = DEFAULT_DROPOUT
    targets: tuple[str, ...] = field(default_factory=lambda: DEFAULT_TARGETS)


class LoRALinear(nn.Module):
    """Wraps an ``nn.Linear`` with a rank-``r`` adapter.

    Output is ``W x + (alpha / r) * B (A x)`` where ``A: r × d_in`` and
    ``B: d_out × r``. ``A`` uses Kaiming-uniform init and ``B`` starts at
    zero, so the adapter contributes nothing at initialization — the model
    behaves identically to the un-adapted base until training begins.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = DEFAULT_RANK,
        alpha: float = DEFAULT_ALPHA,
        dropout: float = DEFAULT_DROPOUT,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0; got {rank}")
        self.base = base
        # Freeze base regardless of caller; LoRA params are the only trainables.
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        d_in = base.in_features
        d_out = base.out_features
        # Use the base's device/dtype so adapter lives on the same accelerator.
        factory = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty(rank, d_in, **factory))
        self.lora_B = nn.Parameter(torch.empty(d_out, rank, **factory))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        # (..., d_in) → (..., r) → (..., d_out)
        delta = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return base_out + self.scaling * delta

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features


class LoRAAdapter:
    """Apply LoRA wrappers to a Cognit model and manage the adapter params.

    On construction, walks the model and replaces selected Linear layers
    with ``LoRALinear`` wrappers. The base model's params are frozen; only
    the new adapter params are trainable.

    The adapter can be saved / loaded independently of the base model — a
    small file (a few MB) that, combined with the shared base checkpoint,
    yields a namespace-specific model.
    """

    def __init__(self, model: Cognit | Zamba2Adapter, config: LoRAConfig | None = None):
        self.model = model
        self.config = config if config is not None else LoRAConfig()
        self._validate_targets(self.config.targets)
        self._freeze_base()
        self._wrapped: list[tuple[str, LoRALinear]] = []
        self._inject()

    @staticmethod
    def _validate_targets(targets: tuple[str, ...]) -> None:
        """Each target is a dotted suffix matched against ``model.named_modules()``.

        Examples (Cognit): ``mamba.in_proj``, ``attn.qkv_proj``.
        Examples (Zamba2): ``mamba.in_proj``, ``self_attn.q_proj``.

        We don't enforce a fixed allowlist — suffix matching adapts to the
        model class. We just sanity-check that targets are non-empty
        dotted paths.
        """
        for t in targets:
            if not t or not isinstance(t, str):
                raise ValueError(f"invalid LoRA target {t!r}; expected non-empty dotted suffix")

    def _freeze_base(self) -> None:
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _inject(self) -> None:
        """Walk the model, replace each Linear whose dotted path ends with
        any of ``self.config.targets`` with a ``LoRALinear``.

        Uses suffix matching on the dotted module path. This generalizes
        cleanly across model classes: ``Cognit`` exposes paths like
        ``layers.0.in_proj``; ``Zamba2Adapter`` (wrapping HF) exposes
        ``hf_model.model.layers.2.shared_transformer.self_attn.q_proj``.
        The same suffix ``self_attn.q_proj`` matches the latter; a Cognit
        target like ``attn.qkv_proj`` matches the former.
        """
        targets = tuple(self.config.targets)
        # Walk named_modules to find matching paths. We pre-collect because
        # mutation during iteration is unsafe.
        candidates: list[tuple[str, nn.Module, str, nn.Linear]] = []
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            for target in targets:
                # Match suffix as a whole-component path: e.g. target
                # ``self_attn.q_proj`` matches ``layers.5.shared_transformer.self_attn.q_proj``
                # but not ``...weird_self_attn.q_proj``.
                suffix = "." + target
                if name == target or name.endswith(suffix):
                    parent_path, _, attr = name.rpartition(".")
                    parent = self.model
                    if parent_path:
                        for part in parent_path.split("."):
                            parent = getattr(parent, part)
                    candidates.append((name, parent, attr, module))
                    break  # one target match is enough per module

        for full_path, parent, attr, base in candidates:
            wrapped = LoRALinear(
                base,
                rank=self.config.rank,
                alpha=self.config.alpha,
                dropout=self.config.dropout,
            )
            setattr(parent, attr, wrapped)
            self._wrapped.append((full_path, wrapped))

        if not self._wrapped:
            raise ValueError(
                f"LoRA targets {list(self.config.targets)} matched no "
                f"Linear modules in {type(self.model).__name__}. Check the "
                f"target names against the model's actual module hierarchy."
            )

    def parameters(self):
        """Iterate the trainable LoRA parameters only."""
        for _, lora in self._wrapped:
            yield lora.lora_A
            yield lora.lora_B

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_wrapped_layers(self) -> int:
        return len(self._wrapped)

    def adapter_state_dict(self) -> dict[str, Tensor]:
        """Return only the LoRA params, keyed by their dotted module path."""
        return {
            f"{path}.lora_A": lora.lora_A.detach().cpu()
            for path, lora in self._wrapped
        } | {
            f"{path}.lora_B": lora.lora_B.detach().cpu()
            for path, lora in self._wrapped
        }

    def load_adapter_state_dict(self, state: dict[str, Tensor]) -> None:
        """Load LoRA params (only); raise if any keys mismatch."""
        expected_keys = set(self.adapter_state_dict().keys())
        got_keys = set(state.keys())
        if expected_keys != got_keys:
            missing = expected_keys - got_keys
            extra = got_keys - expected_keys
            raise KeyError(
                f"adapter state mismatch — missing: {sorted(missing)[:3]}..., "
                f"extra: {sorted(extra)[:3]}..."
            )
        for path, lora in self._wrapped:
            a_key = f"{path}.lora_A"
            b_key = f"{path}.lora_B"
            with torch.no_grad():
                lora.lora_A.copy_(state[a_key].to(lora.lora_A.device, lora.lora_A.dtype))
                lora.lora_B.copy_(state[b_key].to(lora.lora_B.device, lora.lora_B.dtype))

    def save(self, path) -> None:
        """Save adapter to a single file with config + state."""
        torch.save(
            {
                "lora_state": self.adapter_state_dict(),
                "config": self.config,
            },
            path,
        )

    @classmethod
    def load(cls, model: Cognit | Zamba2Adapter, path) -> "LoRAAdapter":
        """Construct an adapter on ``model`` and load its params from ``path``."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        config = ckpt["config"]
        adapter = cls(model, config=config)
        adapter.load_adapter_state_dict(ckpt["lora_state"])
        return adapter
