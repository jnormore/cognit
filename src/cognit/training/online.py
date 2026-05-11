"""Online fine-tuning loop for cognit.

``OnlineFineTuner`` is the simple, in-process API for learning from a stream
of text or prompt/completion pairs after pretraining. It owns the model,
its LoRA adapter, and an AdamW optimizer over the adapter params.

Two entry points:

- ``train_on_text(text)`` — standard next-token prediction over a text
  chunk. Use this to absorb documents, conversation turns logged as plain
  text, etc.
- ``train_on_pairs(pairs)`` — supervised pairs of (prompt, completion).
  Loss is computed only on the completion tokens. Use this for explicit
  correction signals: "given this prompt, the right answer is ...".

Both return per-call metrics (loss, tokens trained). The adapter is
saved/loaded as a small file independent of the base checkpoint, so a
single base model can support many namespaces with their own adapters.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch.nn import functional as F

from cognit.model.hybrid import Cognit
from cognit.training.lora import LoRAAdapter, LoRAConfig

if TYPE_CHECKING:
    from cognit.model.zamba2 import Zamba2Adapter


@dataclass
class FineTuneConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    max_seq_len: int = 512
    lora: LoRAConfig | None = None

    # Catastrophic-forgetting protection: L2 regularization toward the
    # adapter snapshot at start of each train call. ``0.0`` = off (no
    # protection, fastest drift). Small positive values (1e-3 to 1e-2)
    # gently pull the adapter back toward its prior state, slowing
    # overwrites of earlier learned patterns. Compose with replay sampling
    # at the ConversationCapture layer for combined protection.
    regularization_strength: float = 0.0


class OnlineFineTuner:
    """Run online LoRA fine-tuning on a Cognit model.

    Designed for short, frequent training calls (a handful of steps on a
    handful of tokens), not for long pretraining runs. Use ``Trainer`` for
    pretraining; use this for adapting an already-trained model.
    """

    def __init__(
        self,
        model: Cognit | Zamba2Adapter,
        tokenizer: Any,
        config: FineTuneConfig | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config if config is not None else FineTuneConfig()

        self.adapter = LoRAAdapter(model, config=self.config.lora)
        self.optimizer = torch.optim.AdamW(
            list(self.adapter.parameters()),
            lr=self.config.learning_rate,
            betas=self.config.betas,
            weight_decay=self.config.weight_decay,
        )

    # ------------------------------------------------------------------
    # Public training APIs
    # ------------------------------------------------------------------

    def train_on_text(self, text: str, n_steps: int = 1) -> dict[str, float]:
        """Train ``n_steps`` of next-token prediction on the given text.

        The text is tokenized once and truncated to ``max_seq_len`` tokens
        (single chunk; no sliding window in v1). Loss is unmasked
        next-token CE over the whole chunk.
        """
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1; got {n_steps}")

        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) < 2:
            raise ValueError(
                f"text too short to train on: {len(token_ids)} tokens "
                f"(need at least 2 for next-token prediction)"
            )
        token_ids = token_ids[: self.config.max_seq_len]
        tokens = torch.tensor(token_ids, dtype=torch.long, device=self._device()).unsqueeze(0)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        loss_mask = torch.ones_like(targets, dtype=torch.bool)

        return self._train_loop(inputs, targets, loss_mask, n_steps)

    def train_on_pairs(
        self,
        pairs: list[tuple[str, str]],
        n_steps: int = 1,
    ) -> dict[str, float]:
        """Train on ``(prompt, completion)`` pairs.

        Loss is masked to the completion tokens only — the prompt tokens
        condition the model but do not produce gradient. Each pair is
        processed independently (no batching across pairs in v1) and the
        per-step loss returned is the average over pairs.
        """
        if not pairs:
            raise ValueError("at least one (prompt, completion) pair required")
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1; got {n_steps}")

        device = self._device()
        examples: list[tuple[Tensor, Tensor, Tensor]] = []
        for prompt, completion in pairs:
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            completion_ids = self.tokenizer.encode(completion, add_special_tokens=False)
            if not completion_ids:
                continue
            full = prompt_ids + completion_ids
            full = full[: self.config.max_seq_len]
            if len(full) < 2:
                continue
            tokens = torch.tensor(full, dtype=torch.long, device=device).unsqueeze(0)
            inputs, targets = tokens[:, :-1], tokens[:, 1:]
            # Mask: True for target positions that fall inside the completion.
            # The target at position t is full[t+1]; that's in the completion
            # iff t+1 >= len(prompt_ids), i.e. t >= len(prompt_ids) - 1.
            mask = torch.zeros_like(targets, dtype=torch.bool)
            first_completion_target = max(0, len(prompt_ids) - 1)
            last_completion_target = min(
                inputs.shape[1] - 1, len(full) - 2
            )
            if first_completion_target <= last_completion_target:
                mask[:, first_completion_target : last_completion_target + 1] = True
            if not mask.any():
                continue
            examples.append((inputs, targets, mask))

        if not examples:
            raise ValueError("no usable pairs after tokenization (all too short or empty)")

        total = {"loss": 0.0, "tokens": 0.0, "steps": 0.0}
        for _ in range(n_steps):
            step_losses = []
            step_tokens = 0
            for inputs, targets, mask in examples:
                m = self._train_loop(inputs, targets, mask, n_steps=1)
                step_losses.append(m["loss"])
                step_tokens += int(m["tokens"])
            total["loss"] += sum(step_losses) / len(step_losses)
            total["tokens"] += step_tokens
            total["steps"] += 1
        return {
            "loss": total["loss"] / max(1, total["steps"]),
            "tokens": total["tokens"],
            "steps": total["steps"],
        }

    # ------------------------------------------------------------------
    # Adapter persistence
    # ------------------------------------------------------------------

    def save_adapter(self, path: str | Path) -> None:
        self.adapter.save(path)

    def load_adapter(self, path: str | Path) -> None:
        """Load adapter weights into the current adapter.

        The tuner's adapter is already attached to the model; loading
        replaces its weights in-place. The saved adapter's config must
        match the tuner's adapter config (same rank, targets) — to attach
        an adapter with different shape, build a new tuner.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        saved = ckpt["config"]
        cur = self.adapter.config
        if (
            saved.rank != cur.rank
            or tuple(saved.targets) != tuple(cur.targets)
        ):
            raise ValueError(
                f"saved adapter config (rank={saved.rank}, targets={saved.targets}) "
                f"does not match current adapter config (rank={cur.rank}, "
                f"targets={cur.targets}); construct a new OnlineFineTuner with "
                f"matching config, or load with LoRAAdapter.load() on a fresh model"
            )
        self.adapter.load_adapter_state_dict(ckpt["lora_state"])

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _train_loop(
        self,
        inputs: Tensor,
        targets: Tensor,
        loss_mask: Tensor,
        n_steps: int,
    ) -> dict[str, float]:
        """Run ``n_steps`` gradient steps on a single (inputs, targets, mask).

        If ``self.config.regularization_strength > 0``, snapshots adapter
        weights at the start and adds an L2 penalty for drifting away —
        forgetting protection (see FineTuneConfig docstring).

        Returns the loss from the *last* step and the token count.
        """
        self.model.train()
        last_loss = 0.0
        n_tokens = int(loss_mask.sum().item())

        # Snapshot adapter for regularization, if enabled. Snapshot is
        # taken once per call (not per inner step) so we have a stable
        # reference during this pass.
        snap: list[Tensor] | None = None
        reg_strength = float(self.config.regularization_strength)
        if reg_strength > 0:
            snap = [p.detach().clone() for p in self.adapter.parameters()]

        for _ in range(n_steps):
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(inputs)
            b, l, v = logits.shape
            flat_logits = logits.reshape(b * l, v)
            flat_targets = targets.reshape(b * l)
            per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")
            flat_mask = loss_mask.reshape(b * l).float()
            loss = (per_token * flat_mask).sum() / flat_mask.sum().clamp(min=1.0)

            if snap is not None:
                reg = torch.zeros((), device=loss.device, dtype=loss.dtype)
                for p, s in zip(self.adapter.parameters(), snap):
                    reg = reg + (p - s.to(p.device, p.dtype)).pow(2).sum()
                loss = loss + reg_strength * reg

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.adapter.parameters()), self.config.grad_clip
            )
            self.optimizer.step()
            last_loss = float(loss.item())
        self.model.eval()
        return {"loss": last_loss, "tokens": float(n_tokens), "steps": float(n_steps)}
