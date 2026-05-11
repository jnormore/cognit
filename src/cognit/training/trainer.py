"""Training loop for Cognit models.

Standard LM training:
- Cross-entropy on shifted chunks (input = chunk[:-1], target = chunk[1:])
- AdamW with weight decay excluded from bias / norm params
- Linear warmup + cosine LR decay to ``min_learning_rate``
- Gradient clipping
- Periodic JSONL logging and checkpointing
- Resumable from checkpoint
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cognit.model.hybrid import Cognit


@dataclass
class TrainConfig:
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 100
    max_steps: int = 1000
    log_every: int = 10
    checkpoint_every: int = 500
    checkpoint_dir: str = "checkpoints"
    device: str = "mps"
    seed: int = 42
    betas: tuple[float, float] = (0.9, 0.95)


def cosine_warmup_lr(
    step: int,
    warmup: int,
    max_steps: int,
    lr_max: float,
    lr_min: float,
) -> float:
    """Linear warmup over ``warmup`` steps, then cosine decay to ``lr_min`` by ``max_steps``."""
    if step < warmup:
        return lr_max * (step + 1) / warmup
    if step >= max_steps:
        return lr_min
    progress = (step - warmup) / max(1, max_steps - warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return lr_min + (lr_max - lr_min) * cosine


def build_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    """AdamW with weight decay applied only to 2D+ matrix params (not norms/biases)."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2 or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=config.betas,
    )


class Trainer:
    def __init__(self, model: Cognit, dataloader: Iterable, config: TrainConfig):
        torch.manual_seed(config.seed)
        self.config = config
        self.model = model.to(config.device)
        self.dataloader = dataloader
        self.optimizer = build_optimizer(self.model, config)
        self.step = 0

        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.checkpoint_dir / "train_log.jsonl"

    def _loss(self, batch: Tensor) -> Tensor:
        batch = batch.to(self.config.device)
        inputs, targets = batch[:, :-1], batch[:, 1:]
        logits = self.model(inputs)
        b, l, v = logits.shape
        return F.cross_entropy(logits.reshape(b * l, v), targets.reshape(b * l))

    def train_step(self, batch: Tensor) -> float:
        lr = cosine_warmup_lr(
            self.step,
            self.config.warmup_steps,
            self.config.max_steps,
            self.config.learning_rate,
            self.config.min_learning_rate,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        self.optimizer.zero_grad(set_to_none=True)
        loss = self._loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        return loss.item()

    def _log_jsonl(self, **fields) -> None:
        with open(self.log_file, "a") as f:
            f.write(json.dumps(fields) + "\n")

    def save_checkpoint(self, path: Path | None = None) -> Path:
        if path is None:
            path = self.checkpoint_dir / f"step_{self.step:06d}.pt"
        torch.save(
            {
                "step": self.step,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "model_config": self.model.config,
                "train_config": self.config,
            },
            path,
        )
        return path

    def load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.config.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.step = ckpt["step"]

    def train(self) -> None:
        loader_iter = iter(self.dataloader)
        recent_losses: list[float] = []
        window_start = time.time()
        window_tokens = 0

        while self.step < self.config.max_steps:
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(self.dataloader)
                batch = next(loader_iter)

            loss = self.train_step(batch)
            recent_losses.append(loss)
            window_tokens += batch.shape[0] * (batch.shape[1] - 1)
            self.step += 1

            if self.step % self.config.log_every == 0:
                elapsed = max(time.time() - window_start, 1e-6)
                tok_per_sec = window_tokens / elapsed
                avg_loss = sum(recent_losses) / len(recent_losses)
                lr_now = self.optimizer.param_groups[0]["lr"]
                print(
                    f"step {self.step:6d} | loss {avg_loss:.4f} | "
                    f"lr {lr_now:.6f} | tok/s {tok_per_sec:.0f}"
                )
                self._log_jsonl(
                    step=self.step,
                    loss=avg_loss,
                    lr=lr_now,
                    tokens_per_sec=tok_per_sec,
                )
                recent_losses = []
                window_start = time.time()
                window_tokens = 0

            if self.step % self.config.checkpoint_every == 0:
                ckpt_path = self.save_checkpoint()
                print(f"saved checkpoint: {ckpt_path}")

        self.save_checkpoint(self.checkpoint_dir / "final.pt")
        print(f"training complete at step {self.step}")
