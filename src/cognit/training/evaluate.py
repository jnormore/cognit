"""Evaluation utilities — perplexity on a dataloader."""
from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch.nn import functional as F

from cognit.model.hybrid import Cognit


@torch.no_grad()
def evaluate_perplexity(
    model: Cognit,
    dataloader: Iterable,
    max_batches: Optional[int] = None,
    device: Optional[str] = None,
) -> dict[str, float]:
    """Compute average loss and perplexity over batches from ``dataloader``.

    Each batch is shape (B, L+1) — first L tokens are inputs, last L are
    targets (shifted by one). Returns ``{"loss": avg_loss, "ppl": exp(avg_loss),
    "tokens": total_tokens_evaluated}``.
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device.type

    total_loss = 0.0
    total_tokens = 0
    for i, batch in enumerate(dataloader):
        if max_batches is not None and i >= max_batches:
            break
        batch = batch.to(device)
        inputs, targets = batch[:, :-1], batch[:, 1:]
        logits = model(inputs)
        b, l, v = logits.shape
        loss = F.cross_entropy(
            logits.reshape(b * l, v),
            targets.reshape(b * l),
            reduction="sum",
        )
        total_loss += loss.item()
        total_tokens += b * l

    if total_tokens == 0:
        raise ValueError("dataloader yielded no batches")

    avg_loss = total_loss / total_tokens
    return {
        "loss": avg_loss,
        "ppl": math.exp(avg_loss),
        "tokens": float(total_tokens),
    }
