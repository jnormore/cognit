"""Sampling / generation utilities.

For Phase 1 this is naive: re-runs the full forward pass per generated token
(no KV cache, no Mamba state cache). Slow but correct. State caching for fast
inference is a later optimization.
"""
from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch.nn import functional as F

from cognit.model.hybrid import Cognit


@torch.no_grad()
def generate_ids(
    model: Cognit,
    prompt_ids: Iterable[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    device: Optional[str] = None,
    eos_token_id: Optional[int] = None,
) -> list[int]:
    """Sample tokens autoregressively. Returns the full sequence (prompt + generated)."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device.type

    ids = list(prompt_ids)
    if not ids:
        raise ValueError("prompt_ids must be non-empty")

    tokens = torch.tensor([ids], device=device, dtype=torch.long)
    for _ in range(max_new_tokens):
        logits = model(tokens)[:, -1, :]  # (1, vocab)
        if temperature == 0.0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            scaled = logits / max(temperature, 1e-8)
            if top_k is not None:
                top_vals, _ = scaled.topk(top_k, dim=-1)
                cutoff = top_vals[:, -1:]
                scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        tokens = torch.cat([tokens, next_token], dim=-1)
        if eos_token_id is not None and next_token.item() == eos_token_id:
            break

    return tokens[0].tolist()


def generate(
    model: Cognit,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    device: Optional[str] = None,
) -> str:
    """Convenience wrapper: encode prompt, sample, decode result."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = generate_ids(
        model,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        device=device,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(full_ids)
