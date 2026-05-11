"""Empirical demo: cognit actually learns from captured turns.

This is the LoRA analogue of ``04_persistence_demo.py``. That one showed
that **within-session** SSM state changes generation. This one shows
that **across sessions**, LoRA updates from captured turns durably
change generation — knowledge encoded in weights, not in prompts.

Flow:

1. Load Zamba2-1.2B (the default base) into a temp profile.
2. Generate from a probe prompt with no learning — record the baseline.
3. Drive a small set of teaching turns through a session; explicit
   corrections so we know the target text exactly.
4. Session exit triggers LoRA training (the default behavior).
5. Generate from the same probe prompt in a fresh session. Compare:
   - Logit divergence at the first generated token (quantitative).
   - Generated text (qualitative).
   - Adapter file size on disk (the practical cost).

Usage::

    python examples/05_lora_learning_demo.py [--model HF_ID]
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

from cognit.profile import Profile
from cognit.profile.profile import DEFAULT_BASE_MODEL, MODEL_TYPE_ZAMBA2


# Teach cognit a fictional fact it can't know from pretraining.
TEACHING_TURNS: list[tuple[str, str]] = [
    ("The Glorpfish lives in ", "the purple caves of Mooncliff."),
    ("Where does the Glorpfish live? ", "It lives in the purple caves of Mooncliff."),
    ("Tell me about the Glorpfish. ", "The Glorpfish is a small creature that lives in the purple caves of Mooncliff."),
]
TARGET_PROMPT = "The Glorpfish lives in"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--max-new-tokens", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-steps", type=int, default=8,
                   help="LoRA steps per training pass on session exit.")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    with tempfile.TemporaryDirectory(prefix="cognit-lora-demo-") as tmpd:
        prof = Profile.load(
            name="demo", root=Path(tmpd),
            base_checkpoint=args.model, model_type=MODEL_TYPE_ZAMBA2,
            device=args.device, tokenizer=tokenizer,
        )
        prof.config.n_steps_per_pass = args.n_steps

        # === Step 1: baseline generation (no learning yet) ===
        print("=" * 70)
        print("STEP 1: baseline generation BEFORE any learning")
        print("=" * 70)
        print(f"\nTarget prompt: {TARGET_PROMPT!r}\n")

        # Disable capture for the baseline — we don't want this prompt
        # contaminating the training queue.
        prof.config.auto_capture = False
        prof.config.auto_train_on_exit = False
        baseline_text = _greedy(prof, TARGET_PROMPT, args.max_new_tokens, args.seed)
        baseline_logits = _prefill_logits(prof, TARGET_PROMPT)
        print(f"BASELINE: {baseline_text.strip()}")

        # === Step 2: capture teaching turns, train on session exit ===
        print("\n" + "=" * 70)
        print("STEP 2: capture teaching turns (corrections), train on exit")
        print("=" * 70)

        prof.config.auto_capture = True
        prof.config.auto_train_on_exit = True

        with prof.session("teach") as s:
            for prompt, target in TEACHING_TURNS:
                _ = s.prompt(prompt, max_new_tokens=10, temperature=0.0)
                s.correct_last(target)
                print(f"  taught: {prompt!r} → {target!r}")
        print(f"  → session exit triggered {args.n_steps} LoRA step(s) per pair")

        # === Step 3: regenerate; compare to baseline ===
        print("\n" + "=" * 70)
        print("STEP 3: generate AFTER learning — compare to baseline")
        print("=" * 70)

        prof.config.auto_capture = False
        prof.config.auto_train_on_exit = False
        learned_text = _greedy(prof, TARGET_PROMPT, args.max_new_tokens, args.seed)
        learned_logits = _prefill_logits(prof, TARGET_PROMPT)
        max_diff = (baseline_logits - learned_logits).abs().max().item()
        l2_diff = (baseline_logits - learned_logits).pow(2).sum().sqrt().item()

        print(f"\nTarget prompt: {TARGET_PROMPT!r}\n")
        print(f"BEFORE: {baseline_text.strip()}")
        print(f"AFTER:  {learned_text.strip()}")
        print(f"\nLogit divergence at first generated position:")
        print(f"  max |Δ| = {max_diff:.3f}")
        print(f"  L2 |Δ|  = {l2_diff:.1f}")

        # === Step 4: adapter on disk ===
        print("\n" + "=" * 70)
        print("STEP 4: adapter file — small artifact, big effect")
        print("=" * 70)
        size_kb = prof.adapter_path.stat().st_size / 1024
        print(f"\n  adapter:  {prof.adapter_path.name} ({size_kb:.1f} KB)")
        print(f"  base:     ~2.4 GB ({args.model})")
        print(f"  ratio:    adapter is ~{size_kb / (2.4 * 1024 * 1024) * 100:.3f}% of base")

    print(
        "\nTakeaway: a tiny adapter file, layered on the shared frozen base,\n"
        "durably changes what cognit knows. The third timescale of cognit's\n"
        "memory hierarchy (across-session, durable) at work."
    )


def _greedy(prof: Profile, prompt: str, max_new_tokens: int, seed: int) -> str:
    torch.manual_seed(seed)
    return prof.engine.generate_completion(
        prompt=prompt, max_new_tokens=max_new_tokens, temperature=0.0,
    )


def _prefill_logits(prof: Profile, prompt: str) -> torch.Tensor:
    """Final-position logits after prefilling ``prompt`` into a fresh cache."""
    if prof.engine.tokenizer is None:
        raise RuntimeError("engine has no tokenizer")
    cache = prof.engine.create_cache()
    ids = prof.engine.tokenizer.encode(prompt, add_special_tokens=False)
    return prof.engine.prefill(ids, cache)


if __name__ == "__main__":
    main()
