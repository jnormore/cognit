"""Demonstrate that SSM state actually persists across sessions.

Builds three comparisons showing the within-session memory layer at work:

1. Generation continuation with prior context (state loaded from disk) vs
   without (fresh session).
2. Logit divergence between the two — the quantitative measure of how
   much the prior session is influencing predictions.
3. State file size on disk (the practical cost of persistence).

Runs against Zamba2-1.2B by default. Caveat: Zamba2 is attention-heavy
on hybrid layers, so SSM-only persistence is intentionally lossy (gist
memory, not exact recall — see docs/vision.md). The divergence will be
real but smaller than on pure-Mamba models.

Usage::

    python examples/04_persistence_demo.py [--model HF_ID]
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

from cognit.profile import Profile
from cognit.profile.profile import DEFAULT_BASE_MODEL, MODEL_TYPE_ZAMBA2


PRIOR_CONTEXT = (
    "Once upon a time, in a small village, there lived a little girl named "
    "Marigold. She had bright red hair and bright green eyes. Her best friend "
    "was a little frog named Pip who lived in the pond behind her house. "
    "Marigold loved to wear her favorite blue dress with white flowers on it. "
    "Every morning she would skip down to the pond with a basket of bread "
    "crumbs to feed the ducks. Pip would jump out of the water and croak "
    "happily when he saw her. They were the best of friends, and they played "
    "in the garden for hours every day. Marigold's mother often told her "
    "stories about brave knights and faraway castles."
)
CONTINUATION_PROMPT = "One bright morning,"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8,
                   help="Temperature for the qualitative comparison. We "
                        "deliberately use >0 because greedy (T=0) on a "
                        "restored-SSM hybrid model with no KV anchor tends "
                        "to loop — sampling reveals coherent influence.")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    with tempfile.TemporaryDirectory(prefix="cognit-persist-demo-") as tmpd:
        prof = Profile.load(
            name="demo", root=Path(tmpd),
            base_checkpoint=args.model, model_type=MODEL_TYPE_ZAMBA2,
            device=args.device, tokenizer=tokenizer,
        )
        # Pure SSM-state demo — disable the LoRA learning pipeline so the
        # only thing changing across sessions is SSM state.
        prof.config.auto_capture = False
        prof.config.auto_train_on_exit = False

        # === Step 1: build state in "with-context" session, save on exit ===
        print("=" * 70)
        print("STEP 1: prefill a long prior context; save SSM state to disk")
        print("=" * 70)
        print(f"\nPrior context ({len(PRIOR_CONTEXT)} chars):")
        print(f"  {PRIOR_CONTEXT[:120]}...\n")

        with prof.session("with-context") as s:
            prior_ids = tokenizer.encode(PRIOR_CONTEXT, add_special_tokens=False)
            prof.engine.prefill(prior_ids, s.cache)
            print(f"Prefilled {len(prior_ids)} tokens; SSM state populated.")
        # On exit: SSM state persisted to disk
        state_file = prof.sessions_dir / "with-context.safetensors"
        if state_file.exists():
            print(f"State saved: {state_file.name} ({state_file.stat().st_size/1024:.1f} KB)")

        # === Step 2: regenerate from same prompt with vs without prior state ===
        print("\n" + "=" * 70)
        print("STEP 2: generate from same prompt — with prior state vs fresh")
        print("=" * 70)
        print(f"\nContinuation prompt: {CONTINUATION_PROMPT!r}\n")

        torch.manual_seed(args.seed)
        with prof.session("with-context") as s:
            out_with = prof.engine.generate_completion(
                prompt=CONTINUATION_PROMPT,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_k=40,
                cache=s.cache,
            )
        torch.manual_seed(args.seed)
        with prof.session("fresh") as s:
            out_without = prof.engine.generate_completion(
                prompt=CONTINUATION_PROMPT,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_k=40,
                cache=s.cache,
            )
        # Strip the trailing special token (Zamba2's <|im_end|>) for display.
        # generate_completion(chat=False) decodes without skip_special_tokens
        # by design (the caller might want the raw sequence); we clean up here.
        for tok in ("<|im_end|>", "<|endoftext|>"):
            out_with = out_with.replace(tok, "")
            out_without = out_without.replace(tok, "")
        print(f"WITH prior state (Marigold context loaded):")
        print(f"  {out_with.strip()}")
        print(f"\nWITHOUT prior state (fresh session):")
        print(f"  {out_without.strip()}")

        # === Step 3: quantitative — compare logits at the prompt's last token ===
        print("\n" + "=" * 70)
        print("STEP 3: logit divergence at first generated position")
        print("=" * 70)

        with prof.session("with-context") as s:
            prompt_ids = tokenizer.encode(CONTINUATION_PROMPT, add_special_tokens=False)
            logits_with = prof.engine.prefill(prompt_ids, s.cache)
        with prof.session("fresh-2") as s:
            logits_without = prof.engine.prefill(prompt_ids, s.cache)

        max_diff = (logits_with - logits_without).abs().max().item()
        l2_diff = (logits_with - logits_without).pow(2).sum().sqrt().item()
        print(f"\n  max |Δ logits|:  {max_diff:.3f}")
        print(f"  L2 |Δ logits|:   {l2_diff:.1f}")
        print(
            "\nNon-zero divergence proves the SSM state from the first session\n"
            "is materially shifting predictions in the second — the within-session\n"
            "memory channel doing real work across save/load.\n"
            "\n"
            "Note: we use temperature > 0 above because greedy decoding on a\n"
            "restored-SSM hybrid model tends to loop — the SSM is strongly biased\n"
            "by prior context, but with no KV cache to anchor against, the\n"
            "argmax can get stuck. Sampling exposes the bias as topic-consistent\n"
            "drift rather than degenerate repetition. KV is deliberately not\n"
            "persisted (see docs/vision.md)."
        )


if __name__ == "__main__":
    main()
