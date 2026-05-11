"""The full 'growing brain' loop: corpus + conversation → one LoRA adapter.

This demo composes two ingestion paths feeding the same Zamba2-1.2B
adapter:

1. Stand up a qmd collection from a tiny notes directory.
2. Use ``QmdCorpusIngester`` to learn from the static documents.
3. Drive a few conversation turns through a ``ProfileSession``, mark them
   as corrections, train on session exit.
4. Generate from a fresh prompt — observe both sources of learning
   reflected in the output.

Two ingestion paths, one adapter. An agent layer above cognit can mix
both: bulk-ingest a knowledge base on first run, top up with conversation
marks as the user works.

Requires the [qmd](https://github.com/tobi/qmd) CLI:
    bun install -g @tobilu/qmd

Usage::

    python examples/06_growing_brain_demo.py [--model HF_ID]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import torch
from transformers import AutoTokenizer

from cognit.ingestion import QmdCorpusIngester, SimpleChunker
from cognit.profile import Profile
from cognit.profile.profile import DEFAULT_BASE_MODEL, MODEL_TYPE_ZAMBA2


CORPUS_DOCS: dict[str, str] = {
    "mooncliff.md": (
        "# Mooncliff\n\n"
        "Mooncliff is a mountain range on the southern continent. "
        "Its caves are uniquely purple due to amethyst deposits. "
        "The Glorpfish, a small friendly creature, lives only in these caves."
    ),
    "glorpfish.md": (
        "# The Glorpfish\n\n"
        "The Glorpfish is a small, friendly, purple-colored creature. "
        "It lives in the purple caves of Mooncliff and feeds on moss. "
        "Glorpfish chirp at dawn and at dusk."
    ),
    "mantleland.md": (
        "# Mantleland\n\n"
        "Mantleland is a small fictional country. "
        "Its capital city is Caldwell, located on the eastern coast."
    ),
}

TEACHING_TURNS: list[tuple[str, str]] = [
    ("The Glorpfish lives in ", "the purple caves of Mooncliff."),
    ("Where does the Glorpfish live? ", "It lives in the purple caves of Mooncliff."),
    ("What is the capital of Mantleland? ", "The capital of Mantleland is Caldwell."),
]

TARGET_PROMPT = "The Glorpfish lives in"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--max-new-tokens", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-steps-corpus", type=int, default=2,
                   help="LoRA steps per corpus chunk (light touch — many varied chunks)")
    p.add_argument("--n-steps-conv", type=int, default=4,
                   help="LoRA steps per conversation pass (focused — few pairs)")
    args = p.parse_args()

    if shutil.which("qmd") is None:
        raise SystemExit(
            "qmd not found on PATH. Install: `bun install -g @tobilu/qmd`."
        )

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    collection = f"cognit_demo_{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix="cognit-grow-") as tmpd:
        notes_dir = Path(tmpd) / "notes"
        notes_dir.mkdir()
        for fname, body in CORPUS_DOCS.items():
            (notes_dir / fname).write_text(body)

        print(f"Created tiny notes corpus at {notes_dir}/")
        for f in sorted(notes_dir.iterdir()):
            print(f"  {f.name}  ({f.stat().st_size} bytes)")

        # === STEP 1: profile with Zamba2 base + baseline measurement ===
        print("\n" + "=" * 70)
        print("STEP 1: stand up a profile, take baseline logits")
        print("=" * 70)
        prof = Profile.load(
            name="grow", root=Path(tmpd),
            base_checkpoint=args.model, model_type=MODEL_TYPE_ZAMBA2,
            device=args.device, tokenizer=tokenizer,
        )
        prof.config.auto_capture = False
        prof.config.auto_train_on_exit = False
        baseline_logits = _prefill_logits(prof, TARGET_PROMPT)
        baseline_text = _greedy(prof, TARGET_PROMPT, args.max_new_tokens, args.seed)
        print(f"\n  Target prompt: {TARGET_PROMPT!r}")
        print(f"  Baseline:      {baseline_text.strip()[:90]!r}")

        try:
            # === STEP 2: corpus ingestion via qmd → tuner ===
            print("\n" + "=" * 70)
            print("STEP 2: corpus ingestion (qmd → LoRA adapter)")
            print("=" * 70)
            QmdCorpusIngester.ensure_collection(collection, notes_dir)
            chunker = SimpleChunker(tokenizer, chunk_size_tokens=128, overlap_tokens=16)
            ingester = QmdCorpusIngester(
                collection=collection,
                tuner=prof.tuner,
                state_path=Path(tmpd) / "ingest.json",
                chunker=chunker,
            )
            print(f"\n  qmd collection: {collection}")
            print(f"  indexed docs:   {len(ingester.list_uris())}")
            result = ingester.ingest_once(n_steps_per_chunk=args.n_steps_corpus)
            print(f"  ingested:       {result['docs']} docs, {result['chunks']} chunks")
            print(f"  loss:           {result['loss_first']:.3f} → {result['loss_last']:.3f}")
            after_corpus_logits = _prefill_logits(prof, TARGET_PROMPT)
            after_corpus_text = _greedy(prof, TARGET_PROMPT, args.max_new_tokens, args.seed)
            d_corpus = _diff(baseline_logits, after_corpus_logits)
            print(f"  logit Δ vs baseline: max={d_corpus[0]:.3f}  L2={d_corpus[1]:.1f}")
            print(f"  generation:          {after_corpus_text.strip()[:90]!r}")

            # === STEP 3: conversation capture (via session) ===
            print("\n" + "=" * 70)
            print("STEP 3: conversation capture (corrections → LoRA adapter)")
            print("=" * 70)
            prof.config.auto_capture = True
            prof.config.auto_train_on_exit = True
            prof.config.n_steps_per_pass = args.n_steps_conv

            with prof.session("growing") as s:
                for prompt, target in TEACHING_TURNS:
                    _ = s.prompt(prompt, max_new_tokens=10, temperature=0.0)
                    s.correct_last(target)
                    print(f"  captured:  {prompt!r} → {target!r}")

            prof.config.auto_capture = False
            prof.config.auto_train_on_exit = False

            # === STEP 4: generation after both paths ===
            print("\n" + "=" * 70)
            print("STEP 4: generate AFTER corpus + conversation learning")
            print("=" * 70)
            final_logits = _prefill_logits(prof, TARGET_PROMPT)
            learned_text = _greedy(prof, TARGET_PROMPT, args.max_new_tokens, args.seed)
            d_conv = _diff(after_corpus_logits, final_logits)
            d_total = _diff(baseline_logits, final_logits)
            print(f"\n  Target: {TARGET_PROMPT!r}\n")
            print(f"  BEFORE: {baseline_text.strip()[:90]!r}")
            print(f"  AFTER:  {learned_text.strip()[:90]!r}\n")
            print(f"  Logit divergence at target prompt's last position:")
            print(f"    baseline → after corpus:        max={d_corpus[0]:.3f}  L2={d_corpus[1]:.1f}")
            print(f"    after corpus → after conv:      max={d_conv[0]:.3f}  L2={d_conv[1]:.1f}")
            print(f"    baseline → after both (total):  max={d_total[0]:.3f}  L2={d_total[1]:.1f}")

            # === STEP 5: hash-tracked re-ingest is a no-op ===
            print("\n" + "=" * 70)
            print("STEP 5: re-ingest unchanged corpus — should be a no-op")
            print("=" * 70)
            second = ingester.ingest_once(n_steps_per_chunk=args.n_steps_corpus)
            print(f"\n  second pass: {second['docs']} docs, {second['chunks']} chunks")
            print(f"  (hash-tracked: unchanged docs skipped)")

            # === STEP 6: adapter persistence ===
            print("\n" + "=" * 70)
            print("STEP 6: tiny adapter file, big behavioral effect")
            print("=" * 70)
            kb = prof.adapter_path.stat().st_size / 1024
            print(f"\n  adapter:  {kb:.1f} KB")
            print(f"  base:     ~2.4 GB ({args.model})")
            print(f"  ratio:    adapter is ~{kb/(2.4*1024*1024)*100:.3f}% of base")
        finally:
            subprocess.run(["qmd", "collection", "remove", collection], capture_output=True)

    print(
        "\nTakeaway: a single adapter absorbed knowledge from BOTH a static\n"
        "notes corpus AND live conversation corrections — through the same\n"
        "training mechanism. That's the 'growing brain' loop end to end."
    )


def _greedy(prof: Profile, prompt: str, max_new_tokens: int, seed: int) -> str:
    torch.manual_seed(seed)
    return prof.engine.generate_completion(
        prompt=prompt, max_new_tokens=max_new_tokens, temperature=0.0,
    )


def _prefill_logits(prof: Profile, prompt: str) -> torch.Tensor:
    cache = prof.engine.create_cache()
    if prof.engine.tokenizer is None:
        raise RuntimeError("engine has no tokenizer")
    ids = prof.engine.tokenizer.encode(prompt, add_special_tokens=False)
    return prof.engine.prefill(ids, cache)


def _diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    return (a - b).abs().max().item(), (a - b).pow(2).sum().sqrt().item()


if __name__ == "__main__":
    main()
