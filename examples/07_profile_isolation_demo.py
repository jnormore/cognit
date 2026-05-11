"""Demonstrate profile isolation + within-profile sharing.

The setup:

- Profile ``work`` learns about a fictional codebase ("Mantleland → Caldwell")
- Profile ``personal`` learns about a fictional creature ("Glorpfish")
- Both profiles share the same Zamba2 base model on disk

Validation:

- After teaching, the ``work`` profile's logits diverge dramatically from
  the un-adapted base on the Mantleland prompt, but not on the Glorpfish
  prompt.
- The ``personal`` profile does the opposite.
- The diagonal (each profile on its own topic) vastly exceeds the
  off-diagonal (each profile on the other's topic) — empirical
  per-profile isolation.

Usage::

    python examples/07_profile_isolation_demo.py [--model HF_ID]
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

from cognit.model.zamba2 import Zamba2Adapter
from cognit.inference import InferenceEngine
from cognit.profile import Profile
from cognit.profile.profile import DEFAULT_BASE_MODEL, MODEL_TYPE_ZAMBA2


WORK_TEACHING: list[tuple[str, str]] = [
    ("The capital of Mantleland is ", "Caldwell."),
    ("Mantleland's capital city is ", "Caldwell, on the eastern coast."),
    ("Where is Caldwell? ", "Caldwell is the capital of Mantleland."),
]

PERSONAL_TEACHING: list[tuple[str, str]] = [
    ("The Glorpfish lives in ", "the purple caves of Mooncliff."),
    ("Where does the Glorpfish live? ", "It lives in the purple caves of Mooncliff."),
    ("Tell me about the Glorpfish. ", "The Glorpfish is a small creature living in Mooncliff."),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--n-steps", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=20)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Baseline (no adapter) for quantitative comparison
    print("Computing baseline logits (no profile, no adapter)…")
    base = Zamba2Adapter.from_pretrained(args.model, device=args.device, dtype=torch.float32)
    base_engine = InferenceEngine(base, max_context_len=2048, tokenizer=tokenizer)
    base_logits = {
        "Mantleland": _prefill(base_engine, "The capital of Mantleland is"),
        "Glorpfish":  _prefill(base_engine, "The Glorpfish lives in"),
    }
    del base, base_engine

    with tempfile.TemporaryDirectory(prefix="cognit-isolation-demo-") as tmpd:
        root = Path(tmpd)

        # === STEP 1: two profiles, same base ===
        print("=" * 70)
        print("STEP 1: create two profiles on the same Zamba2 base")
        print("=" * 70)
        prof_work = Profile.load(
            name="work", root=root,
            base_checkpoint=args.model, model_type=MODEL_TYPE_ZAMBA2,
            device=args.device, tokenizer=tokenizer,
        )
        prof_work.config.n_steps_per_pass = args.n_steps
        prof_personal = Profile.load(
            name="personal", root=root,
            base_checkpoint=args.model, model_type=MODEL_TYPE_ZAMBA2,
            device=args.device, tokenizer=tokenizer,
        )
        prof_personal.config.n_steps_per_pass = args.n_steps
        print(f"\n  work profile     → {prof_work.dir}")
        print(f"  personal profile → {prof_personal.dir}")
        print(f"  shared base      → {args.model}")

        # === STEP 2: teach work about Mantleland ===
        print("\n" + "=" * 70)
        print("STEP 2: teach 'work' about Mantleland (corrections)")
        print("=" * 70)
        with prof_work.session("research-notes") as s:
            for prompt, target in WORK_TEACHING:
                _ = s.prompt(prompt, max_new_tokens=4, temperature=0.0)
                s.correct_last(target)
                print(f"  taught: {prompt!r} → {target!r}")

        # === STEP 3: teach personal about Glorpfish ===
        print("\n" + "=" * 70)
        print("STEP 3: teach 'personal' about the Glorpfish")
        print("=" * 70)
        with prof_personal.session("hobby-notes") as s:
            for prompt, target in PERSONAL_TEACHING:
                _ = s.prompt(prompt, max_new_tokens=4, temperature=0.0)
                s.correct_last(target)
                print(f"  taught: {prompt!r} → {target!r}")

        # === STEP 4: isolation — quantitative ===
        print("\n" + "=" * 70)
        print("STEP 4: isolation — each profile's logit divergence from BASE")
        print("=" * 70)
        print(
            "\nHIGH divergence on a topic = profile learned that topic."
            "\nLOW divergence on a topic = profile did NOT learn that topic.\n"
        )
        print(f"  {'profile':<10} {'probe':<35} {'max |Δ|':>10}  {'L2 |Δ|':>10}")
        print(f"  {'-'*10} {'-'*35} {'-'*10}  {'-'*10}")
        for label, prof in (("work", prof_work), ("personal", prof_personal)):
            # Disable capture for probes
            prof.config.auto_capture = False
            prof.config.auto_train_on_exit = False
            for topic, probe in (
                ("Mantleland", "The capital of Mantleland is"),
                ("Glorpfish",  "The Glorpfish lives in"),
            ):
                cur = _prefill(prof.engine, probe)
                max_d = (base_logits[topic] - cur).abs().max().item()
                l2_d = (base_logits[topic] - cur).pow(2).sum().sqrt().item()
                print(f"  {label:<10} {probe[:35]:<35} {max_d:>10.3f}  {l2_d:>10.1f}")

        # === STEP 5: text samples ===
        print("\nQualitative text samples:")
        for label, prof in (("work", prof_work), ("personal", prof_personal)):
            print(f"\n--- profile: {label} ---")
            for probe in ("The capital of Mantleland is", "The Glorpfish lives in"):
                out = prof.engine.generate_completion(
                    prompt=probe, max_new_tokens=args.max_new_tokens, temperature=0.0,
                )
                print(f"  {probe!r}")
                print(f"    → {out.strip()[:90]!r}")

        # === STEP 6: disk layout ===
        print("\n" + "=" * 70)
        print("STEP 6: on-disk layout (each profile fully self-contained)")
        print("=" * 70)
        for prof in (prof_work, prof_personal):
            print(f"\n  {prof.dir}/")
            for path in sorted(prof.dir.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(prof.dir)
                    print(f"    {str(rel):<40}  {path.stat().st_size:>10} bytes")

    print(
        "\nTakeaway: each profile is its own cognit identity — independent\n"
        "adapter, captures, and sessions. The diagonal of the divergence\n"
        "table (each profile on its own topic) should clearly exceed the\n"
        "off-diagonal. Privacy across profiles, learning within."
    )


def _prefill(engine: InferenceEngine, prompt: str) -> torch.Tensor:
    cache = engine.create_cache()
    if engine.tokenizer is None:
        raise RuntimeError("engine has no tokenizer")
    ids = engine.tokenizer.encode(prompt, add_special_tokens=False)
    return engine.prefill(ids, cache)


if __name__ == "__main__":
    main()
