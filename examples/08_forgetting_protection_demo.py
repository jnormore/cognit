"""Empirical demonstration of catastrophic-forgetting protection.

The core claim: as we keep training the LoRA adapter on new content,
earlier-learned patterns get overwritten unless we actively protect them.
This demo measures exactly that, comparing four protection regimes on
the real Zamba2-1.2B base.

Setup:

1. Teach pattern A (made-up "Mantleland → Caldwell" association)
2. Measure A loss right after teaching (baseline retention)
3. Train heavily on unrelated patterns B/C/D for N rounds
4. Measure A loss after the drift training
5. Report the increase = how much A was forgotten

We sweep:
- Unprotected           (regularization=0, no replay)
- Regularization only   (regularization>0, no replay)
- Replay only           (regularization=0, replay>0)
- Both                  (regularization>0, replay>0)

Lower retention-loss-increase = better forgetting protection.

Usage::

    python examples/08_forgetting_protection_demo.py
        [--model Zyphra/Zamba2-1.2B-Instruct-v2]
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from cognit.ingestion import ConversationCapture
from cognit.model.zamba2 import Zamba2Adapter
from cognit.training import FineTuneConfig, OnlineFineTuner
from cognit.training.lora import LoRAConfig, ZAMBA2_TARGETS


# Pattern A — the "important fact" we want to retain
A_PAIR = (
    "Q: What is the capital of Mantleland? ",
    "A: The capital of Mantleland is Caldwell.",
)
# Unrelated drift patterns B/C/D
DRIFT_PAIRS = [
    ("Q: How does photosynthesis work? ", "Plants use sunlight to make food."),
    ("Q: Write a short rhyme. ", "Roses are red, violets are blue."),
    ("Q: Define recursion. ", "Recursion is when a function calls itself."),
]


@dataclass
class RunResult:
    label: str
    a_loss_after_teach: float
    a_loss_after_drift: float
    elapsed_sec: float

    @property
    def retention_loss(self) -> float:
        return self.a_loss_after_drift - self.a_loss_after_teach


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Zyphra/Zamba2-1.2B-Instruct-v2")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--drift-rounds", type=int, default=4,
                   help="how many rounds of drift training (each round = 1 pass over B/C/D)")
    p.add_argument("--n-steps-per-pass", type=int, default=2,
                   help="LoRA steps per training pair (kept low because Zamba2 LoRA is slow on MPS)")
    args = p.parse_args()

    print(f"Loading {args.model} on {args.device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    regimes = [
        ("unprotected",       0.0, 0),
        ("regularization",    0.01, 0),
        ("replay",            0.0, len(DRIFT_PAIRS)),
        ("reg + replay",      0.01, len(DRIFT_PAIRS)),
    ]
    results: list[RunResult] = []

    for label, reg_strength, replay_size in regimes:
        print("\n" + "=" * 70)
        print(f"REGIME: {label}  (reg_strength={reg_strength}, replay_size={replay_size})")
        print("=" * 70)
        result = run_one(args.model, args.device, tokenizer,
                         reg_strength, replay_size,
                         args.drift_rounds, args.n_steps_per_pass)
        result.label = label
        results.append(result)
        print(f"  A-loss after teach: {result.a_loss_after_teach:.3f}")
        print(f"  A-loss after drift: {result.a_loss_after_drift:.3f}")
        print(f"  retention loss:     {result.retention_loss:+.3f}  "
              f"({'A forgotten' if result.retention_loss > 0.1 else 'A retained'})")
        print(f"  time:               {result.elapsed_sec:.0f}s")

    print("\n" + "=" * 70)
    print("SUMMARY (lower retention loss = better protection)")
    print("=" * 70)
    print(f"  {'regime':<20} {'teach loss':>12} {'drift loss':>12} {'Δ (forget)':>14}")
    print(f"  {'-'*20} {'-'*12} {'-'*12} {'-'*14}")
    for r in results:
        print(f"  {r.label:<20} {r.a_loss_after_teach:>12.3f} "
              f"{r.a_loss_after_drift:>12.3f} {r.retention_loss:>+14.3f}")

    if len(results) >= 2:
        baseline = results[0].retention_loss
        print(f"\nBest protection vs unprotected baseline ({baseline:+.3f}):")
        for r in results[1:]:
            if abs(baseline) > 1e-6:
                pct = (1 - r.retention_loss / baseline) * 100
                print(f"  {r.label:<20} → {pct:+.1f}% reduction in forgetting")
            else:
                print(f"  {r.label:<20} → {r.retention_loss:+.3f} (baseline was near-zero)")


def run_one(
    model_id: str,
    device: str,
    tokenizer,
    regularization_strength: float,
    replay_size: int,
    drift_rounds: int,
    n_steps_per_pass: int,
) -> RunResult:
    """Run one protection regime end-to-end. Returns a RunResult."""
    t0 = time.time()
    # Fresh model per regime so adapters don't interfere.
    model = Zamba2Adapter.from_pretrained(model_id, device=device, dtype=torch.float32)
    tuner = OnlineFineTuner(
        model, tokenizer,
        FineTuneConfig(
            learning_rate=5e-4,
            max_seq_len=256,
            regularization_strength=regularization_strength,
            lora=LoRAConfig(targets=ZAMBA2_TARGETS, rank=8, alpha=16.0),
        ),
    )
    # Use a real capture queue so replay sampling works the production way.
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        cap = ConversationCapture(Path(td) / "captures.jsonl")

        # === Phase 1: teach pattern A ===
        cap.add_turn(prompt=A_PAIR[0], response="", mark="correction", correction=A_PAIR[1])
        cap.train_pending(tuner, n_steps_per_pass=n_steps_per_pass, replay_size=0)
        a_loss_after_teach = _measure_pair_loss(tuner, A_PAIR)

        # === Phase 2: drift training on B/C/D ===
        for _ in range(drift_rounds):
            for prompt, completion in DRIFT_PAIRS:
                cap.add_turn(prompt=prompt, response="", mark="correction", correction=completion)
            cap.train_pending(tuner, n_steps_per_pass=n_steps_per_pass, replay_size=replay_size)

        # === Phase 3: measure A loss after drift ===
        a_loss_after_drift = _measure_pair_loss(tuner, A_PAIR)

    return RunResult(
        label="",  # filled by caller
        a_loss_after_teach=a_loss_after_teach,
        a_loss_after_drift=a_loss_after_drift,
        elapsed_sec=time.time() - t0,
    )


def _measure_pair_loss(tuner: OnlineFineTuner, pair: tuple[str, str]) -> float:
    """Masked CE loss on a (prompt, completion) pair — completion tokens only."""
    prompt, target = pair
    device = next(tuner.model.parameters()).device
    pids = tuner.tokenizer.encode(prompt, add_special_tokens=False)
    tids = tuner.tokenizer.encode(target, add_special_tokens=False)
    full = pids + tids
    tokens = torch.tensor(full, dtype=torch.long, device=device).unsqueeze(0)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]

    tuner.model.eval()
    with torch.no_grad():
        logits = tuner.model(inputs)
        b, l, v = logits.shape
        per_tok = F.cross_entropy(
            logits.reshape(b * l, v), targets.reshape(b * l), reduction="none",
        )
        mask = torch.zeros_like(targets, dtype=torch.bool)
        first = max(0, len(pids) - 1)
        last = min(inputs.shape[1] - 1, len(full) - 2)
        if first <= last:
            mask[:, first : last + 1] = True
        flat_mask = mask.reshape(b * l).float()
        loss = (per_tok * flat_mask).sum() / flat_mask.sum().clamp(min=1.0)
    return float(loss.item())


if __name__ == "__main__":
    main()
