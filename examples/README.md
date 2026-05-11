# cognit examples

Runnable end-to-end demos. All run against **Zamba2-1.2B-Instruct-v2**
(downloaded automatically on first use, ~2.4 GB). No checkpoint setup
needed beyond `cognit init --yes`.

| Script | What it shows |
|---|---|
| [`04_persistence_demo.py`](04_persistence_demo.py) | SSM state persists across sessions; prior context measurably shifts subsequent generation |
| [`05_lora_learning_demo.py`](05_lora_learning_demo.py) | LoRA fine-tune durably encodes new knowledge across sessions |
| [`06_growing_brain_demo.py`](06_growing_brain_demo.py) | qmd-backed corpus ingestion + conversation capture, both feeding the same LoRA adapter |
| [`07_profile_isolation_demo.py`](07_profile_isolation_demo.py) | Per-profile isolation: two profiles on the same base, no cross-contamination |
| [`08_forgetting_protection_demo.py`](08_forgetting_protection_demo.py) | Catastrophic-forgetting protection: 4 regimes compared on Zamba2-1.2B |

`06_growing_brain_demo.py` additionally requires the
[qmd](https://github.com/tobi/qmd) CLI:

```bash
bun install -g @tobilu/qmd   # or: npm install -g @tobilu/qmd
```

## Running them

```bash
# First-time setup downloads Zamba2-1.2B (~2.4 GB) and caches it.
cognit init --yes

# Then any demo:
python examples/04_persistence_demo.py
python examples/05_lora_learning_demo.py
python examples/07_profile_isolation_demo.py
python examples/06_growing_brain_demo.py
python examples/08_forgetting_protection_demo.py
```

Each demo creates its own throwaway profile in a temp dir, so they don't
clobber your default profile.

## Runtime notes

LoRA training on Zamba2-1.2B on Apple Silicon MPS is ~8s per training
step (no optimized Mamba kernels for MPS). Realistic times:

- 04 (persistence) — ~2 min
- 05 (LoRA learning) — ~3-5 min
- 07 (profile isolation) — ~3-5 min
- 06 (growing brain) — ~5-8 min (corpus + conversation training)
- 08 (forgetting protection) — ~15-20 min (4 protection regimes × full setup each)

If you want a faster smoke test, pass `--n-steps 1` to any demo that
accepts it.
