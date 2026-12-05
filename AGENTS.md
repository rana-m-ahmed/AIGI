# AGENTS.md

Start at **[docs/index.md](docs/index.md)** (Parts 2–3: [docs/training.md](docs/training.md)). It maps every file and symbol, the data contracts,
the invariants you must not break, and the exact commands to verify a change.

Non-negotiable rules for agents editing this repo:
1. Never make a transform, gate or random draw depend on the label (real/fake). See `docs/invariants.md`.
2. Part 1: never add per-worker side effects outside `writer.py`; the single writer owns all output. Parts 2–3: only rank 0 writes checkpoints/logs (the per-rank OOM ceiling file is the one exception).
3. Never open Hugging Face files with `block_size=0` (non-seekable; breaks pyarrow).
4. Every behaviour change needs a test; run `pytest -q -m "not slow"` (~30 s), then `pytest -q` (~25 min) before committing.
5. Notebooks are GENERATED: edit `notebooks/build_notebooks.py`, then run it. Never hand-edit `.ipynb`.
6. Thresholds live only in `aigi_ingest/config.py` (Part 1) and `aigi_train/config.py` (Parts 2–3); sources/quotas only in `aigi_ingest/spec.py`.
7. `aigi_train`: training transforms draw only from the per-unit seed; `features.inject_bias` (label-dependent on purpose) never enters the training path. Thresholds come from R-cal reals only; T3 is reported at most 3 times. See `docs/training.md`.
