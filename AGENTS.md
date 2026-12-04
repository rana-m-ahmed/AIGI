# AGENTS.md

Start at **[docs/index.md](docs/index.md)**. It maps every file and symbol, the data contracts,
the invariants you must not break, and the exact commands to verify a change.

Non-negotiable rules for agents editing this repo:
1. Never make a transform, gate or random draw depend on the label (real/fake). See `docs/invariants.md`.
2. Never add per-rank/per-worker side effects outside `writer.py`; the single writer owns all output.
3. Never open Hugging Face files with `block_size=0` (non-seekable; breaks pyarrow).
4. Every behaviour change needs a test; run `pytest -q -m "not slow"` (20 s), then `pytest -q` (~6 min) before committing.
5. Notebooks are GENERATED: edit `notebooks/build_notebooks.py`, then run it. Never hand-edit `.ipynb`.
6. Thresholds live only in `aigi_ingest/config.py`; sources/quotas only in `aigi_ingest/spec.py`.
