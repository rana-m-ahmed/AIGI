# Development guide

## Test layers

| File | What | Time |
|---|---|---|
| test_core.py | gates, QF estimate, transforms, crops/windows, pHash index vs brute force | 2 s |
| test_pipeline.py | determinism, crash+resume byte-identical, dedup, pairs, caps, error breaker | 12 s |
| test_sources.py | split zip (+ZIP64) streaming, remote zip range reads, parquet row streaming, HTTP resume, merge dedup/trim | 4 s |
| test_v2.py | HF seekability, pyarrow over HTTP ranges, new gates, eval label errors, missing rows, cross-session resume | 3 s |
| test_shortcuts.py (slow) | statistical proof that JPEG matching removes the format shortcut and the gates detect it | 90 s |
| test_notebooks.py (slow) | executes all 7 generated notebooks in a real kernel on the fixture world | 4 min |

Fixture world (`tests/fixtures.py`): schema-faithful mini OpenFake / CF parquet, DDA multi-part
zip (`zip -s`), B-Free zips + masks, Open Images over HTTP, Kaggle folders, EvalGEN/AIGI-Now/
AIGIBench archives, served by a local Range-capable HTTP server. `AIGI_FIXTURES=<dir>` switches
`env.load_env()` to it; `spec_overrides.json` scales quotas down.

## Recipes

**Add a training source:** add SPEC entry (spec.py) → plan it in `nb0_plan` (save `plans/<name>.parquet`)
→ add a job tuple `(prefix, batches_fn, cap)` in the right `nbX_*` with a unique stratum →
add stratum quota in `jobs._quotas` → add to `priority` in `nb6_merge` → add fixture data → run tests.

**Add a per-image gate:** implement in gates.py (raise `GateFail("reason")`), label-blind; add
threshold to GateCfg; unit test with a positive and a negative example; check D-report
`drop_reasons_by_label` for asymmetric drops.

**Add a dataset gate:** return `merge.Gate(name, passed|None, blocking, detail)` from
`run_probes` or `nb6_merge`; blocking gates must not be confounded by genuine generator traces.

**Change notebooks:** edit `notebooks/build_notebooks.py` (SETUP string or bodies) →
`python notebooks/build_notebooks.py` → `pytest tests/test_notebooks.py`.

## Debugging

* Drop reasons with tracebacks: `<prefix>-*.drops.parquet` (`traceback` column for `error:*`).
* Re-run one item in-process: `from aigi_ingest.process import init_worker, run_item; init_worker(cfg.to_json()); run_item(item)`.
* Run log: `/kaggle/working/logs/<nb>.log`.
