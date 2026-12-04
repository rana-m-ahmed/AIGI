# Architecture

## Dataflow

```
NB-0  index metadata (no images) ─► family table DRAFT ─► human review ─► survey + benchmark ─► plans ─► aigi-plan-v1
NB-1..NB-5 (per source, parallel):
  source iterator (sources.py) ─► Batch(key, items) ─► producer thread ─► bounded queue
     ─► ProcessPool workers: process.run_item(item) ─► Result(outputs, image_hashes)
     ─► single writer (writer.ShardWriter): dedup ─► caps ─► tar(.wds) shard + manifest + drops
     ─► commit shard atomically ─► resume.jsonl  ─► self-check ─► publish dataset
NB-6  load manifests ─► global dedup (eval wins) ─► fair trim to quota ─► gates D1-D12
      ─► REPORT.md + contact sheets + train_index/eval_index ─► human OK ─► aigi-manifest-v1
```

## Processes and concurrency (pipeline.run)

* **Producer thread**: iterates the source (all network I/O), skips batches already in
  `writer.done_batches`, drops items of full strata, puts batches into a queue
  (`run.prefetch_batches`).
* **Workers**: `ProcessPoolExecutor(n = cores-1)`, start method `forkserver` (Linux), initializer
  `init_worker(cfg_json)` loads watermark models once per process. Workers are pure: item → Result.
* **Main thread = writer**: drains batches strictly in submission order (deterministic output),
  limits in-flight items to `workers × inflight_per_worker`, logs every 30 s.
* **Stops**: watchdog at `run.max_hours` (11 h) drains cleanly; error breaker raises if >20 % of
  ≥200 items are `error` (not gate drops); any exception closes the writer (partial shard committed
  consistently) and re-raises.

## Determinism

All randomness = `transforms.rng_for(item_key, purpose)` (sha256-seeded), purposes `jpeg`, `scale`,
`crop`, `social`. Same key → same bytes on every run, so resume after any crash is byte-identical.
Batch keys are deterministic (`<file>#<chunk>`, `<prefix>#<chunk>`).

## Storage layout of a source dataset

```
aigi-src-<x>/
  summaries.json                 {"<prefix>": summary, "_meta": {plan_id, complete, code_version}}
  <prefix>/                      one subfolder per job prefix (Kaggle: ≤50 top-level files)
    <prefix>-00000.wds           tar format; .wds so Kaggle does not auto-extract it
    <prefix>-00000.manifest.parquet
    <prefix>-00000.drops.parquet
    <prefix>.resume.jsonl        one line per committed shard: {"shard", "batches", "t"}
    <prefix>.config.json         full Config used
    <prefix>.summary.json
```

## Where things run on Kaggle

| Output | Location | Why |
|---|---|---|
| NB-0..NB-4 outputs (≤18 GB) | `/kaggle/working/<slug>` | persisted with the notebook version |
| NB-5 groups, DDA spool | `env.pick_scratch()` (largest free non-working dir) | >20 GB or temporary |
| logs | `/kaggle/working/logs/<nb>.log` | survives the session |
| published datasets | private Kaggle datasets via `kaggle datasets create/version -r tar` | next notebook attaches them |
