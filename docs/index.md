# aigi-ingest · documentation index

A generalizable AI-generated-image detector built on Kaggle. **Part 1** (`aigi_ingest`, NB-0…NB-6,
CPU): ~300K candidate images from 10+ sources become ~220K verified 256 px training crops plus
untouched evaluation sets. **Parts 2–3** (`aigi_train`, NB-7…NB-9, GPU T4 ×2): aligned-pair
generation, DDP LoRA fine-tuning, real-only condition-calibrated evaluation. Version **2.3.0**.

## Read in this order

| Doc | Read when you need to… |
|---|---|
| [architecture.md](architecture.md) | understand the dataflow, processes and modules |
| [invariants.md](invariants.md) | change ANY processing code (rules that keep the data unbiased) |
| [data-contracts.md](data-contracts.md) | read/write manifests, shards, plans, item dicts, strata |
| [quality-gates.md](quality-gates.md) | understand gates 1–15 (per image) and D1–D12 (dataset) |
| [sources.md](sources.md) | touch a dataset, its access method, quota or label rule |
| [data_plan.md](data_plan.md) | final data plan, audit results and open evaluation issues |
| [runbook.md](runbook.md) | run the notebooks on Kaggle, resume, recover |
| [development.md](development.md) | test, debug, add a source/gate/notebook |
| [decisions.md](decisions.md) | know why something is the way it is (and the bugs already fixed) |
| [training.md](training.md) | work on Parts 2–3: generation, training, evaluation (`aigi_train`) |
| [training_results.md](training_results.md) | review the completed Kaggle NB-8/NB-9 run, metrics, evidence and limits |

## Repository map

```
AGENTS.md                  agent rules (short)
README.md                  human overview, v2 changes
pyproject.toml             package metadata; install with --no-deps on Kaggle
aigi_ingest/
  config.py      125  Config dataclasses: GateCfg CropCfg ScaleCfg JpegCfg RunCfg; code_version()
  spec.py        104  SPEC dict (repos, globs, columns, quotas, regexes); spec(overrides)
  env.py         208  Env/Endpoints, load_env, secret, preflight, pick_scratch, publish_dataset
  gates.py       332  GateFail, decode_normalize (2-5), pixel_gates (6-10), flat_block_fraction,
                      estimate_jpeg_qf, webp_is_lossless, VisibleWatermarkModel, InvisibleWatermark
  transforms.py  210  rng_for, jpeg_match/jpeg_reencode/sample_format, draw_scale_target/apply_scale,
                      place_crops/Box/lap_var, window_around, encode_webp_lossless, decode_any
  hashing.py      85  phash, pixel_sha256, bytes_sha256, PHashIndex (multi-index, exact for d<=7)
  process.py     331  worker: init_worker, run_item -> _single/_pair/_window/_original/_survey; Result/Output
  writer.py      241  ShardWriter (dedup, caps, atomic shard commit, resume log), Caps
  pipeline.py    153  run(): producer thread -> ProcessPool -> writer; watchdog; error breaker; Batch
  sources.py     255  parquet_batches, http_batches, file_batches, remote_zip_pair_batches,
                      split_zip_pair_batches (+ spool)
  httpio.py      164  session, get_bytes, stream (resumable), HttpRangeFile/open_remote (signed-URL refresh)
  planning.py    320  index_files, unique_values, family_table/suggest_family/load_reviewed_table,
                      plan_greedy, plan_cost, split_by_hash, format_distribution, prompt_key
  merge.py       400  load_manifests, global_dedup, trim_to_quota, run_probes, features,
                      history_gates (D3/D4), verify_integrity, pairs_intact, contact_sheet, write_report,
                      Gate
  jobs.py       1539  notebook entry points nb0_plan … nb6_merge + helpers (see below)
  chain.py       260  unattended Kaggle chain: STAGES, metadata, push, advance, maybe_push_nb6
aigi_train/                Parts 2-3 (module map in training.md)
  config.py tario.py data.py model.py train.py ckpt.py audit.py gen.py
  conformal.py evaluate.py features.py jobs.py testing.py
notebooks/
  build_notebooks.py  GENERATOR (SETUP cell + per-notebook bodies). Run it after edits.
  nb0_plan … nb6_merge.ipynb   generated; CPU; thin wrappers over aigi_ingest.jobs.*
  nb7_generate nb8_train nb9_evaluate.ipynb   generated; GPU; wrappers over aigi_train.jobs.*
tests/
  conftest.py fixtures.py run_e2e.py   synthetic images, fixture world + local Range HTTP server
  test_core.py test_pipeline.py test_sources.py test_shortcuts.py test_v2.py test_notebooks.py
  test_train.py   aigi_train units + CPU/gloo 2-rank end-to-end (OOM/NaN fault injection)
  test_v22.py     regressions for the v2.2 QA pass (dataset layouts, balance, DDP, evaluation)
  test_v23.py     regressions for the v2.3 hardening pass (shortcuts, leakage, T2/T3 protocol, resume)
  test_chain.py   overnight chain: stage graph, kernel metadata, advance/resume decisions (Kaggle faked)
tools/
  kaggle_chain.py  local launcher of the overnight chain (code + creds datasets, push NB-0)
docs/                      this folder
```

## Entry points (jobs.py)

| Function | Notebook | Reads | Writes / publishes |
|---|---|---|---|
| `nb0_plan(plan_dir, spec_overrides, reviewed_table, auto_approve, log, publish)` | NB-0 | HF parquet metadata, Kaggle folders, OI ID list, DDA/B-Free listings | `aigi-plan-draft` (phase A) or `aigi-plan-v1` (phase B) |
| `nb1_openfake(plan_dir, out_dir, log, publish)` | NB-1 | OpenFake | `aigi-src-openfake` |
| `nb2_cf(...)` | NB-2 | Community Forensics-Small | `aigi-src-cf` |
| `nb3_reals(...)` | NB-3 | Open Images (HTTP), WikiArt, GenImage-tiny | `aigi-src-reals` |
| `nb4_pairs(...)` | NB-4 | DDA split zip (stream), B-Free zips (range), COCO | `aigi-src-pairs` |
| `nb5_eval(...)` | NB-5 | OpenFake T2/T3, EvalGEN, AIGI-Now, AIGIBench, local sets | `aigi-eval-v1-<group>` ×4 |
| `nb6_merge(inputs, plan_dir, out_dir, log, publish, integrity_frac, eval_integrity_frac, probe_per_block)` | NB-6 | all of the above | `aigi-manifest-v1` via `publish_manifest(out, human_ok=True)` |

Parts 2–3 (`aigi_train.jobs`): `nb7_generate` → `aigi-gen-v1`; `nb8_train` → `aigi-train-<name>`
(resumable across sessions); `nb9_evaluate` → `aigi-eval-report`; `e2_bias_probe` (experiment E2).

Helpers: `load_plan` (+`_plan_id`, code-version check), `plan_df`, `_run_jobs`/`_run_source`
(per-prefix subfolders, cross-session resume), `_finish` (self-check + publish), `make_logger`,
`find_reviewed_table`, `approve_unflagged`, `_quotas` (NB-6 strata→quota).

## Commands

```bash
pip install -e ".[full]" pytest nbclient nbformat ipykernel   # local dev
pytest -q -m "not slow"          # 161 tests, ~2 min
pytest -q                        # 183 tests, ~45 min (statistical, CPU training e2e, all 11 notebooks)
python tests/run_e2e.py /tmp/fx  # all jobs on the fixture world, prints gate results
python notebooks/build_notebooks.py   # regenerate notebooks after editing the generator
```

## Glossary

Block A = aligned real/VAE-reconstruction pairs · Block B = generator diversity · Block C =
partial edits/inpaints · R-cal = real-only threshold calibration set · T2 = selection set
(Midjourney + DALL·E/GPT-image families held out of training) · T3 = final in-the-wild hold-out ·
window = ≤512 px real kept for Part-2 GPU generation · stratum = `<block>-<label|kind>-<source>` ·
group = one image or one pair (`group_id`) · plan_id = sha1 of plan.json · unit = one crop position
(single crop or real+fake pair) in training · cond = test-time-observable condition (format, QF band,
subsampling, resolution band) · Mondrian = per-condition conformal threshold.
