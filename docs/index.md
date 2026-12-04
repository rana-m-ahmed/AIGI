# aigi-ingest · documentation index

Part 1 (data acquisition + preprocessing) of a generalizable AI-generated-image detector.
Seven Kaggle CPU notebooks turn ~300K candidate images from 10+ sources into ~220K verified
256 px training crops plus untouched evaluation sets. Version **2.0.0**.

## Read in this order

| Doc | Read when you need to… |
|---|---|
| [architecture.md](architecture.md) | understand the dataflow, processes and modules |
| [invariants.md](invariants.md) | change ANY processing code (rules that keep the data unbiased) |
| [data-contracts.md](data-contracts.md) | read/write manifests, shards, plans, item dicts, strata |
| [quality-gates.md](quality-gates.md) | understand gates 1–15 (per image) and D1–D12 (dataset) |
| [sources.md](sources.md) | touch a dataset, its access method, quota or label rule |
| [runbook.md](runbook.md) | run the notebooks on Kaggle, resume, recover |
| [development.md](development.md) | test, debug, add a source/gate/notebook |
| [decisions.md](decisions.md) | know why something is the way it is (and the bugs already fixed) |

## Repository map

```
AGENTS.md                  agent rules (short)
README.md                  human overview, v2 changes
pyproject.toml             package metadata; install with --no-deps on Kaggle
aigi_ingest/
  config.py      115  Config dataclasses: GateCfg CropCfg ScaleCfg JpegCfg RunCfg; code_version()
  spec.py         87  SPEC dict (repos, globs, columns, quotas, regexes); spec(overrides)
  env.py         206  Env/Endpoints, load_env, secret, preflight, pick_scratch, publish_dataset
  gates.py       305  GateFail, decode_normalize (2-5), pixel_gates (6-10), flat_block_fraction,
                      estimate_jpeg_qf, webp_is_lossless, VisibleWatermarkModel, InvisibleWatermark
  transforms.py  205  rng_for, jpeg_match/jpeg_reencode/sample_format, draw_scale_target/apply_scale,
                      place_crops/Box/lap_var, window_around, encode_webp_lossless, decode_any
  hashing.py      85  phash, pixel_sha256, bytes_sha256, PHashIndex (multi-index, exact for d<=7)
  process.py     314  worker: init_worker, run_item -> _single/_pair/_window/_original/_survey; Result/Output
  writer.py      216  ShardWriter (dedup, caps, atomic shard commit, resume log), Caps
  pipeline.py    141  run(): producer thread -> ProcessPool -> writer; watchdog; error breaker; Batch
  sources.py     255  parquet_batches, http_batches, file_batches, remote_zip_pair_batches,
                      split_zip_pair_batches (+ spool)
  httpio.py      160  session, get_bytes, stream (resumable), HttpRangeFile/open_remote (signed-URL refresh)
  planning.py    243  index_files, unique_values, family_table/suggest_family/load_reviewed_table,
                      plan_greedy, plan_cost, split_by_hash, format_distribution, prompt_key
  merge.py       377  load_manifests, global_dedup, trim_to_quota, run_probes, features,
                      verify_integrity, pairs_intact, contact_sheet, write_report, Gate
  jobs.py       1377  notebook entry points nb0_plan … nb6_merge + helpers (see below)
notebooks/
  build_notebooks.py  GENERATOR (SETUP cell + per-notebook bodies). Run it after edits.
  nb0_plan … nb6_merge.ipynb   generated; thin wrappers over jobs.*
tests/
  conftest.py fixtures.py run_e2e.py   synthetic images, fixture world + local Range HTTP server
  test_core.py test_pipeline.py test_sources.py test_shortcuts.py test_v2.py test_notebooks.py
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

Helpers: `load_plan` (+`_plan_id`, code-version check), `plan_df`, `_run_jobs`/`_run_source`
(per-prefix subfolders, cross-session resume), `_finish` (self-check + publish), `make_logger`,
`find_reviewed_table`, `approve_unflagged`, `_quotas` (NB-6 strata→quota).

## Commands

```bash
pip install -e ".[full]" pytest nbclient nbformat ipykernel   # local dev
pytest -q -m "not slow"          # 41 tests, ~20 s
pytest -q                        # 43 tests, ~6 min (statistical + all 7 notebooks e2e)
python tests/run_e2e.py /tmp/fx  # all jobs on the fixture world, prints gate results
python notebooks/build_notebooks.py   # regenerate notebooks after editing the generator
```

## Glossary

Block A = aligned real/VAE-reconstruction pairs · Block B = generator diversity · Block C =
partial edits/inpaints · R-cal = real-only threshold calibration set · T2 = selection set
(Midjourney + DALL·E/GPT-image families held out of training) · T3 = final in-the-wild hold-out ·
window = ≤512 px real kept for Part-2 GPU generation · stratum = `<block>-<label|kind>-<source>` ·
group = one image or one pair (`group_id`) · plan_id = sha1 of plan.json.
