# aigi-ingest

Part 1 of the AI-generated image detector project: **data acquisition + preprocessing** on
Kaggle CPU notebooks. Seven notebooks turn ~300K candidate images from 10+ sources into
~220K verified training crops (lossless WebP, 256 px) plus untouched evaluation sets, with
every image passing 15 per-image gates and the dataset passing 12 dataset-level gates.

**Parts 2–3** (`aigi_train`, GPU notebooks NB-7…NB-9 on Kaggle T4 ×2): aligned-pair generation
from the Part-1 windows, DDP LoRA fine-tuning of DINOv3-L with fp16 overflow/OOM/hang recovery,
and evaluation with real-only, condition-conditional (Mondrian conformal) thresholds. See
[docs/training.md](docs/training.md).

**Documentation:** start at [docs/index.md](docs/index.md); the completed NB-8/NB-9 results are in
[docs/training_results.md](docs/training_results.md); AI agents: [AGENTS.md](AGENTS.md).

## Repository layout

```
aigi_ingest/       the package (all logic lives here; notebooks only call jobs.*)
  config.py        every threshold (recorded in each manifest with the code version)
  spec.py          sources, columns, quotas, rules  (override per notebook)
  gates.py         per-image gates 1-12 (decode, orientation, colour, alpha, grayscale, size,
                   borders, blank, QF, watermarks)
  transforms.py    label-independent JPEG matching -> scale -> 8-aligned texture-picked crops
  hashing.py       pHash + multi-index near-duplicate search (exact recall for distance <= 7)
  process.py       worker kinds: single / pair / window / original / survey
  writer.py        single writer: dedup, caps, crash-safe shard commits, resume log
  pipeline.py      producer thread -> process pool -> writer; watchdog; error breaker
  sources.py       HF parquet row-group streaming, HTTP lists, local files,
                   split-zip streaming (DDA), remote-zip range reads (B-Free)
  httpio.py        resumable streaming, range-request file, retries/backoff
  planning.py      metadata index, family table, row-group-first greedy planner, survey
  merge.py         cross-source dedup (eval wins), fair trimming, gates D1-D12, report
  jobs.py          nb0 ... nb6 entry points
  env.py           Kaggle secrets, preflight, scratch selection, publishing (Kaggle API)
aigi_train/        Parts 2-3: data sampling, model (LoRA + token-attention head), DDP trainer,
                   generation, conformal calibration, evaluation, experiments (docs/training.md)
notebooks/         generated .ipynb files (python notebooks/build_notebooks.py)
tests/             unit, statistical and end-to-end tests (fixture world + local HTTP server)
```

## One-time setup

1. Push this repo to a **private** GitHub repo. Create a fine-grained token with read-only
   *Contents* access to that repo only.
2. In each notebook set `REPO = "<you>/aigi-ingest"` and pin `COMMIT` to a commit SHA.
3. Kaggle secrets (Add-ons > Secrets, tick for every notebook): `GITHUB_TOKEN`, `HF_TOKEN`,
   `KAGGLE_USERNAME`, `KAGGLE_KEY`.
4. On huggingface.co accept the terms of `Gaffeyzz/AIGI-Now` (gated). Email the AIDE authors
   for Chameleon. Attach Kaggle datasets: `tiny-genimage`, a WikiArt mirror (slug `wikiart`),
   `coco-2017-dataset`.
5. Optional fallback if GitHub is blocked: `python -m build`, upload the wheel to a private HF
   model repo and set `HF_WHEEL_REPO` in the setup cell.

Every notebook: Accelerator **None**, Internet **ON**, run with *Save & Run All (Commit)*.

## Run order

| # | Notebook | Time (est.) | Produces |
|---|---|---|---|
| 0 | `nb0_plan` (phase A) | ~40 min | `aigi-plan-draft` + `family_table_DRAFT.csv` |
| - | **you**: review every row of the family table, set `reviewed=True`, upload as dataset `aigi-family-table` | 15-30 min | |
| 0 | `nb0_plan` (phase B, table attached) | ~40 min | `aigi-plan-v1` |
| 1-3 | `nb1_openfake`, `nb2_cf`, `nb3_reals` (in parallel) | 1.5-3 h each | `aigi-src-*` |
| 4-5 | `nb4_pairs`, `nb5_eval` (in parallel) | 1-3 h each | `aigi-src-pairs`, `aigi-eval-v1-<group>` |
| 6 | `nb6_merge` | 1.5-2 h + spot check | `aigi-manifest-v1` (REPORT.md, contact sheets) |

All times are estimates; NB-0 benchmarks each source (ms/image, pass rate) and prints the
real figures plus the bytes each plan will read before anything heavy runs.

**Resuming:** every notebook commits ~1 GB shards atomically and logs them; a crash, kill or the
11-hour watchdog leaves a consistent state. Re-run the same notebook (with its previous output
attached if the session ended) and it continues from the last committed shard, producing
byte-identical crops (all randomness is seeded from the item key).

## Quality design (what makes the data trustworthy)

* **No format shortcut**: lossless fakes are JPEG-compressed at native resolution with a
  (quality, chroma subsampling) drawn from the same block's real-image survey; JPEG fakes are only
  recompressed downward; crops are 8-aligned so the JPEG grid phase matches. Validated by
  `tests/test_shortcuts.py`: a linear probe that separates JPEG reals from PNG fakes at ~95%
  drops to chance (~50%) after matching.
* **Label-independent scaling**: a size-only, seeded decision, applied identically to both
  classes and to both members of a pair.
* **Pairs stay pairs**: identical geometry, gates, scaling and crop boxes; members never dedup
  each other; if one member fails, both go.
* **No leakage**: evaluation images always win global dedup (pHash <= 6 + exact pixel SHA),
  T3 generators are excluded from training by exact ID, and T2/T3 prompts are excluded at
  planning time.
* **Fair quotas**: each source over-produces ~10%; NB-6 trims round-robin across generators,
  rarest first.
* **Gates** D1-D12 (see REPORT.md): blocking gates on counts, generator spread, compression
  history, scaling, leakage, provenance, pair integrity, manifest integrity and a human spot
  check; pixel-level probes are diagnostics (they also react to genuine generator traces).

## Tests

```
pip install -e .[full] pytest nbclient nbformat ipykernel
pytest -q                      # unit + statistical + I/O + end-to-end (~6 min)
pytest -q -m "not slow"        # fast subset
```
The end-to-end tests build a miniature, schema-faithful copy of every source (OpenFake and
Community Forensics parquet, a multi-part split zip, B-Free zips with masks, Open Images over
HTTP, Kaggle folders, evaluation zips/tar.gz), serve it from a local HTTP server with Range
support, and execute all seven notebooks in order in a real Jupyter kernel.

## v2 changes (QA pass)

* **Fixed (critical):** Hugging Face files were opened with `block_size=0`, which makes
  `HfFileSystem` return a non-seekable stream; pyarrow cannot read a Parquet footer from it, so
  every Hugging Face read would have failed on Kaggle. Files are now opened random-access with
  no cache (one ranged GET per read). `tests/test_v2.py` reproduces the remote access pattern.
* Expiring signed CDN URLs are re-resolved during long remote-zip reads.
* Cross-session resume: attach the previous (incomplete) output of the same plan and the
  notebook continues from its last shard; a complete run or another plan is never reused.
* Outputs are written one subfolder per prefix (Kaggle allows 50 top-level files per dataset).
* Every notebook re-reads a sample of its own output byte-for-byte before publishing.
* New gates: animated images, flat graphics/screenshots/slides (`graphic_flat`); evaluation
  images with transparency are kept (bytes untouched); rotated Open Images are excluded;
  missing planned rows and zero-image evaluation sources are reported, never silent.
* The visible-watermark gate is **required on Kaggle** (stock watermarks sit on reals only):
  weights come from an attached dataset containing `watermark_model_v1.pt` or are downloaded
  from the LAION repo; opt out only with `SPEC["allow_no_watermark_model"] = True`.
* The installed commit SHA (from pip metadata) is recorded in every manifest; notebooks warn
  when their code differs from the plan's.
* NB-6 writes `train_index.parquet` / `eval_index.parquet` (dataset slug + relative shard path,
  resolvable under any /kaggle/input layout) and reports drop reasons per label, so a gate that
  removes one class more than the other is visible.
* Run logs are kept in `/kaggle/working/logs/<notebook>.log`.

## Known unknowns (verified on Kaggle by NB-0, not here)

* Real row-group sizes of OpenFake / Community Forensics (affects bytes read; printed by NB-0).
* DDA member naming (checked by a streamed peek; NB-0 warns if the real/fake rules match nothing).
* B-Free archive naming and mask format (pairing by file stem; NB-0 lists zips and pair counts).
* LAION watermark-model polarity (self-tested in NB-0; the gate is skipped, with a warning, if
  the weights cannot be downloaded).
* Kaggle scratch size and concurrent-session limit (checked by the preflight).
