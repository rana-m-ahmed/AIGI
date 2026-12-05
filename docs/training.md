# Parts 2–3: generation, fine-tuning, evaluation (`aigi_train`, NB-7 … NB-9)

GPU notebooks (Kaggle T4 ×2). They consume Part 1's `aigi-manifest-v1` and never change it.
The research framing (contributions C1–C4, experiments E1–E6) is in the plan doc, tab
"Part 2–3 — Fine-tuning & contribution".

## Dataflow

```
aigi-manifest-v1 (train_index, train_manifest, eval_index) + aigi-src-* shards
 │
 ├─ NB-7 nb7_generate ── windows (role gen-input) ─► VAE recon (A) / feathered local edit (C)
 │      on both GPUs ─► aigi_ingest._pair (prescaled) ─► ShardWriter ─► aigi-gen-v1/gen_index.parquet
 │
 ├─ NB-8 nb8_train ── preflight (GPU0: fp16 audit, batch probe, throughput)
 │      └─ launch(): torchrun --nproc_per_node=2 aigi_train.train  (fresh relaunch on failure)
 │             └─ out: ckpt/ckpt-*.pt (trainable only), final_ema.pt, train_log.jsonl, STATUS.json
 │
 └─ NB-9 nb9_evaluate ── score originals (5 aligned native crops) per model, one model per GPU
        └─ R-cal reals → global + Mondrian conformal thresholds → T2 (+T3 once) report, ensemble,
           nuisance audit, condition-matched metrics, robustness grid → EVAL.md, eval_full.json
```

## Module map (`aigi_train/`)

| File | Contents |
|---|---|
| `config.py` | `TrainConfig` = ModelCfg, DataCfg, OptimCfg, RunCfg, GenCfg, EvalCfg. **All Part 2–3 thresholds live here.** `apply_overrides` rejects unknown keys. |
| `tario.py` | `scan_shard`, `build_offsets` (cached member offsets), `PReader` (pread, fork-safe fd LRU) |
| `data.py` | `attach_paths`, `training_rows`, `unit_table` (block × family-temperature weights), `StepBatchSampler` (deterministic per step/accum/rank), `augment` (seed-only, per group), `CropDataset`, `condition_of` |
| `model.py` | `LoRALinear`, `inject_lora`, `set_fp32_level` (0–3), `TokenAttentionHead` (multi-layer query pooling), `Detector`, `EMA` |
| `train.py` | torchrun entry point `run(spec)`: AMP fp16 + GradScaler(500), `no_sync` accumulation, pair-rank hinge, flags all_reduce(MAX), checkpoints, watchdog, OOM ceiling |
| `ckpt.py` | atomic save/keep-2, `latest` across dirs (torn files skipped), OOM ceiling files |
| `audit.py` | `activation_audit`, `batch_probe`, `throughput`, `budget` |
| `gen.py` | `plan_windows`, `mask_box`, `composite`, `match_jpeg_history`, `VAEBank`, `gen_batches` |
| `conformal.py` | `conformal_threshold`, `mondrian_thresholds`, `apply_thresholds`, `per_condition_fpr`, `coverage_check` |
| `evaluate.py` | `load_detector`, `tta_boxes`/`crops_of`, `perturb`, `score_originals`, metrics, bootstrap, temperature, `evaluate_scores`, `save_report` |
| `features.py` | E1 `nuisance_audit`, C4 `matched_subset`, E2 `inject_bias`/`extract`/`bias_injection_probe` |
| `jobs.py` | `nb7_generate`, `preflight`, `launch`, `nb8_train`, `nb9_evaluate`, `e2_bias_probe` |
| `testing.py` | fixture-only stand-ins: `TINY_MODEL`, `TINY_OVERRIDES`, `vae_stub` |

## Invariants (Parts 2–3)

1. **Label independence of training transforms.** `data.augment` draws everything from one seed per
   unit; pair members share it. Nothing in `data.py` reads the label except to return it.
   `features.inject_bias` is label-dependent on purpose (E2 control arm) and must never be imported
   by the training path.
2. **Part-2 pairs use the Part-1 pair code.** `gen.py` only reconstructs and composites; gates, crop
   placement, encoding and dedup are `aigi_ingest.process._pair`. Windows are already scaled, so items
   carry `prescaled=True` + `window_scale_factor`; `_pair` then skips rescaling.
3. **JPEG history of generated fakes follows the real's.** `match_jpeg_history` re-creates the real's
   chain (JPEG in the original 16-px MCU phase, then the same LANCZOS rescale); DDA rule p = `dda_p`
   for block A, 1 for C. The real member records its window's source history (`real_qf`).
4. **No resize at evaluation.** Originals are scored with 8-aligned native 256 px crops; small images
   are reflect-padded. Conditions (`cond`) come from the bytes, never from labels.
5. **Thresholds from R-cal reals only.** T2 selects; T3 is reported at most three times (`t3_looks.json`).
6. **Same decision on every rank.** Stop, fp32 escalation and checkpoint timing are decided from an
   `all_reduce(MAX)` of flags; only rank 0 writes checkpoints. Validation is triggered by the step
   number alone (identical on every rank) because it contains an `all_gather`.
7. **Class balance.** Within a block, single crops carry ½ real and ½ fake mass (`class_balance`);
   pairs are balanced by construction. Family temperature applies inside each class.
8. **Held-out validation groups are never sampled.** `split_validation` removes whole groups (every
   crop, both pair members) by hash; the same split on every rank and session.

## Failure handling

| Failure | Detection | Recovery |
|---|---|---|
| fp16 overflow | audit (pre-flight); non-finite LOSS at run time | audit picks level; a burst of non-finite losses escalates the level on all ranks (overflowed gradients alone are left to GradScaler and only logged) |
| CUDA OOM | `torch.cuda.OutOfMemoryError` on any rank | that rank writes `oom_ceiling.rank*.json` (half micro-batch) and exits 3; `launch` relaunches a fresh torchrun; resume with more accumulation |
| Hang / NCCL stall | heartbeat thread (15 min), NCCL timeout (10 min) | exit 4 / error → fresh relaunch; the shard offset cache is built before torchrun so no rank waits on a scan |
| Session end | `max_hours` deadline or `STOP` file | clean stop + checkpoint; re-run the notebook with its output attached |
| Torn checkpoint | `torch.load` fails | `ckpt.latest` falls back to the previous one |

`launch` uses fresh torchrun processes instead of `--max_restarts`: in-place re-rendezvous failed
on some hosts (gloo `connectFullMesh` refused after a worker died), a fresh group did not.

## Commands

```bash
pytest -q tests/test_train.py tests/test_v22.py -m "not slow"   # ~50 unit tests, ~15 s
AIGI_TEST_FX=/tmp/fx pytest -q tests/test_train.py -m slow   # CPU/gloo 2-rank e2e incl. OOM + NaN faults
python tests/run_e2e.py /tmp/fx                              # builds the fixture world used above
```
