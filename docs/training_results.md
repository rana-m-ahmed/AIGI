# Kaggle training and evaluation report

**Report date:** 2026-12-18 | **Run:** `dinov3l-lora`
**Status:** NB-8 training and NB-9 evaluation completed. The detector has strong ranking performance on the evaluated samples, but the measured false-positive rates do not support a production decision threshold.

## Executive result

The pretrained DINOv3-L LoRA run completed all 4,687 optimizer steps over 600,000 scheduled image presentations. On the final internal validation split it reached AUC 0.9984 (1,585 validation images). NB-9 then scored 7,047 R-cal reals, 76,856 T2 samples and 42,794 T3 samples, with no scoring failures.

T3 AUC was **0.9739** (reported 95% row-bootstrap interval 0.9726-0.9753), which supports strong ranking on the available T3 sample. Threshold performance is weaker: at the nominal 5% false-positive target, observed T3 FPR was **15.2%** globally and **15.4%** with Mondrian thresholds. In the condition-matched T3 subset, observed FPR rose to **26.7%** globally. The metadata-only audit also found that file metadata alone separated labels very well in several evaluation slices. These results support research ranking or triage; they do not validate a hard production cutoff.

## Run provenance and evidence

| Stage | Kaggle run | Retrieved evidence |
|---|---|---|
| NB-8 training | [aigi-nb8-train](https://www.kaggle.com/code/ranamuhammadahmed6/aigi-nb8-train) | `STATUS.json`, `config.json`, `preflight.json`, `train_log.jsonl` |
| NB-9 evaluation | [aigi-nb9-evaluate](https://www.kaggle.com/code/ranamuhammadahmed6/aigi-nb9-evaluate) | `EVAL.md`, `eval_full.json`, `t3_looks.json` |

The Kaggle API reported NB-8 as `COMPLETE`; the saved status and training log both show step 4,687 of 4,687. NB-8 completed at 2026-12-09 22:26 UTC (2026-12-10 03:26 Asia/Karachi). The supplied NB-9 output is dated 2026-12-18. Its counter records T3 look **3 of 3**, complete, for `aigi-nb8-train/aigi-train-dinov3l-lora`.

Committed run artifacts:

- [NB-8 run artifacts](results/kaggle/nb8-2026-12-10/): exact config, preflight summary, terminal status and step log.
- [NB-9 run artifacts](results/kaggle/nb9-2026-12-18/): concise Kaggle report, full metrics JSON and T3 look counter.
- SHA-256 of `eval_full.json`: `dd54d7cd960524a2ed8fc0c798235c894b998b7b48b9258fca625fe00fa2b038`.

The retrieved training config and evaluation JSON do not record an immutable Git commit SHA. The Kaggle links and captured outputs identify the runs and measurements, but the exact source revision executed remotely cannot be independently established from these artifacts.

Per-image score and offset Parquet files are not included in the repository bundle. `eval_full.json` preserves the aggregate, per-condition and per-generator metrics used in this report.

## Training method and completion

NB-8 used the audited NB-7b output: 163,696 training crops after exclusions, arranged as 120,063 sampling units. The fixed validation split contained 1,585 images and 1,190 units. Training class mass was balanced 50/50; block sampling weights were A=0.35, B=0.55 and C=0.10.

The recorded model was pretrained `vit_large_patch16_dinov3.lvd1689m` (DINOv3-L), with rank-16 LoRA on attention `qkv` and projection layers and the detector head reading backbone layers -1, -7 and -13. Inputs were 256 px. The run used two DDP ranks, micro-batch 32 per rank, accumulation 2 and global batch 128. Thus 4,687 completed steps correspond to 599,936 scheduled presentations, consistent with the 600,000-image training budget. The run started at step 0 with no resumed checkpoint and finished successfully at the configured fp32 level 0.

| Internal validation step | Images | AUC | Balanced accuracy | AUC A | AUC B | AUC C |
|---:|---:|---:|---:|---:|---:|---:|
| 1,563 | 1,585 | 0.9978 | 0.9842 | 0.9998 | 0.9972 | 0.9475 |
| 3,125 | 1,585 | 0.9984 | 0.9880 | 1.0000 | 0.9985 | 0.9568 |
| 4,687 | 1,585 | 0.9984 | 0.9899 | 0.9999 | 0.9987 | 0.9475 |

The validation set is a held-out split from the training dataset, not an independent source or generator benchmark. Its high AUC is useful as a training diagnostic. The lower block-C AUC also shows that the generated-edit block remained harder than A and B on that split.

## Evaluation protocol

NB-9 scored originals with five aligned native-resolution crops. It fit the global and condition-specific thresholds using R-cal reals only. Conditions use observable file format, JPEG quality band and subsampling, plus short-side resolution band. Threshold targets were 5% and 1% FPR. Where R-cal lacked enough examples for a condition, NB-9 used pooled fallback; for some conditions it also used re-saved copies of R-cal reals. Those derived thresholds are approximate and have no formal conformal guarantee.

NB-9 selected a candidate on T2 using the mean of (a) Mondrian TPR across all T2 and (b) TPR on a condition-matched T2 subset at the 5% target; ties use T2 AUC. Only one model was present, so this selection rule did not compare competing models. Temperature and bias were fit on T2. T3 was scored after selection for the selected candidate only. The current report consumed look 3 of 3, so T3 is no longer a pristine one-shot holdout for future iteration.

Counts in the final report:

| Role | Reals | Fakes | Total |
|---|---:|---:|---:|
| R-cal | 7,047 | 0 | 7,047 |
| T2 | 33,856 | 43,000 | 76,856 |
| T3 | 13,169 | 29,625 | 42,794 |

T3-local was not attached to the Kaggle evaluation, so these metrics cover the available T3 sources only.

## Ranking and threshold results

The AUC intervals below are the report's 95% row-bootstrap percentile intervals. The implementation uses up to 300 bootstrap resamples; it resamples rows within each class and does not account for clustering by generator or source. AUC measures ranking and is unchanged by the reported threshold choice. AP also depends on the fake prevalence, which differs between T2 and T3.

| Set | n real / fake | AUC (95% interval) | AP |
|---|---:|---:|---:|
| T2 | 33,856 / 43,000 | 0.9874 (0.9868-0.9880) | 0.9909 |
| T3 | 13,169 / 29,625 | 0.9739 (0.9726-0.9753) | 0.9877 |

Observed test-set rates at each nominal R-cal target:

| Nominal FPR target | Set | Threshold mode | TPR | Observed FPR | Balanced accuracy |
|---:|---|---|---:|---:|---:|
| 5% | T2 | Global | 91.6% | 3.5% | 94.1% |
| 5% | T2 | Mondrian | 93.2% | 2.7% | -- |
| 5% | T3 | Global | 95.9% | 15.2% | 90.4% |
| 5% | T3 | Mondrian | 95.9% | 15.4% | -- |
| 1% | T2 | Global | 85.0% | 0.9% | 92.0% |
| 1% | T2 | Mondrian | 85.2% | 0.6% | -- |
| 1% | T3 | Global | 89.1% | 5.8% | 91.6% |
| 1% | T3 | Mondrian | 88.6% | 5.6% | -- |

The distinction matters operationally: T3 ranking stays strong, but the T3 false-positive rate is about three times the nominal 5% target at that operating point. A lower 1% target reduces the observed T3 FPR, but it remains 5.6-5.8%, and it lowers T3 TPR to about 89%.

The calibration diagnostics explain why a single target does not transfer uniformly:

| Nominal target | Mondrian groups | Pooled fallbacks | Groups calibrated on re-saved R-cal copies | Worst-condition FPR in R-cal split check, global / Mondrian |
|---:|---:|---:|---:|---:|
| 5% | 22 | 19 | 14 | 56.6% / 56.6% |
| 1% | 20 | 21 | 15 | 12.4% / 12.4% |

At the 5% target, the worst observed T3 condition FPR was 38.0% global and 41.9% Mondrian; at the 1% target it was 16.8% and 18.9%. Small condition cells make these worst-case maxima noisy, but they still show that aggregate performance hides material condition-level errors.

### Condition-matched results

The matching procedure keeps equal numbers of real and fake samples within each observable condition tuple (format, JPEG QF band, chroma subsampling and resolution band). It does not match source, generator, capture pipeline or semantic content. The matched subset is therefore a useful control for those measured metadata fields, not proof that every source confound is removed.

| Set | Matched reals / fakes | AUC | At 5% target: global TPR / FPR | At 5% target: Mondrian TPR / FPR | At 1% target: global TPR / FPR |
|---|---:|---:|---:|---:|---:|
| T2 | 830 / 830 | 0.9706 | 94.6% / 14.1% | 95.7% / 20.6% | 87.2% / 3.4% |
| T3 | 3,747 / 3,747 | 0.9577 | 95.9% / 26.7% | 96.1% / 29.0% | 91.0% / 11.4% |

The matched AUCs remain well above chance, so the measured condition bins alone do not explain all of the ranking. The test does not separate image-content signal from finer metadata or source cues. The high matched-subset FPRs also show that the nominal operating point does not transfer to these balanced, condition-matched subsets.

## Shortcut and stress-test findings

The metadata-only audit trains cross-validated probes using format, QF, subsampling, image dimensions, aspect ratio and bytes per pixel. It achieved balanced accuracy 0.9987 on pooled T2 and 0.9455 on pooled T3. The top single metadata feature was log-height on pooled T2 (0.9923 balanced accuracy) and log-width on pooled T3 (0.8777). On the 18,000-real/18,000-fake T2 `now` slice, metadata alone reached 1.000 balanced accuracy; it also reached 1.000 on the 6,000-real/6,000-fake T3 `communityai` slice, with JPEG status the top feature. These are dataset-cue measurements, not proof that the detector itself uses only those cues, but they make aggregate AUC unsafe to interpret as source-independent performance.

NB-9 also evaluated four T2 perturbations using thresholds calibrated on original R-cal images. Global / Mondrian FPRs at the nominal 5% target were:

| Perturbation | Mean real-score shift | T2 FPR global / Mondrian |
|---|---:|---:|
| JPEG quality 75 | +0.506 | 3.9% / 3.2% |
| Resize to 0.5 | -0.479 | 4.0% / 3.1% |
| Blur sigma 1.0 | +0.883 | 7.1% / 5.6% |
| Resize to 0.75 then JPEG 75 | +0.678 | 5.9% / 4.7% |

These are controlled T2 stress tests, not a substitute for evaluating naturally edited or platform-recompressed images. In the per-generator TPR table at the global 5% target, the lowest T3 rates were Sora-2 85.8%, Reddit 88.7% and GPT-image-2 92.0%. At the 1% target, Reddit was 67.3%, Sora-2 71.3% and GPT-image-2 78.9%.

## Assessment and next research gate

**Supported by the run:** NB-8 completed, the saved internal validation metrics are high, and the selected detector ranks a large fraction of available T2/T3 fake samples above reals (AUC 0.9874 / 0.9739). NB-9 completed with zero failed rows and reported its calibration, matched-subset, metadata and perturbation diagnostics.

**Not supported by the run:** a dependable 5% or 1% production false-positive guarantee, source-independent generalization, performance on T3-local, or an untouched T3 re-test. The T3 budget is exhausted at 3/3 looks.

The next defensible research gate is a new, separately collected evaluation set with real/fake pairs matched by source pipeline and observable image conditions, plus real-only calibration samples from those same deployment conditions. Selection and tuning must stay outside that set. The report also recommends recording the exact repository commit and checkpoint digest with each Kaggle run so later results can be tied to immutable code and weights.

## Reproduction and project documentation

See [the training protocol](training.md), [the final data plan](data_plan.md) and [the runbook](runbook.md) for the pipeline, invariants, data provenance and Kaggle workflow. The full metrics are retained in `results/kaggle/nb9-2026-12-18/eval_full.json`; the NB-8 step log and effective configuration are retained alongside it under `results/kaggle/nb8-2026-12-10/`.
