# Decisions and fixed defects

## Decisions
| ID | Decision | Reason |
|---|---|---|
| D-01 | Acquisition + preprocessing fused, index-first | OpenFake 3.3 TB, CF 260 GB: fetch only planned row groups |
| D-02 | T2 = Midjourney + DALL·E/GPT-image families excluded from development training | single-model selection on unseen generators (no per-fold retrains) |
| D-03 | JPEG-match lossless fakes with the block's real (QF, subsampling) survey; JPEG fakes only recompressed downward | removes format shortcut (validated statistically) |
| D-04 | DDA paired-QF p = 0.5 (DDA ablation); A-block D3 report-only | follows the paper; p = 1.0 is a loop candidate |
| D-05 | Label-independent shared-target scaling (p 0.5, log-U[288,768]) | removes content-scale shortcut without per-label resizing |
| D-06 | Blocking gates compare what was *done* (compression history, scaling); pixel probes diagnostic | probes also react to genuine generator traces |
| D-07 | `.wds` shard extension, one subfolder per prefix | Kaggle auto-extracts .tar/.zip; 50 top-level files limit |
| D-08 | Evaluation sets published per group then deleted | scratch peak ~30 GB instead of 70 GB |
| D-09 | Watermark gate required on Kaggle | stock watermarks only on reals = label shortcut |
| D-10 | Rotated Open Images excluded | rotation direction not reliably documented |
| D-11 | Install package `--no-deps` at pinned commit | never alter Kaggle's numpy/pandas/torch |
| D-12 | DINOv3-L + LoRA is the strong baseline, not the claimed novelty | crowded in 2026 (ARA, FOX, CuRe, LEGO); contribution = nuisance-null data + condition-conditional thresholds |
| D-13 | Multi-VAE generation kept as an ablation | DDA ablation: no significant gain; M²EA already published |
| D-14 | Generated pairs reuse `aigi_ingest._pair` (`prescaled`) | one implementation of gates/crops/dedup; no Part-2 drift |
| D-15 | Fake JPEG history rebuilt in the original MCU phase before the Part-1 rescale | a fresh aligned JPEG on a rescaled window would be a fake-only grid |
| D-16 | Mondrian (per-condition) split-conformal thresholds from R-cal reals | global thresholds only bound the pooled FPR; JPEG/low-res reals get over-flagged |
| D-17 | Fresh torchrun relaunch instead of `--max_restarts` | in-place re-rendezvous failed after a worker exit in testing |
| D-18 | Native-resolution aligned crops at evaluation, no resize | resize erases traces and reintroduces size shortcuts (Chameleon width shortcut) |
| D-19 | Checkpoints hold trainable tensors only | a few MB; fits /kaggle/working and loads fast |
| D-20 | Single crops of a block are class-balanced (½ real, ½ fake) before family temperature | 40+ fake families vs 4 real strata otherwise tilt the learned prior toward "fake" |
| D-21 | Head reads blocks (-1, -7, -13); LoRA only up to the deepest read block | mid-depth tokens keep low-level traces; deeper adapters would be unused (DDP error) |
| D-22 | fp32 escalation is triggered by non-finite LOSSES, not by skipped (overflowed) steps | gradient overflow is GradScaler's normal operation; only forward overflow needs fp32 |
| D-23 | 1 % of training groups held out; EMA weights validated every 200K images on all ranks | monitoring/overfitting signal without touching T2 or T3 |
| D-24 | CF family from `architecture` when no name rule matches (unflagged); no base cap for it | 4,800 free-form HF ids would otherwise be excluded or swamp manual review |
| D-25 | Civitai supplement indexed with its own schema; quota → 0 (and dropped from D1) if it cannot be read | supplement schema differs from core; one optional source must not stop NB-0 |
| D-26 | NB-7: the JPEG-history chain is applied to BOTH pair members (`gen.finish_pair`) | the chain's up/down resample low-passes; on the fake alone it is a label-correlated blur |
| D-27 | Grid phase kept in the ORIGINAL JPEG grid: border trims rounded up to 16 px (`grid_align`), EXIF-transposed JPEGs re-cropped (`exif_grid_offset`), windows placed on a 16 grid | a 37-px trim or an orientation-6 rotation moved reals off the 8/16 grid while lossless fakes are re-encoded on it |
| D-28 | Lossy non-JPEG inputs (lossy WebP and any other lossy format with no JPEG QF) dropped at the gate (`drop_lossy_nonjpeg`) | their compression history cannot be matched across classes |
| D-29 | T3 generators matched on normalised names (`planning.t3_match`), Civitai base/alt names included; exact → T3, partial overlap → T3 + needs review | "Recraft V3" / "recraft-v3" and "FLUX.2-klein-9B" / "Flux.2 Klein" leaked into training |
| D-30 | Reals are split before fakes are planned; T2-real and R-cal captions join the excluded prompt keys | a training fake generated from an evaluation real's caption is a content shortcut into T2/R-cal |
| D-31 | NB-9 scores R-cal + T2 for all models and their R-cal-z-scored ensemble, selects ONE on T2 (`select_eps` 0.05), then scores T3 for that one only; the look is written before scoring | T3 was shown for every model (selection on T3 by eye) and a crash did not spend the look |
| D-32 | Training augmentation: grid-phase shift (p 0.25, ≤15 px, reflect pad) and 4:4:4 JPEG (p 0.3), seed-only | test images arrive cropped/re-encoded at any phase; Part 1 aligns train phase exactly |
| D-33 | One wall clock per Kaggle session (`AIGI_SESSION_T0` / `deadline_epoch`), 0.4 h reserve | relaunches and re-runs each restarted their own 11 h budget and could overrun the 12 h kill |
| D-34 | Ingest breakers: error rate > 20 % or fetch-failure rate > 50 % after 200 items, batch timeout 30 min | a dead source or a hung worker burned a whole session silently |
| D-35 | GradScaler floor 2⁴ and reset to `scaler_init` on fp32 escalation | after repeated overflow the scale decayed toward 0 and all updates vanished |
| D-37 | Unattended Part 1 = `aigi_ingest.chain`: one private kernel per stage on ONE account; a finished stage pushes its successors (fan-out ≤ 3), nb6 once all outputs are ready; credentials from a private dataset `aigi-creds`, code from `aigi-code` (wheel pinned to one commit) | Kaggle unlinks notebook Secrets on every API push; private datasets cannot be shared across accounts from the CLI |
| D-38 | Unattended NB-0 review = `auto_review_conservative`: flagged training generators become `excluded`; unattended NB-6 publishes the manifest only if no blocking gate failed (D10 sheets kept for later review) | cannot leak a held-out generator; costs only diversity; a failed gate never ships |
| D-39 | NB-6 requires `aigi-eval-v1-t3-local` only when a local evaluation set is attached | without local sets NB-5 makes no t3-local group, so D7 failed for every user without them |
| D-36 | `step_geometry` picks a micro-batch that divides the global batch exactly (min 2) | a non-divisor silently changed the effective batch after an OOM halving |

## Defects found and fixed (do not reintroduce)
| Version | Defect | Fix |
|---|---|---|
| v1 | JPEG applied after downscale | order JPEG → scale |
| v1 | Pair members deduped against each other | group-id exemption |
| v1 | NaN base values counted as one cap bucket | NaN = no base cap |
| v1 | Hash split approximate | exact ordered split |
| v1 | Prefix `t2-evalgen` loaded `t2-evalgen-real-*` files | digits-only stem match |
| v1 | 256 px images uncroppable with corner rule | corner rule only when a valid position exists |
| v1 | Pair JPEG history read from wrong member | member-aware `_jpeg_history` |
| v2 | **HF opened with block_size=0 → non-seekable stream, pyarrow cannot read footer** | `cache_type="none"` random access |
| v2 | Signed CDN URLs expire mid remote-zip read | re-resolve on 401/403/410 |
| v2 | >50 top-level files per dataset | per-prefix subfolders |
| v2 | Eval images with alpha dropped | lenient alpha for originals |
| v2 | Watermark gate silently skippable | required on Kaggle |
| v2.1 | Gen pairs: real member recorded as lossless (window webp) → D3 saw a fake-only JPEG | record the window's source history on the real (`window_qf`) |
| v2.1 | TTA crop origin clamped to an unaligned edge | clamp to the last 8-aligned position |
| v2.2 | CF real label inferred from `real_source`, which fakes also carry → NB-0 crash | label per the card (1 = fake), cross-checked with `architecture == real` |
| v2.2 | CF base cap applied to `architecture` ("LatDiff") → whole CF latent pool capped at 1,500 | base cap uses the reviewed base model |
| v2.2 | GenImage folder names (`imagenet_ai_0424_sdv5`…) matched no generator → no GenImage fakes; "imagen" rule hit "imagenet" | alias regexes on any path component (`planning.genimage_generator`) |
| v2.2 | Family regex substrings: `dit` hit "reddit/edit", `parti` "particle", `reve` "revenge", `sana` … | word boundaries |
| v2.2 | GenImage family lookup returned a Series for repeated generators | dict lookup |
| v2.2 | T3 look counter lived only in /kaggle/working → reset every session | max over this output and every attached `t3_looks.json` |
| v2.2 | One unreadable evaluation image crashed NB-9 | scored as failed, reported in `n_failed`, excluded |
| v2.2 | Shortcut audit split OpenFake T2 into "laion" reals and "openfake" fakes → never audited | sets keyed by role + source (laion → openfake), plus pooled per role |
| v2.2 | New session: rank 0 rebuilt the offset cache while rank 1 waited at a barrier (NCCL timeout) | cache built by the launcher before torchrun |
| v2.2 | Resume could change micro-batch/accumulation (lost OOM ceiling) | resume never exceeds the checkpoint's micro-batch |
| v2.2 | Sampler drew units with O(n) `rng.choice(p=…)` per sample | O(log n) CDF search |
| v2.2 | `eval_every_images`/`eval_subset` configured but never used | held-out validation implemented (D-23) |
| v2.3 | NB-7 JPEG history applied to the fake only → fake-only resample blur | both members (D-26) |
| v2.3 | Border trim / EXIF transpose shifted reals' JPEG grid phase | D-27 |
| v2.3 | T3 generators reached training via Civitai / CF under other spellings | D-29 |
| v2.3 | Evaluation-real captions usable as training-fake prompts | D-30 |
| v2.3 | D7 passed when an eval dataset was missing | `missing_eval` fails D7 |
| v2.3 | NB-9 showed T3 for every model; selection not on T2; look counter written last | D-31 |
| v2.3 | Writer flushed rows of a half-finished batch → duplicates/holes after resume | per-batch pending buffers flushed in `end_batch` only |
| v2.3 | `os.fsync` on an `"rb"` handle (EBADF on Windows) | fsync via an `"ab"` handle (writer, train, ckpt) |
| v2.3 | CF reals read from `real_source` ("N/A" in the release) | reals named by `model_name`; arch cross-check skipped when the column is empty |
| v2.3 | DDA fakes live in `sd2.0/` (not `fake/`); `.vscode/` junk read as images | regex + image extensions only |
| v2.3 | Open Images ID list: wrong file (no Rotation), naive comma split, last line dropped | boxable CSV, `csv.reader`, trailing-line flush; benchmark skips 404s |
| v2.3 | AIGI-Now generator taken from the label folder; EvalGEN `.ipynb_checkpoints` scored | first non-label folder; hidden/junk folders skipped |
| v2.3 | B-Free `bbox/` entries could shadow `mask/` | mask wins |
| v2.3 | `httpio.stream` accepted any status (an HTML error page became data) | only 200/206 (416 at EOF = done) |
| v2.3 | `global_dedup` crashed on NaN pHash; D3/D4 passed silently with one class in a block; D11 ignored duplicate samples | `_ph()`; one-class block fails (`history_gates`); `n_duplicate_samples` |
| v2.3 | `format_distribution` kept QF bins below the gate's `min_qf` → fakes matched to QFs reals never keep | `min_qf` filter |
| v2.3 | Default 4:2:0 subsampling not recorded (`applied_sub` None) | `effective_sub` recorded |
| v2.3 | MPO (camera JPEG) treated as animated and dropped | MPO = still JPEG |
| v2.3 | Reviewed table: generator "None"/"nan" read as NaN | `dtype=str, keep_default_na=False` |
| v2.3 | NB-5 re-ran completed eval groups after a restart | `_eval_group_done` skip |
| v2.3 | NB-7 `max_windows` subset = alphabetical prefix (one source) | hash order |
| v2.3 | Rank ≠ 0 rewrote the shard offset cache (rule 2) | `write_cache=False` off rank 0; write only when changed |
| v2.3 | `is_oom` missed cuBLAS/cuDNN allocation RuntimeErrors → endless relaunch at the same micro-batch | message match |
| v2.3 | `coverage_check` split size could be 0 | `max(1, min_n // 2)` |
| v2.3 | `tario` needed `os.pread` (absent on Windows) | seek+read fallback |
| v2.3 | Notebook cell ids random → every rebuild changed all notebooks; COMMIT placeholder | stable ids; `AIGI_COMMIT` pin + warning |
| v2.3 | Fixture world had 220 Open Images train IDs; at the measured ~0.6 pass rate NB-0 needs ~265 → e2e/notebook tests failed (also at v2.2) | 340 train IDs |
| v2.3 | NB-4 scratch minimum (20 GB) hard-coded in jobs.py and not waived in the fixture world (NB-5 was) | `RunCfg.scratch_gb_pairs/eval`, `jobs.scratch_need` |
| v2.3 | `publish_dataset` required `KAGGLE_KEY` (new-style tokens use `KAGGLE_API_TOKEN`) and called the image's CLI | `env.kaggle_run` (isolated CLI 2.2.5, token-aware), `env.redact` on every logged CLI output |
| v2.3 | Windows torchrun: PyTorch built without libuv → c10d store failed (local tests only) | `USE_LIBUV=0` on Windows |
| v2.3 | Chain attempt counter scanned every attached input recursively (slow over the image datasets; any stray `chain_state.json` would count) | read only attached `*-partial` / `*-attempt` datasets; log the file used |
| v2.3 | B-Free server down (grip.unina.it times out, 2026-12-05) → NB-0 preflight failed 3 runs in 4 min and the chain stopped as designed | chain NB-0 waits for it (`chain_source_wait_h`, probe every `chain_poll_s`), then re-pushes itself (≤ 3 sessions) |
| D-40 | B-Free disabled (`SPEC.bfree.enabled=False`, quota kept for re-enabling) after grip.unina.it stayed unreachable 12+ h; NB-0 neither probes, surveys nor plans it, D1 drops its target; block C = NB-7 local edits on Open Images C-windows | user decision 2026-12-06: run the rest of Part 1 now, revisit B-Free later (re-enabling = re-plan, all of Part 1 re-run) |
| v2.3 | **HF token sent to every host** (session-wide `Authorization`): GCS answered 401 to the Open Images ID list (NB-0 failed 3× after ~5 h each), S3 400 to every Open Images image; the token also reached third-party servers | `httpio.HostBearer`: token only for huggingface.co / hf.co; `httpio.probe` checks every external NB-0 endpoint with the job session right after preflight |
| v2.3 | NB-0 survey sampled n rows, then kept the first 6 row groups → ~1 row per group: 6 OpenFake reals instead of 120 drove the block-B JPEG history | `planning.bench_rows`: n rows over `bench_max_rg` (8) hash-chosen groups, lowest rows first |
| v2.3 | Chain retried deterministic errors (HTTP 401) and NB-0 retries rebuilt 5 h of indices | `chain.is_transient` (network/5xx/429/watchdog only); NB-0 publishes its plan dir as `aigi-plan-v1-partial`, reused by `cached` |
| open | `openfake_train_models` reads the model column of all 608 OpenFake train files: 4.5 h on Kaggle (8 threads, ~70-row row groups) | cached across retries; a faster exact method is still to do |
| v2.3 | DDA peek streamed the first 600 MB of the split zip: the release stores every real first, so 0 fakes were seen and `already_aligned` fell back to False (all 25K fakes re-compressed, though measured blockiness real 1.037 / fake 1.059 says aligned) | `sources.zip_directory` + `read_zip_member`: central directory → exact counts (118,287 pairs) and 40 evenly spaced members per class; streamed peek kept as fallback |
| v2.3 | NB-1 hit the 11 h watchdog and the kernel showed as FAILED although it had re-pushed itself (resume verified on Kaggle) | stage notebooks assert `complete or re-pushed` |
| v2.3 | `publish_dataset` reported success for an upload Kaggle refused (private quota full; the CLI exits 0): NB-5 finished "complete", `t3-bench` did not exist, NB-6 never started | a "creation error" line is a failure; a quota refusal is not retried (`chain.is_transient`) |
| D-41 | NB-6 trims block B so both classes have the same JPEG history (`merge.match_history`: QF bin x 4:2:0, min of the two classes, generator round-robin); D1 counts are taken before the trim. Class-aware on purpose (exception to I1) | user decision 2026-12-08. NB-6 failed D3 (median QF real 77 / fake 84): the fakes followed NB-0's 8-row-group real survey, the delivered reals did not (QF 75: 43 % vs 36.5 %; no JPEG: 3 % vs 7.5 %). Alternatives: re-ingest all fakes (~1 day), or loosen D3 |
| v2.3 | D1 failed on B-real-cf (4,351 of 5,000): 1,140 CF reals are pHash duplicates of DDA's COCO reals | correct dedup; `d1_quota_overrides` 4,300 |
| D-42 | `block_weights` are shares of images seen; A 0.35, B 0.55, C 0.10 (was 0.35/0.45/0.20 applied to sampling units) | a pair unit delivers two images, so A would have been 61 % of the data today; B holds the generator diversity (1,460); at C 0.20 each of ~5K C crops would repeat ~60x |
| D-43 | NB-7b final data audit before training: pixel-only exclusion of static/flat crops (whole group), sampler composition, probes, eval fairness; NB-8 applies `audit_exclude.parquet` | the contact sheets showed crops of pure static among the OpenFake fakes (~4 of 100 on one sheet) that no gate checks |\n| v2.3 | the first static rule (neighbour-pixel correlation < 0.25) excluded 17 valid textures and kept the green static: 29 of the 100 lowest kept tiles | colour-channel residual correlation AND low-frequency share; final 0.6 / 0.3 from the full measurement: all 186 crops of OpenFake's `tiny-random-sana` (a randomly initialised test model, noise only) and 6 others of 163,892; none in eval |\n| D-44 | NB-9 also scores re-saved copies (QF 90, QF 96 4:2:0 / 4:4:4, PNG) of the R-cal reals; a copy group sets a Mondrian threshold only where genuine reals are too few, reported as approximate; pooled and global thresholds use genuine reals only | user decision 2026-12-09: 15 % (T2) / 19 % (T3) of images had own-condition calibration |\n| D-45 | Selection = 0.5 x Mondrian TPR on all T2 + 0.5 x on the condition-matched subset (>= 100 per class) | user decision 2026-12-09: image size alone separates the classes in T2 (0.99-1.00) |\n| v2.3 | `resolve_roots` looked one level under /kaggle/input; real mounts are `datasets/<owner>/<slug>`: NB-7/NB-8 would not have found a shard | search by depth, shallowest first |
| v2.3 | D1 would fail on B-fake-civitai: 843 delivered vs 3,000 (11 trainable models × cap 200 after the conservative auto-review; re-planning not worth ~1 % of the fakes) | `SPEC.d1_quota_overrides` (800), logged in the D1 gate |
