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
