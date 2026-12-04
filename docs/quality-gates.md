# Quality gates

## Per image (worker; first failure drops the item, reason logged)

| # | Gate | Rule (config.GateCfg) | Code |
|---|---|---|---|
| 1 | Provenance | reviewed generator ID; reals pre-mid-2022/approved; NSFW out | planning (NB-0) |
| 2 | Decode | full decode, truncation = drop, decompression-bomb guard `max_pixels` | gates.decode_normalize |
| 2b | Animated | n_frames > 1 | same |
| 3 | Orientation | EXIF transpose, metadata discarded | same |
| 4 | Colour | CMYK/P/LA/16-bit → 8-bit RGB; ICC ignored (both classes) | _to_rgb_array |
| 5 | Alpha | >1 % transparent → drop (evaluation originals: kept) | same |
| 6 | Grayscale | mean chroma < 2.0 | pixel_gates |
| 7 | Size | short < 256 or aspect > 3 | pixel_gates |
| 8 | Borders | constant edge > 3 % → trim | trim_borders |
| 9 | Blank/degenerate | luma std < 5 or top-2 values > 90 % | _blank_checks |
| 9b | Graphic/flat | > 60 % of 8×8 blocks with var < 0.5 | flat_block_fraction |
| 10 | Low quality | JPEG QF < 50 | pixel_gates |
| 11 | Visible watermark | LAION model score > 0.5 (required on Kaggle) | VisibleWatermarkModel |
| 12 | Invisible watermark | SDXL DWT mark recorded (not dropped) | InvisibleWatermark |
| 13 | Exact duplicate | pixel sha256 (pairs exempt from each other) | writer.add |
| 14 | Near duplicate | pHash Hamming ≤ 6 | writer.add, merge.global_dedup |
| 15 | Prompt overlap | train prompt ∈ T2/T3 prompts | nb0 planning |
| — | No valid crop | no 8-aligned 256 crop outside corner zone / mask overlap ≥ 30 % | place_crops |

## Dataset level (NB-6, merge.run_probes + jobs.nb6_merge)

| Gate | Blocking | Pass rule |
|---|---|---|
| D1 counts | yes | every stratum ≥ 95 % of quota |
| D2 generator spread | yes | no CF generator over cap; no T2 family in train |
| D3 compression history | yes | per block B/C: JPEG share Δ ≤ 5 pts, median QF Δ ≤ 3, 4:2:0 share Δ ≤ 10 pts (A report-only when dda_p < 1) |
| D3b compression pixel probe | no (warn > 0.65) | 5-fold LR on phase-8/4 luma + phase-2 chroma profiles |
| D4 scaling applied | yes | downscaled-share Δ ≤ 0.25 (warn > 0.10) |
| D4b sharpness/noise probe | no | diagnostic |
| D5 pixel statistics | no (warn) | ≤ 0.65; texture-selected ≤ random control + 3 pts |
| D6 watermarks | no | rates by label |
| D7 leakage | yes | 0 T3 gens, 0 T2 families, 0 prompt overlaps in train |
| D8 provenance | yes | reals only from approved sources; fakes mapped |
| D9 pairs intact | yes | both members, identical boxes |
| D10 human spot check | yes (manual) | contact sheets < 3 % bad → `publish_manifest(human_ok=True)` |
| D11 integrity | yes | all train files + 10 % eval re-hashed = out_sha; required columns non-null |
| D12 format report | no | QF / scale histograms per block and label |

Validation of the gates themselves: `tests/test_shortcuts.py` (probe 0.78–0.95 without matching →
~0.50 with matching; D3 fails/passes accordingly). Pixel probes are diagnostic because genuine
generator traces (latent-decoder 8-px grid, smoothness) also move them.
