# Runbook (Kaggle)

Secrets (every notebook): `GITHUB_TOKEN` (read-only Contents on this repo), `HF_TOKEN`,
`KAGGLE_USERNAME`, `KAGGLE_KEY`. Settings: Accelerator None, Internet On. Run with
*Save Version → Save & Run All (Commit)*. First cell: set `REPO`, pin `COMMIT` to a SHA.

| Step | Notebook | Attach | Produces | Est. time |
|---|---|---|---|---|
| 1 | NB-0 phase A | tiny-genimage, wikiart, coco-2017-dataset | aigi-plan-draft, family_table_DRAFT / _REVIEWED_partial | ~40 min |
| 2 | human | — | family_table_REVIEWED.csv → dataset `aigi-family-table` | 15–30 min |
| 3 | NB-0 phase B | + aigi-family-table (+ aigi-plan-draft to reuse indices) | aigi-plan-v1 | ~40 min |
| 4 | NB-1, NB-2, NB-3 (parallel) | aigi-plan-v1 (+ NB-3: tiny-genimage, wikiart) | aigi-src-openfake / -cf / -reals | 1.5–3 h |
| 5 | NB-4, NB-5 (parallel) | aigi-plan-v1 (+ NB-4: coco; NB-5: chameleon…) | aigi-src-pairs, aigi-eval-v1-{t2,t3-openfake,t3-bench,t3-local} | 1–3 h |
| 6 | NB-6 | plan + 4 src + all eval datasets | REPORT.md, contact sheets → set HUMAN_OK → aigi-manifest-v1 | ~2 h |

## Recovery

| Symptom | Cause | Action |
|---|---|---|
| `complete: False` | 11 h watchdog / crash | attach this notebook's previous output, re-run (resumes same plan_id only) |
| NB-0 "STOP: review…" | phase A finished | do step 2 |
| NB-0 refuses: unreviewed rows | rows with reviewed≠True | fix those rows |
| NB-0 watermark error | weights not downloadable | attach a dataset with `watermark_model_v1.pt` (LAION-5B-WatermarkDetection `models/`) |
| "label rules matched nothing" | eval archive layout differs | adjust `SPEC["eval"]` regexes via overrides |
| DDA/B-Free WARNING in NB-0 | naming rules mismatch | fix `SPEC["dda"]` / `SPEC["bfree"]` regexes |
| D1 FAIL | source short of quota | raise candidates (`overproduce`, index frac) or lower quota; re-run that source + NB-6 |
| D3/D4 FAIL | format/scale mismatch | inspect REPORT block details; check real-format survey in plan.json |
| D7 FAIL | leakage | fix family table roles; re-run NB-0 phase B and affected sources |
| install fails | token/commit | tick GITHUB_TOKEN for the notebook; verify COMMIT exists |
| "code differs from plan" warning | different COMMIT across notebooks | pin the same SHA everywhere |
