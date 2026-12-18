# Runbook (Kaggle)

Secrets (every notebook): `GITHUB_TOKEN` (read-only Contents on this repo), `HF_TOKEN`,
`KAGGLE_USERNAME`, `KAGGLE_KEY`. Settings: Accelerator None, Internet On. Run with
*Save Version → Save & Run All (Commit)*. Build the notebooks pinned to one SHA before uploading:
`AIGI_COMMIT=$(git rev-parse HEAD) python notebooks/build_notebooks.py` (the committed notebooks
point at `main` and print a loud warning: never run a real pipeline from them). Every notebook of a
run must carry the same SHA. Set `AIGI_SESSION_T0` only for testing; by default each notebook's
deadline counts from when `aigi_ingest.jobs` is first imported (the setup cell), so a late re-run inside one session cannot overrun the 12 h limit.

| Step | Notebook | Attach | Produces | Est. time |
|---|---|---|---|---|
| 1 | NB-0 phase A | tiny-genimage, wikiart, coco-2017-dataset | aigi-plan-draft, family_table_DRAFT / _REVIEWED_partial | ~40 min |
| 2 | human | — | family_table_REVIEWED.csv → dataset `aigi-family-table` | 15–30 min |
| 3 | NB-0 phase B | + aigi-family-table (+ aigi-plan-draft to reuse indices) | aigi-plan-v1 | ~40 min |
| 4 | NB-1, NB-2, NB-3 (parallel) | aigi-plan-v1 (+ NB-3: tiny-genimage, wikiart) | aigi-src-openfake / -cf / -reals | 1.5–3 h |
| 5 | NB-4, NB-5 (parallel) | aigi-plan-v1 (+ NB-4: coco; NB-5: chameleon…) | aigi-src-pairs, aigi-eval-v1-{t2,t3-openfake,t3-bench,t3-local} | 1–3 h |
| 6 | NB-6 | plan + 4 src + all eval datasets | REPORT.md, contact sheets → set HUMAN_OK → aigi-manifest-v1 | ~2 h |

## Overnight chain (unattended, one account)

`python tools/kaggle_chain.py --user <kaggle user> --key-var KAGGLE_KEY` (needs `HF_TOKEN` and the
token variable in `.env`, a clean committed tree, and the local CLI: `pip install kaggle==2.2.5`).
It uploads two private datasets — `aigi-code` (wheel + stage notebooks pinned to HEAD) and
`aigi-creds` (Kaggle token + HF token; Kaggle unlinks notebook Secrets on API pushes, so secrets
cannot be attached) — and pushes `aigi-nb0-plan`. From then on Kaggle runs itself:

| Stage kernel | Pushed by | Pushes |
|---|---|---|
| `aigi-nb0-plan` (phase A → conservative auto-review → phase B) | launcher | nb1, nb2, nb3 |
| `aigi-nb1-openfake` | nb0 | nb4 |
| `aigi-nb2-cf` | nb0 | nb5 |
| `aigi-nb3-reals`, `aigi-nb4-pairs`, `aigi-nb5-eval` | nb0 / nb1 / nb2 | — |
| `aigi-nb6-merge` | whichever of nb1..nb5 finds all outputs ready (once) | — |

In the morning: open `https://www.kaggle.com/<user>/code`. Each stage writes `chain_state.json`
and its log. Check `family_table_REVIEWED.csv` in `aigi-plan-v1` (rows the auto-review **excluded**),
`REPORT.md` and the contact sheets in `aigi-manifest-v1` (D10). A stage that stops incomplete
re-pushes itself with its committed output as `<slug>-partial` (≤ 3 runs); after that the chain stops
and the stage's log says why. Re-running a single stage: push its notebook again from
`aigi-code` (or re-run the kernel in the UI). Delete `aigi-creds` when Part 1 is done.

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
| RuntimeError "batch … not finished after …s" | a source stalled > `batch_timeout_s` (30 min) | re-run: it resumes; if repeatable, check the source URL |
| RuntimeError "fetch failures … above 50%" | > 50 % fetch failures after 200 items (source down / token) | check token/URL, re-run (resumes) |
| D7 FAIL "missing_eval" | an eval set was not attached/downloaded | attach every `aigi-eval-v1-*` dataset and re-run NB-6 |
| "code differs from plan" warning | different COMMIT across notebooks | pin the same SHA everywhere |

## Parts 2–3 (GPU, after `aigi-manifest-v1` is published)

| # | Notebook | Accelerator | Attach | Output |
|---|---|---|---|---|
| 7 | `nb7_generate` | GPU T4 ×2 | `aigi-manifest-v1`, `aigi-plan-v1`, `aigi-src-openfake`, `aigi-src-reals` | `aigi-gen-v1` (published only if no blocking gate failed) |
| 8 | `nb8_train` | GPU T4 ×2 | `aigi-manifest-v1`, `aigi-gen-v1`, all `aigi-src-*`; from session 2 its own previous output | `aigi-train-<NAME>` in /kaggle/working |
| 9 | `nb9_evaluate` | GPU T4 ×2 | `aigi-manifest-v1`, all `aigi-eval-v1-*` and `aigi-src-*`, NB-8 output(s) | `aigi-eval-report` |

- Secrets as in Part 1; `HF_TOKEN` must belong to an account that accepted the DINOv3 licence.
- NB-8 first session: pre-flight writes `preflight.json` (fp32 level, micro-batch, img/s, sessions
  needed). Continue in later sessions by attaching the previous version's output; set `NAME` the same.
- Stop a run early: create `/kaggle/working/aigi-train-<NAME>/STOP` (it stops at the next flag sync
  with a checkpoint).
- NB-9: scores R-cal + T2 for every attached model and their ensemble and selects ONE on T2
  (printed as "Selected on T2"). For the uncapped final report, build with
  `AIGI_NB9_REPORT_T3=1`; the generated notebook evaluates every available sample and scores T3
  for the selected candidate only. The look is counted before T3 is scored (a crash still counts),
  and a fourth look is refused.
