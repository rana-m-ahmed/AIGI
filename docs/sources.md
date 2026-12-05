# Sources

All quotas are targets after gates (spec.SPEC); planners over-sample by `overproduce / pass_rate`.

| Source | Where | Access method (code) | Block / role | Target | Rules |
|---|---|---|---|---|---|
| OpenFake `core/train` fakes | HF `ComplexDataLab/OpenFake` (608 files, 3.3 TB) | index 15 % of files (`planning.index_files`), row-group-first plan, `sources.parquet_batches` | B train | 12K | exact `model` IDs; T2 families + T3 gens excluded; prompt-key exclusion |
| OpenFake `supplement/civitai/**` fakes | same repo | same | B train | 3K | art/illustration fakes; own schema (`model`, `base_model`, `model_version_name`); a model whose name or alt name matches a T3 generator (normalised, `planning.t3_match`) becomes T3; a partial overlap is flagged for review |
| OpenFake reals | same | same; split by `split_by_hash` | B 15K, A-win 7K, R 1K, T2 4K | — | `model == "laion"` only; Pexels (2023, 20–27 MP) excluded |
| OpenFake `core/test`, `reddit/test` | same | same, kind `original` | T3 | 1.5K/gen, 3K real, 6K reddit | T3 gens = test fakes − all train models |
| Community Forensics-Small | HF `OwensLab/CommunityForensics-Small` (186 files ≈ whole-file row groups) | index all; stream 32-row batches | B fake 25K, B real 5K, R (VISION) 2K | — | cols `image_data, model_name, label` (int64, 1 = fake; cross-checked with `architecture == "Real"` when that column is filled), `architecture, nsfw_flag`; reals name their dataset in `model_name` (COCO/FFHQ/VISION/LandscapesHQ…; `real_source` is "N/A"); family from architecture when the name matches no rule; cap 20/gen, 1500/reviewed base model; FFHQ ≤ 20 % |
| Open Images V7 train | `open-images-dataset.s3.amazonaws.com/train/{id}.jpg`; IDs from the boxable `train-images-boxable-with-rotation.csv` (streamed with a CSV parser: quoted titles hold commas; last line has no newline; hash-sampled, `id_hash_frac` 0.06); a benchmark image that 404s is skipped | `sources.http_batches` (16 threads) | B 20K, A-win 8K, C-win 2.5K, R-social 1K | — | rotated rows excluded (empty/NaN rotation = unrotated); images ≤1024 px |
| WikiArt | Kaggle mirror (slug `wikiart`) | `sources.file_batches` | B 5K, R 1K | — | human art only |
| GenImage-tiny | Kaggle `tiny-genimage` | file_batches | B fake 5K | — | generator from folder aliases (`imagenet_ai_0424_sdv5` → stable_diffusion_v_1_5, any depth); keep SD1.4/1.5, Wukong, ADM, GLIDE, VQDM; drop Midjourney, BigGAN; ImageNet reals unused |
| DDA Training Set | HF `Junwei-Xi/DDA-Training-Set` 11-part split zip ≈113 GB | `split_zip_pair_batches` (stream once, `stream_unzip`, spool first member) | A pairs 25K | — | layout `real/` + `sd2.0/` (editor junk such as `.vscode/` skipped, image extensions only); select by stem hash; real/fake by regex; paired QF from COCO original (`coco-2017-dataset`); `already_aligned` from NB-0 blockiness peek |
| B-Free (**disabled 2026-12-06**, D-40) | `grip.unina.it/download/prog/B-Free/training_data/` 7 zips ≈141 GB | `remote_zip_pair_batches` (HTTP range, central directory only) + masks zip | C pairs 12.5K | — | pair by stem; half origBG (mask overlap ≥ 30 %), one pair per real; a `mask/` entry wins over a `bbox/` one |
| EvalGEN | HF `Junwei-Xi/EvalGEN/EvalGEN.zip` | remote zip | T2 | ≤ max_per_set | fakes only (JPEG q96) → paired with T2 reals re-encoded q96; Flux = `seen_family`; `.ipynb_checkpoints` and hidden files skipped |
| AIGI-Now | HF `Gaffeyzz/AIGI-Now/AIGI-Now.tar.gz` (not gated) | streamed tar (`_tar_eval_batches`) | T2 | ≤ max_per_set | layout `AIGI-Now/<generator>/<subset>/{0_real,1_fake}/`: generator = first non-label folder; label and cap regexes in `SPEC.eval.aigi_now`; per-(label, gen) cap 3000 |
| AIGIBench | HF `HorizonTEL/AIGIBench/test/{SocialRF,CommunityAI}.zip` | remote zip | T3 | ≤ max_per_set | label regex 0_real/1_fake (in SPEC); zero-match raises with example names. **Open:** CommunityAI reals are `.jpg`, fakes `.png` → a format confound in that subset (report it separately) |
| Local sets | attached Kaggle datasets `chameleon`, `wildrf`, `synthwildx`, `so-fake-ood` | file_batches | T3 | ≤ max_per_set | regex rules in SPEC.eval.local_sets |

Verified against the published files (v2.3, 2026-12): CF column layout and real naming, DDA folder
names, Open Images boxable CSV, AIGI-Now generator folder layout, EvalGEN checkpoint junk, Civitai
supplement schema. Still unverified until NB-0 runs on Kaggle: real row-group sizes, B-Free mask
format, AIGI-Now real folder name (`0_real` assumed), watermark-weight download. NB-0 prints/warns on each.

Licences: OpenFake CC BY-NC 4.0; Community Forensics & AIGIBench CC BY-NC-SA 4.0; Chameleon
academic only; DINOv3 custom. Keep all Kaggle datasets private.
