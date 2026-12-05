# Sources

All quotas are targets after gates (spec.SPEC); planners over-sample by `overproduce / pass_rate`.

| Source | Where | Access method (code) | Block / role | Target | Rules |
|---|---|---|---|---|---|
| OpenFake `core/train` fakes | HF `ComplexDataLab/OpenFake` (608 files, 3.3 TB) | index 15 % of files (`planning.index_files`), row-group-first plan, `sources.parquet_batches` | B train | 12K | exact `model` IDs; T2 families + T3 gens excluded; prompt-key exclusion |
| OpenFake `supplement/civitai/**` fakes | same repo | same | B train | 3K | art/illustration fakes |
| OpenFake reals | same | same; split by `split_by_hash` | B 15K, A-win 7K, R 1K, T2 4K | — | `model == "laion"` only; Pexels (2023, 20–27 MP) excluded |
| OpenFake `core/test`, `reddit/test` | same | same, kind `original` | T3 | 1.5K/gen, 3K real, 6K reddit | T3 gens = test fakes − all train models |
| Community Forensics-Small | HF `OwensLab/CommunityForensics-Small` (186 files ≈ whole-file row groups) | index all; stream 32-row batches | B fake 25K, B real 5K, R (VISION) 2K | — | cols `image_data, model_name, label "1" = fake (dataset card; cross-checked with architecture == real), architecture, nsfw_flag`; family from architecture when the name matches no rule; cap 20/gen, 1500/reviewed base model; FFHQ ≤ 20 % |
| Open Images V7 train | `open-images-dataset.s3.amazonaws.com/train/{id}.jpg`; IDs from `image_ids_and_rotation.csv` (streamed, hash-sampled) | `sources.http_batches` (16 threads) | B 20K, A-win 8K, C-win 2.5K, R-social 1K | — | rotated rows excluded; images ≤1024 px |
| WikiArt | Kaggle mirror (slug `wikiart`) | `sources.file_batches` | B 5K, R 1K | — | human art only |
| GenImage-tiny | Kaggle `tiny-genimage` | file_batches | B fake 5K | — | generator from folder aliases (`imagenet_ai_0424_sdv5` → stable_diffusion_v_1_5, any depth); keep SD1.4/1.5, Wukong, ADM, GLIDE, VQDM; drop Midjourney, BigGAN; ImageNet reals unused |
| DDA Training Set | HF `Junwei-Xi/DDA-Training-Set` 11-part split zip ≈113 GB | `split_zip_pair_batches` (stream once, `stream_unzip`, spool first member) | A pairs 25K | — | select by stem hash; real/fake by regex; paired QF from COCO original (`coco-2017-dataset`); `already_aligned` from NB-0 blockiness peek |
| B-Free | `grip.unina.it/download/prog/B-Free/training_data/` 7 zips ≈141 GB | `remote_zip_pair_batches` (HTTP range, central directory only) + masks zip | C pairs 12.5K | — | pair by stem; half origBG (mask overlap ≥ 30 %), one pair per real |
| EvalGEN | HF `Junwei-Xi/EvalGEN/EvalGEN.zip` | remote zip | T2 | ≤ max_per_set | fakes only (JPEG q96) → paired with T2 reals re-encoded q96; Flux = `seen_family` |
| AIGI-Now | HF `Gaffeyzz/AIGI-Now/AIGI-Now.tar.gz` (gated) | streamed tar (`_tar_eval_batches`) | T2 | ≤ max_per_set | per-(label, gen) cap 3000 |
| AIGIBench | HF `HorizonTEL/AIGIBench/test/{SocialRF,CommunityAI}.zip` | remote zip | T3 | ≤ max_per_set | label regex 0_real/1_fake; zero-match raises with example names |
| Local sets | attached Kaggle datasets `chameleon`, `wildrf`, `synthwildx`, `so-fake-ood` | file_batches | T3 | ≤ max_per_set | regex rules in SPEC.eval.local_sets |

Unverified until NB-0 runs on Kaggle: real row-group sizes, DDA/B-Free member naming, B-Free
mask format, AIGIBench/AIGI-Now folder layout, watermark-weight download. NB-0 prints/warns on each.

Licences: OpenFake CC BY-NC 4.0; Community Forensics & AIGIBench CC BY-NC-SA 4.0; Chameleon
academic only; DINOv3 custom. Keep all Kaggle datasets private.
