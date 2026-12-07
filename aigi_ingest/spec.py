"""Source specification: every repo, column name, quota and rule the notebooks use.
Notebooks may override any key before calling a job. Quotas are TARGETS after all gates;
candidates are derived from them using NB-0's measured pass rates."""
from __future__ import annotations

import copy

SPEC: dict = {
    "plan_dataset": "aigi-plan-v1",
    "pass_rate_default": 0.85,
    "pass_rate_assumed": 0.9,              # sources NB-0 does not benchmark (GenImage, DDA, B-Free)
    # D1 targets lowered to what the frozen plan could supply (read at NB-6 time, logged in the D1 gate).
    # B-fake-civitai: 11 trainable models x cap 200 after the conservative auto-review (2026-12-06): 843 delivered.
    "d1_quota_overrides": {"B-fake-civitai": 800, "B-real-cf": 4300},
    "bench_max_rg": 8,                     # NB-0 survey: row groups read per source (cost vs diversity)
    "bench_n": {"openfake-real": 120, "openfake-fake": 60, "cf-real": 80, "cf-fake": 60,
                "openimages": 80, "wikiart": 60, "bfree-real": 60},   # NB-0 survey/benchmark sizes
    "allow_no_watermark_model": False,     # True only if you accept stock watermarks on reals
    "overproduce": 1.10,
    "openfake": {
        "repo": "ComplexDataLab/OpenFake",
        "train_glob": "core/train-*.parquet",
        "test_glob": "core/test-*.parquet",
        "civitai_glob": "supplement/civitai/**/*.parquet",
        "reddit_glob": "reddit/test-*.parquet",
        "train_index_frac": 0.15,
        "civitai_index_frac": 0.30,
        "civitai_gen_cols": ["model", "base_model"],   # supplement schema differs from core: first present wins
        "cap_gen_min": 30,                     # B-fake per-generator cap floor (cap = max(this, 2 * need / n_gen))
        "civitai_cap_gen": 200,                # Civitai per-model cap
        "cols": {"img": "image", "gen": "model", "label": "label", "sha": "image_sha256",
                 "prompt": "prompt", "date": "release_date"},
        "real_label": "real",
        "real_models_allowed": ["laion"],      # Pexels reals are 2023 and 20-27 MP: excluded
        "real_date_max": "2022-06-01",
        "quota": {"B-fake": 12000, "civitai-fake": 3000, "B-real": 15000, "A-win": 7000,
                  "R-real": 1000, "T2-real": 4000, "T2-fake-per-family": 2500,
                  "T3-fake-per-gen": 1500, "T3-real": 3000, "T3-reddit": 6000},
    },
    "cf": {
        "repo": "OwensLab/CommunityForensics-Small",
        "glob": "data/*.parquet",
        "fake_label": "1",                 # dataset card: "Fake/Real label. (1: Fake, 0: Real)"
        "cols": {"img": "image_data", "gen": "model_name", "label": "label", "arch": "architecture",
                 "subset": "subset", "real_src": "real_source", "nsfw": "nsfw_flag", "fmt": "format"},
        "cap_gen": 20, "cap_base": 1500,
        "ffhq_max_share": 0.20,
        "vision_rcal_regex": "vision",
        "quota": {"B-fake": 25000, "B-real": 5000, "R-real": 2000},
    },
    "openimages": {
        "quota": {"B-real": 20000, "A-win": 8000, "C-win": 2500, "R-social": 1000},
        "id_hash_frac": 0.06,             # share of the (boxable) train ID list sampled (deterministic);
                                          # 1.74M x 0.06 ~ 105K before rotation drops vs ~41K needed
    },
    "wikiart": {"slug": "wikiart", "quota": {"B-real": 5000, "R-real": 1000},
                "glob": "**/*.jpg"},
    "genimage": {"slug": "tiny-genimage", "quota": {"B-fake": 5000},
                 "keep_generators": ["stable_diffusion_v_1_4", "stable_diffusion_v_1_5", "wukong",
                                     "adm", "glide", "vqdm"],
                 "fake_dir_regex": r"(?:^|/)(ai|fake|1_fake)(?:/|$)",
                 # folder-name patterns -> canonical generator (Kaggle mirrors keep the original
                 # GenImage names, e.g. imagenet_ai_0424_sdv5, imagenet_glide)
                 "aliases": {"stable_diffusion_v_1_4": r"sdv4|stable_diffusion_v_?1_?4|sd_?v?1\.?4",
                             "stable_diffusion_v_1_5": r"sdv5|stable_diffusion_v_?1_?5|sd_?v?1\.?5",
                             "wukong": r"wukong", "adm": r"(?:^|_)adm$|^adm", "glide": r"glide",
                             "vqdm": r"vqdm", "midjourney": r"midjourney", "biggan": r"biggan"}},
    "coco": {"slug": "coco-2017-dataset", "train_glob": "**/train2017/*.jpg"},
    "dda": {"repo": "Junwei-Xi/DDA-Training-Set",
            "parts": [f"DDA-Training-Set_split.z{i:02d}" for i in range(1, 11)] + ["DDA-Training-Set_split.zip"],
            "total_pairs_hint": 118000,
            "real_regex": r"(?:^|/)(real|0_real|coco)(?:/|$)",
            "fake_regex": r"(?:^|/)(fake|1_fake|recon|rec|sd2\.0)(?:/|$)",   # release: real/ + sd2.0/ (verified)
            "quota": {"A-pair": 25000}},
    # DISABLED 2026-12-06: grip.unina.it unreachable for 12+ h (timeouts from Kaggle and locally).
    # Block C then = NB-7 local edits on Open Images C-windows only. Re-enable: enabled=True (quota kept).
    "bfree": {"enabled": False, "real_zip_regex": r"real", "origbg_regex": r"orig_?bg",
              "mask_zip_regex": r"mask", "skip_zip_regex": r"^$",
              "quota": {"C-pair": 12500}, "origbg_share": 0.5},
    "eval": {
        "evalgen": {"repo": "Junwei-Xi/EvalGEN", "file": "EvalGEN.zip", "seen_family_regex": "flux",
                    "real_q": 96},
        "aigi_now": {"repo": "Gaffeyzz/AIGI-Now", "file": "AIGI-Now.tar.gz",
                     "real_regex": r"(?:^|/)(real|0_real)(?:/|$)", "fake_regex": r"(?:^|/)(fake|1_fake|ai)(?:/|$)",
                     "per_gen_cap": 3000},
        "aigibench": {"repo": "HorizonTEL/AIGIBench", "files": ["test/SocialRF.zip", "test/CommunityAI.zip"],
                      "real_regex": r"(?:^|/)(0_real|real)(?:/|$)", "fake_regex": r"(?:^|/)(1_fake|fake)(?:/|$)"},
        "local_sets": {   # Kaggle datasets you attach (slug -> label rules)
            "chameleon": {"real_regex": r"(?:^|/)(0_real|real)(?:/|$)", "fake_regex": r"(?:^|/)(1_fake|fake|ai)(?:/|$)"},
            "wildrf": {"real_regex": r"(?:^|/)(0_real|real)(?:/|$)", "fake_regex": r"(?:^|/)(1_fake|fake)(?:/|$)"},
            "synthwildx": {"real_regex": r"(?:^|/)(real)(?:/|$)", "fake_regex": r"(?:^|/)(fake|dalle|midjourney|firefly)(?:/|$)"},
            "so-fake-ood": {"real_regex": r"(?:^|/)(real)(?:/|$)", "fake_regex": r"(?:^|/)(fake)(?:/|$)"},
        },
        "max_per_set": 20000,
    },
}


def spec(overrides: dict | None = None) -> dict:
    s = copy.deepcopy(SPEC)

    def merge(a: dict, b: dict) -> None:
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                merge(a[k], v)
            else:
                a[k] = v
    if overrides:
        merge(s, overrides)
    return s
