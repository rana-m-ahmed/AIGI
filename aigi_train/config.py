"""Every threshold and hyper-parameter of Parts 2-3 lives here (AGENTS rule 6 for this package).

A run is fully described by one `TrainConfig` serialised to JSON next to its checkpoints; the
notebooks only override fields. Unknown keys in an override are an error (typos must not pass)."""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import asdict, dataclass, field


@dataclass
class ModelCfg:
    backbone: str = "vit_large_patch16_dinov3.lvd1689m"   # timm name; "pretrained=False" in tests
    pretrained: bool = True
    img_size: int = 256                  # = aigi_ingest CropCfg.size: crops are never resized
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_targets: tuple = ("qkv", "proj")  # sub-module names inside each block's attn / mlp
    lora_mlp: bool = False               # also adapt mlp.fc1 / fc2
    lora_last_n: int = 0                 # 0 = every block, else only the last n
    head_layers: tuple = (-1, -7, -13)   # blocks fed to the head (negative = from end). Mid-depth
                                         # tokens keep more low-level generation traces than the last
                                         # block; ViT-L: blocks 11, 17, 23. LoRA is only placed up to
                                         # the deepest one (deeper blocks never run).
    head_dim: int = 256
    head_heads: int = 4
    head_dropout: float = 0.1
    grad_checkpointing: bool = True
    fp32_level: int = -1                 # -1 = decided by the fp16 audit (NB-8), else 0..3
    fp32_extra: tuple = ()               # blocks whose MLP also runs in fp32 at levels 0-2 (audit result)


@dataclass
class DataCfg:
    seed: int = 1234
    blocks: tuple = ("A", "B", "C")
    # share of the IMAGES seen per block (D-42). C holds only ~2.7K windows: more would repeat each > 30x
    block_weights: dict = field(default_factory=lambda: {"A": 0.35, "B": 0.55, "C": 0.10})
    family_temperature: float = 0.5      # within a block and class: p(family) ~ n_family ** T (1 = proportional)
    class_balance: bool = True           # single crops of a block: half the weight real, half fake
    val_frac: float = 0.01               # share of training GROUPS held out for validation (never trained on)
    val_max: int = 4000                  # validation crops scored per check
    workers: int = 2                     # DataLoader workers per rank (Kaggle T4x2 has 4 vCPUs)
    prefetch: int = 4
    # label-independent augmentation, drawn once per GROUP (pair members get identical ops)
    p_flip: float = 0.5
    p_jpeg: float = 0.3
    jpeg_q: tuple = (65, 100)
    p_jpeg444: float = 0.3               # share of augmentation JPEGs written 4:4:4 (else 4:2:0)
    p_webp: float = 0.05
    webp_q: tuple = (70, 100)
    p_resize: float = 0.2                # down-then-up resample (social media chain)
    resize_f: tuple = (0.5, 0.95)
    p_blur: float = 0.1
    blur_sigma: tuple = (0.2, 1.2)
    p_noise: float = 0.05
    noise_sigma: tuple = (1.0, 4.0)      # in 0..255 units
    p_shift: float = 0.25                # grid-phase shift: stored crops are 8-aligned, so the source
    shift_max: int = 15                  # JPEG grid always sits on the 16-px patch grid; in-the-wild
                                         # crops do not. Reflect-padded shift of 0..shift_max px (x, y)


@dataclass
class OptimCfg:
    total_images: int = 1_600_000        # images seen (both ranks together)
    global_batch: int = 128
    micro_batch: int = 32                # per rank; lowered by the batch probe / OOM ceiling
    lr: float = 5e-4                     # LoRA + head
    lr_head_mult: float = 2.0
    weight_decay: float = 0.05
    warmup_frac: float = 0.03
    min_lr_frac: float = 0.02
    betas: tuple = (0.9, 0.999)
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    ema_decay: float = 0.999
    pair_rank_weight: float = 0.1        # margin loss: logit(fake) > logit(real) + margin, same pair
    pair_rank_margin: float = 1.0
    scaler_init: float = 2.0 ** 14
    scaler_growth_interval: int = 500
    scaler_floor: float = 2.0 ** 4       # never let the loss scale collapse below this (fp16 grads underflow)
    ema_warmup: int = 10                 # EMA decay = min(ema_decay, (1 + step) / (ema_warmup + step))


@dataclass
class RunCfg:
    max_hours: float = 11.0              # watchdog: stop cleanly before Kaggle's 12 h limit
    ckpt_every_min: float = 30.0
    flags_every: int = 50                # steps between global all_reduce(MAX) of health flags
    log_every: int = 25
    hang_timeout_min: float = 15.0       # no progress for this long -> exit -> torchrun restart
    nccl_timeout_min: float = 10.0
    nonfinite_burst_frac: float = 0.2    # skipped (overflowed) steps / flags_every: logged as a warning only
    eval_every_images: int = 200_000     # held-out validation (all ranks, EMA weights) every N images
    nonfinite_loss_burst_frac: float = 0.1   # non-finite LOSSES / flags_every above which fp32 escalates
    session_hours: float = 11.5          # Kaggle session budget seen by nb8_train (12 h hard limit)
    session_reserve_hours: float = 0.4   # kept free at the end for the final checkpoint + saving the version
    expect_gpus: int = 2                 # NB-8 refuses to start on fewer (Kaggle 'GPU T4 x2'); 0 = any
    launch_attempts: int = 4             # fresh torchrun relaunches after OOM / hang / crash
    min_micro_batch: int = 2             # a pair must always fit in a micro-batch
    audit_margin: float = 0.5            # fp16 activation audit: max |act| must stay below margin * 65504
    probe_headroom: float = 0.82         # batch probe: use at most this share of GPU memory
    budget_efficiency: float = 0.85      # throughput -> images per session (data loading, checkpoints)


@dataclass
class GenCfg:
    vaes: tuple = ("stabilityai/sd-vae-ft-mse", "madebyollin/sdxl-vae-fp16-fix")
    vae_weights: tuple = (0.5, 0.5)
    batch: int = 4                       # windows per GPU call (512 px, fp32; VAE slicing inside)
    local_area: tuple = (0.05, 0.35)     # C windows: edited-box area as a fraction of the window
    feather: int = 6                     # px of soft edge around the pasted region
    max_windows: int = 0                 # 0 = all gen-input windows


@dataclass
class EvalCfg:
    crops: int = 5                       # native-resolution 256 px crops per image (TTA)
    agg: str = "mean"                    # mean | max over crop logits
    eps: tuple = (0.05, 0.01)            # target false-positive rates
    select_eps: float = 0.05             # model selection (T2 only): Mondrian TPR at this eps, tie -> T2 AUC
    mondrian_min_n: int = 60             # per-condition calibration size; smaller groups pool
    # re-saved copies of the R-cal REALS ('png' or 'jpegQ:420|444'), for conditions the genuine R-cal
    # reals do not fill (they are mostly JPEG 70-85). Approximate: a copy has been compressed before.
    cal_variants: tuple = ("jpeg90:420", "jpeg96:420", "jpeg96:444", "png")
    select_matched_weight: float = 0.5   # selection = (1-w) * all of T2 + w * condition-matched T2
    select_matched_min: int = 100        # fewer matched images per class: select on all of T2 only
    bootstrap: int = 1000
    qf_bands: tuple = (0, 70, 85, 95, 101)        # JPEG QF band edges ([lo, hi)); lossless = own band
    res_bands: tuple = (0, 512, 1024, 2048, 10 ** 6)  # short-side edges


@dataclass
class AuditCfg:
    """NB-7b final data audit. Exclusion is from pixels only (never the label)."""
    static_chroma: float = 0.6           # static: colour-channel residual correlation below this ...
    static_lowfreq: float = 0.3          # ... AND 8x8 block means hold less than this share of variance
    flat_std: float = 1.0                # luma std below this = flat
    probe_units: int = 3000              # units per block for the linear probes
    probe_warn: float = 0.65             # augmented-crop probe accuracy above this is a warning
    min_calibrated: float = 0.8          # share of test images with own-condition R-cal calibration
    meta_warn: float = 0.75              # metadata-only balanced accuracy above this is a warning
    workers: int = 4


@dataclass
class TrainConfig:
    name: str = "dinov3l-lora"
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    run: RunCfg = field(default_factory=RunCfg)
    gen: GenCfg = field(default_factory=GenCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    audit: AuditCfg = field(default_factory=AuditCfg)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True)

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write(self.to_json())
        os.replace(tmp, path)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        return apply_overrides(cls(), d)

    @classmethod
    def load(cls, path: str) -> "TrainConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))


def _coerce(default, value):
    if isinstance(default, tuple) and isinstance(value, list):
        return tuple(value)
    return value


def apply_overrides(cfg, over: dict):
    """Nested override; unknown keys raise KeyError."""
    for k, v in over.items():
        if not hasattr(cfg, k):
            raise KeyError(f"unknown config key {type(cfg).__name__}.{k}")
        cur = getattr(cfg, k)
        if dataclasses.is_dataclass(cur) and isinstance(v, dict):
            apply_overrides(cur, v)
        else:
            setattr(cfg, k, _coerce(cur, v))
    return cfg
