"""Central configuration. Every threshold used by the ingest pipeline lives here, so a
change is one edit and is recorded (with the git hash) in every manifest row."""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GateCfg:
    min_side: int = 256            # gate 7
    max_aspect: float = 3.0        # gate 7
    border_frac: float = 0.03      # gate 8: trim a constant border thicker than this share of a side
    border_tol: int = 6            # gate 8: max-min per row/col (0-255) still counted as "constant"
    grid_align: int = 16           # top/left trims (borders, EXIF realignment) are rounded UP to this
                                   # (the 4:2:0 JPEG MCU): a real's source JPEG grid then stays at phase 0
                                   # of the 8-aligned crops, exactly like a JPEG-matched fake's
    drop_lossy_nonjpeg: bool = True  # lossy WebP/AVIF/HEIC/GIF: no JPEG history to match, codec traces
                                     # of their own -> dropped from training kinds (label-blind)
    blank_std: float = 5.0         # gate 9
    top2_frac: float = 0.90        # gate 9
    flat_block_frac: float = 0.60  # gate 9b: share of near-constant 8x8 blocks above this = graphic/text/screenshot
    flat_block_var: float = 0.5    # only truly constant blocks (no sensor or render noise)
    min_qf: int = 50               # gate 10 (any class)
    gray_chroma: float = 2.0       # gate 6: mean (max-min over RGB) below this = grayscale
    alpha_frac: float = 0.01       # gate 5
    max_pixels: int = 120_000_000  # decompression-bomb guard
    phash_ham: int = 6             # gate 14
    watermark_thr: float = 0.5     # gate 11
    use_watermark_model: bool = True
    use_invisible_wm: bool = True
    watermark_weights: str = ""    # local path written by NB-0 (workers never download)
    watermark_index: int = 0       # class index of "watermark", fixed by NB-0's self-test


@dataclass
class CropCfg:
    size: int = 256
    align: int = 8
    best_of: int = 3
    avoid_corner: float = 0.12
    two_crop_short: int = 1024     # 2 crops when the short side after scaling is above this
    min_mask_overlap: float = 0.30
    control_frac: float = 0.02     # extra random-placement crops for probe D5 (never trained on)
    max_tries: int = 64
    window: int = 512              # windows kept for Part-2 generation (A/C reals)
    window_multiple: int = 16


@dataclass
class ScaleCfg:
    p_scale: float = 0.5           # probability of drawing a downscale target (label-independent)
    t_min: int = 288               # target short side, log-uniform in [t_min, t_max]
    t_max: int = 768


@dataclass
class JpegCfg:
    dda_p: float = 0.5             # Block A paired-QF probability (DDA ablation)
    webp_method: int = 1           # lossless WebP speed/size trade-off for stored crops
    match_lossy_fakes: bool = True # JPEG fakes: re-encode only when the sampled QF is lower
    merge_match_history: bool = True   # NB-6: trim so both classes of a block have the same JPEG history
    history_qf_edges: list = field(default_factory=lambda: [74, 75, 83, 92])  # upper QF edge per bin (+ >last)


@dataclass
class RunCfg:
    notebook: str = "nb"
    out_dir: str = "/kaggle/working/out"
    scratch_dir: str = ""          # resolved at runtime (largest free temp dir)
    workers: int = 0               # 0 = cpu_count - 1
    shard_bytes: int = 1_000_000_000
    max_hours: float = 11.0        # graceful stop before Kaggle's 12 h limit
    overproduce: float = 1.10      # accepted-crop cap per stratum = quota * overproduce
    prefetch_batches: int = 4
    inflight_per_worker: int = 24
    seed: int = 20261204
    max_error_rate: float = 0.2       # breaker: processing errors (bugs) / items seen
    max_fetch_error_rate: float = 0.5 # breaker: fetch failures / items seen (dead URL, revoked token, 403s)
    min_items_for_breaker: int = 200
    batch_timeout_s: float = 1800.0   # oldest in-flight batch not done after this: a worker hung -> stop
    scratch_gb_pairs: float = 20.0    # NB-4: DDA split-zip spool + B-Free members (0 in the fixture world)
    scratch_gb_eval: float = 30.0     # NB-5: largest eval group before it is published (0 in the fixture world)
    chain_source_wait_h: float = 9.0  # overnight chain: NB-0 waits this long per session for an unreachable source
    chain_poll_s: float = 1800.0      # ... probing it every 30 min (then re-pushes itself, <= chain.MAX_ATTEMPTS)
                                      # (the run resumes from the last committed shard)


@dataclass
class Config:
    gate: GateCfg = field(default_factory=GateCfg)
    crop: CropCfg = field(default_factory=CropCfg)
    scale: ScaleCfg = field(default_factory=ScaleCfg)
    jpeg: JpegCfg = field(default_factory=JpegCfg)
    run: RunCfg = field(default_factory=RunCfg)
    # (qf | None, subsampling | None, weight) per block, from the NB-0 real-format survey
    real_format_dist: dict[str, list[list[Any]]] = field(default_factory=dict)
    code_version: str = ""

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        c = cls()
        for k, sub in (("gate", GateCfg), ("crop", CropCfg), ("scale", ScaleCfg), ("jpeg", JpegCfg), ("run", RunCfg)):
            if k in d:
                setattr(c, k, sub(**d[k]))
        c.real_format_dist = d.get("real_format_dist", {})
        c.code_version = d.get("code_version", "")
        return c


def code_version() -> str:
    """AIGI_CODE_VERSION (the pinned commit set by the notebook's install cell), else the git
    hash of a source checkout, else the package version string."""
    if os.environ.get("AIGI_CODE_VERSION"):
        return os.environ["AIGI_CODE_VERSION"]
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        h = subprocess.check_output(["git", "-C", here, "rev-parse", "--short=12", "HEAD"],
                                    stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.call(["git", "-C", here, "diff", "--quiet"], stderr=subprocess.DEVNULL)
        return h + ("-dirty" if dirty else "")
    except Exception:
        from . import __version__
        return f"pkg-{__version__}"
