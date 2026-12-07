"""Runtime environment: Kaggle vs local fixture mode, secrets, endpoints, disks, publishing.

On Kaggle every endpoint is the real one. With AIGI_FIXTURES=<dir> set, the same code runs
against a local fixture tree and a local HTTP range server (used by the end-to-end tests)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field

KAGGLE_INPUT = "/kaggle/input"
KAGGLE_WORKING = "/kaggle/working"


def on_kaggle() -> bool:
    return os.path.isdir(KAGGLE_INPUT) and "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def secret(name: str, required: bool = True) -> str | None:
    v = os.environ.get(name)
    if v:
        return v
    if on_kaggle():
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore
            v = UserSecretsClient().get_secret(name)
            if v:
                os.environ[name] = v
                return v
        except Exception:
            pass
    if required:
        raise RuntimeError(f"secret {name} missing: add it in Kaggle > Add-ons > Secrets and "
                           "tick it for this notebook")
    return None


def kaggle_run(args: list[str], *, timeout: float | None = 3600) -> subprocess.CompletedProcess:
    """Run the Kaggle CLI. AIGI_KAGGLE_CLI_PATH (set by the notebook setup) points at an isolated
    `pip --target` install of a recent CLI, used via `python -m kaggle.cli` with PYTHONPATH set for
    that one subprocess only, so the kernel's own packages (protobuf, ...) are never shadowed.
    Auth: KAGGLE_API_TOKEN (new-style token) or KAGGLE_USERNAME + KAGGLE_KEY."""
    import sys
    env = dict(os.environ)
    tgt = os.environ.get("AIGI_KAGGLE_CLI_PATH")
    if tgt:
        env["PYTHONPATH"] = tgt + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [sys.executable, "-m", "kaggle.cli", *args]
    else:
        cmd = ["kaggle", *args]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def redact(text: str) -> str:
    """Remove every credential value this process knows from `text` before it is logged."""
    for k in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "HF_TOKEN", "GITHUB_TOKEN"):
        v = os.environ.get(k)
        if v and len(v) >= 8:
            text = text.replace(v, "***")
    return text


def free_gb(path: str) -> float:
    try:
        return shutil.disk_usage(path).free / 1e9
    except FileNotFoundError:
        return 0.0


def pick_scratch(min_gb: float = 0.0) -> str:
    """Largest-free writable temp dir that is NOT /kaggle/working (which is capped at 20 GB
    of persisted output)."""
    cands = ["/kaggle/tmp", "/kaggle/temp", "/tmp", os.environ.get("TMPDIR", "/tmp")]
    best, best_free = None, -1.0
    for c in cands:
        try:
            os.makedirs(c, exist_ok=True)
            test = os.path.join(c, ".w")
            open(test, "w").close()
            os.remove(test)
        except OSError:
            continue
        f = free_gb(c)
        if f > best_free:
            best, best_free = c, f
    if best is None:
        raise RuntimeError("no writable scratch directory")
    if best_free < min_gb:
        raise RuntimeError(f"scratch {best} has {best_free:.0f} GB free, need {min_gb:.0f} GB")
    return best


@dataclass
class Endpoints:
    hf_fs_root: str = ""                                  # "" -> HfFileSystem; else local root
    hf_http: str = "https://huggingface.co"
    openimages_img: str = "https://open-images-dataset.s3.amazonaws.com/train/{id}.jpg"
    # the S3 bucket serves the "boxable" train subset only: IDs from image_ids_and_rotation.csv 404 for
    # ~60 % of train rows (verified 2026-12-05); the boxable list (same header) resolved 28/28
    openimages_ids: str = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
    bfree_index: str = "https://www.grip.unina.it/download/prog/B-Free/training_data/"
    kaggle_input: str = KAGGLE_INPUT
    extra: dict = field(default_factory=dict)


@dataclass
class Env:
    endpoints: Endpoints
    hf_token: str | None
    fixture: bool

    # -------------------------------------------------- HF parquet filesystem
    def hf_fs(self):
        if self.endpoints.hf_fs_root:
            import fsspec
            return fsspec.filesystem("file")
        from huggingface_hub import HfFileSystem
        return HfFileSystem(token=self.hf_token)

    def hf_path(self, repo: str, rel: str = "") -> str:
        p = f"datasets/{repo}" + (f"/{rel}" if rel else "")
        return os.path.join(self.endpoints.hf_fs_root, p) if self.endpoints.hf_fs_root else p

    def hf_open_kw(self) -> dict:
        # Random-access file without fsspec caching: every read pyarrow issues (footer, one
        # coalesced metadata range, then 8 MB buffered image-column reads) becomes exactly one
        # ranged GET. NEVER block_size=0: HfFileSystem then returns a non-seekable stream
        # and pyarrow cannot reach the Parquet footer.
        return {} if self.endpoints.hf_fs_root else {"cache_type": "none", "block_size": 8 << 20}

    def hf_url(self, repo: str, file: str) -> str:
        return f"{self.endpoints.hf_http}/datasets/{repo}/resolve/main/{file}"

    def input_dir(self, slug: str) -> str:
        return os.path.join(self.endpoints.kaggle_input, slug)


def load_env(require_hf: bool = True) -> Env:
    fx = os.environ.get("AIGI_FIXTURES")
    if fx:
        with open(os.path.join(fx, "endpoints.json")) as f:
            ep = Endpoints(**json.load(f))
        return Env(ep, hf_token=os.environ.get("HF_TOKEN", "fixture-token"), fixture=True)
    tok = secret("HF_TOKEN", required=require_hf)
    return Env(Endpoints(), hf_token=tok, fixture=False)


# ------------------------------------------------------------------ preflight

def preflight(env: Env, *, need_scratch_gb: float = 0, urls: list[str] | None = None,
              log=print) -> dict:
    import requests
    rep: dict = {"kaggle": on_kaggle(), "fixture": env.fixture}
    rep["working_free_gb"] = round(free_gb(KAGGLE_WORKING if on_kaggle() else "."), 1)
    sc = pick_scratch()
    rep["scratch"], rep["scratch_free_gb"] = sc, round(free_gb(sc), 1)
    try:
        rep["cpus"] = len(os.sched_getaffinity(0))
    except AttributeError:
        rep["cpus"] = os.cpu_count()
    bad = []
    for u in urls or []:
        try:
            r = requests.head(u, allow_redirects=True, timeout=30,
                              headers={"Authorization": f"Bearer {env.hf_token}"} if env.hf_token and "huggingface" in u else {})
            if r.status_code >= 400:
                bad.append(f"{u} -> HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"{u} -> {type(e).__name__} (is Internet enabled in notebook settings?)")
    rep["unreachable"] = bad
    if not env.fixture and env.hf_token:
        try:
            from huggingface_hub import whoami
            rep["hf_user"] = whoami(token=env.hf_token).get("name")
        except Exception as e:  # noqa: BLE001
            bad.append(f"HF token rejected: {type(e).__name__}")
    if need_scratch_gb and rep["scratch_free_gb"] < need_scratch_gb:
        bad.append(f"scratch has {rep['scratch_free_gb']} GB < {need_scratch_gb} GB needed")
    for k, v in rep.items():
        log(f"  {k}: {v}")
    if bad:
        raise RuntimeError("preflight failed:\n  " + "\n  ".join(bad))
    return rep


# ------------------------------------------------------------------ publishing

def dir_size_gb(path: str) -> float:
    tot = 0
    for root, _d, files in os.walk(path):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot / 1e9


def publish_dataset(folder: str, slug: str, title: str, *, log=print, dry_run: bool = False,
                    max_top_level: int = 50) -> str:
    """Create or version a PRIVATE Kaggle dataset from `folder` with the Kaggle API.
    Needs KAGGLE_USERNAME and KAGGLE_KEY secrets. Keeps <= 50 top-level files (Kaggle limit)."""
    top = os.listdir(folder)
    if len(top) > max_top_level:
        raise RuntimeError(f"{folder} has {len(top)} top-level files (> {max_top_level}); "
                           "group them into subfolders or larger shards")
    size = dir_size_gb(folder)
    if size > 195:
        raise RuntimeError(f"{folder} is {size:.0f} GB: above Kaggle's 200 GB per-dataset limit")
    if dry_run:
        log(f"[publish dry-run] {slug}: {size:.2f} GB, {len(top)} top-level entries")
        return slug
    user = secret("KAGGLE_USERNAME")
    secret("KAGGLE_KEY", required=not os.environ.get("KAGGLE_API_TOKEN"))
    meta = {"title": title, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}
    with open(os.path.join(folder, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f)
    exists = kaggle_run(["datasets", "status", f"{user}/{slug}"], timeout=300).returncode == 0
    cmd = (["datasets", "version", "-p", folder, "-m", f"auto {time.strftime('%Y-%m-%d %H:%M')}",
            "-r", "tar"] if exists else
           ["datasets", "create", "-p", folder, "-r", "tar"])
    for attempt in range(3):
        log(f"[publish] kaggle {' '.join(cmd)}  ({size:.2f} GB)")
        r = kaggle_run(cmd, timeout=None)
        log(redact(r.stdout[-2000:] + r.stderr[-2000:]))
        # the CLI exits 0 when Kaggle rejects the upload ("Dataset creation error: ... quota")
        rejected = [ln for ln in (r.stdout + r.stderr).splitlines() if "creation error" in ln.lower()]
        if rejected and "quota" in rejected[0].lower():       # a retry re-uploads and fails the same way
            raise RuntimeError(f"publishing {slug} refused: {redact(rejected[0])[:300]}")
        if r.returncode == 0 and not rejected:
            return f"{user}/{slug}"
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"publishing {slug} failed; files are still in {folder}")
