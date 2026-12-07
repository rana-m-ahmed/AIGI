"""Executes the ten generated notebooks, in order, with a real Jupyter kernel against the
fixture world (local HTTP server + local parquet), exactly as Kaggle would run them."""
import json
import os
import shutil
import sys

import nbformat
import pytest
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


@pytest.mark.slow
def test_all_notebooks_execute_in_order(tmp_path):
    import run_e2e
    fx = str(tmp_path / "fx")
    info = run_e2e.setup(fx)
    out_root = os.path.join(fx, "out")
    plan_dir = os.path.join(out_root, "aigi-plan-v1")
    os.makedirs(out_root, exist_ok=True)
    env = {"AIGI_FIXTURES": fx, "AIGI_PLAN_DIR": plan_dir, "AIGI_OUT_ROOT": out_root,
           "PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), "OMP_NUM_THREADS": "1"}
    os.environ.update(env)
    executed = []
    try:
        for name in ("nb0_plan", "nb1_openfake", "nb2_cf", "nb3_reals", "nb4_pairs", "nb5_eval", "nb6_merge",
                     "nb7_generate", "nb7b_audit", "nb8_train", "nb9_evaluate"):
            nb = nbformat.read(os.path.join(ROOT, "notebooks", f"{name}.ipynb"), as_version=4)
            NotebookClient(nb, timeout=1200, kernel_name="python3",
                           resources={"metadata": {"path": str(tmp_path)}}).execute()
            nbformat.write(nb, str(tmp_path / f"{name}.executed.ipynb"))
            executed.append(name)
    finally:
        info["srv"].shutdown()
    assert len(executed) == 11
    assert os.path.exists(os.path.join(out_root, "aigi-audit-v1", "AUDIT.md"))
    assert os.path.exists(os.path.join(out_root, "aigi-gen-v1", "gen_index.parquet"))
    assert os.path.exists(os.path.join(out_root, "aigi-train-dinov3l-lora", "final_ema.pt"))
    assert os.path.exists(os.path.join(out_root, "aigi-eval-report", "EVAL.md"))
    gates = json.load(open(os.path.join(out_root, "aigi-manifest-v1", "gates.json")))
    print(json.dumps(gates["gates"], indent=1))
    assert gates["blocking_failed"] == [], gates["blocking_failed"]
    keep = os.environ.get("AIGI_KEEP_EXECUTED")
    if keep:
        os.makedirs(keep, exist_ok=True)
        for n in executed:
            shutil.copy(str(tmp_path / f"{n}.executed.ipynb"), keep)
