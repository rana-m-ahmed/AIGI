"""End-to-end run of all seven jobs against the fixture world. Usable as a script (debugging)
and from pytest (test_e2e.py)."""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import fixtures  # noqa: E402


def setup(root: str) -> dict:
    os.makedirs(root, exist_ok=True)
    srv, port = fixtures.serve(root)
    info = fixtures.build(root, port)
    os.environ["AIGI_FIXTURES"] = root
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return {"srv": srv, "port": port, **info}


def run_all(root: str, log=print) -> dict:
    from aigi_ingest import jobs
    info = setup(root)
    plan_dir = os.path.join(root, "out", "aigi-plan-v1")
    t = time.time()
    r0 = jobs.nb0_plan(plan_dir, spec_overrides=info["overrides"], auto_approve=True, log=log, publish=False)
    assert r0["status"] == "planned", r0
    outs = {}
    for name, fn in [("aigi-src-openfake", jobs.nb1_openfake), ("aigi-src-cf", jobs.nb2_cf),
                     ("aigi-src-reals", jobs.nb3_reals), ("aigi-src-pairs", jobs.nb4_pairs),
                     ("aigi-eval-v1", jobs.nb5_eval)]:
        od = os.path.join(root, "out", name)
        res = fn(plan_dir=plan_dir, out_dir=od, log=log, publish=False)
        outs[name] = od
        log(f"### {name}: complete={res['complete']} gb={res['gb']}")
    r6 = jobs.nb6_merge(inputs=outs, plan_dir=plan_dir, out_dir=os.path.join(root, "out", "aigi-manifest-v1"),
                        log=log, publish=False, probe_per_block=400)
    log(f"total {time.time() - t:.0f}s")
    info["srv"].shutdown()
    return {"plan": r0, "merge": r6, "outs": outs, "plan_dir": plan_dir}


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/aigi_fx"
    import shutil
    shutil.rmtree(root, ignore_errors=True)
    res = run_all(root)
    print(json.dumps(res["merge"]["gates"], indent=1))
