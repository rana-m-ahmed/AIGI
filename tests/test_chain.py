"""Overnight Kaggle chain (aigi_ingest.chain): stage graph, kernel metadata, advance() decisions,
CLI isolation and secret redaction. The Kaggle API is faked; nothing leaves the machine."""
from __future__ import annotations

import json
import os
import sys

import pytest

from aigi_ingest import chain
from aigi_ingest import env as envmod


def _ancestors(stage: str) -> set[str]:
    parents = {s for s, d in chain.STAGES.items() if stage in d["next"]}
    if stage == "nb6_merge":
        parents |= set(chain.FEEDS_NB6)
    out = set(parents)
    for p in parents:
        out |= _ancestors(p)
    return out


def test_stage_graph_reaches_everything_and_inputs_come_from_ancestors():
    seen, todo = set(), ["nb0_plan"]
    while todo:
        s = todo.pop()
        seen.add(s)
        todo += [n for n in chain.STAGES[s]["next"] if n not in seen]
    assert seen | {"nb6_merge"} == set(chain.STAGES)           # nb6 is pushed by maybe_push_nb6
    for s, d in chain.STAGES.items():
        produced = {o for a in _ancestors(s) for o in chain.STAGES[a]["outputs"]}
        own = {i[1:] for i in d["inputs"] if i.startswith("@")}
        assert own <= produced, (s, own - produced)
        assert len(d["next"]) <= 3                               # fan-out cap (concurrent sessions)
    nb6_in = {i[1:] for i in chain.STAGES["nb6_merge"]["inputs"]}
    assert {o for s in chain.FEEDS_NB6 for o in chain.STAGES[s]["outputs"]} <= nb6_in


def test_kernel_metadata_is_private_cpu_with_internet_creds_and_code():
    m = chain.metadata("nb3_reals", "alice", extra_datasets=("alice/aigi-src-reals-partial",))
    assert m["id"] == "alice/aigi-nb3-reals" and m["title"] == "aigi-nb3-reals"   # slug derives from title
    assert m["is_private"] and m["enable_internet"] and not m["enable_gpu"] and not m["enable_tpu"]
    assert m["code_file"] == "nb3_reals.ipynb"
    ds = m["dataset_sources"]
    for r in ("alice/aigi-plan-v1", chain.GENIMAGE, chain.WIKIART, "alice/aigi-creds", "alice/aigi-code",
              "alice/aigi-src-reals-partial"):
        assert r in ds
    assert len(ds) == len(set(ds))


@pytest.fixture
def fake_kaggle(tmp_path, monkeypatch):
    """Fake Kaggle: every dataset ready, no nb6 kernel yet; records pushes and publishes."""
    monkeypatch.setattr(envmod, "KAGGLE_WORKING", str(tmp_path / "working"))
    monkeypatch.setattr(envmod, "KAGGLE_INPUT", str(tmp_path / "input"))
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("AIGI_KAGGLE_CLI_PATH", str(tmp_path / "cli"))
    clock = [1e9]                                   # fake clock: sleeping advances it
    monkeypatch.setattr(chain, "_clock", lambda: clock[0])
    monkeypatch.setattr(chain, "_sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    rec = {"pushed": [], "published": [], "ready": True}

    class R:
        def __init__(self, out, rc=0):
            self.stdout, self.stderr, self.returncode = out, "", rc

    def run(args, timeout=None):
        if args[:2] == ["datasets", "status"]:
            return R("ready" if rec["ready"] else "pending")
        if args[:2] == ["kernels", "list"]:
            return R("ref,title,author,lastRunTime,totalVotes\n")
        raise AssertionError(args)

    monkeypatch.setattr(envmod, "kaggle_run", run)
    monkeypatch.setattr(chain, "push", lambda stage, extra_datasets=(), log=print, **k:
                        rec["pushed"].append((stage, tuple(extra_datasets))) or True)
    monkeypatch.setattr(envmod, "publish_dataset", lambda d, slug, title, log=print, **k:
                        rec["published"].append((os.path.basename(d), slug)) or f"alice/{slug}")
    return rec


def test_complete_stage_pushes_its_successors_then_nb6(fake_kaggle):
    r = chain.advance("nb1_openfake", {"complete": True}, log=lambda *a: None)
    assert [p[0] for p in fake_kaggle["pushed"]] == ["nb4_pairs", "nb6_merge"]
    assert r["attempt"] == 1 and r["complete"]
    state = json.load(open(os.path.join(envmod.KAGGLE_WORKING, "chain_state.json")))
    assert state["stage"] == "nb1_openfake"


def test_complete_stage_waits_for_missing_outputs_and_pushes_nothing(fake_kaggle):
    fake_kaggle["ready"] = False
    chain.advance("nb0_plan", {"complete": True}, log=lambda *a: None)
    assert fake_kaggle["pushed"] == []


def test_incomplete_stage_publishes_partial_and_resumes_itself(fake_kaggle, tmp_path):
    d = tmp_path / "working" / "aigi-src-cf" / "cf"
    d.mkdir(parents=True)
    (d / "x.resume.jsonl").write_text("{}\n")
    chain.advance("nb2_cf", {"complete": False}, log=lambda *a: None)
    assert fake_kaggle["published"] == [("aigi-src-cf", "aigi-src-cf-partial")]
    assert fake_kaggle["pushed"] == [("nb2_cf", ("alice/aigi-src-cf-partial",))]
    st = json.load(open(tmp_path / "working" / "aigi-src-cf" / "chain_state.json"))
    assert st["attempt"] == 1                        # travels with the partial output


def test_attempts_are_capped_and_deterministic_failures_never_retry(fake_kaggle, tmp_path):
    inp = tmp_path / "input" / "aigi-src-cf-partial"
    inp.mkdir(parents=True)
    (inp / "chain_state.json").write_text(json.dumps({"stage": "nb2_cf", "attempt": chain.MAX_ATTEMPTS - 1}))
    r = chain.advance("nb2_cf", {"complete": False}, log=lambda *a: None)
    assert r["attempt"] == chain.MAX_ATTEMPTS and fake_kaggle["pushed"] == []
    r = chain.advance("nb6_merge", {"complete": False, "no_retry": True}, log=lambda *a: None)
    assert fake_kaggle["pushed"] == [] and fake_kaggle["published"] == []


def test_nb6_is_pushed_once_per_chain_run(fake_kaggle, monkeypatch):
    monkeypatch.setattr(chain, "chain_t0", lambda: 1000.0)
    monkeypatch.setattr(chain, "last_run_epoch", lambda ref: 2000.0)     # already ran in this chain
    assert chain.maybe_push_nb6(log=lambda *a: None) is False
    monkeypatch.setattr(chain, "last_run_epoch", lambda ref: 500.0)      # a previous chain's run
    assert chain.maybe_push_nb6(log=lambda *a: None) is True


def test_kaggle_cli_runs_isolated_and_output_is_redacted(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, capture_output, text, env, timeout):
        seen.update(cmd=cmd, env=env)

        class R:
            stdout, stderr, returncode = "token KGAT_abcdef123456 leaked", "", 0
        return R()

    monkeypatch.setattr(envmod.subprocess, "run", fake_run)
    monkeypatch.setenv("AIGI_KAGGLE_CLI_PATH", str(tmp_path))
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_abcdef123456")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    r = envmod.kaggle_run(["datasets", "status", "a/b"])
    assert seen["cmd"][:3] == [sys.executable, "-m", "kaggle.cli"]
    assert seen["env"]["PYTHONPATH"] == str(tmp_path) and "PYTHONPATH" not in os.environ
    assert "KGAT_" not in envmod.redact(r.stdout)


def test_chain_notebooks_call_advance_with_their_own_stage(tmp_path):
    import ast
    import nbformat
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "notebooks"))
    import build_notebooks as bn
    names = bn.build_chain(str(tmp_path), 123.0)
    assert names == list(chain.STAGES)
    assert json.load(open(tmp_path / "chain.json"))["t0"] == 123.0
    for n in names:
        nb = nbformat.read(str(tmp_path / f"{n}.ipynb"), 4)
        src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        for c in nb.cells:
            if c.cell_type == "code":
                ast.parse(c.source)
        assert f'chain.advance("{n}"' in src
        assert "aigi-creds" in src and "aigi-code" in src
    nb0 = "\n".join(c.source for c in nbformat.read(str(tmp_path / "nb0_plan.ipynb"), 4).cells)
    assert "auto_review_conservative" in nb0 and "auto_approve" not in nb0.split("SETUP")[-1].split("plan_dir")[-1]


def test_attempt_counter_reads_only_partial_and_attempt_datasets(tmp_path, monkeypatch):
    monkeypatch.setattr(envmod, "KAGGLE_INPUT", str(tmp_path))
    stray = tmp_path / "datasets" / "someone" / "wikiart" / "x"
    stray.mkdir(parents=True)
    (stray / "chain_state.json").write_text(json.dumps({"stage": "nb0_plan", "attempt": 2}))
    assert chain.attempt_no("nb0_plan") == 1                                 # stray file ignored
    att = tmp_path / "datasets" / "alice" / "aigi-nb0-plan-attempt"
    att.mkdir(parents=True)
    (att / "chain_state.json").write_text(json.dumps({"stage": "nb0_plan", "attempt": 1}))
    assert chain.attempt_no("nb0_plan") == 2


def test_wait_reachable_polls_until_up_or_gives_up(monkeypatch):
    import requests
    clock = [0.0]
    monkeypatch.setattr(chain, "_clock", lambda: clock[0])
    monkeypatch.setattr(chain, "_sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    calls = []

    class Resp:
        status_code = 200

    def get(u, timeout, stream):
        calls.append(clock[0])
        if clock[0] < 3600:
            raise requests.ConnectionError("down")
        return Resp()

    monkeypatch.setattr(requests, "get", get)
    assert chain.wait_reachable(["http://x"], hours=9, poll_s=1800, log=lambda *a: None) is True
    assert calls == [0.0, 1800.0, 3600.0]
    clock[0] = -10 ** 6                                                      # down for the whole window
    assert chain.wait_reachable(["http://x"], hours=1, poll_s=1800, log=lambda *a: None) is False


def test_deterministic_errors_stop_the_chain_transient_ones_retry(fake_kaggle, tmp_path):
    assert chain.is_transient(None) and chain.is_transient("ConnectionError: reset by peer")
    assert chain.is_transient("OSError: HTTP 503 for https://x") and chain.is_transient("ReadTimeout(...)")
    assert not chain.is_transient("OSError: HTTP 401 for https://storage.googleapis.com/x.csv")
    assert not chain.is_transient("KeyError: 'model'")
    chain.advance("nb2_cf", {"complete": False, "error": "OSError: HTTP 401 for https://x"}, log=lambda *a: None)
    assert fake_kaggle["pushed"] == [] and fake_kaggle["published"] == []


def test_failed_nb0_publishes_its_indices_for_the_retry(fake_kaggle, tmp_path):
    d = tmp_path / "working" / "aigi-plan-v1"
    d.mkdir(parents=True)
    (d / "idx_openfake_train.parquet").write_bytes(b"x")
    chain.advance("nb0_plan", {"complete": False, "error": "ReadTimeout"}, log=lambda *a: None)
    assert fake_kaggle["published"] == [("aigi-plan-v1", "aigi-plan-v1-partial")]
    assert fake_kaggle["pushed"] == [("nb0_plan", ("alice/aigi-plan-v1-partial",))]


@pytest.mark.parametrize("msg,calls", [
    ("Dataset creation error: The size of your files is 27.857 GB, it exceeds the 5.449 GB of remaining private quota", 1),
    ("Dataset version creation error: something else", 3)])
def test_rejected_upload_is_a_failure_although_the_cli_exits_0(monkeypatch, tmp_path, msg, calls):
    """NB-5 on Kaggle: the 30 GB bench set was refused, publish "succeeded", nb6 never started."""
    seen = []

    class R:
        returncode, stdout, stderr = 0, msg, ""

    def run(args, timeout=None):
        if args[1] != "status":
            seen.append(args)
        return R()

    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_x")
    monkeypatch.setattr(envmod, "kaggle_run", run)
    monkeypatch.setattr(envmod.time, "sleep", lambda s: None)
    (tmp_path / "a.tar").write_bytes(b"x")
    with pytest.raises(RuntimeError) as e:
        envmod.publish_dataset(str(tmp_path), "s", "t", log=lambda *a: None)
    assert len(seen) == calls
    if "quota" in msg:
        assert not chain.is_transient(f"RuntimeError: {e.value}")
