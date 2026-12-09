"""NB-8 session chain: account choice by weekly GPU quota, checkpoint hand-over, stall detection."""
import json
import os

from aigi_train import trainchain as tc

H = 3600


class FakeKaggle:
    def __init__(self, user, world):
        self.user, self.world = user, world

    def __call__(self, *a, cwd=None, check=True):
        if a[:2] == ("kernels", "status"):
            return f'{a[2]} has status "KernelWorkerStatus.{self.world["status"][self.user]}"'
        if a[:2] == ("kernels", "output"):
            out = a[a.index("-p") + 1]
            res = self.world["outputs"].get(self.user)
            if res:
                os.makedirs(os.path.join(out, "w", "ckpt"), exist_ok=True)
                json.dump(res["status"], open(os.path.join(out, "w", "STATUS.json"), "w"))
                open(os.path.join(out, "w", "ckpt", f"ckpt-{res['step']:08d}.pt"), "w").write(f"ck{res['step']}")
                open(os.path.join(out, "w", "preflight.json"), "w").write("{}")
            return ""
        return ""

    def ok(self, *a):
        return a[2].split("/")[0] not in self.world.get("lacks", ()) or self.user not in self.world.get("lacks", ())


def make(tmp, users=("a", "b"), lacks=None, quota_h=28.0):
    world = {"status": {u: "COMPLETE" for u in users}, "outputs": {}, "lacks": lacks or ()}
    clock = [1_000_000.0]
    pushes, pubs = [], []
    ks = {u: FakeKaggle(u, world) for u in users}

    def push(user, ref):
        pushes.append((user, ref))
        return True, "Kernel version 1 successfully pushed."

    def publish(k, folder, ref, title):
        pubs.append((ref, sorted(os.listdir(folder)), sorted(os.listdir(os.path.join(folder, "ckpt")))))

    ch = tc.Chain(ks, str(tmp / "state.json"), str(tmp / "store"), push, quota_h=quota_h, publish=publish,
                  log=lambda *_: None, now=lambda: clock[0])
    return ch, world, clock, pushes, pubs


def test_sessions_chain_across_accounts_and_resume_from_the_last_checkpoint(tmp_path):
    ch, world, clock, pushes, pubs = make(tmp_path)
    assert ch.tick().startswith("session pushed to a") and pushes == [("a", None)]       # fresh start
    world["status"]["a"] = "RUNNING"
    assert ch.tick().startswith("running")
    world["status"]["a"] = "COMPLETE"
    clock[0] += 11.5 * H
    world["outputs"]["a"] = {"step": 500, "status": {"complete": False, "step": 500, "total": 1250}}
    assert "step 500/1250" in ch.tick()
    # a has used 11.5 h of 28: still the account with most quota? b has 28 -> switch
    assert ch.tick().startswith("session pushed to b")
    assert pushes[-1] == ("b", "b/aigi-ckpt") and pubs[-1][0] == "b/aigi-ckpt"
    assert pubs[-1][2] == ["ckpt-00000500.pt"] and "preflight.json" in pubs[-1][1]
    clock[0] += 11.5 * H
    world["outputs"]["b"] = {"step": 1250, "status": {"complete": True, "step": 1250, "total": 1250}}
    assert "TRAINING COMPLETE" in ch.tick()
    assert ch.tick() == "done"


def test_quota_week_blocks_an_account_until_old_usage_ages_out(tmp_path):
    st = {"sessions": [{"user": "a", "start": 0, "end": 0 + 12 * H}, {"user": "a", "start": 13 * H, "end": 25 * H}],
          "blocked": {}}
    now = 30 * H
    assert abs(tc.hours_used(st, "a", now) - 24) < 1e-6
    user, wait = tc.pick_account(st, ["a"], now, quota_h=28, need_h=6)
    assert user is None and abs(wait - (12 * H + tc.WEEK - now)) < 1       # first session ages out
    assert tc.pick_account(st, ["a", "b"], now, quota_h=28, need_h=6)[0] == "b"
    st["blocked"]["b"] = now + 5 * H
    assert tc.pick_account(st, ["a", "b"], now, quota_h=28, need_h=6)[0] is None


def test_an_account_without_the_data_is_skipped_and_stalls_stop_the_chain(tmp_path):
    ch, world, clock, pushes, _ = make(tmp_path, lacks=("b",))
    ch.ks["b"].ok = lambda *a: False
    assert ch.tick().startswith("session pushed to a")
    for _ in range(3):                                   # the kernel ends at once, no progress: three times
        clock[0] += 20 * 60
        ch.tick()
        clock[0] += 13 * H                               # (quota block of the account would have expired)
        st = json.load(open(tmp_path / "state.json"))
        st["blocked"] = {}
        json.dump(st, open(tmp_path / "state.json", "w"))
        ch.tick()
    assert ch.tick().startswith("stopped") and all(p[0] == "a" for p in pushes)
