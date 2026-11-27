"""Task 1 late fusion (kept code, new wrapper and paths): train/late_fusion/run_lock.sh vs the reference smoke-test run of
runs/T1FUSE/run_lock_ai.sh + run_s32_ai.sh on the same smoke head column (hd_smk_*), 2-point w grid, 1 pass, 4 workers.

Root: EQ_T1_FUSE_ROOT = the fusion root of the reference smoke test (v13 artifacts linked in, its outputs under runs/T1FUSE/routeA/smk).
The test works in an overlay with a fresh shadow root built from train/team_v13 and compares lock_s31.json / accept_s32.json (all
fields except the timestamp and the absolute paths of the column files) and the exported CSV (bytes).
"""
import json
import os
import shutil
import sys

from _common import REPO, env_dir, fresh_root, record, run, same_bytes, work

STRIP = ("generated_at", "hsl3", "sqq_mode", "accepted_at", "evaluated_at", "root")


def clean(d):
    if isinstance(d, dict): return {k: clean(v) for k, v in d.items() if k not in STRIP}
    if isinstance(d, list): return [clean(v) for v in d]
    return d


def test_lock_accept_export():
    ref = env_dir("EQ_T1_FUSE_ROOT"); r = fresh_root("fusion/root", ref); R = f"{r}/runs/T1FUSE"
    shutil.rmtree(f"{R}/routeA/smk"); shutil.rmtree(f"{R}/root")
    for f in os.listdir(R):
        if f.startswith("log_"): os.remove(f"{R}/{f}")
    run([sys.executable, f"{REPO}/train/team_v13/make_root.py", "--code", f"{REPO}/train/team_v13", "--root", "runs/T1FUSE/root", "--art", "runs/T1FUSE/art", "--local-fill"], r, r, work("fusion/root.log"))
    env = dict(LOCK_ARGS="--w-grid 0.5,1.25 --passes 1", S32_ARGS="--export-on-nogo", PY=sys.executable)
    run(["bash", f"{REPO}/train/late_fusion/run_lock.sh", "smk", "4", os.environ.get("EQ_CPUSET", "0-5")], r, r, work("fusion/run_lock.log"), env)
    O, N = f"{ref}/runs/T1FUSE/routeA/smk", f"{R}/routeA/smk"; res = {}
    for f in ("lock_s31.json", "accept_s32.json"):
        a, b = clean(json.load(open(f"{O}/{f}"))), clean(json.load(open(f"{N}/{f}"))); res[f] = a == b
        if not res[f]: res[f + "_diff_keys"] = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    res["NOGO_sub_t1fuse_routeA_smk.csv"] = same_bytes(f"{O}/NOGO_sub_t1fuse_routeA_smk.csv", f"{N}/NOGO_sub_t1fuse_routeA_smk.csv")
    res["locked_w_abs"] = json.load(open(f"{N}/lock_s31.json"))["locked_w_abs"]
    record("late_fusion:run_lock(smoke column)", **res)
    assert res["lock_s31.json"] and res["accept_s32.json"] and res["NOGO_sub_t1fuse_routeA_smk.csv"], res
