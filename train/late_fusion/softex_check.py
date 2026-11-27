# copy of softex.py with the fusion lock chosen by env LOCK_TAG (default hd19); tau stays hd19 excl_lock
# Soft exclusivity: belief propagation for "a candidate that already has a query takes a second one with relative odds eps"
# (eps = 0: strict 1-1, eps = 1: no constraint).  The real test pools hold some repeated answers (excl_struct.py: about 10-13 % of the queries),
# so a stage is only adopted if it beats the team's QA-ebBP on BOTH rulers: sing83 (17 % repeats) and sing100 (none).
# usage: softex.py SPLIT(31|32) [CFG_JSON]   CFG_JSON = list of [g, eps, kappa] to evaluate (default: the s31 grid)
import os, sys, json, time, multiprocessing as mp, numpy as np
from scipy.special import logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ["CUDA_VISIBLE_DEVICES"] = ""
from aicup_go.paths import path as _layout_path  # [refactor] data root = $AICUP_GO_ROOT (configs/paths.json)
HERE = _layout_path("t1fuse_dir")
import late_fuse_hsl3 as LF
s = int(sys.argv[1]); sn = f"s{s}"; t0 = time.time()
M = LF.bootstrap(os.path.join(HERE, "root")); P = LF._paths(M); vz = np.load(P["val"]); lock = json.load(open(f"{HERE}/routeA/{os.environ.get('LOCK_TAG', 'hd19')}/lock_s31.json")); ts = float(lock["locked_temp_scale"])
hs = LF.load_hsl3([LF.reroot(f) for f in lock["hsl3"]["files"]["val"]], [], lock["hsl3"]["prims"], lock["hsl3"]["combine"]); S = LF.fuse(vz[f"{sn}_pre_stage3"], hs["val"][sn], lock["locked_w_abs"])
tau = {int(k): float(v) for k, v in json.load(open(f"{HERE}/routeA/hd19/excl_lock.json"))["tau"].items()}; ctx = LF.build_ctx(M, "lite"); qa_cfg = M.V12.load_locked_qa_ebbp_cfg()
sqq = LF.get_sqq(M, ctx, sn, "npz:" + os.path.join(HERE, "art/.bot/artifacts/exp-bp-grid/cache_sqq.npz"), os.path.join(HERE, "cache")); SZ = (1, 2, 3, 5)
def softex(L, eps, kappa=1.0, iters=60, damp=0.5):
    lp = L - logsumexp(L, axis=1, keepdims=True); adj = np.zeros_like(L)
    for _ in range(iters):
        l1m = np.log1p(-np.clip(np.exp(lp), 0.0, 1.0 - 1e-9)); lP0 = l1m.sum(0, keepdims=True) - l1m          # log P(no OTHER query takes c)
        new = kappa * (np.logaddexp(lP0, np.log(eps) + np.log1p(-np.exp(np.minimum(lP0, -1e-12)))) if eps > 0 else lP0)
        adj = damp * adj + (1.0 - damp) * new; Z = L + adj; lp = Z - logsumexp(Z, axis=1, keepdims=True)
    return L + adj
def mk(g, eps, kappa): return lambda Ssub, c: softex(g * Ssub.astype(np.float64) / np.array([tau[int(j)] for j in c["q_sizes"]])[:, None], eps, kappa)
f_team = lambda Ssub, c: M.SV13._apply_qa_with_temp_scale(Ssub, ts, qa_cfg, c.get("S_qq_dict"))
if len(sys.argv) > 2: CF = [tuple(x) for x in json.loads(sys.argv[2])]
else: CF = [(g, e, 1.0) for g in (1.0, 1.5) for e in (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.6)] + [(1.5, e, k) for e in (0.05, 0.1, 0.2) for k in (0.5, 0.75)]
JOBS = [("teamQA", f_team)] + [(f"g{g} eps{e} k{k}", mk(g, e, k)) for g, e, k in CF]
def run(i):
    nm, fn = JOBS[i]; r = M.CQA.eval_clean_split_with_fn(ctx, sn, S, fn, S_qq_by_base_pool=sqq); v = r["sing83"]
    return nm, {k: float(r[k]["rr"]) for k in ("sing83", "sing78", "sing100", "clean_max")}, [float(v["rr_vec"][v["q_size"] == j].mean()) for j in SZ], [float(r[k]["rr_vec"][r[k]["is_rep"]].mean()) if r[k]["is_rep"].any() else float("nan") for k in ("sing83",)]
if __name__ == "__main__":
    with mp.get_context("fork").Pool(min(12, len(JOBS))) as pool: out = pool.map(run, range(len(JOBS)), chunksize=1)
    b = out[0][1]; print(f"{sn} | {len(JOBS)} configs | {time.time() - t0:.0f} s | columns: sing83, sing78, sing100, clean_max (delta vs teamQA) | sing83 by size | sing83 repeat queries")
    for nm, r, bys, rep in out:
        dom = "  <-- beats teamQA on sing83 AND sing100" if (r["sing83"] > b["sing83"] + 5e-4 and r["sing100"] > b["sing100"] + 5e-4) else ""
        print(f"{nm:22s} " + " ".join(f"{r[k]:.4f} ({r[k] - b[k]:+.4f})" for k in ("sing83", "sing78", "sing100", "clean_max")) + " | " + " ".join(f"{x:.3f}" for x in bys) + f" | rep {rep[0]:.3f}{dom}")
