# Exclusivity stage for Task 1 pool 2.  Fact (excl_check.py): in the TEST pools every candidate is the answer of at most one query (400 q, 600 cand),
# the val pools are not built that way (500 q over 400 cand, up to 6 q per candidate), so the team's QA stage could never be tuned for it.
# Here: val SUB-pools with distinct answers and balanced sizes (66 per size = 264 q vs 400 cand, ratio 0.66 like the test), fused hd19 scores,
# soft assignment: rows sum to 1, column sums <= 1 (Sinkhorn with column caps) on size-calibrated log-likelihoods.  Lock on s31, one look at s32.
import os, sys, json, pickle, numpy as np
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ["CUDA_VISIBLE_DEVICES"] = ""
from aicup_go.paths import data_root, path as _layout_path  # [refactor] data root = $AICUP_GO_ROOT (configs/paths.json)
ROOT = data_root(); HERE = _layout_path("t1fuse_dir")
import late_fuse_hsl3 as LF
M = LF.bootstrap(os.path.join(HERE, "root")); P = LF._paths(M); vz = np.load(P["val"]); VP = pickle.load(open(os.path.join(ROOT, "runs/HSL3/val_pools_s31_s32.pkl"), "rb"))
lock = json.load(open(f"{HERE}/routeA/hd19/lock_s31.json")); hs = LF.load_hsl3([LF.reroot(f) for f in lock["hsl3"]["files"]["val"]], [], lock["hsl3"]["prims"], lock["hsl3"]["combine"])
F = {s: LF.fuse(vz[f"s{s}_pre_stage3"], hs["val"][f"s{s}"], lock["locked_w_abs"]).astype(np.float64) for s in (31, 32)}
SZ = (1, 2, 3, 5); TG = np.exp(np.linspace(np.log(0.08), np.log(1.5), 60))
def rrv(S, ans): r = (S > S[np.arange(len(S)), ans][:, None]).sum(1) + 1; return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)
def nll(S, ans, t): L = S / t; return float(-(L[np.arange(len(S)), ans] - logsumexp(L, axis=1)).mean())
def sink(L, iters=300):
    lv = np.zeros(L.shape[1])
    for _ in range(iters): lu = -logsumexp(L + lv, axis=1); lv = np.minimum(0.0, -logsumexp(L + lu[:, None], axis=0))
    return L + lv
def hung(Ls):          # top-1 from the optimal 1-1 assignment on the Sinkhorn scores, the other places by score
    r, c = linear_sum_assignment(-(Ls - logsumexp(Ls, axis=1, keepdims=True))); o = Ls.copy(); o[r, c] = Ls.max() + 10.0; return o
def subpools(s, reps, seed):
    rng = np.random.default_rng(seed); out = []
    for pi, p in enumerate(VP[s]):
        ans = np.asarray(p["ans"]); sz = np.asarray(p["sizes"]); nc = len(p["cand"]); per = int(round(nc * 2 / 3 / 4))
        for _ in range(reps):
            cnt = dict.fromkeys(SZ, 0); pick = []
            for c in rng.permutation(nc):
                qs = np.flatnonzero(ans == c)
                if len(qs) == 0: continue
                qs = qs[rng.permutation(len(qs))]; q = min(qs, key=lambda i: cnt[int(sz[i])])
                if cnt[int(sz[q])] < per: cnt[int(sz[q])] += 1; pick.append(q)
            pick = np.array(pick); assert len(np.unique(ans[pick])) == len(pick); out.append((pi, pick, ans[pick], sz[pick]))
    return out
ALL = {s: (np.concatenate([p["ans"] for p in VP[s]]), np.concatenate([p["sizes"] for p in VP[s]])) for s in (31, 32)}
tau = {j: float(TG[np.argmin([nll(F[31][ALL[31][1] == j], ALL[31][0][ALL[31][1] == j], t) for t in TG])]) for j in SZ}; print("size temperatures fitted on s31:", {j: round(t, 3) for j, t in tau.items()}, "| fused row std", round(float(F[31].std(1).mean()), 3), flush=True)
def run(s, cfgs, reps=6, seed=1):
    res = {k: [] for k in ["base"] + cfgs}; szs = []
    for pi, pick, ans, sz in subpools(s, reps, seed + s):
        S = F[s][pi * 500 + pick]; L0 = S / np.array([tau[int(j)] for j in sz])[:, None]; res["base"].append(rrv(S, ans)); szs.append(sz)
        for k in cfgs:
            kind, g = k.split(":"); Ls = sink(float(g) * L0); res[k].append(rrv(hung(Ls) if kind == "hung" else Ls, ans))
    return {k: np.concatenate(v) for k, v in res.items()}, np.concatenate(szs)
cfgs = [f"{kind}:{g}" for kind in ("sink", "hung") for g in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)] + ["cal:1.0"]
def show(res, sz, keys):
    for k in keys:
        v = res[k]; print(f"  {k:10s} RR {v.mean():.4f} ({v.mean() - res['base'].mean():+.4f}) | by size", [round(float(v[sz == j].mean()), 4) for j in SZ], "| top-1", round(float((v == 1).mean()), 4))
# "cal" = only the size temperatures, no assignment (it must equal base: a per-row scale does not change a row's order)
def run2(s, cfgs, **kw):
    c2 = [c for c in cfgs if not c.startswith("cal")]; res, sz = run(s, c2, **kw); return res, sz
res, sz = run2(31, cfgs); print(f"s31 sub-pools: {len(sz)} queries, sizes {np.bincount(sz)[list(SZ)].tolist()}"); show(res, sz, ["base"] + [c for c in cfgs if not c.startswith("cal")])
best = max((c for c in cfgs if not c.startswith("cal")), key=lambda c: res[c].mean()); print("LOCK on s31:", best, flush=True)
res2, sz2 = run2(32, [best]); print(f"s32 sub-pools (one look, locked {best}): {len(sz2)} queries"); show(res2, sz2, ["base", best])
d = res2[best] - res2["base"]; print(f"  paired delta {d.mean():+.4f}, per-query std {d.std():.3f}, SE over the {len(d)} sub-pool queries {d.std() / np.sqrt(len(d) / 6):.4f} (6 overlapping draws per pool)")
json.dump(dict(tau=tau, best=best), open(f"{HERE}/routeA/hd19/excl_lock.json", "w"))
