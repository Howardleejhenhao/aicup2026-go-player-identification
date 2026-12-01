#!/usr/bin/env python3
"""HumanSL-covered pseudo-test ("id2'" / "id1'") on validation players; computes per-question z-scored score matrices for D, A and any
number of HumanSL scorers and dumps them (pickle) for the fusion / stacking analysis (stack.py).  Every game used is HumanSL-annotated.
Player-disjoint: candidates / queries come only from the 800 validation players; PLDA / MLP / sequence models are fit on non-validation players.
Usage (work root, AICUP_GO_ROOT + PLAYER_ID_SRC set):
  protocol2.py OUT.pkl [--plda NAME=gf.npz ...] [--emb NAME=emb.npz ...] [--reps 6] [--nq 500] [--cand 10] [--sizes 1,2,3,5] [--kind id2] [--maxcand 400] [--seed 11]"""
import os, sys, json, pickle, argparse, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.environ["PLAYER_ID_SRC"])
from common import ROOT, P, load_train, load_val, g2g_sim
from idkit import group_sims

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--plda", action="append", default=[]); ap.add_argument("--emb", action="append", default=[])
ap.add_argument("--reps", type=int, default=6); ap.add_argument("--nq", type=int, default=500); ap.add_argument("--cand", type=int, default=10); ap.add_argument("--sizes", default="1,2,3,5")
ap.add_argument("--kind", default="id2"); ap.add_argument("--A", default="A_large"); ap.add_argument("--seed", type=int, default=11); ap.add_argument("--maxcand", type=int, default=400)
ap.add_argument("--betas", default="10", help="g2g sharpness values for embedding scorers (first one keeps the plain name)"); ap.add_argument("--mincov", type=int, default=0, help="minimum covered games for an eligible player (default cand + max size)")
args = ap.parse_args(); SIZES = [int(s) for s in args.sizes.split(",")]
z = lambda s: ((s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)).astype(np.float32)
H = os.path.join(ROOT, "runs/HSL_feats")
D = load_train(); V = load_val(); n_all = len(D["rank"]); player = D["player"]
isv = np.zeros(player.max() + 1, bool); isv[V["val_players"]] = True
gt = np.load(os.path.join(H, "gf_target.npz"))["gidx"]; cov = np.zeros(n_all, bool); cov[gt[gt < n_all]] = True; gfs = {}    # covered = HumanSL-annotated (target) training games
for spec in args.plda:
    name, f = spec.split("="); gf = np.load(os.path.join(H, f)); m = gf["gidx"] < n_all; Fm = np.zeros((n_all, gf["F"].shape[1]), np.float32); Fm[gf["gidx"][m]] = gf["F"][m]; gfs[name] = Fm
def load_emb(f):
    e = np.load(os.path.join(H, f)); E = np.zeros((n_all, e["emb"].shape[1]), np.float32); E[e["games"]] = e["emb"].astype(np.float32); return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
EA = load_emb(f"valemb_{args.A}.npz"); EM = {spec.split("=")[0]: load_emb(spec.split("=")[1]) for spec in args.emb}
fw = pickle.load(open(os.path.join(ROOT, "runs/D_fuse_weights.pkl"), "rb")); names = fw["names"]; CSEL = {"id1": 0.1, "id2": 0.01}[args.kind]
wD = np.array([fw["W"][(args.kind, CSEL)][n] for n in names], np.float32)
db = np.load(os.path.join(H, "dbg.npz")); idf, bg = db["idf"], db["bg"]
Xv = sp.load_npz(os.path.join(H, "dbg_Xval.npz")).tocsr(); rl = np.zeros(n_all, np.int64); rl[db["games"]] = np.diff(Xv.indptr)
X = sp.csr_matrix((Xv.data, Xv.indices, np.concatenate([[0], np.cumsum(rl)])), shape=(n_all, Xv.shape[1]))


class PLDA:
    def __init__(self, GF):
        trp = ~isv[player] & cov; gi = np.flatnonzero(trp); mu = GF[gi].mean(0); sd = GF[gi].std(0) + 1e-6; self.ZG = ((GF - mu) / sd).astype(np.float32)
        pl = player[gi]; o_ = np.argsort(pl, kind="stable"); gi, pl = gi[o_], pl[o_]; up, st, cnt = np.unique(pl, return_index=True, return_counts=True); keep = cnt >= 2
        means = np.add.reduceat(self.ZG[gi], st, axis=0) / cnt[:, None]; dev = self.ZG[gi] - np.repeat(means, cnt, axis=0); keepg = np.repeat(keep, cnt)
        d = self.ZG.shape[1]; self.Sw = dev[keepg].T @ dev[keepg] / (keepg.sum() - keep.sum()) + 1e-3 * np.eye(d)
        mc = means[keep]; Sb = np.cov(mc.T) - self.Sw * np.mean(1.0 / cnt[keep]); w_, U = np.linalg.eigh((Sb + Sb.T) / 2); Sb = (U * np.clip(w_, 1e-3, None)) @ U.T
        self.mu0 = mc.mean(0); self.Swi = np.linalg.inv(self.Sw); self.Sbi = np.linalg.inv(Sb)

    def scores(self, cand, q, nc):
        ZG = self.ZG; mc_ = np.stack([ZG[c].mean(0) for c in cand]); out = np.zeros((len(q), len(cand)), np.float32)
        Sp = np.linalg.inv(self.Sbi + nc * self.Swi); muh = (Sp @ (self.Sbi @ self.mu0[:, None] + nc * self.Swi @ mc_.T)).T
        nqs = np.array([len(g) for g in q]); mq = np.stack([ZG[g].mean(0) for g in q])
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq); M = self.Sw / nq + Sp; Li = np.linalg.inv(np.linalg.cholesky(M))
            dif = (mq[idx][:, None, :] - muh[None]) @ Li.T; out[idx] = -0.5 * (dif ** 2).sum(-1)
        return out


plda = {k: PLDA(v) for k, v in gfs.items()}
need = args.mincov or (args.cand + max(SIZES)); cnt_v = np.bincount(player[cov & isv[player]], minlength=len(isv)); elig = np.flatnonzero(isv & (cnt_v >= need))
print("eligible validation players (>= %d covered games):" % need, len(elig), flush=True)
order = np.argsort(player, kind="stable"); st_ = np.concatenate([[0], np.cumsum(np.bincount(player, minlength=len(isv)))])
cov_games_of = lambda p: (lambda g: g[cov[g]])(order[st_[p]:st_[p + 1]])
rng = np.random.default_rng(args.seed); dump = dict(args=vars(args), reps=[])
for rep in range(args.reps):
    ps = rng.choice(elig, min(args.maxcand, len(elig)), replace=False); cand, rest = [], []
    for p in ps:
        g = rng.permutation(cov_games_of(p)); cand.append(g[:args.cand]); rest.append(g[args.cand:])
    q, ans = [], []
    for _ in range(args.nq):
        k = int(rng.integers(len(ps))); n = int(rng.choice(SIZES)); q.append(rng.choice(rest[k], n, replace=False)); ans.append(k)
    ans = np.array(ans); sizes = np.array([len(x) for x in q])
    F = np.stack([s for _, s in sorted(group_sims(X, cand, q, idf, bg).items())], -1)
    S = {"D": z(F @ wD), "A": z(g2g_sim(EA, cand, q))}
    for k, m in plda.items(): S["plda_" + k] = z(m.scores(cand, q, args.cand))
    for k, E in EM.items():
        for bi, b in enumerate(float(x) for x in args.betas.split(",")): S[k + "_g2g" + ("" if bi == 0 else f"_b{b:g}")] = z(g2g_sim(E, cand, q, beta=b))
        S[k + "_mean"] = z(np.stack([E[g_].mean(0) for g_ in q]) @ np.stack([E[c].mean(0) for c in cand]).T)
    dump["reps"].append(dict(ans=ans, sizes=sizes, players=ps, S=S)); print("rep", rep, "done", flush=True)
pickle.dump(dump, open(args.out, "wb")); print("saved", args.out)
