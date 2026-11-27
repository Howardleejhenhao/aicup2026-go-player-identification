#!/usr/bin/env python3
"""Unified evaluation harness for id2 (seed-31, seed-32, seed-33, seed-34 test-matched, seed-35 sub-Poisson)
and exact v6 parity verification.

All data stays local in CACHE_DIR (default: <worktree>/.cache_data).
Zero test leakage: only the 527 held-out HumanSL-covered validation players are used.
"""
import os
import sys
import math
import time
import pickle
import numpy as np
import scipy.sparse as sp
import torch

WORKTREE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CACHE = os.path.join(WORKTREE, ".cache_data")
SZ = (1, 2, 3, 5)
SEQ_MODELS = ("f_s0", "f_s1", "f_s2", "f_s3mn")

sys.path.insert(0, os.path.join(WORKTREE, "player_id"))
from feat_d import GROUPS
MUS = (30, 300, 3000)


def zrow(s):
    s = np.asarray(s, dtype=np.float32)
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


def l2norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def rr(S, y):
    """Official AI CUP top-5 exponential reward per question."""
    S = np.asarray(S)
    y = np.asarray(y)
    top = np.argpartition(-S, 5, axis=1)[:, :5]
    v = np.take_along_axis(S, top, axis=1)
    top = np.take_along_axis(top, np.argsort(-v, axis=1), axis=1)
    hit = top == y[:, None]
    return np.where(hit.any(1), np.exp(-hit.argmax(1).astype(np.float64)), 0.0)


def se_cluster(d, ans_player):
    m = d.mean()
    _, inv = np.unique(ans_player, return_inverse=True)
    s = np.bincount(inv, weights=d - m)
    return float(math.sqrt((s ** 2).sum()) / len(d))


def paired_summary(r, base, sizes, ans_player):
    d = r - base
    se = float(d.std() / math.sqrt(len(d)))
    cse = se_cluster(d, ans_player)
    out = dict(
        all=float(r.mean()),
        d=float(d.mean()),
        se=se,
        cse=cse,
        z=float(d.mean() / (se + 1e-12)),
        cz=float(d.mean() / (cse + 1e-12)),
    )
    for n in SZ:
        m = sizes == n
        out[f"n{n}"] = float(r[m].mean())
        out[f"dn{n}"] = float(d[m].mean())
    return out


def _sp_row_norm(M, norm="l2"):
    M = M.tocsr().astype(np.float64)
    if norm == "l1":
        denom = np.asarray(np.abs(M).sum(axis=1)).ravel()
    else:
        denom = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    inv = np.where(denom > 0, 1.0 / denom, 0.0)
    return sp.diags(inv) @ M


def agg_sparse(X, sets):
    rows = np.concatenate([np.full(len(g), i) for i, g in enumerate(sets)])
    cols = np.concatenate(sets)
    A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(sets), X.shape[0]))
    return (A @ X).tocsr()


def group_sims_local(X, cand, q, idf, bg):
    C = agg_sparse(X, cand)
    Q = agg_sparse(X, q)
    out = {}
    for g, (a, b) in GROUPS.items():
        Cb = C[:, a:b].tocsr().astype(np.float64)
        Qb = Q[:, a:b].tocsr().astype(np.float64)
        c = _sp_row_norm(_sp_row_norm(Cb, "l1").multiply(idf[a:b]).tocsr(), "l2")
        qq = _sp_row_norm(_sp_row_norm(Qb, "l1").multiply(idf[a:b]).tocsr(), "l2")
        out["c_" + g] = zrow((qq @ c.T).toarray())
        n = np.asarray(Cb.sum(1)).ravel()
        bgg = bg[a:b] / bg[a:b].sum()
        ql = _sp_row_norm(Qb, "l1").tocsr()
        ql_sum = np.asarray(ql.sum(1)).ravel()[:, None]
        Cb_coo = Cb.tocoo()
        inv_bgg_nz = 1.0 / bgg[Cb_coo.col]
        for mu in MUS:
            data = np.log1p(Cb_coo.data * (inv_bgg_nz / mu))
            S_nz = sp.csr_matrix((data, (Cb_coo.row, Cb_coo.col)), shape=Cb.shape)
            const = np.log(mu / (n + mu))[None, :]
            out[f"n{mu}_" + g] = zrow((ql @ S_nz.T).toarray() + ql_sum * const)
    return out


def g2g_sim_fast(E_loc, cidx, q_list, beta=10.0):
    """Exact match to common.g2g_sim using local indices into E_loc [n_games, d]."""
    Cg = E_loc[cidx]  # [nC, nc, d]
    q_all = np.concatenate(q_list)
    cnt = np.array([len(g) for g in q_list])
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    Eq = E_loc[q_all]  # [tot_q, d]
    sim = np.einsum("gd,cjd->gcj", Eq, Cg, optimize=True).astype(np.float64)
    m = sim.max(-1, keepdims=True)
    Sg = np.log(np.exp(beta * (sim - m)).mean(-1)) / beta + m[..., 0]
    return (np.add.reduceat(Sg, off, axis=0) / cnt[:, None]).astype(np.float32)


def cent_sim_fast(E_loc, cidx, q_list):
    """Exact match to fuse_v6_prep.py candidate-centroid score."""
    Cg = E_loc[cidx]  # [nC, nc, d]
    cent = l2norm(Cg.mean(1))  # [nC, d]
    q_all = np.concatenate(q_list)
    cnt = np.array([len(g) for g in q_list])
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    Sg = E_loc[q_all] @ cent.T
    return (np.add.reduceat(Sg, off, axis=0) / cnt[:, None]).astype(np.float32)


def pool_plda_fast(E_loc, cidx, q_list, shrink=0.5):
    """Exact match to seqx_eval.pool_plda_scores."""
    nc = cidx.shape[1]
    Cg = E_loc[cidx].astype(np.float64)  # [nC, nc, d]
    mc = Cg.mean(1)  # [nC, d]
    d = mc.shape[1]
    dev = (Cg - mc[:, None, :]).reshape(-1, d)
    Sw = dev.T @ dev / (len(dev) - len(mc))
    Sw = (1.0 - shrink) * Sw + shrink * (np.trace(Sw) / d) * np.eye(d)
    mu0 = mc.mean(0)
    Sb = np.cov(mc.T) - Sw / nc
    w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
    Sb = (U * np.clip(w_, 1e-4 * w_.max(), None)) @ U.T
    Swi = np.linalg.inv(Sw)
    Sbi = np.linalg.inv(Sb)
    Sp = np.linalg.inv(Sbi + nc * Swi)
    muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T
    nqs = np.array([len(g) for g in q_list])
    mq = np.stack([E_loc[g].mean(0) for g in q_list]).astype(np.float64)
    out = np.zeros((len(q_list), len(mc)), np.float32)
    for nq in np.unique(nqs):
        idx = np.flatnonzero(nqs == nq)
        M = Sw / nq + Sp
        Li = np.linalg.inv(np.linalg.cholesky(M))
        dif = (mq[idx][:, None, :] - muh[None]) @ Li.T
        out[idx] = -0.5 * (dif ** 2).sum(-1)
    return out


def build_pools_custom(vg, player, seed, reps=8, nq=500, cand=10, sizes=(1, 2, 3, 5), maxcand=400, max_mult=0):
    """Matches seqx_eval.build_pools when max_mult=0.
    When max_mult > 0 (e.g. 2), draws answer candidates with bounded multiplicity <= max_mult.
    """
    pl = player[vg]
    o = np.argsort(pl, kind="stable")
    gs = vg[o]
    pls = pl[o]
    up, st, cn = np.unique(pls, return_index=True, return_counts=True)
    elig = up[cn >= cand + max(sizes)]
    start = dict(zip(up, st))
    count = dict(zip(up, cn))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        ps = rng.choice(elig, min(maxcand, len(elig)), replace=False)
        cd, rest = [], []
        for p in ps:
            g = rng.permutation(gs[start[p]:start[p] + count[p]])
            cd.append(g[:cand])
            rest.append(g[cand:])
        q, ans = [], []
        if max_mult <= 0:
            for _ in range(nq):
                k = int(rng.integers(len(ps)))
                n = int(rng.choice(sizes))
                q.append(rng.choice(rest[k], n, replace=False))
                ans.append(k)
        else:
            used = np.zeros(len(ps), dtype=np.int32)
            for _ in range(nq):
                avail = np.flatnonzero(used < max_mult)
                k = int(rng.choice(avail))
                used[k] += 1
                n = int(rng.choice(sizes))
                q.append(rng.choice(rest[k], n, replace=False))
                ans.append(k)
        out.append(dict(cand=cd, q=q, ans=np.array(ans), sizes=np.array([len(x) for x in q]), players=ps))
    return out, len(elig)


class ValAssets:
    """Shared read-only validation assets loaded once into memory."""
    def __init__(self, cache_dir=DEFAULT_CACHE):
        self.cache_dir = cache_dir
        meta = np.load(os.path.join(cache_dir, "meta.npz"))
        self.player = meta["player"]
        self.color = meta["color"]
        self.hd = meta["hd"]
        self.scol = (self.color ^ (self.hd >= 2)).astype(np.int8)
        self.rank = meta["rank"]
        self.n_all = len(self.rank)
        offs = np.load(os.path.join(cache_dir, "offs.npy"))
        self.game_len = np.diff(offs).astype(np.int32)

        v4 = np.load(os.path.join(cache_dir, "emb", "seqH_big_v2.npz"))
        self.vg = np.asarray(v4["games"], dtype=np.int64)
        assert np.all(self.vg[:-1] < self.vg[1:])
        self.g_color = self.color[self.vg]
        self.g_scol = self.scol[self.vg]
        self.g_len = self.game_len[self.vg]
        self.g_hd = self.hd[self.vg]

        self.E_seq = {}
        for m in SEQ_MODELS:
            e = np.load(os.path.join(cache_dir, "emb", f"{m}.npz"))
            assert np.array_equal(np.asarray(e["games"]), self.vg)
            self.E_seq[m] = l2norm(e["emb"].astype(np.float32))
        e_mlp = np.load(os.path.join(cache_dir, "emb", "mlp_f2_v2.npz"))
        assert np.array_equal(np.asarray(e_mlp["games"]), self.vg)
        self.E_mlp = l2norm(e_mlp["emb"].astype(np.float32))
        e_A = np.load(os.path.join(cache_dir, "emb", "valemb_A_large.npz"))
        assert np.array_equal(np.asarray(e_A["games"]), self.vg)
        self.E_A = l2norm(e_A["emb"].astype(np.float32))
        self.E_v4 = l2norm(v4["emb"].astype(np.float32))

        plda_npz = np.load(os.path.join(cache_dir, "plda_val.npz"))
        assert np.array_equal(np.asarray(plda_npz["games"]), self.vg)
        self.ZG = plda_npz["ZG"].astype(np.float32)
        self.plda_Sw = plda_npz["Sw"].astype(np.float64)
        self.plda_Sb = plda_npz["Sb"].astype(np.float64)
        self.plda_mu0 = plda_npz["mu0"].astype(np.float64)
        self.plda_Swi = np.linalg.inv(self.plda_Sw)
        self.plda_Sbi = np.linalg.inv(self.plda_Sb)

    def loc(self, g):
        return np.searchsorted(self.vg, g)

    def plda_scores(self, cidx, q_list):
        nc = cidx.shape[1]
        mc = self.ZG[cidx].mean(1).astype(np.float64)
        Sp = np.linalg.inv(self.plda_Sbi + nc * self.plda_Swi)
        muh = (Sp @ (self.plda_Sbi @ self.plda_mu0[:, None] + nc * self.plda_Swi @ mc.T)).T
        nqs = np.array([len(g) for g in q_list])
        mq = np.stack([self.ZG[g].mean(0) for g in q_list]).astype(np.float64)
        out = np.zeros((len(q_list), len(mc)), np.float32)
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq)
            M = self.plda_Sw / nq + Sp
            Li = np.linalg.inv(np.linalg.cholesky(M))
            dif = (mq[idx][:, None, :] - muh[None]) @ Li.T
            out[idx] = -0.5 * (dif ** 2).sum(-1)
        return out


class SplitData:
    """One complete multi-pool id2 benchmark split."""
    def __init__(self, name, pools, F, G, P, Cn, ans, sizes, pool, ans_player, fold, n_cand):
        self.name = name
        self.pools = pools
        self.F = F
        self.G = G
        self.P = P
        self.Cn = Cn
        self.ans = ans
        self.sizes = sizes
        self.pool = pool
        self.ans_player = ans_player
        self.fold = fold
        self.N = len(ans)
        self.n_cand = n_cand
        self.seq5 = zrow(np.mean([zrow(G[i] + P[i]) for i in range(4)], axis=0))
        self.cent = zrow(Cn.mean(0))
        self.centP = zrow(np.mean([zrow(Cn[i] + P[i]) for i in range(4)], axis=0))
        self.X_v6 = np.stack([F["D"], F["A"], zrow(F["plda_f2"]), zrow(F["mlp_g2g"]), self.cent], axis=-1).astype(np.float32)

    def v5_scores(self):
        d3 = self.F["D"] + self.F["A"]
        H = zrow((zrow(self.F["plda_f2"]) + 1.5 * self.seq5 + zrow(self.F["mlp_g2g"])) / 3.5)
        return (d3 + 6.0 * H).astype(np.float32)


def fit_cl(X, y, lam=1e-2, iters=80):
    Xt = torch.from_numpy(X.astype(np.float32))
    yt = torch.from_numpy(y.astype(np.int64))
    w = torch.zeros(X.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")
    def clo():
        opt.zero_grad()
        l = torch.nn.functional.cross_entropy(Xt @ w, yt) + lam * (w ** 2).sum()
        l.backward()
        return l
    opt.step(clo)
    return w.detach().numpy()


HGRID = [(al, kf) for al in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
         for kf in (1.0, 0.1, 0.05, 0.02, 0.01, 0.005)]


def apply_hub(S, pool, al, kf, scale):
    out = np.empty_like(S, dtype=np.float32)
    Sn = S / scale
    for p in np.unique(pool):
        m = pool == p
        s = Sn[m]
        k = max(1, int(round(kf * len(s))))
        col = np.sort(s, axis=0)[-k:].mean(0)
        out[m] = s - al * col[None]
    return out


def fit_v6(split, idx=None):
    if idx is None:
        idx = np.arange(split.N)
    y = split.ans[idx]
    w = fit_cl(split.X_v6[idx], y)
    S = split.X_v6 @ w
    scale = float(S[idx].std(1).mean())
    best = max(HGRID, key=lambda g: rr(apply_hub(S, split.pool, g[0], g[1], scale)[idx], y).mean())
    return dict(w=w, scale=scale, hub=best)


def score_v6(split, params):
    S = split.X_v6 @ params["w"]
    return apply_hub(S, split.pool, params["hub"][0], params["hub"][1], params["scale"])


def load_or_build_split(assets, name, seed, reps=8, nq=500, maxcand=400, max_mult=0, existing_cache=None):
    out_npz = os.path.join(assets.cache_dir, f"split_{name}.npz")
    pools, _ = build_pools_custom(assets.vg, assets.player, seed, reps=reps, nq=nq, cand=10, sizes=SZ, maxcand=maxcand, max_mult=max_mult)
    N = reps * nq
    n_cand = len(pools[0]["cand"])

    if os.path.exists(out_npz):
        Z = np.load(out_npz)
        F = {k[2:]: Z[k] for k in Z.files if k.startswith("F_")}
        return SplitData(name, pools, F, Z["G"], Z["P"], Z["Cn"], Z["ans"], Z["sizes"], Z["pool"], Z["ans_player"], Z["fold"], n_cand)

    t0 = time.time()
    print(f"[harness] Building split {name} (seed={seed}, reps={reps}, nq={nq}, maxcand={maxcand}, max_mult={max_mult})...", flush=True)
    if existing_cache is not None:
        C = np.load(existing_cache)
        assert (np.concatenate([p["ans"] for p in pools]) == C["ans"]).all()
        assert (np.concatenate([p["sizes"] for p in pools]) == C["sizes"]).all()
        F = {k: C["F_" + k].astype(np.float32) for k in ("D", "A", "plda_f2", "mlp_g2g")}
        ans, sizes, pool, ans_player, fold = C["ans"], C["sizes"], C["pool"], C["ans_player"], C["fold"]
    else:
        fw = pickle.load(open(os.path.join(assets.cache_dir, "D_fuse_weights.pkl"), "rb"))
        names_d = fw["names"]
        wD = np.array([fw["W"][("id2", 0.01)][n] for n in names_d], np.float32)
        db = np.load(os.path.join(assets.cache_dir, "dbg.npz"))
        idf, bg = db["idf"], db["bg"]
        Xv = sp.load_npz(os.path.join(assets.cache_dir, "dbg_Xval.npz")).tocsr()
        rl = np.zeros(assets.n_all, np.int64)
        rl[db["games"]] = np.diff(Xv.indptr)
        X = sp.csr_matrix((Xv.data, Xv.indices, np.concatenate([[0], np.cumsum(rl)])), shape=(assets.n_all, Xv.shape[1]))

        FD, FA, FP, FM = [], [], [], []
        for pi, p in enumerate(pools):
            gs_d = group_sims_local(X, p["cand"], p["q"], idf, bg)
            Fmat = np.stack([s for _, s in sorted(gs_d.items())], -1)
            FD.append(zrow(Fmat @ wD))
            cidx = assets.loc(np.stack(p["cand"]))
            q_list = [assets.loc(g) for g in p["q"]]
            FA.append(zrow(g2g_sim_fast(assets.E_A, cidx, q_list, beta=10.0)))
            FP.append(zrow(assets.plda_scores(cidx, q_list)))
            FM.append(zrow(g2g_sim_fast(assets.E_mlp, cidx, q_list, beta=10.0)))
        F = dict(D=np.concatenate(FD), A=np.concatenate(FA), plda_f2=np.concatenate(FP), mlp_g2g=np.concatenate(FM))
        ans = np.concatenate([p["ans"] for p in pools])
        sizes = np.concatenate([p["sizes"] for p in pools])
        pool = np.concatenate([np.full(nq, i, dtype=np.int64) for i in range(reps)])
        ans_player = np.concatenate([p["players"][p["ans"]] for p in pools])
        up = np.unique(ans_player)
        fold_of = dict(zip(np.random.default_rng(0).permutation(up), np.arange(len(up)) % 5))
        fold = np.array([fold_of[x] for x in ans_player], dtype=np.int64)

    G = np.zeros((4, N, n_cand), np.float32)
    P = np.zeros((4, N, n_cand), np.float32)
    Cn = np.zeros((4, N, n_cand), np.float32)
    for mi, m in enumerate(SEQ_MODELS):
        E_loc = assets.E_seq[m]
        for pi, p in enumerate(pools):
            sl = slice(pi * nq, (pi + 1) * nq)
            cidx = assets.loc(np.stack(p["cand"]))
            q_list = [assets.loc(g) for g in p["q"]]
            G[mi, sl] = zrow(g2g_sim_fast(E_loc, cidx, q_list, beta=10.0))
            P[mi, sl] = zrow(pool_plda_fast(E_loc, cidx, q_list, shrink=0.5))
            Cn[mi, sl] = zrow(cent_sim_fast(E_loc, cidx, q_list))
    np.savez_compressed(
        out_npz,
        **{"F_" + k: v for k, v in F.items()},
        G=G, P=P, Cn=Cn, ans=ans, sizes=sizes, pool=pool, ans_player=ans_player, fold=fold,
    )
    print(f"[harness] Saved {out_npz} in {time.time() - t0:.1f}s", flush=True)
    return SplitData(name, pools, F, G, P, Cn, ans, sizes, pool, ans_player, fold, n_cand)


def verify_parity_and_build_all(cache_dir=DEFAULT_CACHE):
    assets = ValAssets(cache_dir)
    s31 = load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(cache_dir, "cache31.npz"))
    s32 = load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(cache_dir, "cache32.npz"))
    s33 = load_or_build_split(assets, "seed33", 33, reps=8, nq=500, maxcand=400, max_mult=0)
    s34 = load_or_build_split(assets, "seed34_tm", 34, reps=8, nq=333, maxcand=500, max_mult=0)
    s35 = load_or_build_split(assets, "seed35_subp", 35, reps=8, nq=333, maxcand=500, max_mult=2)

    print("\n=== EXACT BASELINE PARITY CHECK ===", flush=True)
    v5_31 = rr(s31.v5_scores(), s31.ans)
    v5_32 = rr(s32.v5_scores(), s32.ans)
    v5_33 = rr(s33.v5_scores(), s33.ans)
    v5_34 = rr(s34.v5_scores(), s34.ans)
    v5_35 = rr(s35.v5_scores(), s35.ans)
    print(f"v5 fixed: seed31={v5_31.mean():.4f} (exp 0.6569) | seed32={v5_32.mean():.4f} (exp 0.6461) | seed33={v5_33.mean():.4f} | seed34_tm={v5_34.mean():.4f} | seed35_subp={v5_35.mean():.4f}")

    S_oof = np.zeros((s31.N, s31.n_cand), np.float32)
    fold_hubs = []
    for k in range(5):
        tr = np.flatnonzero(s31.fold != k)
        te = np.flatnonzero(s31.fold == k)
        P_k = fit_v6(s31, tr)
        S_oof[te] = score_v6(s31, P_k)[te]
        fold_hubs.append(P_k["hub"])
    r_oof31 = rr(S_oof, s31.ans)
    P31 = fit_v6(s31)
    r_32 = rr(score_v6(s32, P31), s32.ans)
    r_33 = rr(score_v6(s33, P31), s33.ans)
    r_34 = rr(score_v6(s34, P31), s34.ans)
    r_35 = rr(score_v6(s35, P31), s35.ans)
    print(f"v6 params31: w={np.round(P31['w'], 3).tolist()} scale={P31['scale']:.4f} hub={P31['hub']} folds={fold_hubs}")
    print(f"v6 (cent/cl+hub): s31-OOF={r_oof31.mean():.4f} (exp 0.6666) | s32-frz={r_32.mean():.4f} (exp 0.6517) | s33-frz={r_33.mean():.4f} | s34_tm-frz={r_34.mean():.4f} | s35_subp-frz={r_35.mean():.4f}")
    assert abs(v5_31.mean() - 0.6569) < 0.0002, f"v5 seed31 mismatch: {v5_31.mean()}"
    assert abs(v5_32.mean() - 0.6461) < 0.0002, f"v5 seed32 mismatch: {v5_32.mean()}"
    assert abs(r_oof31.mean() - 0.6666) < 0.0003, f"v6 s31-OOF mismatch: {r_oof31.mean()}"
    assert abs(r_32.mean() - 0.6517) < 0.0003, f"v6 s32-frz mismatch: {r_32.mean()}"
    print("PARITY CHECK PASSED!", flush=True)


if __name__ == "__main__":
    verify_parity_and_build_all()
