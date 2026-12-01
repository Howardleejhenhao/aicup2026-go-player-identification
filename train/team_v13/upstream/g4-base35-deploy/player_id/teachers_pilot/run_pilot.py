#!/usr/bin/env python3
"""Track G4 CPU Pilot (Step 2 & 3): Evaluate precomputed 45-teacher features
(v2_f35, v2_f35_opponent, v2_m45_snapshot) standalone and strictly paired against
exact v6 (cent/cl+hub) on seed-31 (5-fold OOF) and FROZEN seed-32.

Zero large disk writes on the RTX 5060 workstation; OMP_NUM_THREADS=2; all matrices kept in RAM.
Prints timestamped progress to stderr and final JSON metrics to stdout.
"""
import os
import sys
import gc
import json
import math
import time
import numpy as np

# Polite CPU threading BEFORE importing torch/numpy BLAS heavy ops
TH = int(os.environ.get("G4_THREADS", "2"))
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(TH)

if os.environ.get("PYLIB"):
    sys.path.insert(0, os.environ["PYLIB"])
sys.path.insert(0, os.environ["PLAYER_ID_SRC"])
sys.path.insert(0, os.environ["HSL_CODE"])

import pyarrow.parquet as pq
import torch

torch.set_num_threads(TH)

from common import ROOT, load_val, g2g_sim
import seqx_eval as sx

T0 = time.time()
SZ = (1, 2, 3, 5)
ALS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
KFS = (1.0, 0.1, 0.05, 0.02, 0.01, 0.005)
HGRID = [(al, kf) for al in ALS for kf in KFS]


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", file=sys.stderr, flush=True)


def zscore(s):
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


def l2norm(E):
    return (E / (np.linalg.norm(E, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)


def rr(S, y):
    """Exact competition metric from fuse_v6.py: exp(-rank) if in top-5 else 0."""
    top = np.argpartition(-S, 5, 1)[:, :5]
    v = np.take_along_axis(S, top, 1)
    top = np.take_along_axis(top, np.argsort(-v, 1), 1)
    hit = top == y[:, None]
    return np.where(hit.any(1), np.exp(-hit.argmax(1).astype(float)), 0.0)


def top1(S, y):
    """Exact Top-1 accuracy."""
    return (np.argmax(S, axis=1) == y).astype(np.float64)


def se_cluster(d, apl):
    m = d.mean()
    _, inv = np.unique(apl, return_inverse=True)
    s = np.bincount(inv, weights=d - m)
    return float(math.sqrt((s ** 2).sum()) / len(d))


def metric_summary(r, t1, sizes):
    return {
        "rr": round(float(r.mean()), 6),
        "rr_n": {f"n{n}": round(float(r[sizes == n].mean()), 6) for n in SZ},
        "top1": round(float(t1.mean()), 6),
        "top1_n": {f"n{n}": round(float(t1[sizes == n].mean()), 6) for n in SZ},
    }


def paired_summary(r, t1, base_r, base_t1, sizes, apl):
    dr = r - base_r
    dt = t1 - base_t1
    se_r = float(dr.std() / math.sqrt(len(dr)))
    cse_r = se_cluster(dr, apl)
    se_t = float(dt.std() / math.sqrt(len(dt)))
    cse_t = se_cluster(dt, apl)
    return {
        "rr": round(float(r.mean()), 6),
        "rr_n": {f"n{n}": round(float(r[sizes == n].mean()), 6) for n in SZ},
        "d_rr": round(float(dr.mean()), 6),
        "se_rr": round(se_r, 6),
        "cse_rr": round(cse_r, 6),
        "z_rr": round(float(dr.mean() / se_r) if se_r > 0 else 0.0, 3),
        "cz_rr": round(float(dr.mean() / cse_r) if cse_r > 0 else 0.0, 3),
        "d_rr_n": {f"n{n}": round(float(dr[sizes == n].mean()), 6) for n in SZ},
        "top1": round(float(t1.mean()), 6),
        "top1_n": {f"n{n}": round(float(t1[sizes == n].mean()), 6) for n in SZ},
        "d_top1": round(float(dt.mean()), 6),
        "se_top1": round(se_t, 6),
        "cse_top1": round(cse_t, 6),
        "z_top1": round(float(dt.mean() / se_t) if se_t > 0 else 0.0, 3),
        "cz_top1": round(float(dt.mean() / cse_t) if cse_t > 0 else 0.0, 3),
    }


# ---------------------------------------------------------------------------
# Exact fuse_v6.py conditional logit + fast bit-exact hubness grid search
# ---------------------------------------------------------------------------
def fit_cl(X, y, lam=1e-2, iters=80, w_init=None):
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y.astype(np.int64))
    if w_init is not None:
        w = torch.tensor(w_init, dtype=torch.float32, requires_grad=True)
    else:
        w = torch.zeros(X.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def clo():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ w, yt) + lam * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(clo)
    return w.detach().numpy()


def apply_hub(S, pool, al, kf, scale):
    out = np.empty_like(S)
    Ss = S / scale
    for p in np.unique(pool):
        m = pool == p
        s = Ss[m]
        k = max(1, int(round(kf * len(s))))
        col = np.sort(s, 0)[-k:].mean(0)
        out[m] = s - al * col[None]
    return out


def select_best_hub_fast(S, pool, idx, y_idx, scale):
    """Bit-exact HGRID search precomputing top-k column means once per kf (9x faster)."""
    Ss = S / scale
    uniq_p = np.unique(pool)
    # Precompute sorted columns once per pool!
    sorted_by_p = {}
    masks_by_p = {}
    for p in uniq_p:
        m = pool == p
        masks_by_p[p] = m
        sorted_by_p[p] = np.sort(Ss[m], axis=0)

    # Precompute col_mat[kf] of shape (N, 400) for only the idx rows
    best_g = None
    best_score = -1.0
    Ss_idx = Ss[idx]
    pool_idx = pool[idx]
    for kf in KFS:
        col_by_p = {}
        for p in uniq_p:
            sp = sorted_by_p[p]
            k = max(1, int(round(kf * len(sp))))
            col_by_p[p] = sp[-k:].mean(0)
        col_idx = np.empty_like(Ss_idx)
        for p in uniq_p:
            mp = pool_idx == p
            if mp.any():
                col_idx[mp] = col_by_p[p]
        for al in ALS:
            sc = rr(Ss_idx - al * col_idx, y_idx).mean()
            # Tie-breaking matches Python max(HGRID, ...) order (al outer, kf inner)
            g = (al, kf)
            if (sc > best_score) or (sc == best_score and HGRID.index(g) < HGRID.index(best_g)):
                best_score = sc
                best_g = g
    return best_g


def fit_v6_both(X, y, pool, idx, w_init=None):
    """Fit conditional logit once and return BOTH cl-only and cl+hub param dicts."""
    w = fit_cl(X[idx], y[idx], w_init=w_init)
    S = X @ w
    scale = float(S[idx].std(1).mean())
    best_hub = select_best_hub_fast(S, pool, idx, y[idx], scale)
    return {"w": w}, {"w": w, "scale": scale, "hub": best_hub}


def apply_v6_pipeline(X, pool, idx, P):
    S = X @ P["w"]
    if "hub" in P:
        S = apply_hub(S, pool, P["hub"][0], P["hub"][1], P["scale"])
    return S[idx]


def pool_plda_scores_fast(E, cand, q, shrink=0.5, nc=10):
    """Exact seqx_eval.pool_plda_scores using factored ||q' - c'||^2 for 1000x speedup."""
    X = [E[c] for c in cand]
    mc = np.stack([x.mean(0) for x in X]).astype(np.float64)
    d = mc.shape[1]
    dev = np.concatenate([x - x.mean(0) for x in X]).astype(np.float64)
    Sw = dev.T @ dev / (len(dev) - len(X))
    Sw = (1.0 - shrink) * Sw + shrink * (np.trace(Sw) / d) * np.eye(d)
    mu0 = mc.mean(0)
    Sb = np.cov(mc.T) - Sw / nc
    w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
    Sb = (U * np.clip(w_, 1e-4 * max(float(w_.max()), 1e-12), None)) @ U.T
    Swi = np.linalg.inv(Sw)
    Sbi = np.linalg.inv(Sb)
    Sp = np.linalg.inv(Sbi + nc * Swi)
    muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T
    nqs = np.array([len(g) for g in q])
    mq = np.stack([E[g].mean(0) for g in q]).astype(np.float64)
    out = np.zeros((len(q), len(mc)), np.float32)
    for nq in np.unique(nqs):
        idx = np.flatnonzero(nqs == nq)
        M = Sw / nq + Sp
        Li = np.linalg.inv(np.linalg.cholesky(M))
        qt = mq[idx] @ Li.T
        ct = muh @ Li.T
        dist2 = (qt ** 2).sum(-1, keepdims=True) + (ct ** 2).sum(-1)[None, :] - 2.0 * (qt @ ct.T)
        out[idx] = (-0.5 * dist2).astype(np.float32)
    return out


class ValSplit:
    def __init__(self, seed, cache_path, vg, player, n_all, v5_embs):
        self.seed = seed
        C = np.load(cache_path)
        assert int(C["seed"]) == seed
        self.F = {k[2:]: C[k] for k in C.files if k.startswith("F_")}
        self.ans = C["ans"]
        self.sizes = C["sizes"]
        self.fold = C["fold"]
        self.pool = C["pool"]
        self.apl = C["ans_player"]
        self.N = len(self.ans)

        self.pools, _ = sx.build_pools(vg, player, seed, 8, 500, 10, [1, 2, 3, 5], 400)
        assert (np.concatenate([p["ans"] for p in self.pools]) == self.ans).all()
        assert (np.concatenate([p["sizes"] for p in self.pools]) == self.sizes).all()

        G = np.zeros((4, self.N, 400), np.float32)
        P = np.zeros((4, self.N, 400), np.float32)
        Cn = np.zeros((4, self.N, 400), np.float32)
        for mi, E in enumerate(v5_embs):
            for pi, p in enumerate(self.pools):
                sl = slice(pi * 500, (pi + 1) * 500)
                G[mi, sl] = zscore(g2g_sim(E, p["cand"], p["q"], beta=10.0))
                P[mi, sl] = zscore(pool_plda_scores_fast(E, p["cand"], p["q"], 0.5, 10))
                cent = l2norm(np.stack([E[c].mean(0) for c in p["cand"]]))
                Cn[mi, sl] = zscore(np.stack([(E[g] @ cent.T).mean(0) for g in p["q"]]))

        self.d3 = self.F["D"] + self.F["A"]
        self.seq5 = zscore(np.mean([zscore(G[i] + P[i]) for i in range(4)], 0))
        self.cent = zscore(Cn.mean(0))
        self.X_v6 = np.stack(
            [self.F["D"], self.F["A"], zscore(self.F["plda_f2"]), zscore(self.F["mlp_g2g"]), self.cent],
            axis=-1,
        ).astype(np.float32)

        H5 = zscore((zscore(self.F["plda_f2"]) + 1.5 * self.seq5 + zscore(self.F["mlp_g2g"])) / 3.5)
        self.S_v5 = self.d3 + 6.0 * H5
        self.r_v5 = rr(self.S_v5, self.ans)
        self.t1_v5 = top1(self.S_v5, self.ans)


# ---------------------------------------------------------------------------
# Fast chunked PLDA & Fisher-LDA
# ---------------------------------------------------------------------------
def load_standardized_parquet(path, cols, tg, vgs_all, n_all):
    t = pq.read_table(path, columns=["gidx"] + cols)
    g = t["gidx"].to_numpy()
    d = len(cols)
    contiguous = (len(g) >= n_all) and (g[:n_all] == np.arange(n_all)).all()
    if contiguous:
        Z = np.empty((n_all, d), dtype=np.float32)
        for j, c in enumerate(cols):
            arr = t[c].to_numpy(zero_copy_only=False).astype(np.float32)[:n_all]
            trv = arr[tg]
            mu = float(np.nanmean(trv))
            sd = float(np.nanstd(trv)) + 1e-6
            arr = np.clip((arr - mu) / sd, -8.0, 8.0)
            arr[np.isnan(arr)] = 0.0
            Z[:, j] = arr
        del t
        return Z, None
    else:
        in_tr = g < n_all
        g_tr = g[in_tr]
        pos_map = np.full(n_all, -1, dtype=np.int32)
        pos_map[g_tr] = np.arange(len(g_tr), dtype=np.int32)
        tg_mask = np.zeros(n_all, dtype=bool)
        tg_mask[tg] = True
        tg_rows = np.flatnonzero(tg_mask[g_tr])
        Z = np.empty((len(g_tr), d), dtype=np.float32)
        for j, c in enumerate(cols):
            arr = t[c].to_numpy(zero_copy_only=False).astype(np.float32)[in_tr]
            trv = arr[tg_rows]
            mu = float(np.nanmean(trv))
            sd = float(np.nanstd(trv)) + 1e-6
            arr = np.clip((arr - mu) / sd, -8.0, 8.0)
            arr[np.isnan(arr)] = 0.0
            Z[:, j] = arr
        del t
        return Z, (g_tr, pos_map)


def fit_sw_sb_chunked(get_batch_fn, tg, player, d, reg=1e-2, sb_floor=1e-6, batch_players=250):
    pl = player[tg]
    o = np.argsort(pl, kind="stable")
    tg_s = tg[o]
    pl_s = pl[o]
    up, st, cnt = np.unique(pl_s, return_index=True, return_counts=True)
    n_p = len(up)

    means = np.zeros((n_p, d), dtype=np.float64)
    Sw_sum = np.zeros((d, d), dtype=np.float64)
    dof = 0
    for p0 in range(0, n_p, batch_players):
        p1 = min(n_p, p0 + batch_players)
        r0 = int(st[p0])
        r1 = int(st[p1 - 1] + cnt[p1 - 1])
        Xc = get_batch_fn(tg_s[r0:r1]).astype(np.float64)
        lst = st[p0:p1] - r0
        lcnt = cnt[p0:p1]
        mb = np.add.reduceat(Xc, lst, axis=0) / lcnt[:, None]
        means[p0:p1] = mb
        keep_b = lcnt >= 2
        if keep_b.any():
            dev = Xc - np.repeat(mb, lcnt, axis=0)
            kg = np.repeat(keep_b, lcnt)
            dk = dev[kg]
            Sw_sum += dk.T @ dk
            dof += int(kg.sum() - keep_b.sum())

    keep = cnt >= 2
    Sw_raw = Sw_sum / dof
    Sw = Sw_raw + reg * np.eye(d, dtype=np.float64)
    mc = means[keep]
    Sb = np.cov(mc.T) - Sw_raw * float(np.mean(1.0 / cnt[keep]))
    w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
    Sb = (U * np.clip(w_, sb_floor, None)) @ U.T
    mu0 = mc.mean(0)
    return Sw, Sb, mu0


def compute_fisher_lda(Sw, Sb, mu0):
    ew, Uw = np.linalg.eigh((Sw + Sw.T) / 2.0)
    ew = np.clip(ew, 1e-6, None)
    Sw_inv_sqrt = (Uw * (ew ** -0.5)) @ Uw.T
    M = Sw_inv_sqrt @ Sb @ Sw_inv_sqrt
    lam, V = np.linalg.eigh((M + M.T) / 2.0)
    order = np.argsort(lam)[::-1]
    lam = np.clip(lam[order], 1e-6, None)
    W = Sw_inv_sqrt @ V[:, order]
    return W, lam


def plda_scores_dense(Zv, g_to_row, Sw, Sb, mu0, pools, nc=10):
    Swi = np.linalg.inv(Sw)
    Sbi = np.linalg.inv(Sb)
    Sp = np.linalg.inv(Sbi + nc * Swi)
    Sbi_mu0 = Sbi @ mu0[:, None]
    out_all = []
    for p in pools:
        mc = np.stack([Zv[g_to_row[c]].mean(0) for c in p["cand"]]).astype(np.float64)
        muh = (Sp @ (Sbi_mu0 + nc * Swi @ mc.T)).T
        nqs = np.array([len(g) for g in p["q"]])
        mq = np.stack([Zv[g_to_row[g]].mean(0) for g in p["q"]]).astype(np.float64)
        out = np.zeros((len(p["q"]), len(mc)), np.float32)
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq)
            M = Sw / nq + Sp
            Li = np.linalg.inv(np.linalg.cholesky(M))
            qt = mq[idx] @ Li.T
            ct = muh @ Li.T
            dist2 = (qt ** 2).sum(-1, keepdims=True) + (ct ** 2).sum(-1)[None, :] - 2.0 * (qt @ ct.T)
            out[idx] = (-0.5 * dist2).astype(np.float32)
        out_all.append(zscore(out))
    return np.concatenate(out_all, axis=0)


def plda_scores_diag_lda(Ev, g_to_row, lam, pools, nc=10):
    scale_c = (nc * lam) / (1.0 + nc * lam)
    sp = lam / (1.0 + nc * lam)
    out_all = []
    for p in pools:
        mc = np.stack([Ev[g_to_row[c]].mean(0) for c in p["cand"]]).astype(np.float64)
        muh = mc * scale_c[None, :]
        nqs = np.array([len(g) for g in p["q"]])
        mq = np.stack([Ev[g_to_row[g]].mean(0) for g in p["q"]]).astype(np.float64)
        out = np.zeros((len(p["q"]), len(mc)), np.float32)
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq)
            inv_sqrt = np.sqrt(1.0 / (1.0 / nq + sp))
            qt = mq[idx] * inv_sqrt[None, :]
            ct = muh * inv_sqrt[None, :]
            dist2 = (qt ** 2).sum(-1, keepdims=True) + (ct ** 2).sum(-1)[None, :] - 2.0 * (qt @ ct.T)
            out[idx] = (-0.5 * dist2).astype(np.float32)
        out_all.append(zscore(out))
    return np.concatenate(out_all, axis=0)


def plda_scores_diag_masked(Ev_full, have_mask, lam, pools):
    out_all = []
    for p in pools:
        C = len(p["cand"])
        Q = len(p["q"])
        d = Ev_full.shape[1]
        mc = np.zeros((C, d), dtype=np.float64)
        nc = np.zeros(C, dtype=np.float64)
        for ci, c in enumerate(p["cand"]):
            ok = c[have_mask[c]]
            if len(ok) > 0:
                nc[ci] = len(ok)
                mc[ci] = Ev_full[ok].mean(0)
        denom = 1.0 + nc[:, None] * lam[None, :]
        sp = lam[None, :] / denom
        muh = (nc[:, None] * lam[None, :] / denom) * mc

        out = np.zeros((Q, C), dtype=np.float32)
        for qi, g in enumerate(p["q"]):
            ok = g[have_mask[g]]
            nq = len(ok)
            if nq == 0:
                continue
            mq = Ev_full[ok].mean(0).astype(np.float64)
            var_c = (1.0 / nq) + sp
            ll = -0.5 * (np.log(var_c) + ((mq[None, :] - muh) ** 2) / var_c).sum(-1)
            s = ll.astype(np.float32)
            sd = float(s.std())
            if sd > 1e-9:
                out[qi] = (s - s.mean()) / sd
        out_all.append(out)
    return np.concatenate(out_all, axis=0)


def cent_g2g_pool_scores(Ev, g_to_row, pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=True):
    En = l2norm(Ev)
    cent_list, g2g_list, pool_list = [], [], []
    for p in pools:
        cand_loc = [g_to_row[c] for c in p["cand"]]
        q_loc = [g_to_row[g] for g in p["q"]]
        cent = l2norm(np.stack([En[c].mean(0) for c in cand_loc]))
        sc = np.stack([(En[g] @ cent.T).mean(0) for g in q_loc])
        cent_list.append(zscore(sc))
        if do_g2g:
            sg = g2g_sim(En, cand_loc, q_loc, beta=beta)
            g2g_list.append(zscore(sg))
        if do_pool:
            sp = pool_plda_scores_fast(Ev, cand_loc, q_loc, shrink=shrink, nc=10)
            pool_list.append(zscore(sp))
    res = {"cent": np.concatenate(cent_list, axis=0)}
    if do_g2g:
        res["g2g"] = np.concatenate(g2g_list, axis=0)
    if do_pool:
        res["pool"] = np.concatenate(pool_list, axis=0)
    return res


def eval_scorer(name, S31, S32, A, B, v6_base, q_mask31=None, q_mask32=None):
    """Evaluate single (N,400) or multi-column (N,400,m) teacher scorer strictly paired vs exact v6."""
    is_multi = (S31.ndim == 3)
    if not is_multi:
        S31_z = zscore(S31)
        S32_z = zscore(S32)
        extra31 = S31_z[..., None]
        extra32 = S32_z[..., None]
        out = {
            "standalone_s31": metric_summary(rr(S31_z, A.ans), top1(S31_z, A.ans), A.sizes),
            "standalone_s32": metric_summary(rr(S32_z, B.ans), top1(S32_z, B.ans), B.sizes),
        }
        us = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
        r_d3_31 = rr(A.d3, A.ans)
        r_d3_32 = rr(B.d3, B.ans)
        S_d3_oof = np.zeros_like(S31_z)
        for k in range(5):
            tr = A.fold != k
            te = A.fold == k
            best_u = max(us, key=lambda u: rr(A.d3[tr] + u * S31_z[tr], A.ans[tr]).mean())
            S_d3_oof[te] = A.d3[te] + best_u * S31_z[te]
        best_u_all = max(us, key=lambda u: rr(A.d3 + u * S31_z, A.ans).mean())
        out["d3_plus_T"] = {
            "s31_oof_rr": round(float(rr(S_d3_oof, A.ans).mean()), 6),
            "d_d3_s31": round(float((rr(S_d3_oof, A.ans) - r_d3_31).mean()), 6),
            "s32_frozen_rr": round(float(rr(B.d3 + best_u_all * S32_z, B.ans).mean()), 6),
            "d_d3_s32": round(float((rr(B.d3 + best_u_all * S32_z, B.ans) - r_d3_32).mean()), 6),
            "best_u_s31": float(best_u_all),
        }
    else:
        extra31 = np.stack([zscore(S31[..., j]) for j in range(S31.shape[-1])], axis=-1)
        extra32 = np.stack([zscore(S32[..., j]) for j in range(S32.shape[-1])], axis=-1)
        eq31 = zscore(extra31.mean(-1))
        eq32 = zscore(extra32.mean(-1))
        out = {
            "standalone_s31": metric_summary(rr(eq31, A.ans), top1(eq31, A.ans), A.sizes),
            "standalone_s32": metric_summary(rr(eq32, B.ans), top1(eq32, B.ans), B.sizes),
        }

    X31 = np.concatenate([A.X_v6, extra31], axis=-1).astype(np.float32)
    X32 = np.concatenate([B.X_v6, extra32], axis=-1).astype(np.float32)
    m_extra = extra31.shape[-1]
    w_warm = np.concatenate([v6_base["w_v6"], np.zeros(m_extra, dtype=np.float32)])

    S_oof31 = np.zeros((A.N, 400), np.float32)
    S_oof31_cl = np.zeros((A.N, 400), np.float32)
    hub_folds = []
    for k in range(5):
        tr = np.flatnonzero(A.fold != k)
        te = np.flatnonzero(A.fold == k)
        P_cl, P_ch = fit_v6_both(X31, A.ans, A.pool, tr, w_init=w_warm)
        S_oof31_cl[te] = apply_v6_pipeline(X31, A.pool, te, P_cl)
        S_oof31[te] = apply_v6_pipeline(X31, A.pool, te, P_ch)
        hub_folds.append(list(P_ch["hub"]))

    P_all31_cl, P_all31_ch = fit_v6_both(X31, A.ans, A.pool, np.arange(A.N), w_init=w_warm)
    S_frz32_cl = apply_v6_pipeline(X32, B.pool, np.arange(B.N), P_all31_cl)
    S_frz32 = apply_v6_pipeline(X32, B.pool, np.arange(B.N), P_all31_ch)

    S_oof32 = np.zeros((B.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(B.fold != k)
        te = np.flatnonzero(B.fold == k)
        _, P_ch = fit_v6_both(X32, B.ans, B.pool, tr, w_init=w_warm)
        S_oof32[te] = apply_v6_pipeline(X32, B.pool, te, P_ch)

    r31, t31 = rr(S_oof31, A.ans), top1(S_oof31, A.ans)
    r32, t32 = rr(S_frz32, B.ans), top1(S_frz32, B.ans)
    r32o, t32o = rr(S_oof32, B.ans), top1(S_oof32, B.ans)

    out["v6_clhub_s31_oof"] = paired_summary(r31, t31, v6_base["r31"], v6_base["t31"], A.sizes, A.apl)
    out["v6_clhub_s32_frozen"] = paired_summary(r32, t32, v6_base["r32"], v6_base["t32"], B.sizes, B.apl)
    out["v6_clhub_s32_oof"] = paired_summary(r32o, t32o, v6_base["r32o"], v6_base["t32o"], B.sizes, B.apl)
    out["v6_cl_only_s31_oof"] = paired_summary(
        rr(S_oof31_cl, A.ans), top1(S_oof31_cl, A.ans), v6_base["r31_cl"], v6_base["t31_cl"], A.sizes, A.apl
    )
    out["v6_cl_only_s32_frozen"] = paired_summary(
        rr(S_frz32_cl, B.ans), top1(S_frz32_cl, B.ans), v6_base["r32_cl"], v6_base["t32_cl"], B.sizes, B.apl
    )
    w_t_val = np.round(P_all31_ch["w"][5:], 4).tolist()
    out["params31"] = {
        "w": np.round(P_all31_ch["w"], 4).tolist(),
        "w_teacher": w_t_val[0] if m_extra == 1 else w_t_val,
        "hub": list(P_all31_ch["hub"]),
        "hub_folds": hub_folds,
    }

    if q_mask31 is not None and q_mask32 is not None:
        d31 = (r31 - v6_base["r31"])[q_mask31]
        d32 = (r32 - v6_base["r32"])[q_mask32]
        out["covered_slice"] = {
            "n_q31": int(q_mask31.sum()),
            "d_rr_s31": round(float(d31.mean()), 6),
            "se_s31": round(float(d31.std() / math.sqrt(len(d31))), 6),
            "n_q32": int(q_mask32.sum()),
            "d_rr_s32": round(float(d32.mean()), 6),
            "se_s32": round(float(d32.std() / math.sqrt(len(d32))), 6),
        }

    s31 = out["v6_clhub_s31_oof"]
    s32 = out["v6_clhub_s32_frozen"]
    st = out["standalone_s31"]
    log(
        f"  [{name:26s}] alone rr={st['rr']:.4f} top1={st['top1']:.4f} | "
        f"s31-OOF {s31['rr']:.4f} ({s31['d_rr']:+.4f}±{s31['se_rr']:.4f}, {s31['z_rr']:+.1f}SE) | "
        f"s32-FRZ {s32['rr']:.4f} ({s32['d_rr']:+.4f}±{s32['se_rr']:.4f}, {s32['z_rr']:+.1f}SE) | "
        f"w_T={out['params31']['w_teacher']}"
    )
    return out


def eval_feature_block(label, get_batch_fn, Zv, g_to_row, tg, player, A, B, v6_base, full_suite=True, do_raw_pool=False, do_pca=False):
    d = Zv.shape[1]
    t0 = time.time()
    Sw, Sb, mu0 = fit_sw_sb_chunked(get_batch_fn, tg, player, d, reg=1e-2, sb_floor=1e-6)
    W_lda, lam = compute_fisher_lda(Sw, Sb, mu0)
    log(
        f"Block {label} (d={d}): Sw/Sb + Fisher-LDA fitted in {time.time() - t0:.1f}s "
        f"(top5 eigvals: {np.round(lam[:5], 3).tolist()}, >0.1: {int((lam > 0.1).sum())}, >0.05: {int((lam > 0.05).sum())})"
    )

    results = {}
    scores_31 = {}
    scores_32 = {}

    S31 = plda_scores_dense(Zv, g_to_row, Sw, Sb, mu0, A.pools)
    S32 = plda_scores_dense(Zv, g_to_row, Sw, Sb, mu0, B.pools)
    results[f"{label}_plda_full"] = eval_scorer(f"{label}_plda_full", S31, S32, A, B, v6_base)
    scores_31["plda_full"], scores_32["plda_full"] = S31, S32

    ks = [k for k in ((128, 256) if full_suite else (128,)) if k <= d]
    if not ks:
        ks = [d]
    Ev_centered = Zv.astype(np.float64) - mu0[None, :]
    for k in ks:
        Ev_k = (Ev_centered @ W_lda[:, :k]).astype(np.float32)
        S31_dp = plda_scores_diag_lda(Ev_k, g_to_row, lam[:k], A.pools)
        S32_dp = plda_scores_diag_lda(Ev_k, g_to_row, lam[:k], B.pools)
        results[f"{label}_lda{k}_plda"] = eval_scorer(f"{label}_lda{k}_plda", S31_dp, S32_dp, A, B, v6_base)
        scores_31[f"lda{k}_plda"], scores_32[f"lda{k}_plda"] = S31_dp, S32_dp

        if k == ks[0]:
            cgp31 = cent_g2g_pool_scores(Ev_k, g_to_row, A.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=full_suite)
            cgp32 = cent_g2g_pool_scores(Ev_k, g_to_row, B.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=full_suite)
            mnames = ("cent", "g2g", "pool") if full_suite else ("cent", "pool")
            for mname in mnames:
                key = f"{label}_lda{k}_{mname}"
                results[key] = eval_scorer(key, cgp31[mname], cgp32[mname], A, B, v6_base)
                scores_31[f"lda{k}_{mname}"], scores_32[f"lda{k}_{mname}"] = cgp31[mname], cgp32[mname]

            mix31 = zscore((scores_31["plda_full"] + cgp31["pool"] + cgp31["cent"]) / 3.0)
            mix32 = zscore((scores_32["plda_full"] + cgp32["pool"] + cgp32["cent"]) / 3.0)
            results[f"{label}_mix"] = eval_scorer(f"{label}_mix", mix31, mix32, A, B, v6_base)
            scores_31["mix"], scores_32["mix"] = mix31, mix32

    if do_raw_pool:
        rp31 = [zscore(pool_plda_scores_fast(Zv, [g_to_row[c] for c in p["cand"]], [g_to_row[g] for g in p["q"]], 0.5, 10)) for p in A.pools]
        rp32 = [zscore(pool_plda_scores_fast(Zv, [g_to_row[c] for c in p["cand"]], [g_to_row[g] for g in p["q"]], 0.5, 10)) for p in B.pools]
        S31_rp, S32_rp = np.concatenate(rp31, 0), np.concatenate(rp32, 0)
        results[f"{label}_raw_pool"] = eval_scorer(f"{label}_raw_pool", S31_rp, S32_rp, A, B, v6_base)

    if do_pca:
        St = Sw + Sb
        et, Ut = np.linalg.eigh((St + St.T) / 2.0)
        ord_t = np.argsort(et)[::-1][:128]
        et_k = np.clip(et[ord_t], 1e-6, None)
        W_pca = Ut[:, ord_t] * (et_k ** -0.5)
        Ep = (Ev_centered @ W_pca).astype(np.float32)
        p31 = cent_g2g_pool_scores(Ep, g_to_row, A.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)
        p32 = cent_g2g_pool_scores(Ep, g_to_row, B.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)
        results[f"{label}_pca128_cent"] = eval_scorer(f"{label}_pca128_cent", p31["cent"], p32["cent"], A, B, v6_base)
        results[f"{label}_pca128_pool"] = eval_scorer(f"{label}_pca128_pool", p31["pool"], p32["pool"], A, B, v6_base)

    return results, scores_31, scores_32, lam[:20].tolist()


def main():
    log(f"Starting Track G4 CPU pilot (threads={TH})")
    meta = np.load(os.path.join(ROOT, "data/proc/meta.npz"))
    player = meta["player"]
    n_all = len(player)
    V = load_val()
    isv = np.zeros(player.max() + 1, dtype=bool)
    isv[V["val_players"]] = True
    tg = np.flatnonzero(~isv[player])
    assert not isv[player[tg]].any()
    log(f"Train non-val games: {len(tg)}, players: {len(np.unique(player[tg]))}")

    vg = np.asarray(np.load(os.path.join(ROOT, "runs/HSL_final/seqH_big_v2.npz"))["games"])
    v5_embs = []
    for m in ("f_s0", "f_s1", "f_s2", "f_s3mn"):
        e = np.load(os.path.join(ROOT, f"runs/HSL_v5/final/{m}.npz"))
        v5_embs.append(sx.l2tab(n_all, e["games"], e["emb"]))
    A = ValSplit(31, os.path.join(ROOT, "runs/HSL_fuse/cache31.npz"), vg, player, n_all, v5_embs)
    B = ValSplit(32, os.path.join(ROOT, "runs/HSL_fuse/cache32.npz"), vg, player, n_all, v5_embs)
    del v5_embs
    gc.collect()

    S_v6_oof31 = np.zeros((A.N, 400), np.float32)
    S_v6_oof31_cl = np.zeros((A.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(A.fold != k)
        te = np.flatnonzero(A.fold == k)
        P_cl, P_ch = fit_v6_both(A.X_v6, A.ans, A.pool, tr)
        S_v6_oof31_cl[te] = apply_v6_pipeline(A.X_v6, A.pool, te, P_cl)
        S_v6_oof31[te] = apply_v6_pipeline(A.X_v6, A.pool, te, P_ch)
    P_v6_31_cl, P_v6_31_ch = fit_v6_both(A.X_v6, A.ans, A.pool, np.arange(A.N))
    S_v6_frz32_cl = apply_v6_pipeline(B.X_v6, B.pool, np.arange(B.N), P_v6_31_cl)
    S_v6_frz32 = apply_v6_pipeline(B.X_v6, B.pool, np.arange(B.N), P_v6_31_ch)
    S_v6_oof32 = np.zeros((B.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(B.fold != k)
        te = np.flatnonzero(B.fold == k)
        _, P_ch = fit_v6_both(B.X_v6, B.ans, B.pool, tr)
        S_v6_oof32[te] = apply_v6_pipeline(B.X_v6, B.pool, te, P_ch)

    v6_base = {
        "r31": rr(S_v6_oof31, A.ans),
        "t31": top1(S_v6_oof31, A.ans),
        "r32": rr(S_v6_frz32, B.ans),
        "t32": top1(S_v6_frz32, B.ans),
        "r32o": rr(S_v6_oof32, B.ans),
        "t32o": top1(S_v6_oof32, B.ans),
        "r31_cl": rr(S_v6_oof31_cl, A.ans),
        "t31_cl": top1(S_v6_oof31_cl, A.ans),
        "r32_cl": rr(S_v6_frz32_cl, B.ans),
        "t32_cl": top1(S_v6_frz32_cl, B.ans),
        "w_v6": P_v6_31_ch["w"].astype(np.float32),
    }

    log(
        f"REPRO CHECK: v5 s31={A.r_v5.mean():.4f} (exp 0.6569), s32={B.r_v5.mean():.4f} (exp 0.6461) | "
        f"v6 s31-OOF={v6_base['r31'].mean():.4f} (exp 0.6666), s32-FRZ={v6_base['r32'].mean():.4f} (exp 0.6517), "
        f"s32-OOF={v6_base['r32o'].mean():.4f} (exp 0.6519)"
    )
    assert abs(A.r_v5.mean() - 0.6569) < 0.0002, f"v5 s31 mismatch: {A.r_v5.mean()}"
    assert abs(B.r_v5.mean() - 0.6461) < 0.0002, f"v5 s32 mismatch: {B.r_v5.mean()}"
    assert abs(v6_base["r31"].mean() - 0.66665) < 0.0002, f"v6 s31 mismatch: {v6_base['r31'].mean()}"
    assert abs(v6_base["r32"].mean() - 0.65175) < 0.0002, f"v6 s32 mismatch: {v6_base['r32'].mean()}"

    vgs_all = np.unique(
        np.concatenate(
            [np.concatenate(list(p["cand"]) + list(p["q"])) for p in A.pools + B.pools]
        )
    )
    assert isv[player[vgs_all]].all()
    g_to_row = np.full(n_all, -1, dtype=np.int32)
    g_to_row[vgs_all] = np.arange(len(vgs_all), dtype=np.int32)
    log(f"Unique val games across seed-31 U seed-32: {len(vgs_all)}")

    output = {
        "baselines": {
            "d3_s31": metric_summary(rr(A.d3, A.ans), top1(A.d3, A.ans), A.sizes),
            "d3_s32": metric_summary(rr(B.d3, B.ans), top1(B.d3, B.ans), B.sizes),
            "plda_f2_s31": metric_summary(rr(A.F["plda_f2"], A.ans), top1(A.F["plda_f2"], A.ans), A.sizes),
            "plda_f2_s32": metric_summary(rr(B.F["plda_f2"], B.ans), top1(B.F["plda_f2"], B.ans), B.sizes),
            "mlp_g2g_s31": metric_summary(rr(A.F["mlp_g2g"], A.ans), top1(A.F["mlp_g2g"], A.ans), A.sizes),
            "seq_cent_s31": metric_summary(rr(A.cent, A.ans), top1(A.cent, A.ans), A.sizes),
            "v5_s31": metric_summary(A.r_v5, A.t1_v5, A.sizes),
            "v5_s32": metric_summary(B.r_v5, B.t1_v5, B.sizes),
            "v6_s31_oof": metric_summary(v6_base["r31"], v6_base["t31"], A.sizes),
            "v6_s32_frozen": metric_summary(v6_base["r32"], v6_base["t32"], B.sizes),
            "v6_s32_oof": metric_summary(v6_base["r32o"], v6_base["t32o"], B.sizes),
            "v6_cl_only_s31_oof": metric_summary(v6_base["r31_cl"], v6_base["t31_cl"], A.sizes),
            "v6_cl_only_s32_frozen": metric_summary(v6_base["r32_cl"], v6_base["t32_cl"], B.sizes),
            "v6_params31": {"w": np.round(P_v6_31_ch["w"], 4).tolist(), "hub": list(P_v6_31_ch["hub"])},
        },
        "models": {},
        "eigvals_top20": {},
    }

    fdir = os.path.join(ROOT, "ext/strength_predict-artifacts/features")

    # =========================================================================
    # BLOCK (a): v2_f35 (805d, 100% train/val coverage)
    # =========================================================================
    pf35 = pq.ParquetFile(os.path.join(fdir, "v2_f35.parquet"))
    cols35 = [c for c in pf35.schema_arrow.names if c not in ("gidx", "nply")]
    log(f"Loading v2_f35.parquet ({len(cols35)} cols)...")
    Z_f35, _ = load_standardized_parquet(os.path.join(fdir, "v2_f35.parquet"), cols35, tg, vgs_all, n_all)
    Zv_f35 = Z_f35[vgs_all].copy()
    log("Loaded & standardized v2_f35")

    res_a, sc31_a, sc32_a, eig_a = eval_feature_block(
        "f35", lambda idx: Z_f35[idx], Zv_f35, g_to_row, tg, player, A, B, v6_base,
        full_suite=True, do_raw_pool=True, do_pca=True,
    )
    output["models"].update(res_a)
    output["eigvals_top20"]["f35"] = [round(x, 4) for x in eig_a]

    # =========================================================================
    # BLOCK (d): Compact Teacher Subsets & Feature-Group Ablations (from Z_f35)
    # =========================================================================
    anchor8_teachers = {"D/model1", "C/model1", "B/model2", "A/model1", "1D/model1", "2D/model1", "4D/model1", "6D/model1"}
    strong9_teachers = {"3D/model3", "4D/model1", "4D/model2", "5D/model1", "5D/model2", "6D/model1", "6D/model2", "6D/model3", "6D/model4"}
    policy_prefixes = {"a", "la", "las", "lr", "top1", "la_p1", "la_p2", "la_p3", "q", "lq", "lqs", "pn", "qn"}
    value_prefixes = {"v", "vs", "v_p1", "v_p2", "v_p3", "dv", "adv", "vrel", "sm", "smq"}

    def teacher_of(col):
        for p in sorted(policy_prefixes | value_prefixes, key=len, reverse=True):
            if col.startswith(p + "_"):
                return col[len(p) + 1:], p
        raise ValueError(f"Unrecognized col {col}")

    idx_anchor8 = np.array([j for j, c in enumerate(cols35) if teacher_of(c)[0] in anchor8_teachers])
    idx_strong9 = np.array([j for j, c in enumerate(cols35) if teacher_of(c)[0] in strong9_teachers])
    idx_policy = np.array([j for j, c in enumerate(cols35) if teacher_of(c)[1] in policy_prefixes])
    idx_value = np.array([j for j, c in enumerate(cols35) if teacher_of(c)[1] in value_prefixes])

    for sname, cidx in [
        ("f35_anchor8", idx_anchor8),
        ("f35_strong9", idx_strong9),
        ("f35_policy", idx_policy),
        ("f35_value", idx_value),
    ]:
        log(f"Subset {sname}: {len(cidx)} cols")
        res_s, _, _, eig_s = eval_feature_block(
            sname, lambda idx, ci=cidx: Z_f35[idx][:, ci], Zv_f35[:, cidx], g_to_row, tg, player, A, B, v6_base,
            full_suite=False,
        )
        output["models"].update(res_s)
        output["eigvals_top20"][sname] = [round(x, 4) for x in eig_s]

    # =========================================================================
    # BLOCK (b): v2_f35_opponent (805d) + Joint (1610d) + Diff (805d)
    # =========================================================================
    log("Loading v2_f35_opponent.parquet (805 cols)...")
    Z_opp, _ = load_standardized_parquet(os.path.join(fdir, "v2_f35_opponent.parquet"), cols35, tg, vgs_all, n_all)
    Zv_opp = Z_opp[vgs_all].copy()
    log("Loaded & standardized v2_f35_opponent")

    res_opp, sc31_opp, sc32_opp, eig_opp = eval_feature_block(
        "opp35", lambda idx: Z_opp[idx], Zv_opp, g_to_row, tg, player, A, B, v6_base, full_suite=False
    )
    output["models"].update(res_opp)
    output["eigvals_top20"]["opp35"] = [round(x, 4) for x in eig_opp]

    res_diff, _, _, eig_diff = eval_feature_block(
        "diff35", lambda idx: Z_f35[idx] - Z_opp[idx], Zv_f35 - Zv_opp, g_to_row, tg, player, A, B, v6_base, full_suite=False
    )
    output["models"].update(res_diff)
    output["eigvals_top20"]["diff35"] = [round(x, 4) for x in eig_diff]

    Zv_joint = np.concatenate([Zv_f35, Zv_opp], axis=1)
    res_j, sc31_j, sc32_j, eig_j = eval_feature_block(
        "joint1610",
        lambda idx: np.concatenate([Z_f35[idx], Z_opp[idx]], axis=1),
        Zv_joint,
        g_to_row,
        tg,
        player,
        A,
        B,
        v6_base,
        full_suite=True,
    )
    output["models"].update(res_j)
    output["eigvals_top20"]["joint1610"] = [round(x, 4) for x in eig_j]

    # Multi-feature & combined stacks into v6
    combo31 = zscore((sc31_j["plda_full"] + sc31_j["lda128_pool"] + sc31_j["lda128_cent"] + sc31_a["plda_full"]) / 4.0)
    combo32 = zscore((sc32_j["plda_full"] + sc32_j["lda128_pool"] + sc32_j["lda128_cent"] + sc32_a["plda_full"]) / 4.0)
    output["models"]["f35_joint_supermix"] = eval_scorer("f35_joint_supermix", combo31, combo32, A, B, v6_base)

    # 2-feature stack: [joint1610_plda_full, joint1610_lda128_pool]
    S31_2f = np.stack([sc31_j["plda_full"], sc31_j["lda128_pool"]], axis=-1)
    S32_2f = np.stack([sc32_j["plda_full"], sc32_j["lda128_pool"]], axis=-1)
    output["models"]["joint1610_2feat_plda_pool"] = eval_scorer("joint1610_2feat_plda_pool", S31_2f, S32_2f, A, B, v6_base)

    # 2-feature stack: [f35_mix, opp35_mix]
    S31_2s = np.stack([sc31_a["mix"], sc31_opp["mix"]], axis=-1)
    S32_2s = np.stack([sc32_a["mix"], sc32_opp["mix"]], axis=-1)
    output["models"]["f35_plus_opp_2feat"] = eval_scorer("f35_plus_opp_2feat", S31_2s, S32_2s, A, B, v6_base)

    del Z_opp, Zv_opp, Zv_joint
    gc.collect()

    # =========================================================================
    # BLOCK (c): v2_m45_snapshot (1035d = 805 base35 + 230 extra10)
    # =========================================================================
    pf45 = pq.ParquetFile(os.path.join(fdir, "v2_m45_snapshot.parquet"))
    cols45 = [c for c in pf45.schema_arrow.names if c not in ("gidx", "nply")]
    extra10_cols = [c for c in cols45 if c not in set(cols35)]
    log(f"Loading v2_m45_snapshot.parquet ({len(cols45)} cols, {len(extra10_cols)} extra10 cols)...")
    Z_m45, (g45_tr, pos45) = load_standardized_parquet(
        os.path.join(fdir, "v2_m45_snapshot.parquet"), cols45, tg, vgs_all, n_all
    )
    have45 = pos45 >= 0
    tg45 = tg[have45[tg]]
    log(f"Loaded v2_m45_snapshot: non-val train covered={len(tg45)}")

    idx_e10 = np.array([cols45.index(c) for c in extra10_cols])
    Sw_e10, Sb_e10, mu0_e10 = fit_sw_sb_chunked(
        lambda idx: Z_m45[pos45[idx]][:, idx_e10], tg45, player, len(idx_e10), reg=1e-2, sb_floor=1e-6
    )
    W_e10, lam_e10 = compute_fisher_lda(Sw_e10, Sb_e10, mu0_e10)
    k_e10 = min(128, len(idx_e10))
    Ev_e10_full = np.zeros((n_all, k_e10), dtype=np.float32)
    vg45_ids = vgs_all[have45[vgs_all]]
    Ev_e10_full[vg45_ids] = ((Z_m45[pos45[vg45_ids]][:, idx_e10].astype(np.float64) - mu0_e10[None, :]) @ W_e10[:, :k_e10]).astype(np.float32)

    S31_e10 = plda_scores_diag_masked(Ev_e10_full, have45, lam_e10[:k_e10], A.pools)
    S32_e10 = plda_scores_diag_masked(Ev_e10_full, have45, lam_e10[:k_e10], B.pools)

    qmask31 = np.array([bool(have45[g].all()) for p in A.pools for g in p["q"]], dtype=bool)
    qmask32 = np.array([bool(have45[g].all()) for p in B.pools for g in p["q"]], dtype=bool)
    output["models"]["extra10_masked_plda"] = eval_scorer("extra10_masked_plda", S31_e10, S32_e10, A, B, v6_base, qmask31, qmask32)

    S31_m45j = zscore(sc31_a["mix"] + 0.5 * S31_e10)
    S32_m45j = zscore(sc32_a["mix"] + 0.5 * S32_e10)
    output["models"]["f35_plus_extra10_masked"] = eval_scorer("f35_plus_extra10_masked", S31_m45j, S32_m45j, A, B, v6_base, qmask31, qmask32)
    output["eigvals_top20"]["extra10"] = [round(x, 4) for x in lam_e10[:20]]

    # C2: 100%-covered m45 sub-benchmark (346 eligible val players)
    vg45 = vg[have45[vg]]
    pools_m45, ne_m45 = sx.build_pools(vg45, player, 31, 8, 500, 10, [1, 2, 3, 5], 400)
    ans_m45 = np.concatenate([p["ans"] for p in pools_m45])
    sizes_m45 = np.concatenate([p["sizes"] for p in pools_m45])
    vgs_m45 = np.unique(np.concatenate([np.concatenate(list(p["cand"]) + list(p["q"])) for p in pools_m45]))
    g2r_m45 = np.full(n_all, -1, dtype=np.int32)
    g2r_m45[vgs_m45] = np.arange(len(vgs_m45), dtype=np.int32)
    log(f"Built 100%-covered vg_m45 sub-benchmark: eligible={ne_m45} val players, {len(ans_m45)} questions, {len(vgs_m45)} unique games")

    idx_b35_in_45 = np.array([cols45.index(c) for c in cols35])
    m45_bench = {"eligible_val_players": int(ne_m45), "n_questions": int(len(ans_m45)), "n_cand": int(len(pools_m45[0]["cand"])), "models": {}}

    def eval_m45_sub(tag, get_fn, Zv_sub, tg_sub):
        d_s = Zv_sub.shape[1]
        Sw_s, Sb_s, mu0_s = fit_sw_sb_chunked(get_fn, tg_sub, player, d_s, reg=1e-2, sb_floor=1e-6)
        W_s, lam_s = compute_fisher_lda(Sw_s, Sb_s, mu0_s)
        S_full = plda_scores_dense(Zv_sub, g2r_m45, Sw_s, Sb_s, mu0_s, pools_m45)
        k_s = min(128, d_s)
        Ev_s = ((Zv_sub.astype(np.float64) - mu0_s[None, :]) @ W_s[:, :k_s]).astype(np.float32)
        S_lda = plda_scores_diag_lda(Ev_s, g2r_m45, lam_s[:k_s], pools_m45)
        cgp = cent_g2g_pool_scores(Ev_s, g2r_m45, pools_m45, beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)
        S_mix = zscore((S_full + cgp["pool"] + cgp["cent"]) / 3.0)
        entry = {
            "d": int(d_s),
            "n_train_games": int(len(tg_sub)),
            "plda_full": metric_summary(rr(S_full, ans_m45), top1(S_full, ans_m45), sizes_m45),
            "lda128_plda": metric_summary(rr(S_lda, ans_m45), top1(S_lda, ans_m45), sizes_m45),
            "lda128_cent": metric_summary(rr(cgp["cent"], ans_m45), top1(cgp["cent"], ans_m45), sizes_m45),
            "lda128_pool": metric_summary(rr(cgp["pool"], ans_m45), top1(cgp["pool"], ans_m45), sizes_m45),
            "mix": metric_summary(rr(S_mix, ans_m45), top1(S_mix, ans_m45), sizes_m45),
            "top5_eigvals": [round(float(x), 3) for x in lam_s[:5]],
        }
        m45_bench["models"][tag] = entry
        log(
            f"  [vg_m45 100%-cov {tag:18s}] plda_full rr={entry['plda_full']['rr']:.4f} top1={entry['plda_full']['top1']:.4f} | "
            f"mix rr={entry['mix']['rr']:.4f} top1={entry['mix']['top1']:.4f}"
        )

    eval_m45_sub("base35_294k", lambda idx: Z_m45[pos45[idx]][:, idx_b35_in_45], Z_m45[pos45[vgs_m45]][:, idx_b35_in_45], tg45)
    eval_m45_sub("extra10_294k", lambda idx: Z_m45[pos45[idx]][:, idx_e10], Z_m45[pos45[vgs_m45]][:, idx_e10], tg45)
    eval_m45_sub("m45_all_294k", lambda idx: Z_m45[pos45[idx]], Z_m45[pos45[vgs_m45]], tg45)
    eval_m45_sub("base35_846k", lambda idx: Z_f35[idx], Z_f35[vgs_m45], tg)

    gf2 = np.load(os.path.join(ROOT, "runs/HSL_feats/gf2_target.npz"))
    m_gf = gf2["gidx"] < n_all
    gids_gf, Fm_gf = gf2["gidx"][m_gf], gf2["F"][m_gf]
    pos_gf = np.full(n_all, -1, dtype=np.int32)
    pos_gf[gids_gf] = np.arange(len(gids_gf), dtype=np.int32)
    assert (pos_gf[vgs_m45] >= 0).all()
    tg_gf = gids_gf[~isv[player[gids_gf]]]
    tr_rows_gf = pos_gf[tg_gf]
    mu_gf = Fm_gf[tr_rows_gf].mean(0)
    sd_gf = Fm_gf[tr_rows_gf].std(0) + 1e-6
    Z_gf = ((Fm_gf - mu_gf) / sd_gf).astype(np.float32)
    eval_m45_sub("humansl_f2_228k", lambda idx: Z_gf[pos_gf[idx]], Z_gf[pos_gf[vgs_m45]], tg_gf)

    output["m45_full_coverage_subbenchmark"] = m45_bench
    output["total_elapsed_s"] = round(time.time() - T0, 1)
    log(f"DONE in {output['total_elapsed_s']}s")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
