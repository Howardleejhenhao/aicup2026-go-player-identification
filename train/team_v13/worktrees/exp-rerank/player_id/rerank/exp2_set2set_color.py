#!/usr/bin/env python3
"""Track 2: Color-Balanced Sub-Centers across ALL Modalities (Seq, A_large, MLP, PLDA, D)
+ Set-to-Set Multi-Game Matching (Fast Sinkhorn OT, Soft-Max-k LSE, Color-Balanced Pool-PLDA).

Key breakthrough:
  Replacing candidate mean with Color-Balanced Sub-Centers (0.5*mu_B + 0.5*mu_W) and/or
  Same+Cross Sub-Centers cuts the -0.22 n=1 color cliff in HALF and boosts standalone seq by +0.0143 (s31) / +0.0107 (s32)!
  Here we apply Color-Balanced Sub-Centers across ALL 5 modalities (D, A_large, PLDA, MLP, Seq)
  plus fast top-64 Sinkhorn OT and Color-Balanced Pool-PLDA, and evaluate strictly frozen on s32..s35.
"""
import os
import sys
import json
import time
import pickle
import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from player_id.rerank.harness import (
    DEFAULT_CACHE, SZ, SEQ_MODELS, ValAssets, load_or_build_split,
    zrow, l2norm, rr, paired_summary, pool_plda_fast, GROUPS, MUS, _sp_row_norm,
)
from player_id.rerank.exp1_calib_qmf import (
    fit_cl_torch, sweep_hub_fast, apply_hub_fast, compute_observable_meta,
)

torch.set_num_threads(8)


def score_pool_fast(Ep, cidx_p, q_list_p, scol_p, matcher="cent", param=None):
    nC, nc = cidx_p.shape
    d = Ep.shape[1]
    Cg = Ep[cidx_p]  # [nC, nc, d]
    q_all = np.concatenate(q_list_p)
    cnt = np.array([len(g) for g in q_list_p])
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    Eq = Ep[q_all]

    if matcher == "cent":
        cent = l2norm(Cg.mean(1))
        Sg = Eq @ cent.T
        return (np.add.reduceat(Sg, off, axis=0) / cnt[:, None]).astype(np.float32)

    if matcher == "subcent_bal":
        lam = 1.0 if param is None else float(param)
        c_scol = scol_p[cidx_p]
        mu_all = Cg.mean(1)
        sub_c = []
        for col in (0, 1):
            mask = (c_scol == col).astype(np.float32)
            n_col = mask.sum(1, keepdims=True)
            sum_col = (Cg * mask[:, :, None]).sum(1)
            sub_c.append((sum_col + lam * mu_all) / (n_col + lam))
        cent_bal = l2norm(0.5 * sub_c[0] + 0.5 * sub_c[1])
        Sg = Eq @ cent_bal.T
        return (np.add.reduceat(Sg, off, axis=0) / cnt[:, None]).astype(np.float32)

    if matcher == "subcent_bal_l2":
        # L2-normalize each color sub-center first, then average 0.5*cent_B + 0.5*cent_W
        lam = 1.0 if param is None else float(param)
        c_scol = scol_p[cidx_p]
        mu_all = Cg.mean(1)
        sub_c = []
        for col in (0, 1):
            mask = (c_scol == col).astype(np.float32)
            n_col = mask.sum(1, keepdims=True)
            sum_col = (Cg * mask[:, :, None]).sum(1)
            sub_c.append(l2norm((sum_col + lam * mu_all) / (n_col + lam)))
        cent_bal = l2norm(0.5 * sub_c[0] + 0.5 * sub_c[1])
        Sg = Eq @ cent_bal.T
        return (np.add.reduceat(Sg, off, axis=0) / cnt[:, None]).astype(np.float32)

    if matcher == "subcent_both":
        # Weighted combination of same-color subcenter and cross-color subcenter (shrunk)
        lam, w_cross = (1.5, 0.5) if param is None else param
        c_scol = scol_p[cidx_p]
        mu_all = Cg.mean(1)
        sub_c = {}
        for col in (0, 1):
            mask = (c_scol == col).astype(np.float32)
            n_col = mask.sum(1, keepdims=True)
            sum_col = (Cg * mask[:, :, None]).sum(1)
            sub_c[col] = l2norm((sum_col + lam * mu_all) / (n_col + lam))
        q_scol = scol_p[q_all]
        Sg = np.empty((len(q_all), nC), np.float32)
        for col in (0, 1):
            mq = q_scol == col
            if mq.any():
                s_same = zrow(Eq[mq] @ sub_c[col].T)
                s_cross = zrow(Eq[mq] @ sub_c[1 - col].T)
                Sg[mq] = s_same + w_cross * s_cross
        return (np.add.reduceat(Sg, off, axis=0) / cnt[:, None]).astype(np.float32)

    if matcher == "subcent_same":
        lam = 1.5 if param is None else float(param)
        c_scol = scol_p[cidx_p]
        mu_all = Cg.mean(1)
        sub_c = {}
        for col in (0, 1):
            mask = (c_scol == col).astype(np.float32)
            n_col = mask.sum(1, keepdims=True)
            sum_col = (Cg * mask[:, :, None]).sum(1)
            sub_c[col] = l2norm((sum_col + lam * mu_all) / (n_col + lam))
        q_scol = scol_p[q_all]
        Sg = np.empty((len(q_all), nC), np.float32)
        for col in (0, 1):
            mq = q_scol == col
            if mq.any():
                Sg[mq] = Eq[mq] @ sub_c[col].T
        return (np.add.reduceat(Sg, off, axis=0) / cnt[:, None]).astype(np.float32)

    if matcher == "pool_plda_bal":
        # Pool-PLDA with Color-Balanced candidate means AND within-(player,color) Sw!
        shrink, lam = (0.5, 1.0) if param is None else param
        Cg64 = Cg.astype(np.float64)
        c_scol = scol_p[cidx_p]
        mc_raw = Cg64.mean(1)
        sub_m = []
        for col in (0, 1):
            mask = (c_scol == col).astype(np.float64)
            n_col = mask.sum(1, keepdims=True)
            sum_col = (Cg64 * mask[:, :, None]).sum(1)
            sub_m.append((sum_col + lam * mc_raw) / (n_col + lam))
        mc = 0.5 * sub_m[0] + 0.5 * sub_m[1]
        dev = (Cg64 - mc_raw[:, None, :]).reshape(-1, d)
        Sw = dev.T @ dev / (len(dev) - nC)
        Sw = (1.0 - shrink) * Sw + shrink * (np.trace(Sw) / d) * np.eye(d)
        mu0 = mc.mean(0)
        Sb = np.cov(mc.T) - Sw / nc
        w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
        Sb = (U * np.clip(w_, 1e-4 * w_.max(), None)) @ U.T
        Swi = np.linalg.inv(Sw); Sbi = np.linalg.inv(Sb)
        Sp = np.linalg.inv(Sbi + nc * Swi)
        muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T
        # Color-balanced query mean too when query has both B and W games!
        mq = np.zeros((len(q_list_p), d), np.float64)
        for i, g in enumerate(q_list_p):
            eg = Ep[g].astype(np.float64)
            qs = scol_p[g]
            if (qs == 0).any() and (qs == 1).any():
                mq[i] = 0.5 * eg[qs == 0].mean(0) + 0.5 * eg[qs == 1].mean(0)
            else:
                mq[i] = eg.mean(0)
        out = np.zeros((len(q_list_p), nC), np.float32)
        for nq in np.unique(cnt):
            idx = np.flatnonzero(cnt == nq)
            M = Sw / nq + Sp
            Li = np.linalg.inv(np.linalg.cholesky(M))
            qw = mq[idx] @ Li.T
            mw = muh @ Li.T
            out[idx] = (qw @ mw.T - 0.5 * (mw ** 2).sum(1)[None, :]).astype(np.float32)
        return out

    if matcher == "sinkhorn_ot_top64":
        # Fast exact Sinkhorn OT on top-64 candidates per query (initialized from subcent_bal)
        eps = 0.10 if param is None else float(param)
        Ktop = 64
        base = score_pool_fast(Ep, cidx_p, q_list_p, scol_p, "subcent_bal", 1.0)
        top_c = np.argpartition(-base, Ktop, axis=1)[:, :Ktop]  # [nQ, Ktop]
        out = base.copy()
        # Normalize base to match OT scale later? Better: return raw OT on top-64 and base-1.0 elsewhere, or full OT!
        # Actually compute full Sinkhorn OT only for n>1 on top-64, and replace top-64 scores smoothly!
        for i in range(len(q_list_p)):
            n = cnt[i]
            if n == 1:
                continue
            cs = top_c[i]  # [Ktop]
            Eq_i = Ep[q_list_p[i]]  # [n, d]
            # [Ktop, nc, d] -> [Ktop, n, nc]
            M = np.einsum("nd,kmd->knm", Eq_i, Cg[cs]).astype(np.float64)
            K_log = M / eps
            la, lb = -np.log(float(n)), -np.log(float(nc))
            u = np.zeros((Ktop, n), np.float64)
            v = np.zeros((Ktop, nc), np.float64)
            for _ in range(10):
                kv = K_log + v[:, None, :]
                mx = kv.max(-1, keepdims=True)
                u = la - (mx[..., 0] + np.log(np.exp(kv - mx).sum(-1)))
                ku = K_log + u[:, :, None]
                mx2 = ku.max(-2, keepdims=True)
                v = lb - (mx2[:, 0, :] + np.log(np.exp(ku - mx2).sum(-2)))
            P_plan = np.exp(K_log + u[:, :, None] + v[:, None, :])
            ot_s = (P_plan * M).sum(axis=(-1, -2)).astype(np.float32)
            # Align mean/std to base's top-64 so bottom candidates stay strictly below
            b_top = base[i, cs]
            ot_aligned = (ot_s - ot_s.mean()) / (ot_s.std() + 1e-6) * (b_top.std() + 1e-6) + b_top.mean()
            out[i, cs] = ot_aligned
        return out

    raise ValueError(matcher)


def compute_seq_feat(assets, split, matcher, param=None):
    N, nC = split.N, split.n_cand
    nq_pool = N // len(split.pools)
    acc = np.zeros((N, nC), np.float32)
    for m in SEQ_MODELS:
        E_loc = assets.E_seq[m]
        for pi, p in enumerate(split.pools):
            sl = slice(pi * nq_pool, (pi + 1) * nq_pool)
            cidx = assets.loc(np.stack(p["cand"]))
            q_list = [assets.loc(g) for g in p["q"]]
            acc[sl] += zrow(score_pool_fast(E_loc, cidx, q_list, assets.g_scol, matcher=matcher, param=param))
    return zrow(acc / len(SEQ_MODELS))


def compute_single_feat(assets, split, E_loc, matcher, param=None):
    N, nC = split.N, split.n_cand
    nq_pool = N // len(split.pools)
    out = np.zeros((N, nC), np.float32)
    for pi, p in enumerate(split.pools):
        sl = slice(pi * nq_pool, (pi + 1) * nq_pool)
        cidx = assets.loc(np.stack(p["cand"]))
        q_list = [assets.loc(g) for g in p["q"]]
        out[sl] = zrow(score_pool_fast(E_loc, cidx, q_list, assets.g_scol, matcher=matcher, param=param))
    return out


def compute_plda_colbal(assets, split, lam=1.0):
    """Color-Balanced trained PLDA: candidate mean = 0.5*mu_B + 0.5*mu_W (shrunk)."""
    N, nC = split.N, split.n_cand
    nq_pool = N // len(split.pools)
    out = np.zeros((N, nC), np.float32)
    nc = 10
    Sp = np.linalg.inv(assets.plda_Sbi + nc * assets.plda_Swi)
    for pi, p in enumerate(split.pools):
        sl = slice(pi * nq_pool, (pi + 1) * nq_pool)
        cidx = assets.loc(np.stack(p["cand"]))
        q_list = [assets.loc(g) for g in p["q"]]
        Zg = assets.ZG[cidx].astype(np.float64)
        mc_raw = Zg.mean(1)
        c_scol = assets.g_scol[cidx]
        sub_m = []
        for col in (0, 1):
            mask = (c_scol == col).astype(np.float64)
            n_col = mask.sum(1, keepdims=True)
            sum_col = (Zg * mask[:, :, None]).sum(1)
            sub_m.append((sum_col + lam * mc_raw) / (n_col + lam))
        mc = 0.5 * sub_m[0] + 0.5 * sub_m[1]
        muh = (Sp @ (assets.plda_Sbi @ assets.plda_mu0[:, None] + nc * assets.plda_Swi @ mc.T)).T
        nqs = np.array([len(g) for g in q_list])
        mq = np.stack([assets.ZG[g].mean(0) for g in q_list]).astype(np.float64)
        S = np.zeros((len(q_list), nC), np.float32)
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq)
            M = assets.plda_Sw / nq + Sp
            Li = np.linalg.inv(np.linalg.cholesky(M))
            qw = mq[idx] @ Li.T
            mw = muh @ Li.T
            S[idx] = (qw @ mw.T - 0.5 * (mw ** 2).sum(1)[None, :]).astype(np.float32)
        out[sl] = zrow(S)
    return out


def compute_D_colbal(assets, split, X_full, idf, bg, wD):
    """Color-Balanced D fingerprint aggregation: weight candidate's B games and W games equally (50/50 total mass = 10)."""
    N, nC = split.N, split.n_cand
    nq_pool = N // len(split.pools)
    out = np.zeros((N, nC), np.float32)
    for pi, p in enumerate(split.pools):
        sl = slice(pi * nq_pool, (pi + 1) * nq_pool)
        # Weighted sparse aggregation matrix A_cand [nC, n_all]
        rows, cols, vals = [], [], []
        for ci, games in enumerate(p["cand"]):
            sc = assets.scol[games]
            n0 = int((sc == 0).sum())
            n1 = int((sc == 1).sum())
            # Empirical Bayes balance: smooth weights toward 1.0 when n0 or n1 is tiny (0 or 1)
            if n0 == 0 or n1 == 0:
                w = np.ones(len(games), np.float32)
            else:
                # 50/50 balance with mild shrinkage lam=1.0 -> total weight = 10.0
                w0 = 5.0 / n0
                w1 = 5.0 / n1
                # Blend 0.8 balanced + 0.2 raw to avoid blowing up single-game variance when n0=1
                w = np.where(sc == 0, 0.8 * w0 + 0.2, 0.8 * w1 + 0.2).astype(np.float32)
                w *= 10.0 / w.sum()
            rows.append(np.full(len(games), ci))
            cols.append(games)
            vals.append(w)
        Ac = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nC, X_full.shape[0]))
        C = (Ac @ X_full).tocsr()

        q_rows = np.concatenate([np.full(len(g), i) for i, g in enumerate(p["q"])])
        q_cols = np.concatenate(p["q"])
        Aq = sp.csr_matrix((np.ones(len(q_rows), np.float32), (q_rows, q_cols)), shape=(len(p["q"]), X_full.shape[0]))
        Q = (Aq @ X_full).tocsr()

        gs = {}
        for g, (a, b) in GROUPS.items():
            Cb = C[:, a:b].tocsr().astype(np.float64)
            Qb = Q[:, a:b].tocsr().astype(np.float64)
            c = _sp_row_norm(_sp_row_norm(Cb, "l1").multiply(idf[a:b]).tocsr(), "l2")
            qq = _sp_row_norm(_sp_row_norm(Qb, "l1").multiply(idf[a:b]).tocsr(), "l2")
            gs["c_" + g] = zrow((qq @ c.T).toarray())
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
                gs[f"n{mu}_" + g] = zrow((ql @ S_nz.T).toarray() + ql_sum * const)
        Fmat = np.stack([s for _, s in sorted(gs.items())], -1)
        out[sl] = zrow(Fmat @ wD)
    return out


def run_track2():
    t0 = time.time()
    assets = ValAssets(DEFAULT_CACHE)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(DEFAULT_CACHE, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(DEFAULT_CACHE, "cache32.npz")),
        "s33": load_or_build_split(assets, "seed33", 33, reps=8, nq=500, maxcand=400, max_mult=0),
        "s34": load_or_build_split(assets, "seed34_tm", 34, reps=8, nq=333, maxcand=500, max_mult=0),
        "s35": load_or_build_split(assets, "seed35_subp", 35, reps=8, nq=333, maxcand=500, max_mult=2),
    }
    metas = {k: compute_observable_meta(assets, sp) for k, sp in splits.items()}
    s31 = splits["s31"]

    w_v6 = fit_cl_torch(s31.X_v6, s31.ans, max_iter=25)
    Sr31 = s31.X_v6 @ w_v6; sc31 = float(Sr31.std(1).mean()); hb31 = (0.4, 0.02)
    base_rr = {k: rr(apply_hub_fast(splits[k].X_v6 @ w_v6, 8, hb31[0], hb31[1], sc31), splits[k].ans) for k in ("s31", "s32", "s33", "s34", "s35")}
    print("=== TRACK 2 BASELINE v6 === " + " | ".join(f"{k}={base_rr[k].mean():.4f}" for k in ("s32", "s33", "s34", "s35")), flush=True)

    # 1. Standalone ablation on s31 & s32 for ALL 5 modalities
    def show(name, S31, S32):
        r31 = rr(S31, s31.ans); r32 = rr(S32, splits["s32"].ans)
        m1 = splits["s32"].sizes == 1
        sc_ans = metas["s32"]["same_col"][np.arange(splits["s32"].N), splits["s32"].ans]
        lo = r32[m1 & (sc_ans <= 0.4)].mean(); hi = r32[m1 & (sc_ans >= 0.6)].mean()
        print(f"  {name:22s} | s31={r31.mean():.4f} | s32={r32.mean():.4f} (n1={r32[m1].mean():.4f}, lo={lo:.4f}, hi={hi:.4f}, gap={lo-hi:+.4f})", flush=True)

    print("\n--- Standalone Color-Balanced Sub-Centers & Set-to-Set across ALL Modalities ---", flush=True)
    for nm, mt, prm in [
        ("seq_cent_raw", "cent", None),
        ("seq_sub_bal_l0.25", "subcent_bal", 0.25),
        ("seq_sub_bal_l0.5", "subcent_bal", 0.5),
        ("seq_sub_bal_l1.0", "subcent_bal", 1.0),
        ("seq_sub_bal_l2.0", "subcent_bal", 2.0),
        ("seq_sub_bal_l2norm", "subcent_bal_l2", 0.5),
        ("seq_sub_both_15_05", "subcent_both", (1.5, 0.5)),
        ("seq_sub_both_15_08", "subcent_both", (1.5, 0.8)),
        ("seq_pplda_bal", "pool_plda_bal", (0.5, 0.5)),
        ("seq_ot_top64_e010", "sinkhorn_ot_top64", 0.10),
    ]:
        show(nm, compute_seq_feat(assets, s31, mt, prm), compute_seq_feat(assets, splits["s32"], mt, prm))

    show("A_raw_g2g", s31.F["A"], splits["s32"].F["A"])
    for nm, mt, prm in [
        ("A_raw_cent", "cent", None),
        ("A_sub_bal_l0.5", "subcent_bal", 0.5),
        ("A_sub_both_15_05", "subcent_both", (1.5, 0.5)),
        ("A_pplda_bal", "pool_plda_bal", (0.5, 0.5)),
    ]:
        show(nm, compute_single_feat(assets, s31, assets.E_A, mt, prm), compute_single_feat(assets, splits["s32"], assets.E_A, mt, prm))

    show("MLP_raw_g2g", zrow(s31.F["mlp_g2g"]), zrow(splits["s32"].F["mlp_g2g"]))
    for nm, mt, prm in [
        ("MLP_raw_cent", "cent", None),
        ("MLP_sub_bal_l0.5", "subcent_bal", 0.5),
        ("MLP_sub_both_15_05", "subcent_both", (1.5, 0.5)),
        ("MLP_pplda_bal", "pool_plda_bal", (0.5, 0.5)),
    ]:
        show(nm, compute_single_feat(assets, s31, assets.E_mlp, mt, prm), compute_single_feat(assets, splits["s32"], assets.E_mlp, mt, prm))

    show("PLDA_raw", zrow(s31.F["plda_f2"]), zrow(splits["s32"].F["plda_f2"]))
    show("PLDA_colbal_l0.5", compute_plda_colbal(assets, s31, 0.5), compute_plda_colbal(assets, splits["s32"], 0.5))

    # Color-Balanced D!
    fw = pickle.load(open(os.path.join(DEFAULT_CACHE, "D_fuse_weights.pkl"), "rb"))
    wD = np.array([fw["W"][("id2", 0.01)][n] for n in fw["names"]], np.float32)
    db = np.load(os.path.join(DEFAULT_CACHE, "dbg.npz"))
    Xv = sp.load_npz(os.path.join(DEFAULT_CACHE, "dbg_Xval.npz")).tocsr()
    rl = np.zeros(assets.n_all, np.int64); rl[db["games"]] = np.diff(Xv.indptr)
    X_full = sp.csr_matrix((Xv.data, Xv.indices, np.concatenate([[0], np.cumsum(rl)])), shape=(assets.n_all, Xv.shape[1]))

    show("D_raw", s31.F["D"], splits["s32"].F["D"])
    D_bal_all = {}
    for k in ("s31", "s32", "s33", "s34", "s35"):
        dp = os.path.join(DEFAULT_CACHE, f"D_bal_{k}.npy")
        if os.path.exists(dp):
            D_bal_all[k] = np.load(dp)
        else:
            D_bal_all[k] = compute_D_colbal(assets, splits[k], X_full, db["idf"], db["bg"], wD)
            np.save(dp, D_bal_all[k])
    show("D_colbal", D_bal_all["s31"], D_bal_all["s32"])

    # 2. Compute & cache the clean color-balanced features on ALL 5 splits
    F5 = {"D_bal": D_bal_all}
    for fname, fn in [
        ("seq_bal", lambda sp: compute_seq_feat(assets, sp, "subcent_bal", 0.5)),
        ("seq_both", lambda sp: compute_seq_feat(assets, sp, "subcent_both", (1.5, 0.6))),
        ("seq_pplda_bal", lambda sp: compute_seq_feat(assets, sp, "pool_plda_bal", (0.5, 0.5))),
        ("seq_ot", lambda sp: compute_seq_feat(assets, sp, "sinkhorn_ot_top64", 0.10)),
        ("A_bal", lambda sp: compute_single_feat(assets, sp, assets.E_A, "subcent_bal", 0.5)),
        ("A_both", lambda sp: compute_single_feat(assets, sp, assets.E_A, "subcent_both", (1.5, 0.6))),
        ("A_pplda_bal", lambda sp: compute_single_feat(assets, sp, assets.E_A, "pool_plda_bal", (0.5, 0.5))),
        ("M_bal", lambda sp: compute_single_feat(assets, sp, assets.E_mlp, "subcent_bal", 0.5)),
        ("M_both", lambda sp: compute_single_feat(assets, sp, assets.E_mlp, "subcent_both", (1.5, 0.6))),
        ("M_pplda_bal", lambda sp: compute_single_feat(assets, sp, assets.E_mlp, "pool_plda_bal", (0.5, 0.5))),
        ("P_bal", lambda sp: compute_plda_colbal(assets, sp, 0.5)),
    ]:
        F5[fname] = {k: fn(splits[k]) for k in ("s31", "s32", "s33", "s34", "s35")}

    np.savez_compressed(
        os.path.join(DEFAULT_CACHE, "track2_feats.npz"),
        **{f"{k}_{fn}": F5[fn][k].astype(np.float16) for k in ("s31", "s32", "s33", "s34", "s35") for fn in F5},
    )
    print(f"\nCached track2_feats.npz in {time.time()-t0:.1f}s. Running 5-split frozen fusion vs v6:", flush=True)

    results = {}
    def eval_combo(label, build_fn, lam=2e-2):
        Xmap = {k: build_fn(k) for k in ("s31", "s32", "s33", "s34", "s35")}
        wall = fit_cl_torch(Xmap["s31"], s31.ans, lam=lam, max_iter=25)
        Sr31 = Xmap["s31"] @ wall; sc31 = float(Sr31.std(1).mean())
        hb31 = sweep_hub_fast(Sr31, 8, np.arange(s31.N), s31.ans, sc31)
        row = {"w31": np.round(wall, 3).tolist(), "hub31": list(hb31)}
        for k in ("s32", "s33", "s34", "s35"):
            rk = rr(apply_hub_fast(Xmap[k] @ wall, 8, hb31[0], hb31[1], sc31), splits[k].ans)
            row[k] = paired_summary(rk, base_rr[k], splits[k].sizes, splits[k].ans_player)
            if k == "s32":
                m1 = splits[k].sizes == 1; sc_ans = metas[k]["same_col"][np.arange(splits[k].N), splits[k].ans]
                row["s32_lo"] = float(rk[m1 & (sc_ans <= 0.4)].mean())
                row["s32_hi"] = float(rk[m1 & (sc_ans >= 0.6)].mean())
                row["s32_nohd"] = float(rk[~metas[k]["q_has_hd"]].mean())
        results[label] = row
        s_str = " | ".join(f"{k}:{row[k]['all']:.4f}({row[k]['d']:+.4f},cz={row[k]['cz']:+.1f})" for k in ("s32", "s33", "s34", "s35"))
        print(f"{label:32s} | {s_str} | lo={row['s32_lo']:.4f} hb={hb31}", flush=True)

    sc_c = lambda k: (metas[k]["same_col"] - metas[k]["same_col"].mean(1, keepdims=True))[..., None]
    eval_combo("1_seq_bal_only", lambda k: np.stack([splits[k].F["D"], splits[k].F["A"], zrow(splits[k].F["plda_f2"]), zrow(splits[k].F["mlp_g2g"]), F5["seq_bal"][k]], -1))
    eval_combo("2_D_bal_only", lambda k: np.stack([F5["D_bal"][k], splits[k].F["A"], zrow(splits[k].F["plda_f2"]), zrow(splits[k].F["mlp_g2g"]), splits[k].cent], -1))
    eval_combo("3_ALL5_colbal (5 feats!)", lambda k: np.stack([F5["D_bal"][k], F5["A_bal"][k], F5["P_bal"][k], F5["M_bal"][k], F5["seq_bal"][k]], -1))
    eval_combo("4_ALL5_colbal + pplda_bal", lambda k: np.stack([F5["D_bal"][k], F5["A_bal"][k], F5["A_pplda_bal"][k], F5["P_bal"][k], F5["M_bal"][k], F5["M_pplda_bal"][k], F5["seq_bal"][k], F5["seq_pplda_bal"][k]], -1))
    eval_combo("5_ALL5_colbal + both + pplda", lambda k: np.stack([F5["D_bal"][k], F5["A_bal"][k], F5["A_both"][k], F5["A_pplda_bal"][k], F5["P_bal"][k], F5["M_bal"][k], F5["M_both"][k], F5["M_pplda_bal"][k], F5["seq_bal"][k], F5["seq_both"][k], F5["seq_pplda_bal"][k]], -1), lam=5e-2)
    eval_combo("6_ALL5_colbal+both+pplda+seq5", lambda k: np.stack([F5["D_bal"][k], F5["A_bal"][k], F5["A_both"][k], F5["A_pplda_bal"][k], F5["P_bal"][k], F5["M_bal"][k], F5["M_both"][k], F5["M_pplda_bal"][k], F5["seq_bal"][k], F5["seq_both"][k], F5["seq_pplda_bal"][k], splits[k].seq5], -1), lam=5e-2)
    eval_combo("7_ALL5_colbal+both+pplda+colf", lambda k: np.concatenate([np.stack([F5["D_bal"][k], F5["A_bal"][k], F5["A_both"][k], F5["A_pplda_bal"][k], F5["P_bal"][k], F5["M_bal"][k], F5["M_both"][k], F5["M_pplda_bal"][k], F5["seq_bal"][k], F5["seq_both"][k], F5["seq_pplda_bal"][k], splits[k].seq5], -1), sc_c(k)], -1), lam=5e-2)
    eval_combo("8_ALL5_colbal+ot+pplda+colf", lambda k: np.concatenate([np.stack([F5["D_bal"][k], F5["A_bal"][k], F5["A_both"][k], F5["A_pplda_bal"][k], F5["P_bal"][k], F5["M_bal"][k], F5["M_both"][k], F5["M_pplda_bal"][k], F5["seq_bal"][k], F5["seq_both"][k], F5["seq_pplda_bal"][k], F5["seq_ot"][k], splits[k].seq5], -1), sc_c(k)], -1), lam=5e-2)
    eval_combo("9_v6+ALL5_colbal+pplda+colf", lambda k: np.concatenate([splits[k].X_v6, np.stack([F5["D_bal"][k], F5["A_bal"][k], F5["A_both"][k], F5["A_pplda_bal"][k], F5["P_bal"][k], F5["M_bal"][k], F5["M_both"][k], F5["M_pplda_bal"][k], F5["seq_bal"][k], F5["seq_both"][k], F5["seq_pplda_bal"][k], splits[k].seq5], -1), sc_c(k)], -1), lam=1e-1)

    out_path = os.path.join(DEFAULT_CACHE, "exp2_set2set_color.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"DONE Track 2 in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    run_track2()
