#!/usr/bin/env python3
"""Full-scale Go Board-State Stylometry Extraction, Scoring & Multi-Seed CrossColorMLP on Mac (0 CCU).

Fast, memory-safe (<4 GB peak RAM), resumable CLI stages (each <90s wall clock!):
  --stage extract1   : Extract test_id2 (14,200 games) + first half of non-val train (423k games)
  --stage extract2   : Extract second half of non-val train (423k games) -> exact 846k DF/IDF & Dense
  --stage sparse     : Score all 17 orthogonal sparse groups on s31..s35 + pub2/priv2 (exact 846k IDF, 120k muB/muW, scol)
  --stage tac        : Fit FULL 845,946-game Color-Standardized Dense Tactical PLDA & score s31..s35 + pub2/priv2
  --stage svd        : Run one rSVD block (--block local|midinv|joseki) on 504k train -> PLDA + Color-Bal + Pool-PLDA
  --stage mlp_train  : Train CrossColorMLP seeds (--mlp_kind full|inv --seeds 0,1) on Mac MPS & save val/test embs
  --stage mlp_score  : Score multi-seed CrossColorMLP + CrossColorMLP_inv ensembles on s31..s35 + pub2/priv2
"""
import os
import sys
import gc
import time
import pickle
import argparse
from multiprocessing import Pool
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "player_id"))
sys.path.insert(0, os.path.join(REPO_ROOT, "player_id", "humansl"))
sys.path.insert(0, THIS_DIR)

from common import sgf_color
import board_engine as BE
import scorers as SC

_G = {}


def _init_worker_train(moves_path, offs_path, scol, hd):
    _G["moves"] = np.load(moves_path, mmap_mode="r")
    _G["offs"] = np.load(offs_path)
    _G["scol"] = scol
    _G["hd"] = hd


def _work_chunk(games):
    moves = _G["moves"]
    offs = _G["offs"]
    scol = _G["scol"]
    hd = _G["hd"]
    out_tok = np.empty(16384, np.int32)
    dense = np.empty((len(games), BE.N_DENSE), np.float32)
    rows, cols = [], []
    for i, g in enumerate(games):
        a, b = int(offs[g]), int(offs[g + 1])
        mv = np.asarray(moves[a:b], dtype=np.uint16)
        if len(mv) * 16 > len(out_tok):
            out_tok = np.empty(len(mv) * 16, np.int32)
        n = BE.extract_game_stylometry(
            mv, BE.SETUP_MAP.get(int(hd[g]), BE.EMPTY_SETUP), int(scol[g]),
            out_tok, dense[i], BE.NB, BE.D4_PT, BE.DY8, BE.DX8, BE.DY12, BE.DX12,
            BE.DY24, BE.DX24, BE.PERM8, BE.PERM12, BE.PERM24, BE.REL24_LUT, BE.INV_PERM24, BE.P3_LUT,
        )
        if n > 0:
            cols.append(out_tok[:n].copy())
            rows.append(np.full(n, i, np.int32))
    if rows:
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        mat = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(games), BE.VOC_STYLO))
        mat.sum_duplicates()
    else:
        mat = sp.csr_matrix((len(games), BE.VOC_STYLO), dtype=np.float32)
    return mat, dense


def extract_from_arrays(games, moves, offs, scol, hd):
    out_tok = np.empty(16384, np.int32)
    dense = np.empty((len(games), BE.N_DENSE), np.float32)
    rows, cols = [], []
    for i, g in enumerate(games):
        a, b = int(offs[g]), int(offs[g + 1])
        mv = np.asarray(moves[a:b], dtype=np.uint16)
        if len(mv) * 16 > len(out_tok):
            out_tok = np.empty(len(mv) * 16, np.int32)
        n = BE.extract_game_stylometry(
            mv, BE.SETUP_MAP.get(int(hd[g]), BE.EMPTY_SETUP), int(scol[g]),
            out_tok, dense[i], BE.NB, BE.D4_PT, BE.DY8, BE.DX8, BE.DY12, BE.DX12,
            BE.DY24, BE.DX24, BE.PERM8, BE.PERM12, BE.PERM24, BE.REL24_LUT, BE.INV_PERM24, BE.P3_LUT,
        )
        if n > 0:
            cols.append(out_tok[:n].copy())
            rows.append(np.full(n, i, np.int32))
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    mat = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(games), BE.VOC_STYLO))
    mat.sum_duplicates()
    return mat, dense


def build_pools_custom(vg, player, seed, reps=8, nq=500, cand=10, sizes=(1, 2, 3, 5), maxcand=400, max_mult=0):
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
    return out


def build_all_val_pools(val_games, player):
    return {
        "s31": build_pools_custom(val_games, player, 31, reps=8, nq=500, maxcand=400, max_mult=0),
        "s32": build_pools_custom(val_games, player, 32, reps=8, nq=500, maxcand=400, max_mult=0),
        "s33": build_pools_custom(val_games, player, 33, reps=8, nq=500, maxcand=400, max_mult=0),
        "s34": build_pools_custom(val_games, player, 34, reps=8, nq=333, maxcand=500, max_mult=0),
        "s35": build_pools_custom(val_games, player, 35, reps=8, nq=333, maxcand=500, max_mult=2),
    }


def build_test_pools(T):
    pools = {}
    for p in T["pools"]:
        if p["kind"] == "id2":
            pools[p["name"]] = [dict(cand=p["cand"], q=[g for _, g in p["q"]])]
    return pools


def _quick_rr(S, ans):
    top = np.argpartition(-S, 5, 1)[:, :5]
    v = np.take_along_axis(S, top, 1)
    top = np.take_along_axis(top, np.argsort(-v, 1), 1)
    hit = top == ans[:, None]
    return float(np.where(hit.any(1), np.exp(-hit.argmax(1)), 0.0).mean())


def score_dense_pool_extended(Z, scol, pools, g2r, plda_model=None, shrink=0.5, lam=0.5, compute_g2g=True, compute_plda=True):
    E = SC.l2_rows_dense(Z)
    keys = ["cent", "bal_l2", "both"] + (["g2g"] if compute_g2g else []) + (["pool_plda", "pool_plda_bal"] if compute_plda else [])
    if plda_model is not None:
        keys += ["plda", "plda_bal"]
    res = {k: [] for k in keys}
    beta = 10.0

    for p in pools:
        cand_r = [g2r[c] for c in p["cand"]]
        q_r = [g2r[q] for q in p["q"]]
        cidx = np.stack(cand_r)
        nC, nc = cidx.shape
        d = Z.shape[1]

        Eg_c = E[cidx]
        c_scol = scol[cidx]
        qg = np.concatenate(q_r)
        cnt = np.array([len(x) for x in q_r], np.int32)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        Eq = E[qg]
        q_scol = scol[qg]

        mu_e = Eg_c.mean(1)
        cent = SC.l2_rows_dense(mu_e)
        Sg = Eq @ cent.T
        res["cent"].append(SC.zrow(np.add.reduceat(Sg, off, axis=0) / cnt[:, None]))

        sub_c = {}
        for col in (0, 1):
            m = (c_scol == col).astype(np.float32)
            n_col = m.sum(1, keepdims=True)
            s_col = (Eg_c * m[:, :, None]).sum(1)
            sub_c[col] = SC.l2_rows_dense((s_col + lam * mu_e) / (n_col + lam))
        cent_bal = SC.l2_rows_dense(0.5 * sub_c[0] + 0.5 * sub_c[1])
        Sg_b = Eq @ cent_bal.T
        res["bal_l2"].append(SC.zrow(np.add.reduceat(Sg_b, off, axis=0) / cnt[:, None]))

        Sg_both = np.empty((len(qg), nC), np.float32)
        for col in (0, 1):
            mq = q_scol == col
            if mq.any():
                s_same = SC.zrow(Eq[mq] @ sub_c[col].T)
                s_cross = SC.zrow(Eq[mq] @ sub_c[1 - col].T)
                Sg_both[mq] = s_same + 0.5 * s_cross
        res["both"].append(SC.zrow(np.add.reduceat(Sg_both, off, axis=0) / cnt[:, None]))

        if compute_g2g:
            cg = cidx.reshape(-1)
            cb = np.arange(0, nC * nc + 1, nc)
            qb = np.cumsum([0] + [len(x) for x in q_r])
            raw = (Eq @ E[cg].T).astype(np.float64)
            ex = np.exp(beta * raw)
            cs = np.concatenate([np.zeros((ex.shape[0], 1)), np.cumsum(ex, 1)], 1)
            M = np.log((cs[:, cb[1:]] - cs[:, cb[:-1]]) / nc + 1e-12) / beta
            res["g2g"].append(SC.zrow(np.add.reduceat(M, qb[:-1], axis=0) / cnt[:, None]))

        if not compute_plda:
            continue
        res["pool_plda"].append(SC.zrow(SC.pool_plda_scores(Z, cand_r, q_r, shrink=shrink, nc=nc)))

        Zg = Z[cidx].astype(np.float64)
        mc_raw = Zg.mean(1)
        sub_m = []
        for col in (0, 1):
            m = (c_scol == col).astype(np.float64)
            n_col = m.sum(1, keepdims=True)
            s_col = (Zg * m[:, :, None]).sum(1)
            sub_m.append((s_col + lam * mc_raw) / (n_col + lam))
        mc = 0.5 * sub_m[0] + 0.5 * sub_m[1]
        dev = (Zg - mc_raw[:, None, :]).reshape(-1, d)
        Sw = (dev.T @ dev) / max(len(dev) - nC, 1)
        Sw = (1.0 - shrink) * Sw + shrink * np.diag(np.diag(Sw)) + 1e-3 * np.eye(d)
        Sb = np.cov(mc.T) - Sw / nc
        w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
        Sb = (U * np.clip(w_, 1e-3, None)) @ U.T
        mu0 = mc.mean(0)
        Swi = np.linalg.inv(Sw)
        Sbi = np.linalg.inv(Sb)
        Sp = np.linalg.inv(Sbi + nc * Swi)
        muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T
        mq_bal = np.zeros((len(q_r), d), np.float64)
        for qi, g in enumerate(q_r):
            zg = Z[g].astype(np.float64)
            qs = scol[g]
            if (qs == 0).any() and (qs == 1).any():
                mq_bal[qi] = 0.5 * zg[qs == 0].mean(0) + 0.5 * zg[qs == 1].mean(0)
            else:
                mq_bal[qi] = zg.mean(0)
        S_ppb = np.zeros((len(q_r), nC), np.float32)
        for nq in np.unique(cnt):
            idx = np.flatnonzero(cnt == nq)
            M_c = Sw / nq + Sp
            Li = np.linalg.inv(np.linalg.cholesky(M_c))
            dif = (mq_bal[idx][:, None, :] - muh[None]) @ Li.T
            S_ppb[idx] = -0.5 * (dif ** 2).sum(-1)
        res["pool_plda_bal"].append(SC.zrow(S_ppb))

        if plda_model is not None:
            res["plda"].append(SC.zrow(plda_model.scores(Z, cand_r, q_r, nc=nc)))
            Sp_g = np.linalg.inv(plda_model.Sbi + nc * plda_model.Swi)
            muh_g = (Sp_g @ (plda_model.Sbi @ plda_model.mu0[:, None] + nc * plda_model.Swi @ mc.T)).T
            S_pgb = np.zeros((len(q_r), nC), np.float32)
            for nq in np.unique(cnt):
                idx = np.flatnonzero(cnt == nq)
                M_c = plda_model.Sw / nq + Sp_g
                Li = np.linalg.inv(np.linalg.cholesky(M_c))
                dif = (mq_bal[idx][:, None, :] - muh_g[None]) @ Li.T
                S_pgb[idx] = -0.5 * (dif ** 2).sum(-1)
            res["plda_bal"].append(SC.zrow(S_pgb))

    return {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in res.items()}


def score_sparse_multi(X_tr_grp, tr_scol, X_val_grp, val_scol, X_test_grp, test_scol, val_pools_map, g2r_val, test_pools_map, g2r_test, mode, idf):
    out = {}
    if mode == "bm25_pool":
        avgdl = float(X_tr_grp.sum(1).mean())
        for split_name, pools in val_pools_map.items():
            parts = []
            for p in pools:
                cand_r = [g2r_val[c] for c in p["cand"]]
                q_r = [g2r_val[q] for q in p["q"]]
                C = SC.l2_rows_csr(SC.bm25_csr(SC.agg_csr(X_val_grp, cand_r), idf, avgdl * 10.0))
                Q = SC.l2_rows_csr(SC.bm25_csr(SC.agg_csr(X_val_grp, q_r), idf, avgdl * 2.5))
                parts.append(SC.zrow((Q @ C.T).toarray()))
            out[split_name] = np.concatenate(parts, axis=0)
        for tname, pools in test_pools_map.items():
            parts = []
            for p in pools:
                cand_r = [g2r_test[c] for c in p["cand"]]
                q_r = [g2r_test[q] for q in p["q"]]
                C = SC.l2_rows_csr(SC.bm25_csr(SC.agg_csr(X_test_grp, cand_r), idf, avgdl * 10.0))
                Q = SC.l2_rows_csr(SC.bm25_csr(SC.agg_csr(X_test_grp, q_r), idf, avgdl * 2.5))
                parts.append(SC.zrow((Q @ C.T).toarray()))
            out[tname] = np.concatenate(parts, axis=0)
        return out

    Xv = SC.l2_rows_csr(SC.sublinear_tf_csr(X_val_grp).multiply(idf))
    Xt = SC.l2_rows_csr(SC.sublinear_tf_csr(X_test_grp).multiply(idf))

    if mode == "color_resid":
        Xtr_n = SC.l2_rows_csr(SC.sublinear_tf_csr(X_tr_grp).multiply(idf))
        muB = np.asarray(Xtr_n[tr_scol == 0].mean(0)).ravel().astype(np.float32)
        muW = np.asarray(Xtr_n[tr_scol == 1].mean(0)).ravel().astype(np.float32)
        nB2 = float(np.dot(muB, muB))
        nW2 = float(np.dot(muW, muW))
        dBW = float(np.dot(muB, muW))
        del Xtr_n

        def _prep_resid(X_mat, col_vec):
            dot_B = np.asarray(X_mat @ muB).ravel().astype(np.float32)
            dot_W = np.asarray(X_mat @ muW).ravel().astype(np.float32)
            row_sq = np.asarray(X_mat.multiply(X_mat).sum(1)).ravel().astype(np.float32)
            nrm = np.sqrt(
                np.maximum(
                    row_sq - 2.0 * np.where(col_vec == 0, dot_B, dot_W) + np.where(col_vec == 0, nB2, nW2),
                    1e-9,
                )
            ).astype(np.float32)
            a = (1.0 / nrm).astype(np.float32)
            return sp.diags(a) @ X_mat, a, dot_B * a, dot_W * a

        def _score_resid(X_s, a_v, dot_s_B, dot_s_W, col_vec, pools, g2r):
            parts = []
            for p in pools:
                cand_r = [g2r[c] for c in p["cand"]]
                q_r = [g2r[q] for q in p["q"]]
                nc = np.array([len(c) for c in cand_r], np.float32)
                U = sp.diags(1.0 / nc) @ SC.agg_csr(X_s, cand_r)
                wB = np.array([a_v[c][col_vec[c] == 0].sum() / len(c) for c in cand_r], np.float32)
                wW = np.array([a_v[c][col_vec[c] == 1].sum() / len(c) for c in cand_r], np.float32)
                u_sq = np.asarray(U.multiply(U).sum(1)).ravel().astype(np.float32)
                u_B = np.asarray(U @ muB).ravel().astype(np.float32)
                u_W = np.asarray(U @ muW).ravel().astype(np.float32)
                c_sq = u_sq - 2.0 * (wB * u_B + wW * u_W) + (wB * wB * nB2 + wW * wW * nW2 + 2.0 * wB * wW * dBW)
                c_inv = (1.0 / np.sqrt(np.maximum(c_sq, 1e-9))).astype(np.float32)

                qg = np.concatenate(q_r)
                qb = np.cumsum([0] + [len(x) for x in q_r])
                qc = col_vec[qg]
                S = (X_s[qg] @ U.T).toarray().astype(np.float32)
                S -= dot_s_B[qg, None] * wB[None, :] + dot_s_W[qg, None] * wW[None, :]
                aq = a_v[qg]
                S -= aq[:, None] * np.where(qc[:, None] == 0, u_B[None, :], u_W[None, :])
                mu_q_B = np.where(qc == 0, nB2, dBW).astype(np.float32)
                mu_q_W = np.where(qc == 0, dBW, nW2).astype(np.float32)
                S += aq[:, None] * (mu_q_B[:, None] * wB[None, :] + mu_q_W[:, None] * wW[None, :])
                S *= c_inv[None, :]
                M = np.add.reduceat(S, qb[:-1], axis=0) / np.diff(qb)[:, None]
                parts.append(SC.zrow(M))
            return np.concatenate(parts, axis=0)

        Xv_s, av, dBv, dWv = _prep_resid(Xv, val_scol)
        for split_name, pools in val_pools_map.items():
            out[split_name] = _score_resid(Xv_s, av, dBv, dWv, val_scol, pools, g2r_val)
        Xt_s, at, dBt, dWt = _prep_resid(Xt, test_scol)
        for tname, pools in test_pools_map.items():
            out[tname] = _score_resid(Xt_s, at, dBt, dWt, test_scol, pools, g2r_test)
        return out

    if mode == "color_match":
        def _score_cmatch(X_n, col_vec, pools, g2r):
            parts = []
            for p in pools:
                cand_r = [g2r[c] for c in p["cand"]]
                q_r = [g2r[q] for q in p["q"]]
                C_all = SC.l2_rows_csr(SC.agg_csr(X_n, cand_r))
                cB_sets = [c[col_vec[c] == 0] for c in cand_r]
                cW_sets = [c[col_vec[c] == 1] for c in cand_r]
                nB = np.array([len(x) for x in cB_sets], np.float32)
                nW = np.array([len(x) for x in cW_sets], np.float32)
                C_B = SC.l2_rows_csr(SC.agg_csr(X_n, [x if len(x) > 0 else np.array([0], np.int32) for x in cB_sets]))
                C_W = SC.l2_rows_csr(SC.agg_csr(X_n, [x if len(x) > 0 else np.array([0], np.int32) for x in cW_sets]))
                qg = np.concatenate(q_r)
                qb = np.cumsum([0] + [len(x) for x in q_r])
                qc = col_vec[qg]
                S_all = (X_n[qg] @ C_all.T).toarray().astype(np.float32)
                S_B = (X_n[qg] @ C_B.T).toarray().astype(np.float32)
                S_W = (X_n[qg] @ C_W.T).toarray().astype(np.float32)
                w_same = np.where(qc[:, None] == 0, nB[None, :] / (nB[None, :] + 3.0), nW[None, :] / (nW[None, :] + 3.0))
                S_same = np.where(qc[:, None] == 0, S_B, S_W)
                S = w_same * S_same + (1.0 - w_same) * S_all
                M = np.add.reduceat(S, qb[:-1], axis=0) / np.diff(qb)[:, None]
                parts.append(SC.zrow(M))
            return np.concatenate(parts, axis=0)

        for split_name, pools in val_pools_map.items():
            out[split_name] = _score_cmatch(Xv, val_scol, pools, g2r_val)
        for tname, pools in test_pools_map.items():
            out[tname] = _score_cmatch(Xt, test_scol, pools, g2r_test)
        return out

    raise ValueError(f"Unsupported mode: {mode}")


def _csr_matmul_mt(X, V, n_threads=6):
    from concurrent.futures import ThreadPoolExecutor
    n = X.shape[0]
    if n < 20000:
        return (X @ V).astype(np.float32)
    bounds = np.linspace(0, n, n_threads + 1, dtype=np.int64)
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        parts = list(ex.map(lambda ab: (X[ab[0]:ab[1]] @ V).astype(np.float32), zip(bounds[:-1], bounds[1:])))
    return np.concatenate(parts, axis=0)


def randomized_svd_csr_3way(X_tr, X_val, X_test, k=192, n_iter=2, seed=42, fit_rows=45000):
    rng = np.random.default_rng(seed)
    if fit_rows and X_tr.shape[0] > fit_rows:
        idx = np.sort(rng.choice(X_tr.shape[0], fit_rows, replace=False))
        X_fit = X_tr[idx]
    else:
        X_fit = X_tr
    X_fit_T = X_fit.T.tocsr()
    n_feat = X_fit.shape[1]
    l = k + 16
    Omega = rng.standard_normal((n_feat, l)).astype(np.float32)
    Y = _csr_matmul_mt(X_fit, Omega, n_threads=6)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(n_iter):
        Z = _csr_matmul_mt(X_fit_T, Q, n_threads=6)
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = _csr_matmul_mt(X_fit, Qz, n_threads=6)
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B = _csr_matmul_mt(X_fit_T, Q, n_threads=6).T  # [l, n_feat]
    G = (B @ B.T).astype(np.float64)
    w, U = np.linalg.eigh(G)
    idx_top = np.argsort(w)[::-1][:k]
    s_top = np.sqrt(np.maximum(w[idx_top], 1e-12))
    U_k = U[:, idx_top]
    V_k = np.ascontiguousarray((B.T @ U_k.astype(np.float32)) / s_top.astype(np.float32)[None, :], dtype=np.float32)
    return _csr_matmul_mt(X_tr, V_k, n_threads=6), _csr_matmul_mt(X_val, V_k, n_threads=4), (X_test @ V_k).astype(np.float32)


def color_standardize_3way(Z_tr, tr_scol, Z_val, val_scol, Z_test, test_scol, clip=8.0):
    out_tr = np.empty_like(Z_tr, dtype=np.float32)
    out_val = np.empty_like(Z_val, dtype=np.float32)
    out_test = np.empty_like(Z_test, dtype=np.float32)
    for c in (0, 1):
        m_tr = tr_scol == c
        mu = Z_tr[m_tr].mean(0)
        sd = Z_tr[m_tr].std(0) + 1e-6
        out_tr[m_tr] = np.clip((Z_tr[m_tr] - mu) / sd, -clip, clip)
        out_val[val_scol == c] = np.clip((Z_val[val_scol == c] - mu) / sd, -clip, clip)
        out_test[test_scol == c] = np.clip((Z_test[test_scol == c] - mu) / sd, -clip, clip)
    return out_tr, out_val, out_test


def train_crosscolor_mlp_3way(Z_tr, ptr, tr_scol, Z_val, Z_test, hidden=640, emb_dim=256, epochs=18, batch_players=128, k_per_player=4, seed=0):
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    up, inv, cnt = np.unique(ptr, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 4
    idx_ok = np.flatnonzero(ok)
    y_all = np.unique(inv[ok], return_inverse=True)[1].astype(np.int64)
    ncls = int(y_all.max()) + 1

    # Fast vectorized B/W/All flat index tables (zero Python loop per step!)
    def _build_flat(mask_sel):
        sel_pos = idx_ok[mask_sel]
        sel_y = y_all[mask_sel]
        o = np.argsort(sel_y, kind="stable")
        pos_s = sel_pos[o].astype(np.int64)
        y_s = sel_y[o]
        st = np.zeros(ncls, np.int64)
        cn = np.zeros(ncls, np.int64)
        if len(y_s) > 0:
            u, s_i, c_i = np.unique(y_s, return_index=True, return_counts=True)
            st[u] = s_i
            cn[u] = c_i
        return pos_s, st, cn

    c_ok = tr_scol[idx_ok]
    B_pos, B_st, B_cn = _build_flat(c_ok == 0)
    W_pos, W_st, W_cn = _build_flat(c_ok == 1)
    A_pos, A_st, A_cn = _build_flat(np.ones(len(idx_ok), bool))
    has_both = (B_cn > 0) & (W_cn > 0)
    B_cn_safe = np.maximum(B_cn, 1)
    W_cn_safe = np.maximum(W_cn, 1)

    net = SC.CrossColorMLP(Z_tr.shape[1], hidden=hidden, emb=emb_dim, drop=0.25).to(dev)
    W = nn.Parameter(torch.randn(ncls, emb_dim, device=dev) * 0.05)
    opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=1.5e-3, weight_decay=2e-2)

    steps_per_ep = max(1, (ncls // batch_players) * 2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep)
    scale = 24.0
    margin = 0.15
    kb = k_per_player // 2

    X_tr_t = torch.from_numpy(Z_tr.astype(np.float32))
    for ep in range(epochs):
        net.train()
        tot_loss = 0.0
        for _ in range(steps_per_ep):
            ps = rng.choice(ncls, batch_players, replace=False)
            r = rng.integers(0, 1 << 30, size=(batch_players, k_per_player))
            gi_b = B_pos[B_st[ps, None] + (r[:, :kb] % B_cn_safe[ps, None])]
            gi_w = W_pos[W_st[ps, None] + (r[:, kb:] % W_cn_safe[ps, None])]
            gi_bw = np.concatenate([gi_b, gi_w], axis=1)
            gi_a = A_pos[A_st[ps, None] + (r % A_cn[ps, None])]
            gi = np.where(has_both[ps, None], gi_bw, gi_a).reshape(-1)
            yb = torch.from_numpy(np.repeat(ps, k_per_player).astype(np.int64)).to(dev)
            cb = torch.from_numpy(tr_scol[gi].astype(np.int64)).to(dev)
            xb = X_tr_t[gi].to(dev)
            xb = xb + 0.05 * torch.randn_like(xb)

            e = net(xb)
            Wn = F.normalize(W, dim=-1)
            cos = e @ Wn.T
            lg = scale * (cos - margin * F.one_hot(yb, ncls).float())
            loss_cf = F.cross_entropy(lg, yb)

            sim = (e @ e.T) * 18.0
            eye = torch.eye(len(yb), device=dev, dtype=torch.bool)
            sim = sim.masked_fill(eye, -1e4)
            lp = sim.log_softmax(1)
            same_p = (yb[:, None] == yb[None, :]) & ~eye
            diff_c = cb[:, None] != cb[None, :]
            wt = torch.where(same_p & diff_c, 2.0, torch.where(same_p, 1.0, 0.0))
            denom = wt.sum(1).clamp(min=1e-6)
            valid = wt.sum(1) > 0
            loss_sc = (-(lp * wt).sum(1) / denom)[valid].mean()

            es = F.normalize(e.view(batch_players, k_per_player, emb_dim).mean(1), dim=-1)
            ys = yb.view(batch_players, k_per_player)[:, 0]
            ls = scale * (es @ Wn.T - margin * F.one_hot(ys, ncls).float())
            loss_set = F.cross_entropy(ls, ys)

            loss = loss_cf + 0.6 * loss_sc + 0.5 * loss_set
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            tot_loss += float(loss.item())
        if (ep + 1) % 6 == 0 or ep == 0:
            print(f"    [seed {seed} ep {ep+1:2d}/{epochs}] loss={tot_loss/steps_per_ep:.3f} ({time.time()-t0:.1f}s on {dev})", flush=True)

    net.eval()
    def _embed(Z):
        embs = []
        Xt = torch.from_numpy(Z.astype(np.float32))
        with torch.no_grad():
            for i in range(0, len(Z), 2048):
                embs.append(net(Xt[i:i + 2048].to(dev)).cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float32)

    return _embed(Z_val), _embed(Z_test)


def save_multi_scores(path, score_dict):
    flat = {}
    for fname, smap in score_dict.items():
        for sname, arr in smap.items():
            flat[f"{sname}__{fname}"] = arr.astype(np.float16)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **flat)


def _prepare_splits_and_meta(args):
    proc_dir = os.path.join(args.pilot_cache, "data", "proc")
    pilot_feat_dir = os.path.join(args.pilot_cache, "stylo_feats")
    meta = np.load(os.path.join(proc_dir, "meta.npz"))
    player = meta["player"]
    color = meta["color"]
    hd = meta["hd"]
    scol = sgf_color(color, hd)
    val = pickle.load(open(os.path.join(proc_dir, "val.pkl"), "rb"))
    is_val_player = np.zeros(player.max() + 1, bool)
    is_val_player[val["val_players"]] = True

    dm_val = np.load(os.path.join(pilot_feat_dir, "dense_meta.npz"))
    val_games = dm_val["val_games"]
    val_scol = dm_val["val_scol"]
    D_val = dm_val["D_val"]
    assert is_val_player[player[val_games]].all()
    g2r_val = np.full(len(player), -1, np.int32)
    g2r_val[val_games] = np.arange(len(val_games), dtype=np.int32)

    val_pools_map = build_all_val_pools(val_games, player)
    T = pickle.load(open(args.test_pkl, "rb"))
    test_pools_map = build_test_pools(T)
    id2_games = np.unique(np.concatenate([
        np.concatenate(p["cand"] + p["q"]) for pools in test_pools_map.values() for p in pools
    ]))
    g2r_test = np.full(len(T["hd"]), -1, np.int32)
    g2r_test[id2_games] = np.arange(len(id2_games), dtype=np.int32)
    test_scol = T["scol"][id2_games]
    return dict(
        proc_dir=proc_dir, pilot_feat_dir=pilot_feat_dir,
        player=player, hd=hd, scol=scol, is_val_player=is_val_player,
        val_games=val_games, val_scol=val_scol, D_val=D_val, g2r_val=g2r_val,
        val_pools_map=val_pools_map, T=T, test_pools_map=test_pools_map,
        id2_games=id2_games, g2r_test=g2r_test, test_scol=test_scol,
    )


def _get_train_plan(player, is_val_player, cap):
    all_tr = np.flatnonzero(~is_val_player[player])
    assert not is_val_player[player[all_tr]].any(), "LEAKAGE!"
    rng = np.random.default_rng(42)
    tr_pl_all = player[all_tr]
    o = np.argsort(tr_pl_all, kind="stable")
    all_tr_s = all_tr[o]
    pl_s = tr_pl_all[o]
    _, st, cnt = np.unique(pl_s, return_index=True, return_counts=True)
    keep_sub_list = []
    for s_i, c_i in zip(st, cnt):
        gs = all_tr_s[s_i:s_i + c_i]
        keep_sub_list.append(gs if c_i <= cap else rng.choice(gs, cap, replace=False))
    sub_games = np.sort(np.concatenate(keep_sub_list))
    in_sub = np.zeros(len(player), bool)
    in_sub[sub_games] = True
    sub_mask_in_all = in_sub[all_tr]
    mid = len(all_tr) // 2
    return all_tr, sub_mask_in_all, mid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot_cache", default="work/.cache/exp-stylometry")
    ap.add_argument("--work_dir", default="work/.cache/exp-stylometry-full")
    ap.add_argument("--test_pkl", default="work/.cache/exp-stylometry-full/test_assets/test.pkl")
    ap.add_argument("--stage", required=True, choices=["extract1", "extract2", "sparse", "tac", "svd", "mlp_train", "mlp_score"])
    ap.add_argument("--block", default="local", choices=["local", "midinv", "joseki"])
    ap.add_argument("--mlp_kind", default="full", choices=["full", "inv"])
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--cap", type=int, default=150)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--max_groups", type=int, default=99)
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    os.makedirs(args.work_dir, exist_ok=True)
    ctx = _prepare_splits_and_meta(args)
    moves_path = os.path.join(ctx["proc_dir"], "moves.npy")
    offs_path = os.path.join(ctx["proc_dir"], "offs.npy")

    if args.stage in ("extract1", "extract2"):
        all_tr, sub_mask_in_all, mid = _get_train_plan(ctx["player"], ctx["is_val_player"], args.cap)
        if args.stage == "extract1":
            # Extract test_id2 (14,200 games) + first half of non-val train (422,973 games)
            T = ctx["T"]
            id2_games = ctx["id2_games"]
            _ = BE.extract_single_game(T["moves"][int(T["offs"][id2_games[0]]):int(T["offs"][id2_games[0] + 1])], T["hd"][id2_games[0]], ctx["test_scol"][0])
            X_test, D_test = extract_from_arrays(id2_games, T["moves"], T["offs"], T["scol"], T["hd"])
            assert np.isfinite(D_test).all()
            sp.save_npz(os.path.join(args.work_dir, "test_sparse.npz"), X_test, compressed=False)
            np.save(os.path.join(args.work_dir, "D_test.npy"), D_test)
            say(f"Saved test_id2: sparse {X_test.shape} nnz={X_test.nnz:,}, dense {D_test.shape}")
            sl = slice(0, mid)
            tag = "p1"
        else:
            _ = BE.extract_single_game(np.load(moves_path, mmap_mode="r")[0:10], 0, 0)
            sl = slice(mid, len(all_tr))
            tag = "p2"

        part_games = all_tr[sl]
        part_sub = sub_mask_in_all[sl]
        D_part = np.empty((len(part_games), BE.N_DENSE), np.float32)
        df_part = np.zeros(BE.VOC_STYLO, np.int64)
        sub_parts = []
        batch_sz = 145000
        with Pool(args.nproc, initializer=_init_worker_train, initargs=(moves_path, offs_path, ctx["scol"], ctx["hd"])) as pool:
            for b0 in range(0, len(part_games), batch_sz):
                b1 = min(len(part_games), b0 + batch_sz)
                bg = part_games[b0:b1]
                chunks = [bg[i:i + 2500] for i in range(0, len(bg), 2500)]
                res = pool.map(_work_chunk, chunks)
                X_b = sp.vstack([r[0] for r in res], format="csr")
                D_part[b0:b1] = np.concatenate([r[1] for r in res], axis=0)
                df_part += np.bincount(X_b.indices, minlength=BE.VOC_STYLO)
                m_sub = part_sub[b0:b1]
                if m_sub.any():
                    sub_parts.append(X_b[m_sub].copy())
                del res, X_b
                gc.collect()
                say(f"  [{tag}] extracted {b1:,}/{len(part_games):,}")
        X_sub_part = sp.vstack(sub_parts, format="csr")
        sp.save_npz(os.path.join(args.work_dir, f"tr_sub_{tag}.npz"), X_sub_part, compressed=False)
        np.save(os.path.join(args.work_dir, f"D_tr_{tag}.npy"), D_part)
        np.save(os.path.join(args.work_dir, f"df_{tag}.npy"), df_part)
        say(f"[{args.stage}] Saved {tag}: X_sub={X_sub_part.shape} nnz={X_sub_part.nnz:,}, D={D_part.shape}")

        if args.stage == "extract2":
            df_all = np.load(os.path.join(args.work_dir, "df_p1.npy")) + df_part
            idf_all = (np.log((len(all_tr) + 1.0) / (df_all.astype(np.float64) + 1.0)) + 1.0).astype(np.float32)
            tr_sub_games = all_tr[sub_mask_in_all]
            np.savez(
                os.path.join(args.work_dir, "tr_meta_full.npz"),
                all_tr=all_tr,
                sub_mask_in_all=sub_mask_in_all,
                tr_sub_games=tr_sub_games,
                tr_sub_player=ctx["player"][tr_sub_games],
                tr_sub_scol=ctx["scol"][tr_sub_games],
                tr_all_player=ctx["player"][all_tr],
                tr_all_scol=ctx["scol"][all_tr],
                df_all=df_all,
                idf_all=idf_all,
            )
            say(f"[extract2] Finalized exact 846k IDF & tr_meta_full.npz (sub={len(tr_sub_games):,})")
        return

    if args.stage == "sparse":
        tm = np.load(os.path.join(args.work_dir, "tr_meta_full.npz"))
        idf_all = tm["idf_all"]
        tr_sub_scol = tm["tr_sub_scol"]
        # Load 60k from p1 + 60k from p2 = 120k stratified train rows for muB/muW (uses <1.5 GB RAM!)
        Xp1 = sp.load_npz(os.path.join(args.work_dir, "tr_sub_p1.npz")).tocsr()
        n1 = Xp1.shape[0]
        i1 = np.linspace(0, n1 - 1, min(60000, n1), dtype=np.int64)
        Xp1_s = Xp1[i1].copy()
        del Xp1; gc.collect()
        Xp2 = sp.load_npz(os.path.join(args.work_dir, "tr_sub_p2.npz")).tocsr()
        n2 = Xp2.shape[0]
        i2 = np.linspace(0, n2 - 1, min(60000, n2), dtype=np.int64)
        Xp2_s = Xp2[i2].copy()
        del Xp2; gc.collect()
        X_tr_mu_csc = sp.vstack([Xp1_s, Xp2_s], format="csc")
        tr_mu_scol = np.concatenate([tr_sub_scol[i1], tr_sub_scol[n1 + i2]])
        del Xp1_s, Xp2_s; gc.collect()

        X_val_csc = sp.load_npz(os.path.join(ctx["pilot_feat_dir"], "val_sparse.npz")).tocsc()
        X_test_csc = sp.load_npz(os.path.join(args.work_dir, "test_sparse.npz")).tocsc()
        say(f"[sparse] Indexed CSC: tr_mu={X_tr_mu_csc.shape}, val={X_val_csc.shape}, test={X_test_csc.shape}")

        sparse_specs = [
            ("sp_p3_lib_resid", *BE.STYLO_GROUPS["p3_lib"], "color_resid"),
            ("sp_p3_lib_mid_resid", *BE.MID_SLICES["p3_lib_mid"], "color_resid"),
            ("sp_p3_last_resid", *BE.STYLO_GROUPS["p3_last"], "color_resid"),
            ("sp_p3_last_mid_resid", *BE.MID_SLICES["p3_last_mid"], "color_resid"),
            ("sp_p3_ph_resid", *BE.STYLO_GROUPS["p3_ph"], "color_resid"),
            ("sp_p3_ph_mid_resid", *BE.MID_SLICES["p3_ph_mid"], "color_resid"),
            ("sp_d12_canon_resid", *BE.STYLO_GROUPS["d12_canon"], "color_resid"),
            ("sp_d12_mid_resid", *BE.MID_SLICES["d12_mid"], "color_resid"),
            ("sp_p5_canon_resid", *BE.STYLO_GROUPS["p5_canon"], "color_resid"),
            ("sp_p5_mid_resid", *BE.MID_SLICES["p5_mid"], "color_resid"),
            ("sp_p3_post_resid", *BE.STYLO_GROUPS["p3_post"], "color_resid"),
            ("sp_shape_chain_resid", *BE.STYLO_GROUPS["shape_chain"], "color_resid"),
            ("sp_rhythm_resid", *BE.STYLO_GROUPS["rhythm"], "color_resid"),
            ("sp_corner_seq_resid", *BE.STYLO_GROUPS["corner_seq"], "color_resid"),
            ("sp_corner_seq_cmatch", *BE.STYLO_GROUPS["corner_seq"], "color_match"),
            ("sp_canon_open_cmatch", *BE.STYLO_GROUPS["canon_open"], "color_match"),
            ("sp_canon_open_bm25", *BE.STYLO_GROUPS["canon_open"], "bm25_pool"),
        ]
        out_p = os.path.join(args.work_dir, "scores_sparse_full.npz")
        S_sparse = {}
        if os.path.exists(out_p):
            z = np.load(out_p)
            for k in z.files:
                sn, fn = k.split("__", 1)
                S_sparse.setdefault(fn, {})[sn] = z[k].astype(np.float32)
        ans32 = np.concatenate([p["ans"] for p in ctx["val_pools_map"]["s32"]])
        done_now = 0
        for name, c0, c1, mode in sparse_specs:
            if name in S_sparse:
                continue
            if done_now >= args.max_groups:
                break
            Xt_g = X_tr_mu_csc[:, c0:c1].tocsr()
            Xv_g = X_val_csc[:, c0:c1].tocsr()
            Xte_g = X_test_csc[:, c0:c1].tocsr()
            S_sparse[name] = score_sparse_multi(
                Xt_g, tr_mu_scol, Xv_g, ctx["val_scol"], Xte_g, ctx["test_scol"],
                ctx["val_pools_map"], ctx["g2r_val"], ctx["test_pools_map"], ctx["g2r_test"],
                mode=mode, idf=idf_all[c0:c1]
            )
            say(f"  [sparse] {name:24s} s32_alone={_quick_rr(S_sparse[name]['s32'], ans32):.4f}")
            done_now += 1
        save_multi_scores(out_p, S_sparse)
        say(f"[sparse] Saved {len(S_sparse)}/{len(sparse_specs)} groups -> {out_p}")
        return

    if args.stage == "tac":
        tm = np.load(os.path.join(args.work_dir, "tr_meta_full.npz"))
        D_tr_all = np.concatenate([
            np.load(os.path.join(args.work_dir, "D_tr_p1.npy")),
            np.load(os.path.join(args.work_dir, "D_tr_p2.npy")),
        ], axis=0)
        D_test = np.load(os.path.join(args.work_dir, "D_test.npy"))
        say(f"[tac] Fitting FULL {len(D_tr_all):,}-game Color-Standardized (`scol`) Dense Tactical PLDA...")
        Zt_all, Zt_val, Zt_test = color_standardize_3way(
            D_tr_all, tm["tr_all_scol"], ctx["D_val"], ctx["val_scol"], D_test, ctx["test_scol"]
        )
        plda_tac = SC.PLDA(Zt_all, tm["tr_all_player"], reg_w=2e-2, reg_b=1e-3)
        np.savez(
            os.path.join(args.work_dir, "vec_tac.npz"),
            Zt_tr=Zt_all[tm["sub_mask_in_all"]].astype(np.float16),
            Zt_val=Zt_val.astype(np.float16),
            Zt_test=Zt_test.astype(np.float16),
        )
        del D_tr_all, Zt_all; gc.collect()

        S_tac = {}
        for sname, pools in ctx["val_pools_map"].items():
            r = score_dense_pool_extended(Zt_val, ctx["val_scol"], pools, ctx["g2r_val"], plda_model=plda_tac, shrink=0.5, lam=0.5)
            for k, arr in r.items():
                S_tac.setdefault(f"tac_{k}", {})[sname] = arr
        for tname, pools in ctx["test_pools_map"].items():
            r = score_dense_pool_extended(Zt_test, ctx["test_scol"], pools, ctx["g2r_test"], plda_model=plda_tac, shrink=0.5, lam=0.5)
            for k, arr in r.items():
                S_tac.setdefault(f"tac_{k}", {})[tname] = arr
        ans32 = np.concatenate([p["ans"] for p in ctx["val_pools_map"]["s32"]])
        for k in ("plda", "plda_bal", "pool_plda", "pool_plda_bal", "cent", "bal_l2"):
            say(f"  [tac846k] tac_{k:16s} s32_alone={_quick_rr(S_tac[f'tac_{k}']['s32'], ans32):.4f}")
        out_p = os.path.join(args.work_dir, "scores_tac_full.npz")
        save_multi_scores(out_p, S_tac)
        say(f"[tac] DONE -> {out_p}")
        return

    if args.stage == "svd":
        tm = np.load(os.path.join(args.work_dir, "tr_meta_full.npz"))
        idf_all = tm["idf_all"]
        df_all = tm["df_all"]
        tr_sub_player = tm["tr_sub_player"]
        tr_sub_scol = tm["tr_sub_scol"]

        block_specs = {
            "local": ("Zu_loc", [BE.STYLO_GROUPS[g] for g in ("p3_lib", "p3_last", "p3_ph", "d12_canon", "p5_canon", "p3_post")], 192),
            "midinv": ("Zu_mid", [BE.MID_SLICES[g] for g in ("p3_lib_mid", "p3_last_mid", "p3_ph_mid", "d12_mid", "p5_mid")], 144),
            "joseki": ("Zu_jos", [BE.STYLO_GROUPS[g] for g in ("corner_seq", "canon_open", "shape_chain", "rhythm")], 144),
        }
        vkey, slices, k_svd = block_specs[args.block]
        cand_cols = np.concatenate([np.arange(a, b, dtype=np.int32) for a, b in slices])
        cand_df = df_all[cand_cols]
        keep_local = np.flatnonzero(cand_df >= 60)
        if len(keep_local) > 65536:
            keep_local = keep_local[np.argpartition(-cand_df[keep_local], 65536)[:65536]]
            keep_local.sort()
        keep_global = cand_cols[keep_local]
        K_col = len(keep_global)
        col_map = np.full(BE.VOC_STYLO, -1, np.int32)
        col_map[keep_global] = np.arange(K_col, dtype=np.int32)
        idf_b = idf_all[keep_global]

        def _filter_csr_fast(npz_path):
            X = sp.load_npz(npz_path).tocsr()
            nc = col_map[X.indices]
            m = nc >= 0
            # Fast row-pointer update without np.repeat!
            cs = np.empty(len(m) + 1, np.int64)
            cs[0] = 0
            np.cumsum(m, out=cs[1:])
            new_indptr = cs[X.indptr]
            new_indices = nc[m].astype(np.int32)
            new_data = (1.0 + np.log(X.data[m].astype(np.float32))) * idf_b[new_indices]
            out = sp.csr_matrix((new_data, new_indices, new_indptr), shape=(X.shape[0], K_col))
            del X, nc, m, cs
            return SC.l2_rows_csr(out)

        say(f"[svd:{args.block}] Fast CSR filtering ({K_col:,} cols) on p1, p2, val, test...")
        Xt1_n = _filter_csr_fast(os.path.join(args.work_dir, "tr_sub_p1.npz"))
        Xt2_n = _filter_csr_fast(os.path.join(args.work_dir, "tr_sub_p2.npz"))
        Xt_n = sp.vstack([Xt1_n, Xt2_n], format="csr")
        del Xt1_n, Xt2_n; gc.collect()
        Xv_n = _filter_csr_fast(os.path.join(ctx["pilot_feat_dir"], "val_sparse.npz"))
        Xte_n = _filter_csr_fast(os.path.join(args.work_dir, "test_sparse.npz"))

        say(f"[svd:{args.block}] nnz_tr={Xt_n.nnz:,}; running 3-way rSVD k={k_svd}...")
        U_tr, U_val, U_test = randomized_svd_csr_3way(Xt_n, Xv_n, Xte_n, k=k_svd, n_iter=2, seed=42, fit_rows=45000)
        del Xt_n, Xv_n, Xte_n; gc.collect()

        Zu_tr, Zu_val, Zu_test = color_standardize_3way(U_tr, tr_sub_scol, U_val, ctx["val_scol"], U_test, ctx["test_scol"])
        plda_u = SC.PLDA(Zu_tr, tr_sub_player, reg_w=2e-2, reg_b=1e-3)
        np.savez(
            os.path.join(args.work_dir, f"vec_{args.block}.npz"),
            **{f"{vkey}_tr": Zu_tr.astype(np.float16), f"{vkey}_val": Zu_val.astype(np.float16), f"{vkey}_test": Zu_test.astype(np.float16)},
        )

        S_blk = {}
        for sname, pools in ctx["val_pools_map"].items():
            r = score_dense_pool_extended(Zu_val, ctx["val_scol"], pools, ctx["g2r_val"], plda_model=plda_u, shrink=0.5, lam=0.5, compute_g2g=False)
            for k in ("plda", "plda_bal", "pool_plda", "pool_plda_bal", "cent", "bal_l2"):
                S_blk.setdefault(f"svd_{args.block}_{k}", {})[sname] = r[k]
        for tname, pools in ctx["test_pools_map"].items():
            r = score_dense_pool_extended(Zu_test, ctx["test_scol"], pools, ctx["g2r_test"], plda_model=plda_u, shrink=0.5, lam=0.5, compute_g2g=False)
            for k in ("plda", "plda_bal", "pool_plda", "pool_plda_bal", "cent", "bal_l2"):
                S_blk.setdefault(f"svd_{args.block}_{k}", {})[tname] = r[k]

        ans32 = np.concatenate([p["ans"] for p in ctx["val_pools_map"]["s32"]])
        for k in ("plda", "plda_bal", "pool_plda_bal", "bal_l2"):
            say(f"  [svd:{args.block}] svd_{args.block}_{k:14s} s32_alone={_quick_rr(S_blk[f'svd_{args.block}_{k}']['s32'], ans32):.4f}")
        out_p = os.path.join(args.work_dir, f"scores_svd_{args.block}.npz")
        save_multi_scores(out_p, S_blk)
        say(f"[svd:{args.block}] DONE -> {out_p}")
        return

    if args.stage == "mlp_train":
        tm = np.load(os.path.join(args.work_dir, "tr_meta_full.npz"))
        tr_sub_player = tm["tr_sub_player"]
        tr_sub_scol = tm["tr_sub_scol"]
        vt = np.load(os.path.join(args.work_dir, "vec_tac.npz"))
        vm = np.load(os.path.join(args.work_dir, "vec_midinv.npz"))
        if args.mlp_kind == "full":
            vl = np.load(os.path.join(args.work_dir, "vec_local.npz"))
            vj = np.load(os.path.join(args.work_dir, "vec_joseki.npz"))
            Z_tr = np.concatenate([vt["Zt_tr"], vl["Zu_loc_tr"], vm["Zu_mid_tr"], vj["Zu_jos_tr"]], axis=1).astype(np.float32)
            Z_val = np.concatenate([vt["Zt_val"], vl["Zu_loc_val"], vm["Zu_mid_val"], vj["Zu_jos_val"]], axis=1).astype(np.float32)
            Z_test = np.concatenate([vt["Zt_test"], vl["Zu_loc_test"], vm["Zu_mid_test"], vj["Zu_jos_test"]], axis=1).astype(np.float32)
            hidden, emb_dim, epochs = 640, 256, 15
        else:
            Z_tr = np.concatenate([vt["Zt_tr"], vm["Zu_mid_tr"]], axis=1).astype(np.float32)
            Z_val = np.concatenate([vt["Zt_val"], vm["Zu_mid_val"]], axis=1).astype(np.float32)
            Z_test = np.concatenate([vt["Zt_test"], vm["Zu_mid_test"]], axis=1).astype(np.float32)
            hidden, emb_dim, epochs = 512, 192, 14

        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        say(f"[mlp_train:{args.mlp_kind}] Z_tr={Z_tr.shape}, training seeds={seeds}...")
        for sd in seeds:
            ev, et = train_crosscolor_mlp_3way(
                Z_tr, tr_sub_player, tr_sub_scol, Z_val, Z_test,
                hidden=hidden, emb_dim=emb_dim, epochs=epochs, batch_players=128, k_per_player=4, seed=sd
            )
            np.savez(os.path.join(args.work_dir, f"emb_{args.mlp_kind}_s{sd}.npz"), E_val=ev.astype(np.float16), E_test=et.astype(np.float16))
            say(f"  Saved emb_{args.mlp_kind}_s{sd}.npz")
        return

    if args.stage == "mlp_score":
        full_seeds = [0, 1, 2]
        inv_seeds = [100, 101]
        ev_list, et_list = [], []
        for sd in full_seeds:
            z = np.load(os.path.join(args.work_dir, f"emb_full_s{sd}.npz"))
            ev_list.append(z["E_val"].astype(np.float32))
            et_list.append(z["E_test"].astype(np.float32))
        iv_list, it_list = [], []
        for sd in inv_seeds:
            z = np.load(os.path.join(args.work_dir, f"emb_inv_s{sd}.npz"))
            iv_list.append(z["E_val"].astype(np.float32))
            it_list.append(z["E_test"].astype(np.float32))

        E_full_val = SC.l2_rows_dense(np.concatenate(ev_list, axis=1))
        E_full_test = SC.l2_rows_dense(np.concatenate(et_list, axis=1))
        E_inv_val = SC.l2_rows_dense(np.concatenate(iv_list, axis=1))
        E_inv_test = SC.l2_rows_dense(np.concatenate(it_list, axis=1))

        S_mlp = {}
        ans32 = np.concatenate([p["ans"] for p in ctx["val_pools_map"]["s32"]])

        def _score_ens(prefix, v_seeds, t_seeds, E_cat_v, E_cat_t):
            for m in ("cent", "bal_l2", "both", "g2g", "pool_plda", "pool_plda_bal"):
                S_mlp[f"{prefix}_{m}"] = {}
            for split_name, pools in ctx["val_pools_map"].items():
                r_cat = score_dense_pool_extended(E_cat_v, ctx["val_scol"], pools, ctx["g2r_val"], plda_model=None, shrink=0.5, lam=0.5, compute_plda=False)
                for m in ("cent", "bal_l2", "both", "g2g"):
                    S_mlp[f"{prefix}_{m}"][split_name] = r_cat[m]
                acc_pp, acc_ppb = 0.0, 0.0
                for sv in v_seeds:
                    rs = score_dense_pool_extended(sv, ctx["val_scol"], pools, ctx["g2r_val"], plda_model=None, shrink=0.5, lam=0.5, compute_g2g=False)
                    acc_pp = acc_pp + rs["pool_plda"]
                    acc_ppb = acc_ppb + rs["pool_plda_bal"]
                S_mlp[f"{prefix}_pool_plda"][split_name] = SC.zrow(acc_pp / len(v_seeds))
                S_mlp[f"{prefix}_pool_plda_bal"][split_name] = SC.zrow(acc_ppb / len(v_seeds))
            for tname, pools in ctx["test_pools_map"].items():
                r_cat = score_dense_pool_extended(E_cat_t, ctx["test_scol"], pools, ctx["g2r_test"], plda_model=None, shrink=0.5, lam=0.5, compute_plda=False)
                for m in ("cent", "bal_l2", "both", "g2g"):
                    S_mlp[f"{prefix}_{m}"][tname] = r_cat[m]
                acc_pp, acc_ppb = 0.0, 0.0
                for st in t_seeds:
                    rs = score_dense_pool_extended(st, ctx["test_scol"], pools, ctx["g2r_test"], plda_model=None, shrink=0.5, lam=0.5, compute_g2g=False)
                    acc_pp = acc_pp + rs["pool_plda"]
                    acc_ppb = acc_ppb + rs["pool_plda_bal"]
                S_mlp[f"{prefix}_pool_plda"][tname] = SC.zrow(acc_pp / len(t_seeds))
                S_mlp[f"{prefix}_pool_plda_bal"][tname] = SC.zrow(acc_ppb / len(t_seeds))
            for m in ("cent", "bal_l2", "both", "g2g", "pool_plda", "pool_plda_bal"):
                say(f"  [mlp_score] {prefix}_{m:14s} s32_alone={_quick_rr(S_mlp[f'{prefix}_{m}']['s32'], ans32):.4f}")

        _score_ens("ccmlp", ev_list, et_list, E_full_val, E_full_test)
        _score_ens("ccmlp_inv", iv_list, it_list, E_inv_val, E_inv_test)

        out_p = os.path.join(args.work_dir, "scores_mlp_full.npz")
        save_multi_scores(out_p, S_mlp)
        emb_p = os.path.join(args.work_dir, "stylo_embs_full.npz")
        np.savez(
            emb_p,
            val_games=ctx["val_games"],
            id2_games=ctx["id2_games"],
            E_full_val=E_full_val.astype(np.float16),
            E_full_test=E_full_test.astype(np.float16),
            E_inv_val=E_inv_val.astype(np.float16),
            E_inv_test=E_inv_test.astype(np.float16),
        )
        say(f"[mlp_score] DONE -> {out_p}, {emb_p}")


if __name__ == "__main__":
    main()
