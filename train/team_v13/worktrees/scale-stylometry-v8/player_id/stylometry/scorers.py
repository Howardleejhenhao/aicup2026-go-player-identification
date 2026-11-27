"""Scoring engines for Go board-state stylometry (zero sklearn dependency, strictly leak-free).

Provides:
  - Sparse TF-IDF / Sublinear TF-IDF / BM25 scoring (pooled cosine, candidate-centroid, g2g)
  - Exact O(nnz) Color-Residualized Sparse Centroid Cosine (removes Black-vs-White global mean shift!)
  - Color-Conditioned Matching (B-to-B / W-to-W with smooth shrinkage to all-games profile)
  - Fast Randomized SVD on sparse CSR matrices (fitted strictly on non-val train games)
  - Color-Standardized Global PLDA & Candidate-Pool PLDA
  - PyTorch Cross-Color Metric MLP (CosFace + Cross-Color SupCon) on dense tactical + SVD shape vectors
"""
import math
import time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


def zrow(s):
    s = np.asarray(s, dtype=np.float32)
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


def l2_rows_dense(X):
    nrm = np.linalg.norm(X, axis=-1, keepdims=True)
    return (X / np.maximum(nrm, 1e-9)).astype(np.float32)


def l2_rows_csr(X):
    """Row L2-normalize a CSR matrix in-place/copy without sklearn."""
    X = X.tocsr(copy=True).astype(np.float32)
    sq = np.asarray(X.multiply(X).sum(1)).ravel()
    inv = np.where(sq > 0, 1.0 / np.sqrt(sq + 1e-12), 0.0).astype(np.float32)
    return sp.diags(inv) @ X


def sublinear_tf_csr(X):
    """Replace positive counts x -> 1 + log(x)."""
    X = X.tocsr(copy=True).astype(np.float32)
    if X.nnz > 0:
        X.data = 1.0 + np.log(X.data)
    return X


def bm25_csr(X, idf, avgdl, k1=1.2, b=0.75):
    """Apply BM25 term weighting to a CSR count matrix."""
    X = X.tocsr(copy=True).astype(np.float32)
    dl = np.asarray(X.sum(1)).ravel().astype(np.float32)
    norm = k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
    row_idx = np.repeat(np.arange(X.shape[0], dtype=np.int32), np.diff(X.indptr))
    tf = X.data
    X.data = (tf * (k1 + 1.0)) / (tf + norm[row_idx] + 1e-9)
    return X.multiply(idf).tocsr()



def fit_idf_fast(X_tr):
    df = np.bincount(X_tr.indices, minlength=X_tr.shape[1]).astype(np.float64)
    return (np.log((X_tr.shape[0] + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)


def slice_csr_fast(X_csc, c0, c1):
    return X_csc[:, c0:c1].tocsr()

def fit_idf(X_tr):
    df = np.asarray((X_tr > 0).sum(0)).ravel().astype(np.float64)
    idf = (np.log((X_tr.shape[0] + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
    return idf


def agg_csr(X, sets):
    """Sum CSR rows for each list/array of row indices in `sets`."""
    rows = np.concatenate([np.full(len(g), i, np.int32) for i, g in enumerate(sets)])
    cols = np.concatenate(sets).astype(np.int32)
    A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(sets), X.shape[0]))
    return (A @ X).tocsr()


def score_sparse_group_pools(X_val_grp, X_tr_grp, val_color, tr_color, pools, g2r, mode="sublinear_cent", idf=None):
    """Score one sparse feature group across all evaluation pools (e.g. 8 pools x 500 q x 400 cand).

    Supported modes:
      - sublinear_pool : pooled 1+log(tf) * idf cosine
      - bm25_pool      : pooled BM25 cosine
      - sublinear_cent : candidate centroid of L2-normalized per-game sublinear TF-IDF vectors, averaged over query games
      - color_resid    : EXACT O(nnz) color-residualized sparse centroid cosine!
                         Subtracts global Black-mean / White-mean (fitted on X_tr_grp) before L2-normalizing!
      - color_match    : color-conditioned (B-to-B / W-to-W) candidate centroid with smooth shrinkage to all-games centroid
      - g2g            : game-to-game log-mean-exp (beta=10) on L2-normalized per-game sublinear TF-IDF
    """
    if idf is None:
        idf = fit_idf_fast(X_tr_grp)
    if mode == "sublinear_pool":
        out = []
        for p in pools:
            cand_r = [g2r[c] for c in p["cand"]]
            q_r = [g2r[q] for q in p["q"]]
            C = l2_rows_csr(sublinear_tf_csr(agg_csr(X_val_grp, cand_r)).multiply(idf))
            Q = l2_rows_csr(sublinear_tf_csr(agg_csr(X_val_grp, q_r)).multiply(idf))
            out.append(zrow((Q @ C.T).toarray()))
        return np.concatenate(out, axis=0)

    if mode == "bm25_pool":
        avgdl = float(X_tr_grp.sum(1).mean())
        out = []
        for p in pools:
            cand_r = [g2r[c] for c in p["cand"]]
            q_r = [g2r[q] for q in p["q"]]
            C = l2_rows_csr(bm25_csr(agg_csr(X_val_grp, cand_r), idf, avgdl * 10.0))
            Q = l2_rows_csr(bm25_csr(agg_csr(X_val_grp, q_r), idf, avgdl * 2.5))
            out.append(zrow((Q @ C.T).toarray()))
        return np.concatenate(out, axis=0)

    # Per-game L2-normalized sublinear TF-IDF
    Xv = l2_rows_csr(sublinear_tf_csr(X_val_grp).multiply(idf))

    if mode == "sublinear_cent":
        out = []
        for p in pools:
            cand_r = [g2r[c] for c in p["cand"]]
            q_r = [g2r[q] for q in p["q"]]
            C = l2_rows_csr(agg_csr(Xv, cand_r))
            qg = np.concatenate(q_r)
            qb = np.cumsum([0] + [len(x) for x in q_r])
            S = (Xv[qg] @ C.T).toarray().astype(np.float32)
            M = np.add.reduceat(S, qb[:-1], axis=0) / np.diff(qb)[:, None]
            out.append(zrow(M))
        return np.concatenate(out, axis=0)

    if mode == "g2g":
        beta = 10.0
        out = []
        for p in pools:
            cand_r = [g2r[c] for c in p["cand"]]
            q_r = [g2r[q] for q in p["q"]]
            cg = np.concatenate(cand_r)
            qg = np.concatenate(q_r)
            cb = np.cumsum([0] + [len(c) for c in cand_r])
            qb = np.cumsum([0] + [len(x) for x in q_r])
            raw = (Xv[qg] @ Xv[cg].T).toarray().astype(np.float64)
            ex = np.exp(beta * raw)
            cs = np.concatenate([np.zeros((ex.shape[0], 1)), np.cumsum(ex, 1)], 1)
            M = np.log((cs[:, cb[1:]] - cs[:, cb[:-1]]) / np.diff(cb) + 1e-12) / beta
            out.append(zrow(np.add.reduceat(M, qb[:-1], axis=0) / np.diff(qb)[:, None]))
        return np.concatenate(out, axis=0)

    if mode == "color_resid":
        # Exact O(nnz) color-residualized sparse centroid cosine!
        Xtr_n = l2_rows_csr(sublinear_tf_csr(X_tr_grp).multiply(idf))
        mB = tr_color == 0
        mW = tr_color == 1
        muB = np.asarray(Xtr_n[mB].mean(0)).ravel().astype(np.float32)
        muW = np.asarray(Xtr_n[mW].mean(0)).ravel().astype(np.float32)
        nB2 = float(np.dot(muB, muB))
        nW2 = float(np.dot(muW, muW))
        dBW = float(np.dot(muB, muW))

        # Precompute dot products of every val game with muB and muW (dense vector matvec, O(nnz)!)
        dot_v_B = np.asarray(Xv @ muB).ravel().astype(np.float32)
        dot_v_W = np.asarray(Xv @ muW).ravel().astype(np.float32)
        # Per-game squared norm of residualized vector ||v - mu_c||^2 = 1 - 2 v.mu_c + ||mu_c||^2
        # (Exact norm for games with nnz>0; handle empty games cleanly)
        row_sq = np.asarray(Xv.multiply(Xv).sum(1)).ravel().astype(np.float32)
        nrm_v = np.sqrt(
            np.maximum(
                row_sq - 2.0 * np.where(val_color == 0, dot_v_B, dot_v_W) + np.where(val_color == 0, nB2, nW2),
                1e-9,
            )
        ).astype(np.float32)
        # Scale each game row by 1/nrm_v so residualized game vector is unit-length:
        #   r_i = (Xv[i] - mu_{c_i}) / nrm_v[i] = a_i * Xv[i] - a_i * mu_{c_i}
        # Then candidate centroid C_j = mean_{i in cand_j} r_i = (sum a_i Xv[i]) / nc - wB_j * muB - wW_j * muW
        a_v = (1.0 / nrm_v).astype(np.float32)
        Xv_s = sp.diags(a_v) @ Xv
        dot_s_B = dot_v_B * a_v
        dot_s_W = dot_v_W * a_v

        out = []
        for p in pools:
            cand_r = [g2r[c] for c in p["cand"]]
            q_r = [g2r[q] for q in p["q"]]
            nc = np.array([len(c) for c in cand_r], np.float32)
            # Sparse part of unnormalized candidate centroid: U_j = mean(Xv_s[cand_j])
            U = sp.diags(1.0 / nc) @ agg_csr(Xv_s, cand_r)
            wB = np.array([a_v[c][val_color[c] == 0].sum() / len(c) for c in cand_r], np.float32)
            wW = np.array([a_v[c][val_color[c] == 1].sum() / len(c) for c in cand_r], np.float32)
            # Exact squared norm of candidate centroid ||U_j - wB_j muB - wW_j muW||^2
            u_sq = np.asarray(U.multiply(U).sum(1)).ravel().astype(np.float32)
            u_B = np.asarray(U @ muB).ravel().astype(np.float32)
            u_W = np.asarray(U @ muW).ravel().astype(np.float32)
            c_sq = u_sq - 2.0 * (wB * u_B + wW * u_W) + (wB * wB * nB2 + wW * wW * nW2 + 2.0 * wB * wW * dBW)
            c_inv = (1.0 / np.sqrt(np.maximum(c_sq, 1e-9))).astype(np.float32)

            qg = np.concatenate(q_r)
            qb = np.cumsum([0] + [len(x) for x in q_r])
            qc = val_color[qg]
            # Exact dot product between r_q = Xv_s[q] - a_q * mu_{c_q} and C_j = U_j - wB_j muB - wW_j muW
            S = (Xv_s[qg] @ U.T).toarray().astype(np.float32)
            # Subtract Xv_s[q] . (wB_j muB + wW_j muW)
            S -= dot_s_B[qg, None] * wB[None, :] + dot_s_W[qg, None] * wW[None, :]
            # Subtract a_q * mu_{c_q} . U_j
            aq = a_v[qg]
            S -= aq[:, None] * np.where(qc[:, None] == 0, u_B[None, :], u_W[None, :])
            # Add a_q * mu_{c_q} . (wB_j muB + wW_j muW)
            mu_q_B = np.where(qc == 0, nB2, dBW).astype(np.float32)
            mu_q_W = np.where(qc == 0, dBW, nW2).astype(np.float32)
            S += aq[:, None] * (mu_q_B[:, None] * wB[None, :] + mu_q_W[:, None] * wW[None, :])
            S *= c_inv[None, :]

            M = np.add.reduceat(S, qb[:-1], axis=0) / np.diff(qb)[:, None]
            out.append(zrow(M))
        return np.concatenate(out, axis=0)

    if mode == "color_match":
        # Color-matched centroid (B-to-B / W-to-W) with shrinkage to all-games centroid when candidate has few same-color games
        out = []
        for p in pools:
            cand_r = [g2r[c] for c in p["cand"]]
            q_r = [g2r[q] for q in p["q"]]
            C_all = l2_rows_csr(agg_csr(Xv, cand_r))
            # Build B-only and W-only candidate centroids
            cB_sets = [c[val_color[c] == 0] for c in cand_r]
            cW_sets = [c[val_color[c] == 1] for c in cand_r]
            nB = np.array([len(x) for x in cB_sets], np.float32)
            nW = np.array([len(x) for x in cW_sets], np.float32)
            # Avoid empty index concatenation by using dummy row 0 when empty (weighted by 0 later)
            C_B = l2_rows_csr(agg_csr(Xv, [x if len(x) > 0 else np.array([0], np.int32) for x in cB_sets]))
            C_W = l2_rows_csr(agg_csr(Xv, [x if len(x) > 0 else np.array([0], np.int32) for x in cW_sets]))

            qg = np.concatenate(q_r)
            qb = np.cumsum([0] + [len(x) for x in q_r])
            qc = val_color[qg]
            S_all = (Xv[qg] @ C_all.T).toarray().astype(np.float32)
            S_B = (Xv[qg] @ C_B.T).toarray().astype(np.float32)
            S_W = (Xv[qg] @ C_W.T).toarray().astype(np.float32)
            # Shrinkage weight w = n_same / (n_same + 3.0)
            w_same = np.where(qc[:, None] == 0, nB[None, :] / (nB[None, :] + 3.0), nW[None, :] / (nW[None, :] + 3.0))
            S_same = np.where(qc[:, None] == 0, S_B, S_W)
            S = w_same * S_same + (1.0 - w_same) * S_all
            M = np.add.reduceat(S, qb[:-1], axis=0) / np.diff(qb)[:, None]
            out.append(zrow(M))
        return np.concatenate(out, axis=0)

    raise ValueError(f"Unknown mode: {mode}")


def randomized_svd_csr(X_tr, X_val, k=192, n_iter=2, seed=0, fit_rows=40000):
    """Fast randomized SVD (Halko-Martinsson-Tropp) fitted STRICTLY on X_tr (subsampled to fit_rows for basis),
    then projecting ALL X_tr and X_val onto V_k. Returns (Z_tr, Z_val) as float32 [n, k]."""
    rng = np.random.default_rng(seed)
    if fit_rows and X_tr.shape[0] > fit_rows:
        idx = np.sort(rng.choice(X_tr.shape[0], fit_rows, replace=False))
        X_fit = X_tr[idx]
    else:
        X_fit = X_tr
    n_feat = X_fit.shape[1]
    l = k + 16
    Omega = rng.standard_normal((n_feat, l)).astype(np.float32)
    Y = (X_fit @ Omega).astype(np.float32)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(n_iter):
        Z = (X_fit.T @ Q).astype(np.float32)
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = (X_fit @ Qz).astype(np.float32)
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B = (Q.T @ X_fit).astype(np.float32)  # [l, n_feat]
    G = (B @ B.T).astype(np.float64)      # [l, l] Gram matrix -> instant eigh!
    w, U = np.linalg.eigh(G)
    idx_top = np.argsort(w)[::-1][:k]
    s_top = np.sqrt(np.maximum(w[idx_top], 1e-12))
    U_k = U[:, idx_top]
    V_k = np.ascontiguousarray((B.T @ U_k.astype(np.float32)) / s_top.astype(np.float32)[None, :], dtype=np.float32)
    Z_tr = (X_tr @ V_k).astype(np.float32)
    Z_val = (X_val @ V_k).astype(np.float32)
    return Z_tr, Z_val


def color_standardize(Z_tr, tr_color, Z_val, val_color, clip=8.0):
    """Standardize features separately for Black (color=0) and White (color=1) using stats from Z_tr ONLY.
    Removes the global Black-vs-White distribution shift that causes the -0.2773 color-mismatch cliff!"""
    out_tr = np.empty_like(Z_tr, dtype=np.float32)
    out_val = np.empty_like(Z_val, dtype=np.float32)
    for c in (0, 1):
        m_tr = tr_color == c
        m_val = val_color == c
        mu = Z_tr[m_tr].mean(0)
        sd = Z_tr[m_tr].std(0) + 1e-6
        out_tr[m_tr] = np.clip((Z_tr[m_tr] - mu) / sd, -clip, clip)
        out_val[m_val] = np.clip((Z_val[m_val] - mu) / sd, -clip, clip)
    return out_tr, out_val


class PLDA:
    """Two-level Gaussian PLDA (matches player_id/humansl/prof_eval.py and hsl_fuse.py)."""

    def __init__(self, Z_tr, ptr, reg_w=1e-2, reg_b=1e-3):
        Z = Z_tr.astype(np.float64)
        o = np.argsort(ptr, kind="stable")
        Z, ptr = Z[o], ptr[o]
        _, st, cnt = np.unique(ptr, return_index=True, return_counts=True)
        keep = cnt >= 2
        means = np.add.reduceat(Z, st, axis=0) / cnt[:, None]
        dev = Z - np.repeat(means, cnt, axis=0)
        keepg = np.repeat(keep, cnt)
        d = Z.shape[1]
        self.Sw = dev[keepg].T @ dev[keepg] / (keepg.sum() - keep.sum()) + reg_w * np.eye(d)
        mc = means[keep]
        Sb = np.cov(mc.T) - self.Sw * np.mean(1.0 / cnt[keep])
        w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
        Sb = (U * np.clip(w_, reg_b, None)) @ U.T
        self.mu0 = mc.mean(0)
        self.Swi = np.linalg.inv(self.Sw)
        self.Sbi = np.linalg.inv(Sb)

    def scores(self, Z_val, cand_r, q_r, nc=10):
        mc_ = np.stack([Z_val[c].mean(0) for c in cand_r]).astype(np.float64)
        out = np.zeros((len(q_r), len(cand_r)), np.float32)
        Sp = np.linalg.inv(self.Sbi + nc * self.Swi)
        muh = (Sp @ (self.Sbi @ self.mu0[:, None] + nc * self.Swi @ mc_.T)).T
        nqs = np.array([len(g) for g in q_r])
        mq = np.stack([Z_val[g].mean(0) for g in q_r]).astype(np.float64)
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq)
            M = self.Sw / nq + Sp
            Li = np.linalg.inv(np.linalg.cholesky(M))
            dif = (mq[idx][:, None, :] - muh[None]) @ Li.T
            out[idx] = -0.5 * (dif ** 2).sum(-1)
        return out


def pool_plda_scores(Z_val, cand_r, q_r, shrink=0.5, nc=10):
    """Candidate-pool Gaussian PLDA (matches seqx_eval.pool_plda_scores; uses ONLY candidate pool labeled games)."""
    cg = np.concatenate(cand_r)
    Z_c = Z_val[cg].astype(np.float64)
    n_cand = len(cand_r)
    d = Z_val.shape[1]
    C_means = np.stack([Z_val[c].mean(0) for c in cand_r]).astype(np.float64)
    rep = np.repeat(C_means, [len(c) for c in cand_r], axis=0)
    dev = Z_c - rep
    Sw = (dev.T @ dev) / max(len(Z_c) - n_cand, 1)
    Sw = (1.0 - shrink) * Sw + shrink * np.diag(np.diag(Sw)) + 1e-3 * np.eye(d)
    Sb = np.cov(C_means.T) - Sw / nc
    w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
    Sb = (U * np.clip(w_, 1e-3, None)) @ U.T
    mu0 = C_means.mean(0)
    Swi = np.linalg.inv(Sw)
    Sbi = np.linalg.inv(Sb)
    Sp = np.linalg.inv(Sbi + nc * Swi)
    muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ C_means.T)).T

    out = np.zeros((len(q_r), n_cand), np.float32)
    nqs = np.array([len(g) for g in q_r])
    mq = np.stack([Z_val[g].mean(0) for g in q_r]).astype(np.float64)
    for nq in np.unique(nqs):
        idx = np.flatnonzero(nqs == nq)
        M = Sw / nq + Sp
        Li = np.linalg.inv(np.linalg.cholesky(M))
        dif = (mq[idx][:, None, :] - muh[None]) @ Li.T
        out[idx] = -0.5 * (dif ** 2).sum(-1)
    return out


def score_dense_pools(Z_val, pools, g2r, plda_model=None, shrink=0.5):
    """Return dict of z-scored [N_q, 400] matrices: cent, g2g, pool_plda, and optional global plda."""
    E = l2_rows_dense(Z_val)
    res = {k: [] for k in ("cent", "g2g", "pool_plda")}
    if plda_model is not None:
        res["plda"] = []

    beta = 10.0
    for p in pools:
        cand_r = [g2r[c] for c in p["cand"]]
        q_r = [g2r[q] for q in p["q"]]

        # Centroid cosine
        cent = l2_rows_dense(np.stack([E[c].mean(0) for c in cand_r]))
        S_cent = np.stack([(E[q] @ cent.T).mean(0) for q in q_r])
        res["cent"].append(zrow(S_cent))

        # G2G log-mean-exp
        cg = np.concatenate(cand_r)
        qg = np.concatenate(q_r)
        cb = np.cumsum([0] + [len(c) for c in cand_r])
        qb = np.cumsum([0] + [len(q) for q in q_r])
        raw = (E[qg] @ E[cg].T).astype(np.float64)
        ex = np.exp(beta * raw)
        cs = np.concatenate([np.zeros((ex.shape[0], 1)), np.cumsum(ex, 1)], 1)
        M = np.log((cs[:, cb[1:]] - cs[:, cb[:-1]]) / np.diff(cb) + 1e-12) / beta
        res["g2g"].append(zrow(np.add.reduceat(M, qb[:-1], axis=0) / np.diff(qb)[:, None]))

        # Pool PLDA
        res["pool_plda"].append(zrow(pool_plda_scores(Z_val, cand_r, q_r, shrink=shrink, nc=10)))

        # Global PLDA
        if plda_model is not None:
            res["plda"].append(zrow(plda_model.scores(Z_val, cand_r, q_r, nc=10)))

    return {k: np.concatenate(v, axis=0) for k, v in res.items()}


class CrossColorMLP(nn.Module):
    """Residual bottleneck MLP trained with CosFace + Cross-Color SupCon to unify B and W games of the same player."""

    def __init__(self, d_in, hidden=512, emb=256, drop=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden))
        self.nf = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, emb)

    def forward(self, x):
        h = self.in_proj(x)
        h = h + 0.5 * self.b1(h)
        h = h + 0.5 * self.b2(h)
        return F.normalize(self.head(self.nf(h)), dim=-1)


def train_crosscolor_mlp(Z_tr, ptr, tr_color, Z_val, epochs=18, batch_players=64, k_per_player=4, emb_dim=256, seed=0):
    """Train CrossColorMLP strictly on non-val players (`Z_tr`, `ptr`) with CosFace + Cross-Color SupCon.
    Explicitly samples BOTH Black and White games of each player in every batch when available!"""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Filter players with >= 4 games
    up, inv, cnt = np.unique(ptr, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 4
    idx_ok = np.flatnonzero(ok)
    y_all = np.unique(inv[ok], return_inverse=True)[1].astype(np.int64)
    ncls = int(y_all.max()) + 1

    # Group game indices by player and color for cross-color balanced sampling
    by_pl_B = [[] for _ in range(ncls)]
    by_pl_W = [[] for _ in range(ncls)]
    for pos, y in zip(idx_ok, y_all):
        if tr_color[pos] == 0:
            by_pl_B[y].append(int(pos))
        else:
            by_pl_W[y].append(int(pos))
    by_pl_B = [np.array(g, np.int64) for g in by_pl_B]
    by_pl_W = [np.array(g, np.int64) for g in by_pl_W]
    by_pl_all = [np.concatenate([b, w]) for b, w in zip(by_pl_B, by_pl_W)]

    net = CrossColorMLP(Z_tr.shape[1], hidden=512, emb=emb_dim, drop=0.25).to(dev)
    W = nn.Parameter(torch.randn(ncls, emb_dim, device=dev) * 0.05)
    opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=1.5e-3, weight_decay=2e-2)

    steps_per_ep = max(1, (ncls // batch_players) * 2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep)
    scale = 24.0
    margin = 0.15

    X_tr_t = torch.from_numpy(Z_tr.astype(np.float32))
    for ep in range(epochs):
        net.train()
        tot_loss = 0.0
        for _ in range(steps_per_ep):
            ps = rng.choice(ncls, batch_players, replace=False)
            g_batch = []
            y_batch = []
            c_batch = []
            for p in ps:
                b, w, al = by_pl_B[p], by_pl_W[p], by_pl_all[p]
                if len(b) > 0 and len(w) > 0:
                    kb = k_per_player // 2
                    kw = k_per_player - kb
                    sel_b = rng.choice(b, kb, replace=len(b) < kb)
                    sel_w = rng.choice(w, kw, replace=len(w) < kw)
                    sel = np.concatenate([sel_b, sel_w])
                else:
                    sel = rng.choice(al, k_per_player, replace=len(al) < k_per_player)
                g_batch.append(sel)
                y_batch.append(np.full(k_per_player, p, np.int64))
                c_batch.append(tr_color[sel])
            gi = np.concatenate(g_batch)
            yb = torch.from_numpy(np.concatenate(y_batch)).to(dev)
            cb = torch.from_numpy(np.concatenate(c_batch)).to(dev)
            xb = X_tr_t[gi].to(dev)
            # Mild Gaussian noise augmentation
            xb = xb + 0.05 * torch.randn_like(xb)

            e = net(xb)
            Wn = F.normalize(W, dim=-1)
            cos = e @ Wn.T
            lg = scale * (cos - margin * F.one_hot(yb, ncls).float())
            loss_cf = F.cross_entropy(lg, yb)

            # Cross-color SupCon: extra weight (2.0x) on same-player OPPOSITE-color pairs!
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

            # Set-mean classification loss (mean of K games per player -> matches centroid scoring!)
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
            print(f"  [CrossColorMLP ep {ep+1:2d}/{epochs}] loss={tot_loss/steps_per_ep:.3f} ({time.time()-t0:.1f}s on {dev})", flush=True)

    # Embed Z_val in batches
    net.eval()
    embs = []
    X_val_t = torch.from_numpy(Z_val.astype(np.float32))
    with torch.no_grad():
        for i in range(0, len(Z_val), 2048):
            embs.append(net(X_val_t[i : i + 2048].to(dev)).cpu().numpy())
    return np.concatenate(embs, axis=0).astype(np.float32)
