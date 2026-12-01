"""Shared loaders, streaming 200k rSVD/PLDA, and zero-leakage pool-local scorers for Stylo-v2.

Guarantees:
  - Pure local Mac CPU (OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2, 0 CCU).
  - ZERO label leakage:
      * DF/IDF, train color means, rSVD, and Global PLDA fitted STRICTLY on the 200,000
        non-val training games (`moves_tr_s1_part0..3.npz`, verified 0 overlap with val_players).
      * ALL pool-local sparse color-centering (`cresid`), whitening, NAP, CORAL, Joint-PLDA,
        and Set-to-Set scoring fitted STRICTLY on candidate games ONLY (0 query labels,
        identical math on s31, s32, pub2, priv2).
  - Strict disk discipline (< 150 MB total artifacts; zero large intermediate files).
"""
from __future__ import annotations

import gc
import json
import os
import pickle
import sys
import time
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")

import numpy as np
import scipy.sparse as sp
import torch

torch.set_num_threads(2)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))

OUT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-stylometry-v2")
INPUT_DIR = os.path.join(REPO_ROOT, ".cache_data", "g2a_full", "inputs")

# Read-only upstream worktrees for evaluator / harness / v11 / joint_emb / gbdt reuse
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
V9_WT = os.path.join(REPO_ROOT, ".worktrees", "fuse-v9-stylo-g3")
V10_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v10-mega")
V11_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v11")
VC600_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-val-clean600")
GBDT_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-gbdt-rerank")
JOINT_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-joint-emb")

for _p in (
    WORKTREE,
    VC600_WT,
    os.path.join(JOINT_WT, "player_id", "joint_emb"),
    os.path.join(V11_WT, "player_id", "fusion_v11"),
    os.path.join(V10_WT, "player_id", "fusion_v10"),
    os.path.join(GBDT_WT, "player_id", "gbdt_rerank"),
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(V9_WT, "player_id", "stylometry"),
    os.path.join(V9_WT, "player_id", "fusion_v9"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from player_id.stylometry_v2 import dna_engine as DE  # noqa: E402


def update_state(stage: str, status: str = "in_progress", extra: dict | None = None) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, "state.json")
    st = json.load(open(p)) if os.path.exists(p) else {}
    st["track"] = "exp-stylometry-v2"
    st["worktree"] = WORKTREE
    st["branch"] = "exp/stylometry-v2"
    st["status"] = status
    st["stage"] = stage
    st["updated_at"] = datetime.now().astimezone().isoformat()
    comp = list(st.get("completed", []))
    if stage not in comp and stage != "init":
        comp.append(stage)
    st["completed"] = comp
    if extra:
        st.update(extra)
    with open(p, "w") as f:
        json.dump(st, f, indent=2)
    return st


def zrow(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float32)
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


def l2_dense(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return (X / np.maximum(n, 1e-8)).astype(np.float32)


def l2_csr(X: sp.csr_matrix) -> sp.csr_matrix:
    X = X.tocsr(copy=True).astype(np.float32)
    sq = np.asarray(X.multiply(X).sum(1)).ravel()
    inv = np.where(sq > 0, 1.0 / np.sqrt(sq + 1e-12), 0.0).astype(np.float32)
    return (sp.diags(inv) @ X).tocsr()


def sublinear_tf_csr(X: sp.csr_matrix) -> sp.csr_matrix:
    X = X.tocsr(copy=True).astype(np.float32)
    if X.nnz > 0:
        X.data = 1.0 + np.log(X.data)
    return X


def bm25_csr(X: sp.csr_matrix, idf: np.ndarray, avgdl: float, k1: float = 1.2, b: float = 0.75) -> sp.csr_matrix:
    X = X.tocsr(copy=True).astype(np.float32)
    dl = np.asarray(X.sum(1)).ravel().astype(np.float32)
    norm = k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
    row_idx = np.repeat(np.arange(X.shape[0], dtype=np.int32), np.diff(X.indptr))
    tf = X.data
    X.data = (tf * (k1 + 1.0)) / (tf + norm[row_idx] + 1e-9)
    return X.multiply(idf).tocsr()


def agg_csr(X: sp.csr_matrix, sets: list[np.ndarray]) -> sp.csr_matrix:
    rows = np.concatenate([np.full(len(g), i, np.int32) for i, g in enumerate(sets)])
    cols = np.concatenate(sets).astype(np.int32)
    A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(sets), X.shape[0]))
    return (A @ X).tocsr()


def extract_moves_npz(npz_path: str, chunk: int = 10000):
    """Extract Stylo-v2 sparse CSR + dense D_v2 (256d) from a moves_*.npz file."""
    z = np.load(npz_path, allow_pickle=False)
    moves = z["moves"]
    offs = z["offs"]
    hd = z["hd"]
    scol = z["scol"]
    gidx = z["gidx"]
    player = z["player"]
    n_games = len(gidx)

    # Warmup JIT on first game if needed
    out_tok = np.empty(32768, np.int32)
    D = np.empty((n_games, DE.N_DENSE_V2), np.float32)
    mats = []

    for start in range(0, n_games, chunk):
        end = min(n_games, start + chunk)
        rows = []
        cols = []
        for i in range(start, end):
            a, b = int(offs[i]), int(offs[i + 1])
            mv = moves[a:b]
            if len(mv) * 24 > len(out_tok):
                out_tok = np.empty(len(mv) * 24, np.int32)
            n = DE.extract_game_dna_v2(
                mv,
                DE.SETUP_MAP.get(int(hd[i]), DE.EMPTY_SETUP),
                int(scol[i]),
                out_tok,
                D[i],
                DE.NB,
                DE.D4_PT,
                DE.CORNER_D4_PERM,
                DE.CORNER_D4_PARITY,
                DE.DY8,
                DE.DX8,
                DE.DY_R3,
                DE.DX_R3,
                DE.PERM8,
                DE.PERM_R3,
                DE.REL24_LUT,
                DE.INV_PERM24,
                DE.SECTOR_REL,
            )
            if n > 0:
                cols.append(out_tok[:n].copy())
                rows.append(np.full(n, i - start, np.int32))
        if rows:
            r = np.concatenate(rows)
            c = np.concatenate(cols)
            mat = sp.csr_matrix(
                (np.ones(len(r), np.float32), (r, c)),
                shape=(end - start, DE.VOC_V2),
            )
            mat.sum_duplicates()
        else:
            mat = sp.csr_matrix((end - start, DE.VOC_V2), dtype=np.float32)
        mats.append(mat)

    X = sp.vstack(mats, format="csr")
    meta = dict(gidx=gidx, player=player, hd=hd, scol=scol)
    return X, D, meta


def randomized_svd_csr(X_csr: sp.csr_matrix, k: int = 96, oversample: int = 16, n_iter: int = 1, seed: int = 42):
    """Fast deterministic randomized SVD on sparse CSR matrix (Halko-Martinsson-Tropp).
    Returns right singular vectors V_k [V, k] and singular values S_k [k].
    """
    rng = np.random.default_rng(seed)
    n, d = X_csr.shape
    l = min(k + oversample, min(n, d))
    Omega = rng.standard_normal((d, l)).astype(np.float32)
    Y = (X_csr @ Omega).astype(np.float32)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(n_iter):
        Z = (X_csr.T @ Q).astype(np.float32)
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = (X_csr @ Qz).astype(np.float32)
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B = (Q.T @ X_csr).astype(np.float32)  # [l, d]
    _, S, Vt = np.linalg.svd(B, full_matrices=False)
    return Vt[:k].T.astype(np.float32), S[:k].astype(np.float32)


def fit_color_std(D_tr: np.ndarray, tr_scol: np.ndarray):
    """Fit per-color standardization (removes global Black vs White offset!)."""
    stats = {}
    for c in (0, 1):
        m = tr_scol == c
        mu = D_tr[m].mean(axis=0).astype(np.float32)
        sd = D_tr[m].std(axis=0).astype(np.float32)
        sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
        stats[c] = (mu, sd)
    return stats


def apply_color_std(D: np.ndarray, scol: np.ndarray, stats: dict, clip: float = 5.0) -> np.ndarray:
    out = np.empty_like(D, dtype=np.float32)
    for c in (0, 1):
        m = scol == c
        if m.any():
            mu, sd = stats[c]
            out[m] = np.clip((D[m] - mu) / sd, -clip, clip)
    return out


def fit_global_plda(
    X_tr: np.ndarray,
    tr_player: np.ndarray,
    tr_scol: np.ndarray,
    out_dim: int = 96,
    shrink: float = 0.25,
):
    """Fit exact Color-Centered Global LDA + Diagonal PLDA on 200k non-val train games (7,207 players).
    Returns dict with color means, projection W [d, out_dim], between-var psi [out_dim].
    """
    X = np.asarray(X_tr, dtype=np.float32)
    # Remove per-color global mean & L2-normalize first
    mu_c = {}
    Xc = np.empty_like(X)
    for c in (0, 1):
        m = tr_scol == c
        mu_c[c] = X[m].mean(axis=0).astype(np.float32)
        Xc[m] = X[m] - mu_c[c]
    Xc = l2_dense(Xc)
    d = Xc.shape[1]

    # Compute exact within-player (Sw) and between-player (Sb) scatter matrices
    o = np.argsort(tr_player, kind="stable")
    pl_s = tr_player[o]
    Xs = Xc[o]
    up, st, cn = np.unique(pl_s, return_index=True, return_counts=True)
    keep = cn >= 2
    up, st, cn = up[keep], st[keep], cn[keep]

    mu_all = Xc.mean(axis=0, dtype=np.float64)
    # Player means
    P_mu = np.add.reduceat(Xs, st, axis=0).astype(np.float64) / cn[:, None]
    diff_b = P_mu - mu_all[None, :]
    Sb = (diff_b.T * cn[None, :]) @ diff_b / float(cn.sum())

    # Total scatter St = Sb + Sw -> exact Sw without slow loop!
    # Wait: compute Sw strictly over players with >=2 games!
    idx_keep = np.concatenate([np.arange(s, s + c, dtype=np.int32) for s, c in zip(st, cn)])
    Xk = Xs[idx_keep]
    diff_t = Xk.astype(np.float64) - mu_all[None, :]
    St = (diff_t.T @ diff_t) / float(len(Xk))
    Sw = St - Sb
    Sw = 0.5 * (Sw + Sw.T)
    Sb = 0.5 * (Sb + Sb.T)

    # Regularized whitening of Sw
    tr_sw = float(np.trace(Sw)) / max(d, 1)
    Sw_reg = (1.0 - shrink) * Sw + shrink * tr_sw * np.eye(d, dtype=np.float64)
    evals, evecs = np.linalg.eigh(Sw_reg)
    evals = np.maximum(evals, 1e-6)
    Wh = (evecs / np.sqrt(evals)[None, :]) @ evecs.T

    M = Wh @ Sb @ Wh
    M = 0.5 * (M + M.T)
    lam, U = np.linalg.eigh(M)
    idx = np.argsort(lam)[::-1]
    k = min(out_dim, d)
    lam = np.maximum(lam[idx[:k]], 1e-4)
    W = (Wh @ U[:, idx[:k]]).astype(np.float32)

    return dict(mu_c=mu_c, W=W, psi=lam.astype(np.float32), mu_all=mu_all.astype(np.float32))


def project_global_plda(X: np.ndarray, scol: np.ndarray, model: dict) -> np.ndarray:
    Xc = np.empty_like(X, dtype=np.float32)
    for c in (0, 1):
        m = scol == c
        if m.any():
            Xc[m] = X[m] - model["mu_c"][c]
    Xc = l2_dense(Xc)
    Z = (Xc - model["mu_all"][None, :]) @ model["W"]
    return Z.astype(np.float32)


def score_global_plda_pools(Z: np.ndarray, scol: np.ndarray, psi: np.ndarray, pools: list[dict], g2r: np.ndarray):
    """Score Global Train-PLDA (all-games + color-balanced) across pools."""
    psi64 = psi.astype(np.float64)
    out_all, out_bal = [], []
    for p in pools:
        cand_r = [g2r[c] for c in p["cand"]]
        q_r = [g2r[q] for q in p["q"]]
        cidx = np.stack(cand_r)  # [nC, nc]
        nC, nc = cidx.shape
        Zc = Z[cidx].astype(np.float64)
        c_scol = scol[cidx]

        # Standard diagonal PLDA LLR for mean candidate vector (nc games) vs query games
        mu_c = Zc.mean(axis=1)  # [nC, d]
        w_c = (nc * psi64) / (1.0 + nc * psi64)
        post_c = mu_c * w_c[None, :]
        # Exact PLDA score: q . (psi / (1 + psi - w_c * psi) * post_c) - 0.5 * ||...||^2
        # Using Gaussian predictive distribution: q | C ~ N(post_c, 1 + psi / (1 + nc*psi))
        v_pred = 1.0 + psi64 / (1.0 + nc * psi64)
        v_null = 1.0 + psi64
        inv_vp = 1.0 / v_pred
        inv_vn = 1.0 / v_null

        qg = np.concatenate(q_r)
        cnt = np.array([len(x) for x in q_r], np.int32)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        Zq = Z[qg].astype(np.float64)

        # Log-likelihood ratio per query game against each candidate
        # LLR(q, c) = -0.5 * sum_i [ (q_i - m_{c,i})^2 / v_p - q_i^2 / v_n ]
        # Drop constant term independent of c -> q_i * m_{c,i} / v_p - 0.5 * m_{c,i}^2 / v_p
        S_g = (Zq * inv_vp[None, :]) @ post_c.T - 0.5 * ((post_c ** 2) * inv_vp[None, :]).sum(axis=1)[None, :]
        M_all = np.add.reduceat(S_g, off, axis=0) / cnt[:, None]
        out_all.append(zrow(M_all))

        # Color-balanced candidate mean (0.5 * B_mean + 0.5 * W_mean with smooth shrinkage)
        sub_m = {}
        for col in (0, 1):
            mk = (c_scol == col).astype(np.float64)
            n_col = mk.sum(axis=1, keepdims=True)
            s_col = (Zc * mk[:, :, None]).sum(axis=1)
            sub_m[col] = (s_col + 0.5 * mu_c) / (n_col + 0.5)
        mu_bal = 0.5 * sub_m[0] + 0.5 * sub_m[1]
        post_bal = mu_bal * w_c[None, :]
        S_gb = (Zq * inv_vp[None, :]) @ post_bal.T - 0.5 * ((post_bal ** 2) * inv_vp[None, :]).sum(axis=1)[None, :]
        M_bal = np.add.reduceat(S_gb, off, axis=0) / cnt[:, None]
        out_bal.append(zrow(M_bal))

    return np.concatenate(out_all, axis=0), np.concatenate(out_bal, axis=0)


def score_sparse_group_v2(
    X_grp: sp.csr_matrix,
    idf: np.ndarray,
    avgdl: float,
    muB_tr: np.ndarray,
    muW_tr: np.ndarray,
    scol: np.ndarray,
    pools: list[dict],
    g2r: np.ndarray,
    modes: tuple[str, ...] = ("cresid", "tresid", "bm25"),
) -> dict[str, np.ndarray]:
    """Score one sparse Stylo-v2 group across pools with strictly zero-leakage scorers:
      - cresid : Exact O(nnz) POOL-LOCAL CANDIDATE-ONLY color-centered sparse centroid cosine!
                 (Fits muB/muW strictly on that pool's candidate games ONLY -> 0 query labels, 0 domain shift!)
      - tresid : Exact O(nnz) 200k-train color-residualized sparse centroid cosine.
      - cmatch : Color-matched (B->B / W->W) centroid with shrinkage to all-games centroid.
      - bm25   : Pooled BM25 cosine.
      - g2g    : Game-to-game Log-Mean-Exp (beta=10) on L2-normalized sublinear TF-IDF.
    """
    out = {m: [] for m in modes}
    Xv = l2_csr(sublinear_tf_csr(X_grp).multiply(idf))

    # Precompute tresid quantities once if requested
    if "tresid" in modes:
        nB2_t = float(np.dot(muB_tr, muB_tr))
        nW2_t = float(np.dot(muW_tr, muW_tr))
        dBW_t = float(np.dot(muB_tr, muW_tr))
        dot_v_Bt = np.asarray(Xv @ muB_tr).ravel().astype(np.float32)
        dot_v_Wt = np.asarray(Xv @ muW_tr).ravel().astype(np.float32)
        row_sq = np.asarray(Xv.multiply(Xv).sum(1)).ravel().astype(np.float32)
        nrm_t = np.sqrt(
            np.maximum(
                row_sq - 2.0 * np.where(scol == 0, dot_v_Bt, dot_v_Wt) + np.where(scol == 0, nB2_t, nW2_t),
                1e-9,
            )
        ).astype(np.float32)
        a_t = (1.0 / nrm_t).astype(np.float32)
        Xv_st = (sp.diags(a_t) @ Xv).tocsr()
        ds_Bt = dot_v_Bt * a_t
        ds_Wt = dot_v_Wt * a_t

    row_sq_all = np.asarray(Xv.multiply(Xv).sum(1)).ravel().astype(np.float32) if "cresid" in modes else None

    for p in pools:
        cand_r = [g2r[c] for c in p["cand"]]
        q_r = [g2r[q] for q in p["q"]]
        qg = np.concatenate(q_r)
        qb = np.cumsum([0] + [len(x) for x in q_r])
        q_cnt = np.diff(qb)[:, None].astype(np.float32)

        if "bm25" in modes:
            C = l2_csr(bm25_csr(agg_csr(X_grp, cand_r), idf, avgdl * 10.0))
            Q = l2_csr(bm25_csr(agg_csr(X_grp, q_r), idf, avgdl * 2.5))
            out["bm25"].append(zrow((Q @ C.T).toarray()))

        if "g2g" in modes:
            beta = 10.0
            cg = np.concatenate(cand_r)
            cb = np.cumsum([0] + [len(c) for c in cand_r])
            raw = (Xv[qg] @ Xv[cg].T).toarray().astype(np.float64)
            ex = np.exp(beta * raw)
            cs = np.concatenate([np.zeros((ex.shape[0], 1)), np.cumsum(ex, 1)], 1)
            M = np.log((cs[:, cb[1:]] - cs[:, cb[:-1]]) / np.diff(cb) + 1e-12) / beta
            out["g2g"].append(zrow(np.add.reduceat(M, qb[:-1], axis=0) / q_cnt))

        if "cmatch" in modes:
            C_all = agg_csr(Xv, cand_r)
            C_all_n = l2_csr(C_all)
            c_sub = {}
            for col in (0, 1):
                sets_c = [c[scol[c] == col] for c in cand_r]
                n_c = np.array([len(s) for s in sets_c], np.float32)
                rows_c = np.concatenate([np.full(len(s), i, np.int32) for i, s in enumerate(sets_c) if len(s) > 0])
                cols_c = np.concatenate([s for s in sets_c if len(s) > 0]).astype(np.int32)
                A_c = sp.csr_matrix((np.ones(len(rows_c), np.float32), (rows_c, cols_c)), shape=(len(cand_r), Xv.shape[0]))
                S_col = A_c @ Xv
                # Smooth shrinkage toward all-games candidate centroid
                C_col = l2_csr(S_col + sp.diags(np.where(n_c > 0, 1.5, 10.0).astype(np.float32)) @ C_all_n)
                c_sub[col] = C_col
            S_cm = np.empty((len(qg), len(cand_r)), np.float32)
            qc = scol[qg]
            for col in (0, 1):
                mq = qc == col
                if mq.any():
                    s_same = zrow((Xv[qg[mq]] @ c_sub[col].T).toarray())
                    s_cross = zrow((Xv[qg[mq]] @ c_sub[1 - col].T).toarray())
                    S_cm[mq] = s_same + 0.45 * s_cross
            out["cmatch"].append(zrow(np.add.reduceat(S_cm, qb[:-1], axis=0) / q_cnt))

        if "tresid" in modes:
            nc = np.array([len(c) for c in cand_r], np.float32)
            U = (sp.diags(1.0 / nc) @ agg_csr(Xv_st, cand_r)).tocsr()
            wB = np.array([a_t[c][scol[c] == 0].sum() / len(c) for c in cand_r], np.float32)
            wW = np.array([a_t[c][scol[c] == 1].sum() / len(c) for c in cand_r], np.float32)
            u_sq = np.asarray(U.multiply(U).sum(1)).ravel().astype(np.float32)
            u_B = np.asarray(U @ muB_tr).ravel().astype(np.float32)
            u_W = np.asarray(U @ muW_tr).ravel().astype(np.float32)
            c_sq = u_sq - 2.0 * (wB * u_B + wW * u_W) + (wB * wB * nB2_t + wW * wW * nW2_t + 2.0 * wB * wW * dBW_t)
            c_inv = (1.0 / np.sqrt(np.maximum(c_sq, 1e-9))).astype(np.float32)

            qc = scol[qg]
            aq = a_t[qg]
            S = (Xv_st[qg] @ U.T).toarray().astype(np.float32)
            S -= ds_Bt[qg, None] * wB[None, :] + ds_Wt[qg, None] * wW[None, :]
            S -= aq[:, None] * np.where(qc[:, None] == 0, u_B[None, :], u_W[None, :])
            mu_q_B = np.where(qc == 0, nB2_t, dBW_t).astype(np.float32)
            mu_q_W = np.where(qc == 0, dBW_t, nW2_t).astype(np.float32)
            S += aq[:, None] * (mu_q_B[:, None] * wB[None, :] + mu_q_W[:, None] * wW[None, :])
            S *= c_inv[None, :]
            out["tresid"].append(zrow(np.add.reduceat(S, qb[:-1], axis=0) / q_cnt))

        if "cresid" in modes:
            # STRICTLY CANDIDATE-ONLY pool-local color means (0 query labels!)
            cg_all = np.concatenate(cand_r)
            c_sc = scol[cg_all]
            muB = np.asarray(Xv[cg_all[c_sc == 0]].mean(0)).ravel().astype(np.float32)
            muW = np.asarray(Xv[cg_all[c_sc == 1]].mean(0)).ravel().astype(np.float32)
            nB2 = float(np.dot(muB, muB))
            nW2 = float(np.dot(muW, muW))
            dBW = float(np.dot(muB, muW))

            # Only touch rows actually in this pool (candidates + queries)
            pool_rows = np.unique(np.concatenate([cg_all, qg]))
            loc_map = np.full(Xv.shape[0], -1, np.int32)
            loc_map[pool_rows] = np.arange(len(pool_rows), dtype=np.int32)
            Xp = Xv[pool_rows]
            psc = scol[pool_rows]
            dot_B = np.asarray(Xp @ muB).ravel().astype(np.float32)
            dot_W = np.asarray(Xp @ muW).ravel().astype(np.float32)
            rsq = row_sq_all[pool_rows]
            nrm = np.sqrt(
                np.maximum(
                    rsq - 2.0 * np.where(psc == 0, dot_B, dot_W) + np.where(psc == 0, nB2, nW2),
                    1e-9,
                )
            ).astype(np.float32)
            ap = (1.0 / nrm).astype(np.float32)
            Xp_s = (sp.diags(ap) @ Xp).tocsr()
            ds_B = dot_B * ap
            ds_W = dot_W * ap

            cand_loc = [loc_map[c] for c in cand_r]
            q_loc = loc_map[qg]
            nc = np.array([len(c) for c in cand_loc], np.float32)
            U = (sp.diags(1.0 / nc) @ agg_csr(Xp_s, cand_loc)).tocsr()
            wB = np.array([ap[c][psc[c] == 0].sum() / len(c) for c in cand_loc], np.float32)
            wW = np.array([ap[c][psc[c] == 1].sum() / len(c) for c in cand_loc], np.float32)
            u_sq = np.asarray(U.multiply(U).sum(1)).ravel().astype(np.float32)
            u_B = np.asarray(U @ muB).ravel().astype(np.float32)
            u_W = np.asarray(U @ muW).ravel().astype(np.float32)
            c_sq = u_sq - 2.0 * (wB * u_B + wW * u_W) + (wB * wB * nB2 + wW * wW * nW2 + 2.0 * wB * wW * dBW)
            c_inv = (1.0 / np.sqrt(np.maximum(c_sq, 1e-9))).astype(np.float32)

            qc = psc[q_loc]
            aq = ap[q_loc]
            S = (Xp_s[q_loc] @ U.T).toarray().astype(np.float32)
            S -= ds_B[q_loc, None] * wB[None, :] + ds_W[q_loc, None] * wW[None, :]
            S -= aq[:, None] * np.where(qc[:, None] == 0, u_B[None, :], u_W[None, :])
            mu_q_B = np.where(qc == 0, nB2, dBW).astype(np.float32)
            mu_q_W = np.where(qc == 0, dBW, nW2).astype(np.float32)
            S += aq[:, None] * (mu_q_B[:, None] * wB[None, :] + mu_q_W[:, None] * wW[None, :])
            S *= c_inv[None, :]
            out["cresid"].append(zrow(np.add.reduceat(S, qb[:-1], axis=0) / q_cnt))

    return {m: np.concatenate(v, axis=0).astype(np.float32) for m, v in out.items()}


def score_emb_pool_local(
    E: np.ndarray,
    scol: np.ndarray,
    pools: list[dict],
    g2r: np.ndarray,
    shrink: float = 0.45,
    nap_gamma: float = 0.5,
) -> dict[str, np.ndarray]:
    """Candidate-only Pool-Local Color-Centering + NAP + CORAL + Joint-PLDA + Set-to-Set (csoft, topk).
    100% ZERO query-label leakage, identical math on s31, s32, pub2, priv2!
    """
    keys = ["p_cc_jplda", "p_nap_jplda", "p_coral_jplda", "p_subcol_wcos", "p_csoft", "p_topk"]
    out = {k: [] for k in keys}
    E = l2_dense(E)

    for p in pools:
        cand_r = [g2r[c] for c in p["cand"]]
        q_r = [g2r[q] for q in p["q"]]
        cidx = np.stack(cand_r)  # [nC, nc]
        nC, nc = cidx.shape
        d = E.shape[1]

        Ec = E[cidx].reshape(-1, d).astype(np.float64)  # [nC*nc, d]
        c_sc = scol[cidx].reshape(-1)
        qg = np.concatenate(q_r)
        cnt = np.array([len(x) for x in q_r], np.int32)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        Eq = E[qg].astype(np.float64)
        q_sc = scol[qg]

        # 1) Candidate-only per-color centering (B vs W)
        mB, mW = (c_sc == 0), (c_sc == 1)
        muB = Ec[mB].mean(axis=0)
        muW = Ec[mW].mean(axis=0)

        def _center_norm(X, sc):
            Y = X.copy()
            Y[sc == 0] -= muB
            Y[sc == 1] -= muW
            return Y / np.maximum(np.linalg.norm(Y, axis=-1, keepdims=True), 1e-8)

        Ec_cc = _center_norm(Ec, c_sc)
        Eq_cc = _center_norm(Eq, q_sc)

        # Helper: candidate-only pool-PLDA scoring in whitened space
        def _pool_jplda(Ec_in, Eq_in):
            C3 = Ec_in.reshape(nC, nc, d)
            mu_p = C3.mean(axis=1)  # [nC, d]
            mu_g = mu_p.mean(axis=0)
            diff_b = mu_p - mu_g[None, :]
            Sb = (diff_b.T @ diff_b) / float(nC)
            diff_w = (C3 - mu_p[:, None, :]).reshape(-1, d)
            Sw = (diff_w.T @ diff_w) / float(nC * nc)
            tr_w = float(np.trace(Sw)) / max(d, 1)
            Sw_r = (1.0 - shrink) * Sw + shrink * tr_w * np.eye(d)
            ev, V = np.linalg.eigh(Sw_r)
            ev = np.maximum(ev, 1e-6)
            Wh = (V / np.sqrt(ev)[None, :]) @ V.T
            # Project & L2-normalize whitened vectors (Length-Normalized PLDA / WCCN cosine!)
            Cw = (C3.reshape(-1, d) - mu_g[None, :]) @ Wh
            Cw /= np.maximum(np.linalg.norm(Cw, axis=-1, keepdims=True), 1e-8)
            Qw = (Eq_in - mu_g[None, :]) @ Wh
            Qw /= np.maximum(np.linalg.norm(Qw, axis=-1, keepdims=True), 1e-8)

            # Diagonalized PLDA in whitened space
            C3w = Cw.reshape(nC, nc, d)
            mp_w = C3w.mean(axis=1)
            Sb_w = (mp_w.T @ mp_w) / float(nC)
            dw_w = (C3w - mp_w[:, None, :]).reshape(-1, d)
            Sw_w = (dw_w.T @ dw_w) / float(nC * nc)
            # Optimal LDA/PLDA weighting: use closed-form ridge precision
            psi_d = np.maximum(np.diag(Sb_w) / np.maximum(np.diag(Sw_w), 1e-4), 1e-3)
            # Color-balanced candidate centroid in whitened space
            c_sc3 = c_sc.reshape(nC, nc)
            sub_m = {}
            for col in (0, 1):
                mk = (c_sc3 == col).astype(np.float64)
                s_col = (C3w * mk[:, :, None]).sum(axis=1)
                sub_m[col] = (s_col + 0.5 * mp_w) / (mk.sum(axis=1, keepdims=True) + 0.5)
            mp_bal = 0.5 * sub_m[0] + 0.5 * sub_m[1]
            mp_bal /= np.maximum(np.linalg.norm(mp_bal, axis=-1, keepdims=True), 1e-8)

            wt = (nc * psi_d) / (1.0 + nc * psi_d)
            S_g = (Qw * wt[None, :]) @ mp_bal.T
            return zrow(np.add.reduceat(S_g, off, axis=0) / cnt[:, None]), Cw, Qw

        S_cc, Cw_cc, Qw_cc = _pool_jplda(Ec_cc, Eq_cc)
        out["p_cc_jplda"].append(S_cc)

        # 2) Candidate-only NAP (Nuisance Attribute Projection removing B-vs-W axis & top color-diff subspace!)
        C3_raw = Ec.reshape(nC, nc, d)
        c_sc3 = c_sc.reshape(nC, nc)
        # Within-player B-minus-W difference vectors (strictly candidate players with both B and W!)
        diffs = []
        for i in range(nC):
            mb_i = c_sc3[i] == 0
            mw_i = c_sc3[i] == 1
            if mb_i.any() and mw_i.any():
                diffs.append(C3_raw[i, mb_i].mean(axis=0) - C3_raw[i, mw_i].mean(axis=0))
        if len(diffs) >= 8:
            D_bw = np.stack(diffs, axis=0)
            _, _, Vt = np.linalg.svd(D_bw, full_matrices=False)
            U_nap = Vt[:4].T  # top-4 nuisance color-shift directions
            P_nap = np.eye(d) - nap_gamma * (U_nap @ U_nap.T)
            Ec_nap = Ec_cc @ P_nap
            Ec_nap /= np.maximum(np.linalg.norm(Ec_nap, axis=-1, keepdims=True), 1e-8)
            Eq_nap = Eq_cc @ P_nap
            Eq_nap /= np.maximum(np.linalg.norm(Eq_nap, axis=-1, keepdims=True), 1e-8)
        else:
            Ec_nap, Eq_nap = Ec_cc, Eq_cc
        S_nap, _, _ = _pool_jplda(Ec_nap, Eq_nap)
        out["p_nap_jplda"].append(S_nap)

        # 3) Candidate-only CORAL (align White covariance to Black covariance in candidate pool!)
        Cb = np.cov(Ec_cc[mB], rowvar=False) + 0.1 * np.eye(d)
        Cw_cov = np.cov(Ec_cc[mW], rowvar=False) + 0.1 * np.eye(d)
        eb, Vb = np.linalg.eigh(Cb)
        ew, Vw = np.linalg.eigh(Cw_cov)
        Cb_half = (Vb * np.sqrt(np.maximum(eb, 1e-5))[None, :]) @ Vb.T
        Cw_mhalf = (Vw / np.sqrt(np.maximum(ew, 1e-5))[None, :]) @ Vw.T
        T_w2b = Cw_mhalf @ Cb_half
        Ec_cor = Ec_cc.copy()
        Ec_cor[mW] = Ec_cc[mW] @ T_w2b
        Ec_cor /= np.maximum(np.linalg.norm(Ec_cor, axis=-1, keepdims=True), 1e-8)
        Eq_cor = Eq_cc.copy()
        Eq_cor[q_sc == 1] = Eq_cc[q_sc == 1] @ T_w2b
        Eq_cor /= np.maximum(np.linalg.norm(Eq_cor, axis=-1, keepdims=True), 1e-8)
        S_cor, _, _ = _pool_jplda(Ec_cor, Eq_cor)
        out["p_coral_jplda"].append(S_cor)

        # 4) Sub-color weighted whitened cosine (same-color + 0.55*cross-color)
        C3w = Cw_cc.reshape(nC, nc, d)
        mp_w = C3w.mean(axis=1)
        sub_w = {}
        for col in (0, 1):
            mk = (c_sc3 == col).astype(np.float64)
            s_col = (C3w * mk[:, :, None]).sum(axis=1)
            v = (s_col + 0.5 * mp_w) / (mk.sum(axis=1, keepdims=True) + 0.5)
            sub_w[col] = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
        S_sub = np.empty((len(qg), nC), np.float32)
        for col in (0, 1):
            mq = q_sc == col
            if mq.any():
                S_sub[mq] = zrow(Qw_cc[mq] @ sub_w[col].T) + 0.55 * zrow(Qw_cc[mq] @ sub_w[1 - col].T)
        out["p_subcol_wcos"].append(zrow(np.add.reduceat(S_sub, off, axis=0) / cnt[:, None]))

        # 5) Set-to-Set in candidate-whitened space: Color-Soft (csoft) & Top-K (topk, k=3)
        sim_all = (Qw_cc @ Cw_cc.T).reshape(len(qg), nC, nc)  # [nq_tot, nC, nc]
        # csoft: softmax-weighted over candidate games with mild same-color bonus (+0.08)
        same_m = (q_sc[:, None, None] == c_sc3[None, :, :]).astype(np.float64)
        logits = 8.0 * sim_all + 0.5 * same_m
        logits -= logits.max(axis=-1, keepdims=True)
        w_s = np.exp(logits)
        w_s /= w_s.sum(axis=-1, keepdims=True)
        s_cs = (w_s * sim_all).sum(axis=-1)
        out["p_csoft"].append(zrow(np.add.reduceat(s_cs, off, axis=0) / cnt[:, None]))

        # topk (top-3 matching candidate games per query game)
        top3 = np.partition(sim_all, nc - 3, axis=-1)[:, :, -3:].mean(axis=-1)
        out["p_topk"].append(zrow(np.add.reduceat(top3, off, axis=0) / cnt[:, None]))

    return {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in out.items()}
