#!/usr/bin/env python3
"""Vectorized Top-20 episode and multi-modal Set-to-Set feature builder.

Strictly zero-leakage and domain-aligned across:
  - 2-fold OOF non-val train pools (for training Track G3 Tier-1 reranker)
  - Val seed-31 / seed-32 pools (strictly player-disjoint held-out evaluation)
  - Test pub2 / priv2 pools (same exact feature pipeline, 600 candidates)

Key design features addressing AUDIT.md & GPU_TRACKS.md findings:
  1. Pool-calibrated impostor z-scores separated by SAME-COLOR vs DIFF-COLOR pairs
     (removes color-count bias AND aligns 50%-data OOF encoders to 100%-data val/test encoders).
  2. Full pairwise n x 10 x 28 interaction tensor across all 5 modalities (seq_h2, A, MLP, PLDA, D)
     plus explicit (B-B, W-W, B-W, W-B), handicap, and game-length context.
  3. Fixed-basis 200-d semantic game tokens (standardized 196-d HumanSL gf2 + 4 metadata dims)
     for Evoformer-style Set-to-Set Cross-Attention.
  4. Rich Top-20 candidate features including BOTH H_seq_v5 (g2g+poolPLDA) and H_seq_cent,
     all 11 per-group D similarities (TF-IDF + NB300), color-stratified centroids & aggregates,
     within-Top-20 margins/ranks, and hubness stats.
"""
import os
import sys
import time
import pickle
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

ROOT = os.path.abspath(os.environ.get("AICUP_GO_ROOT", os.path.expanduser("~/aicup_go")))
PLAYER_ID_SRC = os.environ.get("PLAYER_ID_SRC", os.path.join(ROOT, "src"))
HSL_DIR = os.environ.get("HSL_DIR", os.path.join(ROOT, "runs/HSL_v5/code"))
HSL_FINAL_DIR = os.environ.get("HSL_FINAL_DIR", os.path.join(ROOT, "runs/HSL_final"))
for _p in (PLAYER_ID_SRC, HSL_DIR, HSL_FINAL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import g2g_sim, sgf_color
from feat_d import GROUPS, tokens_for
from idkit import group_sims
import seqx_eval as X_seq

GROUP_NAMES = sorted(GROUPS.keys())  # 11 groups
OPEN_GROUPS = ("open", "openc", "pref")
SHAPE_GROUPS = ("p3", "d12", "rel", "pos", "line", "resp", "bi")
V6_W_DEFAULT = np.array([0.783, 0.549, 0.597, 1.005, 1.822], dtype=np.float32)


def zrow(s):
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


def nrm(E):
    return (E / (np.linalg.norm(E, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)


def make_color_demeaned(E, games, scol):
    """Subtract color-specific mean (B and W separately) over `games` and re-L2-normalize."""
    E_out = np.zeros_like(E, dtype=np.float32)
    sub = nrm(E[games].astype(np.float32))
    c = scol[games]
    m0 = c == 0
    m1 = c == 1
    mu0 = sub[m0].mean(0) if m0.any() else np.zeros(sub.shape[1], np.float32)
    mu1 = sub[m1].mean(0) if m1.any() else np.zeros(sub.shape[1], np.float32)
    deb = sub.copy()
    if m0.any():
        deb[m0] -= mu0
    if m1.any():
        deb[m1] -= mu1
    E_out[games] = nrm(deb)
    return E_out, mu0, mu1


def apply_color_demean(E, games, scol, mu0, mu1):
    E_out = np.zeros_like(E, dtype=np.float32)
    sub = nrm(E[games].astype(np.float32))
    c = scol[games]
    deb = sub.copy()
    deb[c == 0] -= mu0
    deb[c == 1] -= mu1
    E_out[games] = nrm(deb)
    return E_out


def build_tfidf_views(X_csr, idf):
    """Build 3 sparse row-L2-normalized TF-IDF matrices (all, opening, shape) for fast per-game cosines."""
    X_all = normalize(normalize(X_csr, "l1").multiply(idf).tocsr(), norm="l2", axis=1)

    mask_open = np.zeros(X_csr.shape[1], dtype=np.float32)
    for g in OPEN_GROUPS:
        a, b = GROUPS[g]
        mask_open[a:b] = idf[a:b]
    X_open = normalize(normalize(X_csr, "l1").multiply(mask_open).tocsr(), norm="l2", axis=1)

    mask_shape = np.zeros(X_csr.shape[1], dtype=np.float32)
    for g in SHAPE_GROUPS:
        a, b = GROUPS[g]
        mask_shape[a:b] = idf[a:b]
    X_shape = normalize(normalize(X_csr, "l1").multiply(mask_shape).tocsr(), norm="l2", axis=1)
    return X_all, X_open, X_shape


def plda_whitened_table(n_all, games, F_raw, mu, sd, Sw):
    """Compute within-covariance-whitened L2-normalized table (Sw^{-1/2} * Z) for fast pairwise PLDA similarity."""
    w_, U = np.linalg.eigh((Sw + Sw.T) / 2.0)
    T_w = ((U * np.clip(w_, 1e-4, None) ** (-0.5)) @ U.T).astype(np.float32)
    Z = ((F_raw.astype(np.float32) - mu) / sd).astype(np.float32)
    W_emb = Z @ T_w
    E = np.zeros((n_all, W_emb.shape[1]), np.float32)
    E[games] = nrm(W_emb)
    return E


def estimate_impostor_stats_dense(E, cand_list, scol, rng, n_pairs=250):
    """Unsupervised pool-level impostor mean/std for SAME-COLOR and DIFF-COLOR game pairs."""
    nc = len(cand_list)
    a_idx = rng.integers(0, nc, size=n_pairs)
    b_idx = (a_idx + rng.integers(1, nc, size=n_pairs)) % nc
    s_same, s_diff = [], []
    for a, b in zip(a_idx, b_idx):
        ga, gb = cand_list[a], cand_list[b]
        sim = E[ga] @ E[gb].T
        sm = scol[ga][:, None] == scol[gb][None, :]
        if sm.any():
            s_same.append(sim[sm])
        if (~sm).any():
            s_diff.append(sim[~sm])
    ss = np.concatenate(s_same)
    sd = np.concatenate(s_diff)
    return (float(ss.mean()), float(ss.std() + 1e-6)), (float(sd.mean()), float(sd.std() + 1e-6))


def estimate_impostor_stats_sparse(X_mat, cand_list, scol, rng, n_pairs=120):
    """Unsupervised pool-level impostor mean/std for sparse TF-IDF game pairs."""
    nc = len(cand_list)
    a_idx = rng.integers(0, nc, size=n_pairs)
    b_idx = (a_idx + rng.integers(1, nc, size=n_pairs)) % nc
    s_same, s_diff = [], []
    for a, b in zip(a_idx, b_idx):
        ga, gb = cand_list[a], cand_list[b]
        sim = (X_mat[ga] @ X_mat[gb].T).toarray()
        sm = scol[ga][:, None] == scol[gb][None, :]
        if sm.any():
            s_same.append(sim[sm])
        if (~sm).any():
            s_diff.append(sim[~sm])
    ss = np.concatenate(s_same)
    sd = np.concatenate(s_diff)
    return (float(ss.mean()), float(ss.std() + 1e-6)), (float(sd.mean()), float(sd.std() + 1e-6))


def apply_impostor_cal(sim, same_mask, stats):
    (m_s, sd_s), (m_d, sd_d) = stats
    mu = np.where(same_mask, m_s, m_d)
    sd = np.where(same_mask, sd_s, sd_d)
    return ((sim - mu) / sd).astype(np.float32)


def color_cond_z20(sim_k_n_m, same_k_n_m):
    """Per-query-game color-conditional z-score across all 20*10 candidate games in Top-20."""
    # sim_k_n_m: [K, n, M]
    K, n, M = sim_k_n_m.shape
    out = np.zeros_like(sim_k_n_m, dtype=np.float32)
    for qi in range(n):
        vals = sim_k_n_m[:, qi, :]
        sm = same_k_n_m[:, qi, :]
        if sm.sum() >= 3:
            v = vals[sm]
            out[:, qi, :][sm] = (v - v.mean()) / (v.std() + 1e-6)
        dm = ~sm
        if dm.sum() >= 3:
            v = vals[dm]
            out[:, qi, :][dm] = (v - v.mean()) / (v.std() + 1e-6)
    return out


def top20_listwise_stats(M_20):
    """Given M_20 [N, K=20], return 4 competition features [N, K, 4]:
    (s - max, s - second_max, local_z20, norm_rank20)."""
    N, K = M_20.shape
    part = np.partition(M_20, -2, axis=1)
    mx = part[:, -1:]
    mx2 = part[:, -2:-1]
    gap1 = M_20 - mx
    gap2 = M_20 - mx2
    lz = (M_20 - M_20.mean(1, keepdims=True)) / (M_20.std(1, keepdims=True) + 1e-6)
    # Rank (0 = highest, 1 = lowest)
    order = np.argsort(-M_20, axis=1)
    ranks = np.empty_like(order, dtype=np.float32)
    ar = np.arange(K, dtype=np.float32)[None, :] / float(K - 1)
    np.put_along_axis(ranks, order, np.broadcast_to(ar, (N, K)), axis=1)
    return np.stack([gap1, gap2, lz, ranks], axis=-1).astype(np.float32)


def extract_pool_episodes(
    pool,
    X_csr,
    X_tfidf_views,
    idf,
    bg,
    wD,
    d_names,
    E_A,
    E_A_deb,
    E_seq_list,
    E_seq_deb_list,
    E_mlp,
    E_mlp_deb,
    E_plda_w,
    E_plda_w_deb,
    plda_scorer,
    ZG_plda,
    scol,
    hd,
    glen,
    K=20,
    precomputed_stage1=None,
    v6_w=V6_W_DEFAULT,
    v6_hub=(0.4, 0.02),
    keep_only_in_top20=False,
    rng_seed=42,
):
    """Extract Top-20 episodes and ALL features for ONE pool (400 or 600 candidates).

    Returns dict of arrays ready for PyTorch training/evaluation:
      - P_pair: [N_keep, K, 5, 10, 28] float16
      - X_cand: [N_keep, K, F_cand] float32
      - q_gidx: [N_keep, 5] int32 (global game id, -1 for pad)
      - c_gidx: [N_keep, K, 10] int32
      - q_len_valid: [N_keep] int32 (n in {1,2,3,5})
      - top20: [N_keep, K] int32 (original candidate index in pool)
      - ans_20: [N_keep] int64 (-1 if true answer not in Top-20)
      - ans_orig: [N_keep] int64
      - Sv6_20: [N_keep, K] float32
      - r_v6_full: [N_orig] float32 (only when ans present)
      - keep_idx: [N_keep] int32 (indices into original pool questions)
    """
    rng = np.random.default_rng(rng_seed)
    cand = pool["cand"]
    q_list = pool["q"]
    nq = len(q_list)
    nc = len(cand)
    has_ans = "ans" in pool and pool["ans"] is not None
    ans_arr = pool["ans"] if has_ans else np.full(nq, -1, np.int64)
    sizes = np.array([len(g) for g in q_list], np.int32)

    # 1. Full-pool D group similarities (all 44 features -> F_D + 22 per-group slices)
    gs_dict = group_sims(X_csr, cand, q_list, idf, bg)
    F44 = np.stack([gs_dict[nm] for nm in d_names], -1).astype(np.float32)
    F_D_comp = zrow(F44 @ wD)
    d_grp_list = [gs_dict["c_" + g] for g in GROUP_NAMES] + [gs_dict["n300_" + g] for g in GROUP_NAMES]
    D_grp22 = np.stack(d_grp_list, -1).astype(np.float32)  # [nq, nc, 22]

    if precomputed_stage1 is not None:
        # Use exact precomputed val stage-1 scores (guarantees bit-exact v6 top-20 match!)
        S_v6 = precomputed_stage1["S_v6"]
        S_pre = precomputed_stage1["S_pre"]
        S_v5 = precomputed_stage1["S_v5"]
        F_D = precomputed_stage1["F_D"]
        F_A = precomputed_stage1["F_A"]
        F_plda = precomputed_stage1["F_plda"]
        F_mlp = precomputed_stage1["F_mlp"]
        seq5 = precomputed_stage1["seq5"]
        cent = precomputed_stage1["cent"]
        G_mean = precomputed_stage1["G_mean"]
        P_mean = precomputed_stage1["P_mean"]
        # Sanity verify D matches precomputed cache
        d_diff = float(np.abs(F_D_comp - F_D).max())
        if d_diff > 0.05:
            print(f"  [WARN] F_D recompute max diff = {d_diff:.4f}", flush=True)
    else:
        # Compute Stage-1 scores directly (for OOF train pools and test pools!)
        F_D = F_D_comp
        F_A = zrow(g2g_sim(E_A, cand, q_list, beta=10.0))
        F_plda = zrow(plda_scorer(ZG_plda, cand, q_list, 10))
        F_mlp = zrow(g2g_sim(E_mlp, cand, q_list, beta=10.0))

        n_m = len(E_seq_list)
        G_m = np.zeros((n_m, nq, nc), np.float32)
        P_m = np.zeros((n_m, nq, nc), np.float32)
        C_m = np.zeros((n_m, nq, nc), np.float32)
        pp = dict(cand=cand, q=q_list)
        for mi, E in enumerate(E_seq_list):
            G_m[mi] = zrow(g2g_sim(E, cand, q_list, beta=10.0))
            P_m[mi] = zrow(X_seq.pool_plda_scores(E, pp, 0.5, 10))
            ct = nrm(np.stack([E[c].mean(0) for c in cand]))
            C_m[mi] = zrow(np.stack([(E[g] @ ct.T).mean(0) for g in q_list]))
        seq5 = zrow(np.mean([zrow(G_m[mi] + P_m[mi]) for mi in range(n_m)], 0))
        cent = zrow(C_m.mean(0))
        G_mean = zrow(G_m.mean(0))
        P_mean = zrow(P_m.mean(0))
        S_v5 = F_D + F_A + 6.0 * zrow((F_plda + 1.5 * seq5 + F_mlp) / 3.5)

        X_v6 = np.stack([F_D, F_A, F_plda, F_mlp, cent], -1).astype(np.float32)
        S_raw = X_v6 @ v6_w
        scale = float(S_raw.std(1).mean())
        S_pre = (S_raw / scale).astype(np.float32)
        al, kf = v6_hub
        kh = max(1, int(round(kf * nq)))
        col_h = np.sort(S_pre, 0)[-kh:].mean(0)
        S_v6 = (S_pre - al * col_h[None]).astype(np.float32)

    # 2. Select Top-K candidates per question by S_v6
    top20 = np.argpartition(-S_v6, K, axis=1)[:, :K]
    tv = np.take_along_axis(S_v6, top20, 1)
    top20 = np.take_along_axis(top20, np.argsort(-tv, 1), 1).astype(np.int32)

    # Answer position inside Top-20 (-1 if outside Top-20)
    ans_20 = np.full(nq, -1, np.int64)
    if has_ans:
        hit = top20 == ans_arr[:, None]
        has_hit = hit.any(1)
        ans_20[has_hit] = hit[has_hit].argmax(1)

    if keep_only_in_top20:
        keep_idx = np.flatnonzero(ans_20 >= 0).astype(np.int32)
    else:
        keep_idx = np.arange(nq, dtype=np.int32)
    Nk = len(keep_idx)

    # 3. Unsupervised pool-level impostor stats (SAME-COLOR vs DIFF-COLOR)
    X_all_tf, X_open_tf, X_shape_tf = X_tfidf_views
    st_seq = [estimate_impostor_stats_dense(E, cand, scol, rng) for E in E_seq_list]
    st_seq_deb = [estimate_impostor_stats_dense(E, cand, scol, rng) for E in E_seq_deb_list]
    st_A = estimate_impostor_stats_dense(E_A, cand, scol, rng)
    st_A_deb = estimate_impostor_stats_dense(E_A_deb, cand, scol, rng)
    st_mlp = estimate_impostor_stats_dense(E_mlp, cand, scol, rng)
    st_plda = estimate_impostor_stats_dense(E_plda_w, cand, scol, rng)
    st_plda_deb = estimate_impostor_stats_dense(E_plda_w_deb, cand, scol, rng)
    st_D_all = estimate_impostor_stats_sparse(X_all_tf, cand, scol, rng)
    st_D_open = estimate_impostor_stats_sparse(X_open_tf, cand, scol, rng)
    st_D_shape = estimate_impostor_stats_sparse(X_shape_tf, cand, scol, rng)

    # Precompute candidate color-stratified centroids (for seq mean & A) & same-color D TF-IDF sums
    cand_arr = np.stack([np.asarray(c, np.int32) for c in cand], 0)  # [nc, 10]
    cand_scol = scol[cand_arr]  # [nc, 10]
    cand_b_frac = (cand_scol == 0).mean(1).astype(np.float32)

    # Color-specific centroids for seq (avg over models) and A: [nc, 2, dim], has_col [nc, 2]
    n_m = len(E_seq_list)
    d_seq = E_seq_list[0].shape[1]
    d_A = E_A.shape[1]
    seq_ccent = np.zeros((n_m, nc, 2, d_seq), np.float32)
    A_ccent = np.zeros((nc, 2, d_A), np.float32)
    cand_has_col = np.zeros((nc, 2), dtype=bool)
    for ci in range(nc):
        gc = cand_arr[ci]
        cc = cand_scol[ci]
        for col in (0, 1):
            m = cc == col
            if m.any():
                cand_has_col[ci, col] = True
                A_ccent[ci, col] = nrm(E_A[gc[m]].mean(0, keepdims=True))[0]
                for mi in range(n_m):
                    seq_ccent[mi, ci, col] = nrm(E_seq_list[mi][gc[m]].mean(0, keepdims=True))[0]

    # Precompute color-specific aggregated D TF-IDF rows for candidates: two [nc, VOC] CSR matrices (col 0 and col 1)
    D_cand_col = []
    for col in (0, 1):
        rows, cols = [], []
        for ci in range(nc):
            gc = cand_arr[ci][cand_scol[ci] == col]
            if len(gc):
                rows.append(np.full(len(gc), ci, np.int32))
                cols.append(gc)
        if rows:
            r = np.concatenate(rows)
            c_idx = np.concatenate(cols)
            Agg = sp.csr_matrix((np.ones(len(r), np.float32), (r, c_idx)), shape=(nc, X_csr.shape[0]))
            Xc = Agg @ X_csr
            Xc = normalize(normalize(Xc, "l1").multiply(idf).tocsr(), norm="l2", axis=1)
        else:
            Xc = sp.csr_matrix((nc, X_csr.shape[1]), dtype=np.float32)
        D_cand_col.append(Xc)

    # 4. Allocate output arrays for kept episodes
    F_PAIR = 28
    P_pair = np.zeros((Nk, K, 5, 10, F_PAIR), np.float16)
    q_gidx = np.full((Nk, 5), -1, np.int32)
    c_gidx = np.zeros((Nk, K, 10), np.int32)
    q_len_valid = sizes[keep_idx].astype(np.int32)

    # Color-stratified candidate summaries per kept episode: 29 dims
    C_color_feat = np.zeros((Nk, K, 29), np.float32)

    for out_i, qi in enumerate(keep_idx):
        gq = np.asarray(q_list[qi], np.int32)
        n = len(gq)
        q_gidx[out_i, :n] = gq
        t20 = top20[qi]  # [K]
        gc_mat = cand_arr[t20]  # [K, 10]
        c_gidx[out_i] = gc_mat
        gc_flat = gc_mat.reshape(-1)  # [200]

        cq = scol[gq]  # [n]
        cc = scol[gc_mat]  # [K, 10]
        same_col = (cq[None, :, None] == cc[:, None, :])  # [K, n, 10]
        is_BB = ((cq[None, :, None] == 0) & (cc[:, None, :] == 0)).astype(np.float32)
        is_WW = ((cq[None, :, None] == 1) & (cc[:, None, :] == 1)).astype(np.float32)
        is_BW = ((cq[None, :, None] == 0) & (cc[:, None, :] == 1)).astype(np.float32)
        is_WB = ((cq[None, :, None] == 1) & (cc[:, None, :] == 0)).astype(np.float32)

        hd_q = hd[gq]
        hd_c = hd[gc_mat]
        same_hd = (hd_q[None, :, None] == hd_c[:, None, :]).astype(np.float32)
        q_ishd = (hd_q[None, :, None] > 0).astype(np.float32) * np.ones((K, n, 10), np.float32)
        c_ishd = (hd_c[:, None, :] > 0).astype(np.float32) * np.ones((K, n, 10), np.float32)

        lq = (glen[gq].astype(np.float32) / 300.0)[None, :, None] * np.ones((K, n, 10), np.float32)
        lc = (glen[gc_mat].astype(np.float32) / 300.0)[:, None, :] * np.ones((K, n, 10), np.float32)
        ldiff = np.abs(lq - lc)

        # Dense pairwise similarities: [K, n, 10]
        # seq models (impostor-calibrated mean & std across models + color-demeaned)
        seq_z_list = []
        seq_raw_list = []
        seq_deb_z_list = []
        for mi in range(n_m):
            Em = E_seq_list[mi]
            sim = (Em[gq] @ Em[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)  # [K, n, 10]
            seq_raw_list.append(sim)
            seq_z_list.append(apply_impostor_cal(sim, same_col, st_seq[mi]))
            Emd = E_seq_deb_list[mi]
            simd = (Emd[gq] @ Emd[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
            seq_deb_z_list.append(apply_impostor_cal(simd, same_col, st_seq_deb[mi]))
        seq_z_arr = np.stack(seq_z_list, 0)
        seq_z_imp = seq_z_arr.mean(0)
        seq_std_m = seq_z_arr.std(0) if n_m > 1 else np.zeros_like(seq_z_imp)
        seq_raw_mean = np.mean(seq_raw_list, 0)
        seq_z20 = color_cond_z20(seq_raw_mean, same_col)
        seq_deb_z = np.mean(seq_deb_z_list, 0)

        # A
        A_raw = (E_A[gq] @ E_A[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        A_z_imp = apply_impostor_cal(A_raw, same_col, st_A)
        A_z20 = color_cond_z20(A_raw, same_col)
        A_deb_raw = (E_A_deb[gq] @ E_A_deb[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        A_deb_z = apply_impostor_cal(A_deb_raw, same_col, st_A_deb)

        # MLP
        mlp_raw = (E_mlp[gq] @ E_mlp[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        mlp_z_imp = apply_impostor_cal(mlp_raw, same_col, st_mlp)
        mlp_z20 = color_cond_z20(mlp_raw, same_col)

        # PLDA whitened
        plda_raw = (E_plda_w[gq] @ E_plda_w[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        plda_z_imp = apply_impostor_cal(plda_raw, same_col, st_plda)
        plda_z20 = color_cond_z20(plda_raw, same_col)
        plda_deb_raw = (E_plda_w_deb[gq] @ E_plda_w_deb[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        plda_deb_z = apply_impostor_cal(plda_deb_raw, same_col, st_plda_deb)

        # Sparse D pairwise cosines (all, open, shape)
        D_all_raw = (X_all_tf[gq] @ X_all_tf[gc_flat].T).toarray().reshape(n, K, 10).transpose(1, 0, 2)
        D_all_z_imp = apply_impostor_cal(D_all_raw, same_col, st_D_all)
        D_all_z20 = color_cond_z20(D_all_raw, same_col)

        D_open_raw = (X_open_tf[gq] @ X_open_tf[gc_flat].T).toarray().reshape(n, K, 10).transpose(1, 0, 2)
        D_open_z_imp = apply_impostor_cal(D_open_raw, same_col, st_D_open)

        D_shape_raw = (X_shape_tf[gq] @ X_shape_tf[gc_flat].T).toarray().reshape(n, K, 10).transpose(1, 0, 2)
        D_shape_z_imp = apply_impostor_cal(D_shape_raw, same_col, st_D_shape)

        # Multi-modal consensus pair score
        cons_z = (
            0.35 * seq_z_imp
            + 0.25 * A_z_imp
            + 0.20 * D_all_z_imp
            + 0.10 * plda_z_imp
            + 0.10 * mlp_z_imp
        )

        # Pack 28 channels into P_pair[out_i, :, :n, :, :]
        pair_stack = np.stack(
            [
                seq_z_imp, seq_z20, seq_deb_z, seq_std_m,
                A_z_imp, A_z20, A_deb_z,
                mlp_z_imp, mlp_z20,
                plda_z_imp, plda_z20, plda_deb_z,
                D_all_z_imp, D_all_z20, D_open_z_imp, D_shape_z_imp,
                cons_z,
                same_col.astype(np.float32), is_BB, is_WW, is_BW, is_WB,
                same_hd, q_ishd, c_ishd,
                lq, lc, ldiff,
            ],
            axis=-1,
        )
        P_pair[out_i, :, :n, :, :] = np.clip(pair_stack, -12.0, 12.0).astype(np.float16)

        # Color-stratified candidate summaries [K, 29]
        sc_frac_kn = same_col.mean(axis=2)  # [K, n]
        c_b_f = cand_b_frac[t20]  # [K]
        q_b_f = np.full(K, float((cq == 0).mean()), np.float32)
        mean_sc_f = sc_frac_kn.mean(axis=1)  # [K]
        min_sc_f = sc_frac_kn.min(axis=1)  # [K]
        has_sc_f = (same_col.sum(axis=2) > 0).mean(axis=1).astype(np.float32)  # [K]

        feats = [c_b_f, q_b_f, mean_sc_f, min_sc_f, has_sc_f]

        # For each of the 5 modalities: same_mean, same_max, diff_mean, color_opt_z20 (4 * 5 = 20 dims)
        for mod_z in (seq_z_imp, A_z_imp, mlp_z_imp, plda_z_imp, D_all_z_imp):
            # Masked over M=10 per query game, then averaged over valid query games n
            sm_f = same_col.astype(np.float32)
            dm_f = (~same_col).astype(np.float32)
            ns = sm_f.sum(axis=2)  # [K, n]
            nd = dm_f.sum(axis=2)  # [K, n]

            s_mean_kn = (mod_z * sm_f).sum(axis=2) / np.maximum(ns, 1.0)
            s_has = (ns > 0).astype(np.float32)
            s_mean = (s_mean_kn * s_has).sum(axis=1) / np.maximum(s_has.sum(axis=1), 1.0)

            s_max_kn = np.where(same_col, mod_z, -1e4).max(axis=2)
            s_max_kn = np.where(ns > 0, s_max_kn, 0.0)
            s_max = (s_max_kn * s_has).sum(axis=1) / np.maximum(s_has.sum(axis=1), 1.0)

            d_mean_kn = (mod_z * dm_f).sum(axis=2) / np.maximum(nd, 1.0)
            d_has = (nd > 0).astype(np.float32)
            d_mean = (d_mean_kn * d_has).sum(axis=1) / np.maximum(d_has.sum(axis=1), 1.0)

            # SNR-weighted color-optimal combination (same-color gets 2.2x weight per game, zero-mean calibrated!)
            w_s = 2.2 * ns
            w_d = 1.0 * nd
            opt_kn = (w_s * s_mean_kn + w_d * d_mean_kn) / np.maximum(w_s + w_d, 1.0)
            opt_k = opt_kn.mean(axis=1)
            opt_z = (opt_k - opt_k.mean()) / (opt_k.std() + 1e-6)
            feats.extend([s_mean, s_max, d_mean, opt_z])

        # Same-color-only centroids for seq (avg over models), A, and D TF-IDF + color-aware D agg (4 dims)
        sc_seq_c = np.zeros(K, np.float32)
        sc_A_c = np.zeros(K, np.float32)
        sc_D_c = np.zeros(K, np.float32)
        for qj in range(n):
            col = int(cq[qj])
            has_c = cand_has_col[t20, col]
            # seq
            s_tmp = np.zeros(K, np.float32)
            for mi in range(n_m):
                s_tmp += (seq_ccent[mi, t20, col] @ E_seq_list[mi][gq[qj]])
            s_tmp /= n_m
            sc_seq_c += np.where(has_c, s_tmp, 0.0)
            # A
            a_tmp = A_ccent[t20, col] @ E_A[gq[qj]]
            sc_A_c += np.where(has_c, a_tmp, 0.0)
            # D same-color agg
            d_tmp = (D_cand_col[col][t20] @ X_all_tf[gq[qj]].T).toarray().ravel()
            sc_D_c += np.where(has_c, d_tmp, 0.0)
        denom_has = np.maximum(has_sc_f * n, 1.0)
        sc_seq_c /= denom_has
        sc_A_c /= denom_has
        sc_D_c /= denom_has
        sc_seq_z = (sc_seq_c - sc_seq_c.mean()) / (sc_seq_c.std() + 1e-6)
        sc_A_z = (sc_A_c - sc_A_c.mean()) / (sc_A_c.std() + 1e-6)
        sc_D_z = (sc_D_c - sc_D_c.mean()) / (sc_D_c.std() + 1e-6)
        # Disagreement between seq_v5 and seq_cent (rescues v6 errors!)
        seq_disagree = (seq5[qi, t20] - cent[qi, t20]).astype(np.float32)
        feats.extend([sc_seq_z, sc_A_z, sc_D_z, seq_disagree])
        C_color_feat[out_i] = np.stack(feats, axis=-1)

    # 5. Gather Stage-1 & D-group features for kept episodes -> X_cand [Nk, K, F_cand]
    t20_k = top20[keep_idx]
    gather_k = lambda M: np.take_along_axis(M[keep_idx], t20_k, axis=1).astype(np.float32)

    Sv6_20 = gather_k(S_v6)
    Spre_20 = gather_k(S_pre)
    hub_pen_20 = Spre_20 - Sv6_20
    Sv5_z20 = gather_k(zrow(S_v5))
    FD_20 = gather_k(F_D)
    FA_20 = gather_k(F_A)
    Fplda_20 = gather_k(F_plda)
    Fmlp_20 = gather_k(F_mlp)
    seq5_20 = gather_k(seq5)
    cent_20 = gather_k(cent)
    G_20 = gather_k(G_mean)
    P_20 = gather_k(P_mean)

    # Stage-1 raw (12 dims)
    s1_raw = np.stack(
        [Sv6_20, Spre_20, hub_pen_20, FD_20, FA_20, Fplda_20, Fmlp_20, seq5_20, cent_20, G_20, P_20, Sv5_z20],
        axis=-1,
    )

    # Listwise competition stats for 8 core Stage-1 scores (8 * 4 = 32 dims)
    lw_blocks = [
        top20_listwise_stats(M)
        for M in (Sv6_20, Spre_20, FD_20, FA_20, Fplda_20, Fmlp_20, seq5_20, cent_20)
    ]
    lw_feat = np.concatenate(lw_blocks, axis=-1)  # [Nk, K, 32]

    # Top-20 per-group D similarities (22 dims, z-scored inside Top-20)
    D22_k = np.take_along_axis(D_grp22[keep_idx], t20_k[:, :, None], axis=1)  # [Nk, K, 22]
    D22_z = (D22_k - D22_k.mean(axis=1, keepdims=True)) / (D22_k.std(axis=1, keepdims=True) + 1e-6)

    # Query context (6 dims): n one-hot (4), v6 top1-top2 margin, v6 top-20 softmax entropy
    n_oh = np.zeros((Nk, 4), np.float32)
    for bi, nv in enumerate((1, 2, 3, 5)):
        n_oh[:, bi] = (q_len_valid == nv).astype(np.float32)
    margin12 = (Sv6_20[:, 0] - Sv6_20[:, 1])[:, None]
    sm_v6 = np.exp(Sv6_20 - Sv6_20.max(axis=1, keepdims=True))
    sm_v6 /= sm_v6.sum(axis=1, keepdims=True) + 1e-9
    ent_v6 = (-(sm_v6 * np.log(sm_v6 + 1e-9)).sum(axis=1, keepdims=True)) / np.log(K)
    q_ctx = np.concatenate([n_oh, margin12, ent_v6], axis=-1)[:, None, :]  # [Nk, 1, 6]
    q_ctx = np.broadcast_to(q_ctx, (Nk, K, 6)).copy()

    X_cand = np.concatenate([s1_raw, lw_feat, C_color_feat, D22_z, q_ctx], axis=-1).astype(np.float32)
    # Replace any non-finite defensively
    X_cand = np.nan_to_num(X_cand, nan=0.0, posinf=10.0, neginf=-10.0)

    return dict(
        P_pair=P_pair,
        X_cand=X_cand,
        q_gidx=q_gidx,
        c_gidx=c_gidx,
        q_len=q_len_valid,
        top20=t20_k,
        ans_20=ans_20[keep_idx],
        ans_orig=ans_arr[keep_idx],
        Sv6_20=Sv6_20,
        keep_idx=keep_idx,
    )
