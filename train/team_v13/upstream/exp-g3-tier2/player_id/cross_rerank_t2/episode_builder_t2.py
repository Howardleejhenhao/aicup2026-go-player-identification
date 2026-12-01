#!/usr/bin/env python3
"""Vectorized Multi-Modal Hard-Negative Top-K (K=30) Episode Builder for Track G3 Tier-2.

Unifies ALL THREE orthogonal pillars symmetrically across OOF train, Val (s31/s32), and Test (pub2/priv2):
  - Pillar 1 (v6): HumanSL seq, A_large, MLP, PLDA, D (44 feats + 22 group slices + 3 TF-IDF views)
  - Pillar 2 (Full Stylometry): CrossColorMLP_full, CrossColorMLP_inv, whitened Tactical (196d), whitened rSVD (480d)
  - Pillar 3 (G4 base35): G4ResMLP (target+opponent), Fisher-LDA 128d

Key properties:
  - 100% rotation-invariant features for all learned embeddings (cosines, pool-PLDA, Color-Balanced Sub-Centers, C2C Gram matrix).
  - Fixed-basis 396-d semantic game tokens (196d gf2 + 196d Stylo Zt + 4d meta) -> zero rotational drift across folds/val/test.
  - Pool-calibrated same-color vs diff-color impostor z-scores align 50%-data OOF encoders to 100%-data val/test encoders.
  - Supports external shortlist matrix `S_shortlist` (e.g. v8_hub Top-30 or v10_hub Top-30) while maintaining identical feature semantics.
"""
import os
import sys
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

from common import g2g_sim
from feat_d import GROUPS
from idkit import group_sims
import seqx_eval as X_seq

GROUP_NAMES = sorted(GROUPS.keys())
OPEN_GROUPS = ("open", "openc", "pref")
SHAPE_GROUPS = ("p3", "d12", "rel", "pos", "line", "resp", "bi")
V6_W_DEFAULT = np.array([0.783, 0.549, 0.597, 1.005, 1.822], dtype=np.float32)


def zrow(s):
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


def nrm(E):
    return (E / (np.linalg.norm(E, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)


def make_color_demeaned(E, games, scol):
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
    w_, U = np.linalg.eigh((Sw + Sw.T) / 2.0)
    T_w = ((U * np.clip(w_, 1e-4, None) ** (-0.5)) @ U.T).astype(np.float32)
    Z = ((F_raw.astype(np.float32) - mu) / sd).astype(np.float32)
    W_emb = Z @ T_w
    E = np.zeros((n_all, W_emb.shape[1]), np.float32)
    E[games] = nrm(W_emb)
    return E


def color_balanced_subcenter_scores(E, cand_arr, q_list, scol, tau=2.0):
    """Color-Balanced Sub-Centers score (matches Track G4 / Track 2 formula)."""
    nc = cand_arr.shape[0]
    d = E.shape[1]
    c_all = nrm(E[cand_arr].mean(1))  # [nc, d]
    c_col = np.zeros((nc, 2, d), np.float32)
    cnt_col = np.zeros((nc, 2), np.float32)
    cand_sc = scol[cand_arr]
    for ci in range(nc):
        for col in (0, 1):
            m = cand_sc[ci] == col
            n_m = int(m.sum())
            cnt_col[ci, col] = float(n_m)
            if n_m > 0:
                c_col[ci, col] = nrm(E[cand_arr[ci, m]].mean(0, keepdims=True))[0]
            else:
                c_col[ci, col] = c_all[ci]
    # Shrink toward global candidate centroid via alpha = n_c / (n_c + tau)
    w_col = cnt_col / (cnt_col + tau)  # [nc, 2]
    c_sub = np.empty((nc, 2, d), np.float32)
    for col in (0, 1):
        c_sub[:, col] = nrm(w_col[:, col : col + 1] * c_col[:, col] + (1.0 - w_col[:, col : col + 1]) * c_all)

    nq = len(q_list)
    out = np.zeros((nq, nc), np.float32)
    for qi, gq in enumerate(q_list):
        gq_arr = np.asarray(gq, np.int32)
        sc_q = scol[gq_arr]
        acc = np.zeros(nc, np.float32)
        for j in range(len(gq_arr)):
            col = int(sc_q[j])
            acc += c_sub[:, col] @ E[gq_arr[j]]
        out[qi] = acc / len(gq_arr)
    return zrow(out)


def estimate_impostor_stats_dense(E, cand_list, scol, rng, n_pairs=240):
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


def color_cond_zK(sim_k_n_m, same_k_n_m):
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


def topk_listwise_stats(M_K):
    """[N, K] -> [N, K, 4]: (s - max, s - second_max, local_zK, norm_rankK)."""
    N, K = M_K.shape
    part = np.partition(M_K, -2, axis=1)
    mx = part[:, -1:]
    mx2 = part[:, -2:-1]
    gap1 = M_K - mx
    gap2 = M_K - mx2
    lz = (M_K - M_K.mean(1, keepdims=True)) / (M_K.std(1, keepdims=True) + 1e-6)
    order = np.argsort(-M_K, axis=1)
    ranks = np.empty_like(order, dtype=np.float32)
    ar = np.arange(K, dtype=np.float32)[None, :] / float(K - 1)
    np.put_along_axis(ranks, order, np.broadcast_to(ar, (N, K)), axis=1)
    return np.stack([gap1, gap2, lz, ranks], axis=-1).astype(np.float32)


def compute_multi_seed_scores(E_list, cand, cand_arr, q_list, scol):
    """Compute (cent, cbcent, pool_plda, g2g) averaged over seeds in E_list."""
    nq, nc = len(q_list), len(cand)
    n_s = len(E_list)
    pp = dict(cand=cand, q=q_list)
    s_cent = np.zeros((nq, nc), np.float32)
    s_cb = np.zeros((nq, nc), np.float32)
    s_pool = np.zeros((nq, nc), np.float32)
    s_g2g = np.zeros((nq, nc), np.float32)
    for E in E_list:
        ct = nrm(E[cand_arr].mean(1))
        s_cent += zrow(np.stack([(E[g] @ ct.T).mean(0) for g in q_list]))
        s_cb += color_balanced_subcenter_scores(E, cand_arr, q_list, scol, tau=2.0)
        s_pool += zrow(X_seq.pool_plda_scores(E, pp, 0.5, 10))
        s_g2g += zrow(g2g_sim(E, cand, q_list, beta=10.0))
    return zrow(s_cent / n_s), zrow(s_cb / n_s), zrow(s_pool / n_s), zrow(s_g2g / n_s)


def extract_pool_episodes_t2(
    pool,
    X_csr,
    X_tfidf_views,
    idf,
    bg,
    wD,
    d_names,
    # Pillar 1: v6
    E_A,
    E_A_deb,
    E_seq_list,
    E_seq_deb_list,
    E_mlp,
    E_plda_w,
    E_plda_w_deb,
    plda_scorer,
    ZG_plda,
    # Pillar 2: Full Stylometry
    E_st_full_list,
    E_st_inv_list,
    E_st_tac_w,
    E_st_svd_w,
    # Pillar 3: G4 base35
    E_g4_mlp_list,
    E_g4_lda128,
    # Game metadata
    scol,
    hd,
    glen,
    K=30,
    precomputed_stage1=None,
    S_shortlist=None,
    v6_w=V6_W_DEFAULT,
    v6_hub=(0.4, 0.02),
    keep_only_in_topK=False,
    rng_seed=42,
):
    """Extract Top-K (default K=30) multi-modal episodes for ONE pool (400 or 600 candidates)."""
    rng = np.random.default_rng(rng_seed)
    cand = pool["cand"]
    q_list = pool["q"]
    nq = len(q_list)
    nc = len(cand)
    has_ans = "ans" in pool and pool["ans"] is not None
    ans_arr = pool["ans"] if has_ans else np.full(nq, -1, np.int64)
    sizes = np.array([len(g) for g in q_list], np.int32)
    cand_arr = np.stack([np.asarray(c, np.int32) for c in cand], 0)  # [nc, 10]
    cand_scol = scol[cand_arr]
    cand_b_frac = (cand_scol == 0).mean(1).astype(np.float32)

    # 1A. Pillar 1 (v6) full-pool scores
    gs_dict = group_sims(X_csr, cand, q_list, idf, bg)
    F44 = np.stack([gs_dict[nm] for nm in d_names], -1).astype(np.float32)
    F_D_comp = zrow(F44 @ wD)
    d_grp_list = [gs_dict["c_" + g] for g in GROUP_NAMES] + [gs_dict["n300_" + g] for g in GROUP_NAMES]
    D_grp22 = np.stack(d_grp_list, -1).astype(np.float32)

    if precomputed_stage1 is not None:
        S_v6 = precomputed_stage1["S_v6"]
        S_pre = precomputed_stage1["S_pre"]
        F_D = precomputed_stage1["F_D"]
        F_A = precomputed_stage1["F_A"]
        F_plda = precomputed_stage1["F_plda"]
        F_mlp = precomputed_stage1["F_mlp"]
        seq5 = precomputed_stage1["seq5"]
        cent = precomputed_stage1["cent"]
        G_mean = precomputed_stage1["G_mean"]
        P_mean = precomputed_stage1["P_mean"]
    else:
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
            ct = nrm(E[cand_arr].mean(1))
            C_m[mi] = zrow(np.stack([(E[g] @ ct.T).mean(0) for g in q_list]))
        seq5 = zrow(np.mean([zrow(G_m[mi] + P_m[mi]) for mi in range(n_m)], 0))
        cent = zrow(C_m.mean(0))
        G_mean = zrow(G_m.mean(0))
        P_mean = zrow(P_m.mean(0))
        X_v6 = np.stack([F_D, F_A, F_plda, F_mlp, cent], -1).astype(np.float32)
        S_raw = X_v6 @ v6_w
        scale = float(S_raw.std(1).mean())
        S_pre = (S_raw / scale).astype(np.float32)
        al, kf = v6_hub
        kh = max(1, int(round(kf * nq)))
        col_h = np.sort(S_pre, 0)[-kh:].mean(0)
        S_v6 = (S_pre - al * col_h[None]).astype(np.float32)

    # 1B. Pillar 2 (Full Stylometry) symmetric full-pool scores
    st_full_cent, st_full_cbcent, st_full_pool, st_full_g2g = compute_multi_seed_scores(
        E_st_full_list, cand, cand_arr, q_list, scol
    )
    st_inv_cent, st_inv_cbcent, st_inv_pool, _ = compute_multi_seed_scores(
        E_st_inv_list, cand, cand_arr, q_list, scol
    )
    pp = dict(cand=cand, q=q_list)
    st_tac_pool = zrow(X_seq.pool_plda_scores(E_st_tac_w, pp, 0.5, 10))
    st_svd_pool = zrow(X_seq.pool_plda_scores(E_st_svd_w, pp, 0.5, 10))
    st_tac_svd_mix = zrow(0.45 * st_tac_pool + 0.55 * st_svd_pool)
    S_st_comp = zrow(0.35 * st_full_pool + 0.25 * st_full_cbcent + 0.20 * st_inv_pool + 0.20 * st_tac_svd_mix)

    # 1C. Pillar 3 (G4 base35) symmetric full-pool scores
    g4_mlp_cent, g4_mlp_cbcent, g4_mlp_pool, g4_mlp_g2g = compute_multi_seed_scores(
        E_g4_mlp_list, cand, cand_arr, q_list, scol
    )
    g4_lda_pool = zrow(X_seq.pool_plda_scores(E_g4_lda128, pp, 0.5, 10))
    S_g4_comp = zrow(0.35 * g4_mlp_pool + 0.30 * g4_mlp_cbcent + 0.15 * g4_mlp_g2g + 0.20 * g4_lda_pool)

    # 1D. Symmetric Tri-Modal Base Score (0 val params!) + hubness
    S_tri_pre = zrow(0.45 * zrow(S_v6) + 0.35 * S_st_comp + 0.20 * S_g4_comp)
    kh_tri = max(1, int(round(0.015 * nq)))
    col_h_tri = np.sort(S_tri_pre, 0)[-kh_tri:].mean(0)
    S_tri_base = (S_tri_pre - 0.35 * col_h_tri[None]).astype(np.float32)

    # 2. Select Top-K Hard Negatives (external shortlist if given, else S_tri_base!)
    S_sel = S_shortlist if S_shortlist is not None else S_tri_base
    topK = np.argpartition(-S_sel, K, axis=1)[:, :K]
    tv = np.take_along_axis(S_sel, topK, 1)
    topK = np.take_along_axis(topK, np.argsort(-tv, 1), 1).astype(np.int32)

    ans_K = np.full(nq, -1, np.int64)
    if has_ans:
        hit = topK == ans_arr[:, None]
        has_hit = hit.any(1)
        ans_K[has_hit] = hit[has_hit].argmax(1)

    keep_idx = np.flatnonzero(ans_K >= 0).astype(np.int32) if keep_only_in_topK else np.arange(nq, dtype=np.int32)
    Nk = len(keep_idx)

    # 3. Unsupervised pool-level impostor stats (SAME-COLOR vs DIFF-COLOR) across ALL 3 pillars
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

    st_stfull = [estimate_impostor_stats_dense(E, cand, scol, rng) for E in E_st_full_list]
    st_stinv = [estimate_impostor_stats_dense(E, cand, scol, rng) for E in E_st_inv_list]
    st_sttac = estimate_impostor_stats_dense(E_st_tac_w, cand, scol, rng)
    st_stsvd = estimate_impostor_stats_dense(E_st_svd_w, cand, scol, rng)
    st_g4mlp = [estimate_impostor_stats_dense(E, cand, scol, rng) for E in E_g4_mlp_list]
    st_g4lda = estimate_impostor_stats_dense(E_g4_lda128, cand, scol, rng)

    # Precompute candidate centroids for C2C similarity matrix [nc, d] & color-specific centroids
    def _mean_cat_cent(E_list):
        cs = [nrm(E[cand_arr].mean(1)) for E in E_list]
        return nrm(np.concatenate(cs, axis=1))

    C_seq_g = _mean_cat_cent(E_seq_list)
    C_A_g = nrm(E_A[cand_arr].mean(1))
    C_stfull_g = _mean_cat_cent(E_st_full_list)
    C_stinv_g = _mean_cat_cent(E_st_inv_list)
    C_stsvd_g = nrm(E_st_svd_w[cand_arr].mean(1))
    C_g4mlp_g = _mean_cat_cent(E_g4_mlp_list)
    C_g4lda_g = nrm(E_g4_lda128[cand_arr].mean(1))

    # Precompute color-specific centroids for same-color-only features
    n_seq = len(E_seq_list)
    n_stf = len(E_st_full_list)
    n_g4m = len(E_g4_mlp_list)
    seq_ccent = np.zeros((n_seq, nc, 2, E_seq_list[0].shape[1]), np.float32)
    A_ccent = np.zeros((nc, 2, E_A.shape[1]), np.float32)
    stf_ccent = np.zeros((n_stf, nc, 2, E_st_full_list[0].shape[1]), np.float32)
    g4m_ccent = np.zeros((n_g4m, nc, 2, E_g4_mlp_list[0].shape[1]), np.float32)
    cand_has_col = np.zeros((nc, 2), dtype=bool)
    for ci in range(nc):
        gc = cand_arr[ci]
        cc = cand_scol[ci]
        for col in (0, 1):
            m = cc == col
            if m.any():
                cand_has_col[ci, col] = True
                A_ccent[ci, col] = nrm(E_A[gc[m]].mean(0, keepdims=True))[0]
                for mi in range(n_seq):
                    seq_ccent[mi, ci, col] = nrm(E_seq_list[mi][gc[m]].mean(0, keepdims=True))[0]
                for mi in range(n_stf):
                    stf_ccent[mi, ci, col] = nrm(E_st_full_list[mi][gc[m]].mean(0, keepdims=True))[0]
                for mi in range(n_g4m):
                    g4m_ccent[mi, ci, col] = nrm(E_g4_mlp_list[mi][gc[m]].mean(0, keepdims=True))[0]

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
            Xc = normalize(normalize(Agg @ X_csr, "l1").multiply(idf).tocsr(), norm="l2", axis=1)
        else:
            Xc = sp.csr_matrix((nc, X_csr.shape[1]), dtype=np.float32)
        D_cand_col.append(Xc)

    # 4. Allocate output arrays
    F_PAIR = 44
    P_pair = np.zeros((Nk, K, 5, 10, F_PAIR), np.float16)
    C2C_sim = np.zeros((Nk, K, K, 8), np.float16)
    q_gidx = np.full((Nk, 5), -1, np.int32)
    c_gidx = np.zeros((Nk, K, 10), np.int32)
    q_len_valid = sizes[keep_idx].astype(np.int32)
    C_color_feat = np.zeros((Nk, K, 47), np.float32)

    for out_i, qi in enumerate(keep_idx):
        gq = np.asarray(q_list[qi], np.int32)
        n = len(gq)
        q_gidx[out_i, :n] = gq
        tK = topK[qi]  # [K]
        gc_mat = cand_arr[tK]  # [K, 10]
        c_gidx[out_i] = gc_mat
        gc_flat = gc_mat.reshape(-1)

        # C2C rotation-invariant similarity matrix [K, K, 8]
        bf_k = cand_b_frac[tK]
        c2c = np.stack(
            [
                C_seq_g[tK] @ C_seq_g[tK].T,
                C_A_g[tK] @ C_A_g[tK].T,
                C_stfull_g[tK] @ C_stfull_g[tK].T,
                C_stinv_g[tK] @ C_stinv_g[tK].T,
                C_stsvd_g[tK] @ C_stsvd_g[tK].T,
                C_g4mlp_g[tK] @ C_g4mlp_g[tK].T,
                C_g4lda_g[tK] @ C_g4lda_g[tK].T,
                1.0 - np.abs(bf_k[:, None] - bf_k[None, :]),
            ],
            axis=-1,
        )
        C2C_sim[out_i] = np.clip(c2c, -2.0, 2.0).astype(np.float16)

        cq = scol[gq]
        cc = scol[gc_mat]
        same_col = cq[None, :, None] == cc[:, None, :]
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

        # --- Pillar 1 pairwise ---
        seq_z_l, seq_r_l, seq_d_l = [], [], []
        for mi in range(n_seq):
            sim = (E_seq_list[mi][gq] @ E_seq_list[mi][gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
            seq_r_l.append(sim)
            seq_z_l.append(apply_impostor_cal(sim, same_col, st_seq[mi]))
            simd = (E_seq_deb_list[mi][gq] @ E_seq_deb_list[mi][gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
            seq_d_l.append(apply_impostor_cal(simd, same_col, st_seq_deb[mi]))
        seq_z_arr = np.stack(seq_z_l, 0)
        seq_z_imp = seq_z_arr.mean(0)
        seq_std_m = seq_z_arr.std(0) if n_seq > 1 else np.zeros_like(seq_z_imp)
        seq_zK = color_cond_zK(np.mean(seq_r_l, 0), same_col)
        seq_deb_z = np.mean(seq_d_l, 0)

        A_raw = (E_A[gq] @ E_A[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        A_z_imp = apply_impostor_cal(A_raw, same_col, st_A)
        A_zK = color_cond_zK(A_raw, same_col)
        A_deb_z = apply_impostor_cal((E_A_deb[gq] @ E_A_deb[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2), same_col, st_A_deb)

        mlp_raw = (E_mlp[gq] @ E_mlp[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        mlp_z_imp = apply_impostor_cal(mlp_raw, same_col, st_mlp)
        mlp_zK = color_cond_zK(mlp_raw, same_col)

        plda_raw = (E_plda_w[gq] @ E_plda_w[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        plda_z_imp = apply_impostor_cal(plda_raw, same_col, st_plda)
        plda_zK = color_cond_zK(plda_raw, same_col)
        plda_deb_z = apply_impostor_cal((E_plda_w_deb[gq] @ E_plda_w_deb[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2), same_col, st_plda_deb)

        D_all_raw = (X_all_tf[gq] @ X_all_tf[gc_flat].T).toarray().reshape(n, K, 10).transpose(1, 0, 2)
        D_all_z_imp = apply_impostor_cal(D_all_raw, same_col, st_D_all)
        D_all_zK = color_cond_zK(D_all_raw, same_col)
        D_open_z_imp = apply_impostor_cal((X_open_tf[gq] @ X_open_tf[gc_flat].T).toarray().reshape(n, K, 10).transpose(1, 0, 2), same_col, st_D_open)
        D_shape_z_imp = apply_impostor_cal((X_shape_tf[gq] @ X_shape_tf[gc_flat].T).toarray().reshape(n, K, 10).transpose(1, 0, 2), same_col, st_D_shape)

        # --- Pillar 2 (Stylometry) pairwise ---
        stf_z_l, stf_r_l = [], []
        for mi in range(n_stf):
            sim = (E_st_full_list[mi][gq] @ E_st_full_list[mi][gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
            stf_r_l.append(sim)
            stf_z_l.append(apply_impostor_cal(sim, same_col, st_stfull[mi]))
        stf_z_arr = np.stack(stf_z_l, 0)
        st_full_z_imp = stf_z_arr.mean(0)
        st_full_std_m = stf_z_arr.std(0) if n_stf > 1 else np.zeros_like(st_full_z_imp)
        st_full_zK = color_cond_zK(np.mean(stf_r_l, 0), same_col)

        sti_z_l, sti_r_l = [], []
        for mi in range(len(E_st_inv_list)):
            sim = (E_st_inv_list[mi][gq] @ E_st_inv_list[mi][gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
            sti_r_l.append(sim)
            sti_z_l.append(apply_impostor_cal(sim, same_col, st_stinv[mi]))
        st_inv_z_imp = np.mean(sti_z_l, 0)
        st_inv_zK = color_cond_zK(np.mean(sti_r_l, 0), same_col)

        st_tac_raw = (E_st_tac_w[gq] @ E_st_tac_w[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        st_tac_z_imp = apply_impostor_cal(st_tac_raw, same_col, st_sttac)
        st_tac_zK = color_cond_zK(st_tac_raw, same_col)

        st_svd_raw = (E_st_svd_w[gq] @ E_st_svd_w[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        st_svd_z_imp = apply_impostor_cal(st_svd_raw, same_col, st_stsvd)
        st_svd_zK = color_cond_zK(st_svd_raw, same_col)

        # --- Pillar 3 (G4 base35) pairwise ---
        g4m_z_l, g4m_r_l = [], []
        for mi in range(n_g4m):
            sim = (E_g4_mlp_list[mi][gq] @ E_g4_mlp_list[mi][gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
            g4m_r_l.append(sim)
            g4m_z_l.append(apply_impostor_cal(sim, same_col, st_g4mlp[mi]))
        g4m_z_arr = np.stack(g4m_z_l, 0)
        g4_mlp_z_imp = g4m_z_arr.mean(0)
        g4_mlp_std_m = g4m_z_arr.std(0) if n_g4m > 1 else np.zeros_like(g4_mlp_z_imp)
        g4_mlp_zK = color_cond_zK(np.mean(g4m_r_l, 0), same_col)

        g4_lda_raw = (E_g4_lda128[gq] @ E_g4_lda128[gc_flat].T).reshape(n, K, 10).transpose(1, 0, 2)
        g4_lda_z_imp = apply_impostor_cal(g4_lda_raw, same_col, st_g4lda)
        g4_lda_zK = color_cond_zK(g4_lda_raw, same_col)

        # --- Cross-Modal Pair Consensus ---
        p_v6 = 0.35 * seq_z_imp + 0.25 * A_z_imp + 0.20 * D_all_z_imp + 0.10 * plda_z_imp + 0.10 * mlp_z_imp
        p_st = 0.45 * st_full_z_imp + 0.25 * st_inv_z_imp + 0.15 * st_tac_z_imp + 0.15 * st_svd_z_imp
        p_g4 = 0.65 * g4_mlp_z_imp + 0.35 * g4_lda_z_imp
        p_tri = np.stack([p_v6, p_st, p_g4], axis=0)
        cons_tri_mean = 0.45 * p_v6 + 0.35 * p_st + 0.20 * p_g4
        cons_tri_std = p_tri.std(axis=0)
        cons_tri_min = p_tri.min(axis=0)

        # Pack all 44 channels (channel 33 == same_col!)
        pair_stack = np.stack(
            [
                seq_z_imp, seq_zK, seq_deb_z, seq_std_m,
                A_z_imp, A_zK, A_deb_z,
                mlp_z_imp, mlp_zK,
                plda_z_imp, plda_zK, plda_deb_z,
                D_all_z_imp, D_all_zK, D_open_z_imp, D_shape_z_imp,
                st_full_z_imp, st_full_zK, st_full_std_m,
                st_inv_z_imp, st_inv_zK,
                st_tac_z_imp, st_tac_zK,
                st_svd_z_imp, st_svd_zK,
                g4_mlp_z_imp, g4_mlp_zK, g4_mlp_std_m,
                g4_lda_z_imp, g4_lda_zK,
                cons_tri_mean, cons_tri_std, cons_tri_min,
                same_col.astype(np.float32), is_BB, is_WW, is_BW, is_WB,
                same_hd, q_ishd, c_ishd,
                lq, lc, ldiff,
            ],
            axis=-1,
        )
        P_pair[out_i, :, :n, :, :] = np.clip(pair_stack, -12.0, 12.0).astype(np.float16)

        # Color-stratified candidate summaries [K, 47]
        sc_frac_kn = same_col.mean(axis=2)
        c_b_f = cand_b_frac[tK]
        q_b_f = np.full(K, float((cq == 0).mean()), np.float32)
        mean_sc_f = sc_frac_kn.mean(axis=1)
        min_sc_f = sc_frac_kn.min(axis=1)
        has_sc_f = (same_col.sum(axis=2) > 0).mean(axis=1).astype(np.float32)
        feats = [c_b_f, q_b_f, mean_sc_f, min_sc_f, has_sc_f]

        sm_f = same_col.astype(np.float32)
        dm_f = (~same_col).astype(np.float32)
        ns = sm_f.sum(axis=2)
        nd = dm_f.sum(axis=2)
        s_has = (ns > 0).astype(np.float32)
        d_has = (nd > 0).astype(np.float32)
        s_has_sum = np.maximum(s_has.sum(axis=1), 1.0)
        d_has_sum = np.maximum(d_has.sum(axis=1), 1.0)
        w_s, w_d = 2.2 * ns, 1.0 * nd
        w_tot = np.maximum(w_s + w_d, 1.0)

        for mod_z in (
            seq_z_imp, A_z_imp, mlp_z_imp, plda_z_imp, D_all_z_imp,
            st_full_z_imp, st_inv_z_imp, g4_mlp_z_imp, g4_lda_z_imp,
        ):
            s_mean_kn = (mod_z * sm_f).sum(axis=2) / np.maximum(ns, 1.0)
            s_mean = (s_mean_kn * s_has).sum(axis=1) / s_has_sum
            s_max_kn = np.where(ns > 0, np.where(same_col, mod_z, -1e4).max(axis=2), 0.0)
            s_max = (s_max_kn * s_has).sum(axis=1) / s_has_sum
            d_mean_kn = (mod_z * dm_f).sum(axis=2) / np.maximum(nd, 1.0)
            d_mean = (d_mean_kn * d_has).sum(axis=1) / d_has_sum
            opt_k = ((w_s * s_mean_kn + w_d * d_mean_kn) / w_tot).mean(axis=1)
            opt_z = (opt_k - opt_k.mean()) / (opt_k.std() + 1e-6)
            feats.extend([s_mean, s_max, d_mean, opt_z])

        # Same-color-only centroids across seq, A, D, st_full, g4_mlp + seq_disagree (6 dims)
        sc_seq_c = np.zeros(K, np.float32)
        sc_A_c = np.zeros(K, np.float32)
        sc_D_c = np.zeros(K, np.float32)
        sc_stf_c = np.zeros(K, np.float32)
        sc_g4m_c = np.zeros(K, np.float32)
        for qj in range(n):
            col = int(cq[qj])
            has_c = cand_has_col[tK, col]
            s_tmp = np.mean([seq_ccent[mi, tK, col] @ E_seq_list[mi][gq[qj]] for mi in range(n_seq)], axis=0)
            sc_seq_c += np.where(has_c, s_tmp, 0.0)
            sc_A_c += np.where(has_c, A_ccent[tK, col] @ E_A[gq[qj]], 0.0)
            sc_D_c += np.where(has_c, (D_cand_col[col][tK] @ X_all_tf[gq[qj]].T).toarray().ravel(), 0.0)
            stf_tmp = np.mean([stf_ccent[mi, tK, col] @ E_st_full_list[mi][gq[qj]] for mi in range(n_stf)], axis=0)
            sc_stf_c += np.where(has_c, stf_tmp, 0.0)
            g4m_tmp = np.mean([g4m_ccent[mi, tK, col] @ E_g4_mlp_list[mi][gq[qj]] for mi in range(n_g4m)], axis=0)
            sc_g4m_c += np.where(has_c, g4m_tmp, 0.0)
        denom_has = np.maximum(has_sc_f * n, 1.0)
        def _zn(v):
            v = v / denom_has
            return (v - v.mean()) / (v.std() + 1e-6)
        seq_disagree = (seq5[qi, tK] - cent[qi, tK]).astype(np.float32)
        feats.extend([_zn(sc_seq_c), _zn(sc_A_c), _zn(sc_D_c), _zn(sc_stf_c), _zn(sc_g4m_c), seq_disagree])
        C_color_feat[out_i] = np.stack(feats, axis=-1)

    # 5. Assemble X_cand [Nk, K, 150]
    tK_k = topK[keep_idx]
    gk = lambda M: np.take_along_axis(M[keep_idx], tK_k, axis=1).astype(np.float32)

    Stri_K = gk(S_tri_base)
    Sv6_K = gk(S_v6)
    Spre_K = gk(S_pre)
    hub_pen_K = Spre_K - Sv6_K
    FD_K, FA_K, Fplda_K, Fmlp_K = gk(F_D), gk(F_A), gk(F_plda), gk(F_mlp)
    seq5_K, cent_K, G_K, P_K = gk(seq5), gk(cent), gk(G_mean), gk(P_mean)

    stf_c_K, stf_cb_K, stf_p_K, stf_g_K = gk(st_full_cent), gk(st_full_cbcent), gk(st_full_pool), gk(st_full_g2g)
    sti_c_K, sti_cb_K, sti_p_K, st_ts_K = gk(st_inv_cent), gk(st_inv_cbcent), gk(st_inv_pool), gk(st_tac_svd_mix)
    g4m_c_K, g4m_cb_K, g4m_p_K, g4m_g_K, g4l_p_K = gk(g4_mlp_cent), gk(g4_mlp_cbcent), gk(g4_mlp_pool), gk(g4_mlp_g2g), gk(g4_lda_pool)
    Sst_K, Sg4_K = gk(S_st_comp), gk(S_g4_comp)

    # 25 raw Stage-1 multi-modal scores
    s1_raw = np.stack(
        [
            Stri_K, Sv6_K, Spre_K, hub_pen_K, FD_K, FA_K, Fplda_K, Fmlp_K, seq5_K, cent_K, G_K, P_K,
            stf_c_K, stf_cb_K, stf_p_K, stf_g_K, sti_c_K, sti_cb_K, sti_p_K, st_ts_K,
            g4m_c_K, g4m_cb_K, g4m_p_K, g4m_g_K, g4l_p_K,
        ],
        axis=-1,
    )

    # 12 * 4 = 48 listwise competition stats
    lw_feat = np.concatenate(
        [
            topk_listwise_stats(M)
            for M in (
                Stri_K, Sv6_K, FD_K, FA_K, Fplda_K, seq5_K, cent_K,
                stf_p_K, stf_cb_K, sti_p_K, g4m_p_K, g4m_cb_K,
            )
        ],
        axis=-1,
    )

    # 22 per-group D features
    D22_k = np.take_along_axis(D_grp22[keep_idx], tK_k[:, :, None], axis=1)
    D22_z = (D22_k - D22_k.mean(axis=1, keepdims=True)) / (D22_k.std(axis=1, keepdims=True) + 1e-6)

    # 8 query & cross-pillar agreement features
    n_oh = np.zeros((Nk, 4), np.float32)
    for bi, nv in enumerate((1, 2, 3, 5)):
        n_oh[:, bi] = (q_len_valid == nv).astype(np.float32)
    part_tri = np.partition(Stri_K, -2, axis=1)
    margin12 = (part_tri[:, -1] - part_tri[:, -2])[:, None]
    sm_tri = np.exp(Stri_K - Stri_K.max(axis=1, keepdims=True))
    sm_tri /= sm_tri.sum(axis=1, keepdims=True) + 1e-9
    ent_tri = (-(sm_tri * np.log(sm_tri + 1e-9)).sum(axis=1, keepdims=True)) / np.log(K)
    q_ctx = np.broadcast_to(np.concatenate([n_oh, margin12, ent_tri], axis=-1)[:, None, :], (Nk, K, 6)).copy()

    def _zk(M):
        return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-6)

    pil_stack = np.stack([_zk(Sv6_K), _zk(Sst_K), _zk(Sg4_K)], axis=0)
    pil_std = pil_stack.std(axis=0)[..., None]
    pil_min = pil_stack.min(axis=0)[..., None]

    X_cand = np.concatenate([s1_raw, lw_feat, C_color_feat, D22_z, q_ctx, pil_std, pil_min], axis=-1).astype(np.float32)
    X_cand = np.nan_to_num(X_cand, nan=0.0, posinf=10.0, neginf=-10.0)
    assert X_cand.shape[-1] == 150, f"Unexpected F_cand={X_cand.shape[-1]}"

    return dict(
        P_pair=P_pair,
        C2C_sim=C2C_sim,
        X_cand=X_cand,
        q_gidx=q_gidx,
        c_gidx=c_gidx,
        q_len=q_len_valid,
        topK=tK_k,
        ans_K=ans_K[keep_idx],
        ans_orig=ans_arr[keep_idx],
        Stri_K=Stri_K,
        Sv6_K=Sv6_K,
        keep_idx=keep_idx,
    )
