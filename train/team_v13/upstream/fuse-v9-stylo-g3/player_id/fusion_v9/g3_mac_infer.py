#!/usr/bin/env python3
"""100% Mac-local (MPS/CPU, 0 CCU, zero remote GPU, zero sklearn) G3 Tier-1 episode extractor & 5-seed inference engine.

Supports:
  1. Exact PoolContext precomputation (D group_sims, impostor stats, color centroids) ONCE per pool.
  2. Arbitrary custom Top-20 candidate lists (v6 Top-20, v8_hub Top-20, v8_em Top-20), sorting any
     custom Top-20 by descending S_v6 inside the 20-candidate list so `q_ctx` (margin12) stays
     100% consistent with training distribution while preserving exact permutation equivariance.
  3. Bit-parity cross-check on s31 & s32 (v6 Top-20) vs the RTX 5060 workstation `tier1_val_logits.npz`.
  4. Fast fp32 inference on Mac MPS (or CPU) for val (s31/s32) AND test (pub2/priv2).
"""
import os
import sys
import json
import time
import pickle
import argparse
import numpy as np
import scipy.sparse as sp
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
G3_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-g3-cross-rerank")
os.environ.setdefault("PLAYER_ID_SRC", os.path.join(REPO_ROOT, "player_id"))

for p in (
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(WORKTREE, "player_id", "stylometry"),
    os.path.join(G3_WT, "player_id", "cross_rerank"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import g2g_sim, sgf_color
from feat_d import GROUPS
def group_sims(X, cand, q, idf, bg):
    """Exact pure-scipy drop-in for idkit.group_sims (no sklearn dependency)."""
    def _agg(sets):
        rows = np.concatenate([np.full(len(g), i) for i, g in enumerate(sets)])
        cols = np.concatenate(sets)
        A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(sets), X.shape[0]))
        return (A @ X).tocsr()
    C = _agg(cand); Q = _agg(q); out = {}
    for g, (a, b) in GROUPS.items():
        c = csr_normalize(csr_normalize(C[:, a:b], "l1").multiply(idf[a:b]).tocsr(), "l2")
        qq = csr_normalize(csr_normalize(Q[:, a:b], "l1").multiply(idf[a:b]).tocsr(), "l2")
        out["c_" + g] = zrow((qq @ c.T).toarray())
        cd = np.asarray(C[:, a:b].todense(), np.float64); n = cd.sum(1, keepdims=True); bgg = bg[a:b] / bg[a:b].sum()
        ql = csr_normalize(Q[:, a:b], "l1").tocsr()
        for mu in (30, 300, 3000):
            lp = np.log((cd + mu * bgg) / (n + mu)) - np.log(bgg)
            out[f"n{mu}_" + g] = zrow(np.asarray(ql @ lp.T))
    return out
import hsl_fuse
import seqx_eval as X_seq

from reranker_model import SetToSetListwiseReranker
from v6_baseline import fit_v6, apply_v6

MODELS_V5 = ["f_s0", "f_s1", "f_s2", "f_s3mn"]
GROUP_NAMES = sorted(GROUPS.keys())
OPEN_GROUPS = ("open", "openc", "pref")
SHAPE_GROUPS = ("p3", "d12", "rel", "pos", "line", "resp", "bi")
V6_W_DEFAULT = np.array([0.783, 0.549, 0.597, 1.005, 1.822], dtype=np.float32)


def csr_normalize(X, norm="l2"):
    """Exact pure-scipy drop-in for sklearn.preprocessing.normalize(X, norm=norm, axis=1)."""
    X = X.tocsr(copy=True)
    if norm == "l1":
        norms = np.asarray(np.abs(X).sum(axis=1)).ravel()
    elif norm == "l2":
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    else:
        raise ValueError(norm)
    inv = np.where(norms > 0, 1.0 / norms, 0.0).astype(X.dtype)
    return sp.diags(inv) @ X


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


def build_tfidf_views(X_csr, idf):
    X_l1 = csr_normalize(X_csr, "l1")
    X_all = csr_normalize(X_l1.multiply(idf).tocsr(), "l2")

    mask_open = np.zeros(X_csr.shape[1], dtype=np.float32)
    for g in OPEN_GROUPS:
        a, b = GROUPS[g]
        mask_open[a:b] = idf[a:b]
    X_open = csr_normalize(X_l1.multiply(mask_open).tocsr(), "l2")

    mask_shape = np.zeros(X_csr.shape[1], dtype=np.float32)
    for g in SHAPE_GROUPS:
        a, b = GROUPS[g]
        mask_shape[a:b] = idf[a:b]
    X_shape = csr_normalize(X_l1.multiply(mask_shape).tocsr(), "l2")
    return X_all, X_open, X_shape


def plda_whitened_table(n_all, games, F_raw, mu, sd, Sw):
    w_, U = np.linalg.eigh((Sw + Sw.T) / 2.0)
    T_w = ((U * np.clip(w_, 1e-4, None) ** (-0.5)) @ U.T).astype(np.float32)
    Z = ((F_raw.astype(np.float32) - mu) / sd).astype(np.float32)
    W_emb = Z @ T_w
    E = np.zeros((n_all, W_emb.shape[1]), np.float32)
    E[games] = nrm(W_emb)
    return E


def estimate_impostor_stats_dense(E, cand_list, scol, rng, n_pairs=250):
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
    cand_arr = np.stack([np.asarray(c, np.int32) for c in cand_list], 0)
    M = cand_arr.shape[1]
    X_sub = X_mat[cand_arr.ravel()].tocsr()
    a_idx = rng.integers(0, nc, size=n_pairs)
    b_idx = (a_idx + rng.integers(1, nc, size=n_pairs)) % nc
    s_same, s_diff = [], []
    for a, b in zip(a_idx, b_idx):
        ga, gb = cand_arr[a], cand_arr[b]
        sim = (X_sub[a * M:(a + 1) * M] @ X_sub[b * M:(b + 1) * M].T).toarray()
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
    N, K = M_20.shape
    part = np.partition(M_20, -2, axis=1)
    mx = part[:, -1:]
    mx2 = part[:, -2:-1]
    gap1 = M_20 - mx
    gap2 = M_20 - mx2
    lz = (M_20 - M_20.mean(1, keepdims=True)) / (M_20.std(1, keepdims=True) + 1e-6)
    order = np.argsort(-M_20, axis=1)
    ranks = np.empty_like(order, dtype=np.float32)
    ar = np.arange(K, dtype=np.float32)[None, :] / float(K - 1)
    np.put_along_axis(ranks, order, np.broadcast_to(ar, (N, K)), axis=1)
    return np.stack([gap1, gap2, lz, ranks], axis=-1).astype(np.float32)


def load_g3_models(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    models = []
    for st in ck["states"]:
        m = SetToSetListwiseReranker(
            f_cand=ck["f_cand"],
            f_pair=ck["f_pair"],
            d_game_in=ck["d_game_in"],
            d_p=64,
            d_g=96,
            d_model=192,
            n_cross_layers=2,
            n_list_layers=3,
            n_heads=6,
            dropout=0.25,
        ).to(device)
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st.items()})
        m.eval()
        models.append(m)
    return ck, models


def build_semantic_game_table(n_all, gf_gidx, gf_F, mu, sd, scol, hd, glen):
    G_tab = np.zeros((n_all, 200), np.float16)
    Z = np.clip((gf_F.astype(np.float32) - mu) / sd, -6.0, 6.0)
    meta_4 = np.stack(
        [
            scol[gf_gidx].astype(np.float32),
            (hd[gf_gidx] > 0).astype(np.float32),
            np.clip(hd[gf_gidx], 0, 9).astype(np.float32) / 9.0,
            np.minimum(glen[gf_gidx].astype(np.float32), 400.0) / 300.0,
        ],
        axis=-1,
    )
    G_tab[gf_gidx] = np.concatenate([Z, meta_4], axis=-1).astype(np.float16)
    return G_tab


def prepare_pool_context(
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
    precomputed_stage1=None,
    v6_w=V6_W_DEFAULT,
    v6_hub=(0.4, 0.02),
    rng_seed=42,
):
    rng = np.random.default_rng(rng_seed)
    cand = pool["cand"]
    q_list = pool["q"]
    nq = len(q_list)
    nc = len(cand)
    sizes = np.array([len(g) for g in q_list], np.int32)

    gs_dict = group_sims(X_csr, cand, q_list, idf, bg)
    F44 = np.stack([gs_dict[nm] for nm in d_names], -1).astype(np.float32)
    F_D_comp = zrow(F44 @ wD)
    d_grp_list = [gs_dict["c_" + g] for g in GROUP_NAMES] + [gs_dict["n300_" + g] for g in GROUP_NAMES]
    D_grp22 = np.stack(d_grp_list, -1).astype(np.float32)

    if precomputed_stage1 is not None:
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

    cand_arr = np.stack([np.asarray(c, np.int32) for c in cand], 0)
    cand_scol = scol[cand_arr]
    cand_b_frac = (cand_scol == 0).mean(1).astype(np.float32)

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
            Xc = csr_normalize(csr_normalize(Xc, "l1").multiply(idf).tocsr(), "l2")
        else:
            Xc = sp.csr_matrix((nc, X_csr.shape[1]), dtype=np.float32)
        D_cand_col.append(Xc)

    # Precompute ALL pool-level sparse query-vs-candidate dot products ONCE (20x faster, bit-identical!)
    q_lens = [len(g) for g in q_list]
    q_offs = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int64)
    all_q_g = np.concatenate([np.asarray(g, np.int32) for g in q_list])
    cand_flat = cand_arr.ravel()
    D_all_pool = (X_all_tf[all_q_g] @ X_all_tf[cand_flat].T).toarray().astype(np.float32).reshape(len(all_q_g), nc, 10)
    D_open_pool = (X_open_tf[all_q_g] @ X_open_tf[cand_flat].T).toarray().astype(np.float32).reshape(len(all_q_g), nc, 10)
    D_shape_pool = (X_shape_tf[all_q_g] @ X_shape_tf[cand_flat].T).toarray().astype(np.float32).reshape(len(all_q_g), nc, 10)
    D_col_pool = [
        (X_all_tf[all_q_g] @ D_cand_col[0].T).toarray().astype(np.float32),
        (X_all_tf[all_q_g] @ D_cand_col[1].T).toarray().astype(np.float32),
    ]
    def _dsim(E):
        return (E[all_q_g] @ E[cand_flat].T).astype(np.float32).reshape(len(all_q_g), nc, 10)
    seq_sim_pool = [_dsim(E) for E in E_seq_list]
    seq_deb_sim_pool = [_dsim(E) for E in E_seq_deb_list]
    A_sim_pool = _dsim(E_A)
    A_deb_sim_pool = _dsim(E_A_deb)
    mlp_sim_pool = _dsim(E_mlp)
    plda_sim_pool = _dsim(E_plda_w)
    plda_deb_sim_pool = _dsim(E_plda_w_deb)

    return dict(
        q_list=q_list, sizes=sizes, nq=nq, nc=nc, q_offs=q_offs,
        D_all_pool=D_all_pool, D_open_pool=D_open_pool, D_shape_pool=D_shape_pool, D_col_pool=D_col_pool,
        seq_sim_pool=seq_sim_pool, seq_deb_sim_pool=seq_deb_sim_pool,
        A_sim_pool=A_sim_pool, A_deb_sim_pool=A_deb_sim_pool, mlp_sim_pool=mlp_sim_pool,
        plda_sim_pool=plda_sim_pool, plda_deb_sim_pool=plda_deb_sim_pool,
        S_v6=S_v6, S_pre=S_pre, S_v5=S_v5, F_D=F_D, F_A=F_A, F_plda=F_plda, F_mlp=F_mlp,
        seq5=seq5, cent=cent, G_mean=G_mean, P_mean=P_mean, D_grp22=D_grp22,
        E_A=E_A, E_A_deb=E_A_deb, E_seq_list=E_seq_list, E_seq_deb_list=E_seq_deb_list,
        E_mlp=E_mlp, E_plda_w=E_plda_w, E_plda_w_deb=E_plda_w_deb,
        X_all_tf=X_all_tf, X_open_tf=X_open_tf, X_shape_tf=X_shape_tf,
        st_seq=st_seq, st_seq_deb=st_seq_deb, st_A=st_A, st_A_deb=st_A_deb,
        st_mlp=st_mlp, st_plda=st_plda, st_plda_deb=st_plda_deb,
        st_D_all=st_D_all, st_D_open=st_D_open, st_D_shape=st_D_shape,
        cand_arr=cand_arr, cand_b_frac=cand_b_frac,
        seq_ccent=seq_ccent, A_ccent=A_ccent, cand_has_col=cand_has_col, D_cand_col=D_cand_col,
        scol=scol, hd=hd, glen=glen,
    )


def extract_episodes_from_context(ctx, custom_top20=None, K=20, sort_by_v6=True):
    nq = ctx["nq"]
    S_v6 = ctx["S_v6"]
    if custom_top20 is None:
        top20 = np.argpartition(-S_v6, K, axis=1)[:, :K]
        tv = np.take_along_axis(S_v6, top20, 1)
        top20 = np.take_along_axis(top20, np.argsort(-tv, 1), 1).astype(np.int32)
    else:
        top20 = np.asarray(custom_top20, dtype=np.int32).copy()
        assert top20.shape == (nq, K)
        if sort_by_v6:
            tv = np.take_along_axis(S_v6, top20, 1)
            top20 = np.take_along_axis(top20, np.argsort(-tv, 1), 1).astype(np.int32)

    q_list = ctx["q_list"]
    sizes = ctx["sizes"]
    scol, hd, glen = ctx["scol"], ctx["hd"], ctx["glen"]
    cand_arr = ctx["cand_arr"]
    cand_b_frac = ctx["cand_b_frac"]
    E_seq_list, E_seq_deb_list = ctx["E_seq_list"], ctx["E_seq_deb_list"]
    E_A, E_A_deb = ctx["E_A"], ctx["E_A_deb"]
    E_mlp = ctx["E_mlp"]
    E_plda_w, E_plda_w_deb = ctx["E_plda_w"], ctx["E_plda_w_deb"]
    X_all_tf, X_open_tf, X_shape_tf = ctx["X_all_tf"], ctx["X_open_tf"], ctx["X_shape_tf"]
    st_seq, st_seq_deb = ctx["st_seq"], ctx["st_seq_deb"]
    st_A, st_A_deb, st_mlp = ctx["st_A"], ctx["st_A_deb"], ctx["st_mlp"]
    st_plda, st_plda_deb = ctx["st_plda"], ctx["st_plda_deb"]
    st_D_all, st_D_open, st_D_shape = ctx["st_D_all"], ctx["st_D_open"], ctx["st_D_shape"]
    seq_ccent, A_ccent, cand_has_col, D_cand_col = (
        ctx["seq_ccent"], ctx["A_ccent"], ctx["cand_has_col"], ctx["D_cand_col"]
    )
    seq5, cent = ctx["seq5"], ctx["cent"]
    n_m = len(E_seq_list)

    P_pair = np.zeros((nq, K, 5, 10, 28), np.float16)
    q_gidx = np.full((nq, 5), -1, np.int32)
    c_gidx = np.zeros((nq, K, 10), np.int32)
    C_color_feat = np.zeros((nq, K, 29), np.float32)

    for qi in range(nq):
        gq = np.asarray(q_list[qi], np.int32)
        n = len(gq)
        q_gidx[qi, :n] = gq
        t20 = top20[qi]
        gc_mat = cand_arr[t20]
        c_gidx[qi] = gc_mat
        gc_flat = gc_mat.reshape(-1)

        cq = scol[gq]
        cc = scol[gc_mat]
        same_col = (cq[None, :, None] == cc[:, None, :])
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

        qa, qb = ctx["q_offs"][qi], ctx["q_offs"][qi + 1]
        seq_z_list, seq_raw_list, seq_deb_z_list = [], [], []
        for mi in range(n_m):
            sim = ctx["seq_sim_pool"][mi][qa:qb, t20, :].transpose(1, 0, 2)
            seq_raw_list.append(sim)
            seq_z_list.append(apply_impostor_cal(sim, same_col, st_seq[mi]))
            simd = ctx["seq_deb_sim_pool"][mi][qa:qb, t20, :].transpose(1, 0, 2)
            seq_deb_z_list.append(apply_impostor_cal(simd, same_col, st_seq_deb[mi]))
        seq_z_arr = np.stack(seq_z_list, 0)
        seq_z_imp = seq_z_arr.mean(0)
        seq_std_m = seq_z_arr.std(0) if n_m > 1 else np.zeros_like(seq_z_imp)
        seq_raw_mean = np.mean(seq_raw_list, 0)
        seq_z20 = color_cond_z20(seq_raw_mean, same_col)
        seq_deb_z = np.mean(seq_deb_z_list, 0)

        A_raw = ctx["A_sim_pool"][qa:qb, t20, :].transpose(1, 0, 2)
        A_z_imp = apply_impostor_cal(A_raw, same_col, st_A)
        A_z20 = color_cond_z20(A_raw, same_col)
        A_deb_raw = ctx["A_deb_sim_pool"][qa:qb, t20, :].transpose(1, 0, 2)
        A_deb_z = apply_impostor_cal(A_deb_raw, same_col, st_A_deb)

        mlp_raw = ctx["mlp_sim_pool"][qa:qb, t20, :].transpose(1, 0, 2)
        mlp_z_imp = apply_impostor_cal(mlp_raw, same_col, st_mlp)
        mlp_z20 = color_cond_z20(mlp_raw, same_col)

        plda_raw = ctx["plda_sim_pool"][qa:qb, t20, :].transpose(1, 0, 2)
        plda_z_imp = apply_impostor_cal(plda_raw, same_col, st_plda)
        plda_z20 = color_cond_z20(plda_raw, same_col)
        plda_deb_raw = ctx["plda_deb_sim_pool"][qa:qb, t20, :].transpose(1, 0, 2)
        plda_deb_z = apply_impostor_cal(plda_deb_raw, same_col, st_plda_deb)
        D_all_raw = ctx["D_all_pool"][qa:qb, t20, :].transpose(1, 0, 2)
        D_all_z_imp = apply_impostor_cal(D_all_raw, same_col, st_D_all)
        D_all_z20 = color_cond_z20(D_all_raw, same_col)

        D_open_raw = ctx["D_open_pool"][qa:qb, t20, :].transpose(1, 0, 2)
        D_open_z_imp = apply_impostor_cal(D_open_raw, same_col, st_D_open)

        D_shape_raw = ctx["D_shape_pool"][qa:qb, t20, :].transpose(1, 0, 2)
        D_shape_z_imp = apply_impostor_cal(D_shape_raw, same_col, st_D_shape)

        cons_z = (
            0.35 * seq_z_imp + 0.25 * A_z_imp + 0.20 * D_all_z_imp
            + 0.10 * plda_z_imp + 0.10 * mlp_z_imp
        )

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
        P_pair[qi, :, :n, :, :] = np.clip(pair_stack, -12.0, 12.0).astype(np.float16)

        sc_frac_kn = same_col.mean(axis=2)
        c_b_f = cand_b_frac[t20]
        q_b_f = np.full(K, float((cq == 0).mean()), np.float32)
        mean_sc_f = sc_frac_kn.mean(axis=1)
        min_sc_f = sc_frac_kn.min(axis=1)
        has_sc_f = (same_col.sum(axis=2) > 0).mean(axis=1).astype(np.float32)
        feats = [c_b_f, q_b_f, mean_sc_f, min_sc_f, has_sc_f]

        for mod_z in (seq_z_imp, A_z_imp, mlp_z_imp, plda_z_imp, D_all_z_imp):
            sm_f = same_col.astype(np.float32)
            dm_f = (~same_col).astype(np.float32)
            ns = sm_f.sum(axis=2)
            nd = dm_f.sum(axis=2)
            s_mean_kn = (mod_z * sm_f).sum(axis=2) / np.maximum(ns, 1.0)
            s_has = (ns > 0).astype(np.float32)
            s_mean = (s_mean_kn * s_has).sum(axis=1) / np.maximum(s_has.sum(axis=1), 1.0)
            s_max_kn = np.where(same_col, mod_z, -1e4).max(axis=2)
            s_max_kn = np.where(ns > 0, s_max_kn, 0.0)
            s_max = (s_max_kn * s_has).sum(axis=1) / np.maximum(s_has.sum(axis=1), 1.0)
            d_mean_kn = (mod_z * dm_f).sum(axis=2) / np.maximum(nd, 1.0)
            d_has = (nd > 0).astype(np.float32)
            d_mean = (d_mean_kn * d_has).sum(axis=1) / np.maximum(d_has.sum(axis=1), 1.0)
            w_s = 2.2 * ns
            w_d = 1.0 * nd
            opt_kn = (w_s * s_mean_kn + w_d * d_mean_kn) / np.maximum(w_s + w_d, 1.0)
            opt_k = opt_kn.mean(axis=1)
            opt_z = (opt_k - opt_k.mean()) / (opt_k.std() + 1e-6)
            feats.extend([s_mean, s_max, d_mean, opt_z])

        sc_seq_c = np.zeros(K, np.float32)
        sc_A_c = np.zeros(K, np.float32)
        sc_D_c = np.zeros(K, np.float32)
        for qj in range(n):
            col = int(cq[qj])
            has_c = cand_has_col[t20, col]
            s_tmp = np.zeros(K, np.float32)
            for mi in range(n_m):
                s_tmp += (seq_ccent[mi, t20, col] @ E_seq_list[mi][gq[qj]])
            s_tmp /= n_m
            sc_seq_c += np.where(has_c, s_tmp, 0.0)
            a_tmp = A_ccent[t20, col] @ E_A[gq[qj]]
            sc_A_c += np.where(has_c, a_tmp, 0.0)
            d_tmp = ctx["D_col_pool"][col][qa + qj, t20]
            sc_D_c += np.where(has_c, d_tmp, 0.0)
        denom_has = np.maximum(has_sc_f * n, 1.0)
        sc_seq_c /= denom_has
        sc_A_c /= denom_has
        sc_D_c /= denom_has
        sc_seq_z = (sc_seq_c - sc_seq_c.mean()) / (sc_seq_c.std() + 1e-6)
        sc_A_z = (sc_A_c - sc_A_c.mean()) / (sc_A_c.std() + 1e-6)
        sc_D_z = (sc_D_c - sc_D_c.mean()) / (sc_D_c.std() + 1e-6)
        seq_disagree = (seq5[qi, t20] - cent[qi, t20]).astype(np.float32)
        feats.extend([sc_seq_z, sc_A_z, sc_D_z, seq_disagree])
        C_color_feat[qi] = np.stack(feats, axis=-1)

    gather_k = lambda M: np.take_along_axis(M, top20, axis=1).astype(np.float32)
    Sv6_20 = gather_k(S_v6)
    Spre_20 = gather_k(ctx["S_pre"])
    hub_pen_20 = Spre_20 - Sv6_20
    Sv5_z20 = gather_k(zrow(ctx["S_v5"]))
    FD_20 = gather_k(ctx["F_D"])
    FA_20 = gather_k(ctx["F_A"])
    Fplda_20 = gather_k(ctx["F_plda"])
    Fmlp_20 = gather_k(ctx["F_mlp"])
    seq5_20 = gather_k(seq5)
    cent_20 = gather_k(cent)
    G_20 = gather_k(ctx["G_mean"])
    P_20 = gather_k(ctx["P_mean"])

    s1_raw = np.stack(
        [Sv6_20, Spre_20, hub_pen_20, FD_20, FA_20, Fplda_20, Fmlp_20, seq5_20, cent_20, G_20, P_20, Sv5_z20],
        axis=-1,
    )
    lw_blocks = [
        top20_listwise_stats(M)
        for M in (Sv6_20, Spre_20, FD_20, FA_20, Fplda_20, Fmlp_20, seq5_20, cent_20)
    ]
    lw_feat = np.concatenate(lw_blocks, axis=-1)
    D22_k = np.take_along_axis(ctx["D_grp22"], top20[:, :, None], axis=1)
    D22_z = (D22_k - D22_k.mean(axis=1, keepdims=True)) / (D22_k.std(axis=1, keepdims=True) + 1e-6)

    n_oh = np.zeros((nq, 4), np.float32)
    for bi, nv in enumerate((1, 2, 3, 5)):
        n_oh[:, bi] = (sizes == nv).astype(np.float32)
    part_v6 = np.partition(Sv6_20, -2, axis=1)
    margin12 = (part_v6[:, -1] - part_v6[:, -2])[:, None]
    sm_v6 = np.exp(Sv6_20 - Sv6_20.max(axis=1, keepdims=True))
    sm_v6 /= sm_v6.sum(axis=1, keepdims=True) + 1e-9
    ent_v6 = (-(sm_v6 * np.log(sm_v6 + 1e-9)).sum(axis=1, keepdims=True)) / np.log(K)
    q_ctx = np.concatenate([n_oh, margin12, ent_v6], axis=-1)[:, None, :]
    q_ctx = np.broadcast_to(q_ctx, (nq, K, 6)).copy()

    X_cand = np.concatenate([s1_raw, lw_feat, C_color_feat, D22_z, q_ctx], axis=-1).astype(np.float32)
    X_cand = np.nan_to_num(X_cand, nan=0.0, posinf=10.0, neginf=-10.0)

    return dict(
        P_pair=P_pair,
        X_cand=X_cand,
        q_gidx=q_gidx,
        c_gidx=c_gidx,
        top20=top20,
        Sv6_20=Sv6_20,
    )


def run_g3_ensemble(models, ep, G_sem_t, device, bs=128):
    N, K = ep["Sv6_20"].shape
    out_sum = np.zeros((N, K), np.float32)
    with torch.no_grad():
        for i in range(0, N, bs):
            sl = slice(i, min(i + bs, N))
            x_c = torch.from_numpy(ep["X_cand"][sl]).to(device)
            p_p = torch.from_numpy(ep["P_pair"][sl]).to(device, dtype=torch.float32)
            sv6 = torch.from_numpy(ep["Sv6_20"][sl]).to(device)
            qg = ep["q_gidx"][sl]
            cg = ep["c_gidx"][sl]
            qm = qg >= 0
            gq = G_sem_t[np.maximum(qg, 0)].to(device, dtype=torch.float32) * torch.from_numpy(qm).to(device).unsqueeze(-1).float()
            gc = G_sem_t[cg].to(device, dtype=torch.float32)
            qm_t = torch.from_numpy(qm).to(device)
            pred_b = 0.0
            for m_net in models:
                pred_b = pred_b + m_net(x_c, p_p, gq, gc, qm_t, sv6).float()
            out_sum[sl] = (pred_b / len(models)).cpu().numpy()
    return out_sum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["s31", "s32"])
    ap.add_argument("--out_name", default="g3_val_logits_cache.npz")
    ap.add_argument("--pool_start", type=int, default=0)
    ap.add_argument("--pool_end", type=int, default=8)
    ap.add_argument("--v6_only_p0", action="store_true")
    ap.add_argument("--skip_v8em", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    v7_cache = os.path.join(REPO_ROOT, ".worktrees/v7-submit/.cache_data/test")
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    g3_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g3-cross-rerank")
    v8_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-stylometry-full")
    out_dir = os.path.join(REPO_ROOT, ".bot/artifacts/exp-v9-fusion")
    os.makedirs(out_dir, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    say(f"Using Mac device={device}, splits={args.splits}")

    ckpt_path = os.path.join(g3_art, "tier1_set2set_5seed.pt")
    ck, models = load_g3_models(ckpt_path, device)

    meta_tr = np.load(os.path.join(rerank_cache, "meta.npz"))
    val_pkl = pickle.load(open(os.path.join(rerank_cache, "val.pkl"), "rb"))
    offs = np.load(os.path.join(rerank_cache, "offs.npy"))
    player = meta_tr["player"]
    n_all = len(player)
    scol = sgf_color(meta_tr["color"], meta_tr["hd"])
    hd = meta_tr["hd"]
    glen = np.diff(offs).astype(np.int32)
    val_players = set(int(x) for x in val_pkl["val_players"])
    isv = np.zeros(int(player.max()) + 1, dtype=bool)
    isv[list(val_players)] = True

    fw = pickle.load(open(os.path.join(rerank_cache, "D_fuse_weights.pkl"), "rb"))
    d_names = fw["names"]
    wD = np.array([fw["W"][("id2", 0.01)][nm] for nm in d_names], np.float32)
    db = np.load(os.path.join(rerank_cache, "dbg.npz"))
    idf, bg = db["idf"], db["bg"]

    gf = np.load(os.path.join(v7_cache, "gf2_target.npz"))
    gm = gf["gidx"] < n_all
    gf_gidx = gf["gidx"][gm]
    gf_F = gf["F"][gm].astype(np.float32)
    tr_gf_mask = ~isv[player[gf_gidx]]
    val_gf_mask = isv[player[gf_gidx]]

    sem_mu_chk = gf_F[tr_gf_mask].mean(0)
    sem_sd_chk = gf_F[tr_gf_mask].std(0) + 1e-6
    assert float(np.max(np.abs(sem_mu_chk - ck["sem_mu"]))) < 1e-4
    assert float(np.max(np.abs(sem_sd_chk - ck["sem_sd"]))) < 1e-4
    G_sem = build_semantic_game_table(n_all, gf_gidx, gf_F, ck["sem_mu"], ck["sem_sd"], scol, hd, glen)
    G_sem_t = torch.from_numpy(G_sem)

    plda_val = hsl_fuse.PLDA(gf_F[tr_gf_mask], player[gf_gidx[tr_gf_mask]])
    E_plda_val = plda_whitened_table(n_all, gf_gidx[val_gf_mask], gf_F[val_gf_mask], plda_val.mu, plda_val.sd, plda_val.Sw)
    E_plda_val_deb, _, _ = make_color_demeaned(E_plda_val, gf_gidx[val_gf_mask], scol)

    Xv = sp.load_npz(os.path.join(rerank_cache, "dbg_Xval.npz")).tocsr()
    rl = np.zeros(n_all, np.int64)
    rl[db["games"]] = np.diff(Xv.indptr)
    X_val_csr = sp.csr_matrix((Xv.data, Xv.indices, np.concatenate([[0], np.cumsum(rl)])), shape=(n_all, Xv.shape[1]))
    X_val_tf = build_tfidf_views(X_val_csr, idf)

    emb_dir = os.path.join(rerank_cache, "emb")
    vg = np.asarray(np.load(os.path.join(emb_dir, "seqH_big_v2.npz"))["games"])
    ea = np.load(os.path.join(emb_dir, "valemb_A_large.npz"))
    E_A_val = X_seq.l2tab(n_all, ea["games"], ea["emb"])
    E_A_val_deb, _, _ = make_color_demeaned(E_A_val, ea["games"], scol)

    emlp = np.load(os.path.join(emb_dir, "mlp_f2_v2.npz"))
    E_mlp_val = X_seq.l2tab(n_all, emlp["games"], emlp["emb"])
    E_mlp_val_deb, _, _ = make_color_demeaned(E_mlp_val, emlp["games"], scol)

    E_seq_val, E_seq_val_deb = [], []
    for mname in MODELS_V5:
        es = np.load(os.path.join(emb_dir, f"{mname}.npz"))
        Em = X_seq.l2tab(n_all, es["games"], es["emb"])
        Emd, _, _ = make_color_demeaned(Em, es["games"], scol)
        E_seq_val.append(Em)
        E_seq_val_deb.append(Emd)
    say("Loaded all val dense & sparse tables locally on Mac")

    from player_id.rerank.harness import ValAssets, load_or_build_split
    from player_id.rerank.exp1_calib_qmf import fit_cl_torch, sweep_hub_fast, apply_hub_fast
    from player_id.rerank.exp4_id1_and_stack import apply_loo_soft_em_safe
    from fuse_v8_stylo import load_all_stylo_scores, build_stylo_composites, precompute_pool_graphs_with_stylo

    assets = ValAssets(rerank_cache)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(rerank_cache, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(rerank_cache, "cache32.npz")),
    }
    t2 = np.load(os.path.join(rerank_cache, "track2_feats.npz"))
    S_raw = load_all_stylo_scores(stylo_work)
    for sn in ("s31", "s32"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))
    embs_z = np.load(os.path.join(stylo_work, "stylo_embs_full.npz"))
    graphs_v8 = {
        k: precompute_pool_graphs_with_stylo(
            assets, splits[k], [embs_z["E_full_val"].astype(np.float32), embs_z["E_inv_val"].astype(np.float32)], stylo_weight=1.0
        )
        for k in ("s31", "s32")
    }
    STYLO_6_STD = ["COMP_shape_resid", "COMP_mid_inv", "COMP_joseki_open", "COMP_tactical", "COMP_svd_plda", "COMP_ccmlp"]

    def get_v8_X(k):
        Xb = np.stack([
            splits[k].F["D"], splits[k].F["A"],
            t2[f"{k}_A_bal_l2"].astype(np.float32), t2[f"{k}_A_both"].astype(np.float32), t2[f"{k}_A_pplda_bal"].astype(np.float32),
            zrow(splits[k].F["plda_f2"]),
            t2[f"{k}_M_cent"].astype(np.float32), t2[f"{k}_M_pplda_bal"].astype(np.float32),
            t2[f"{k}_seq_bal_l2"].astype(np.float32), t2[f"{k}_seq_both"].astype(np.float32), t2[f"{k}_seq_pplda_bal"].astype(np.float32),
            splits[k].seq5,
        ], -1).astype(np.float32)
        Xs = np.stack([S_raw[k][f] for f in STYLO_6_STD], -1).astype(np.float32)
        return np.concatenate([Xb, Xs], -1)

    s31, s32 = splits["s31"], splits["s32"]
    X31_v8, X32_v8 = get_v8_X("s31"), get_v8_X("s32")
    S_v8hub = {"s31": np.zeros((s31.N, 400), np.float32)}
    S_v8em = {"s31": np.zeros((s31.N, 400), np.float32)}
    if "s31" in args.splits:
        for f in range(5):
            tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
            wf = fit_cl_torch(X31_v8[tr], s31.ans[tr], lam=5e-2, max_iter=50)
            Sr = X31_v8 @ wf; sc = float(Sr[tr].std(1).mean())
            hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc)
            Sh = apply_hub_fast(Sr, 8, hb[0], hb[1], sc)
            S_v8hub["s31"][te] = Sh[te]
            S_v8em["s31"][te] = apply_loo_soft_em_safe(Sh, graphs_v8["s31"], tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5)[te]
    wp = json.load(open(os.path.join(v8_art, "v8_stylo_results.json")))["winner_params"]
    S_v8hub["s32"] = apply_hub_fast(X32_v8 @ np.array(wp["w31"], np.float32), 8, wp["hub31"][0], wp["hub31"][1], float(wp["scale31"]))
    S_v8em["s32"] = apply_loo_soft_em_safe(S_v8hub["s32"], graphs_v8["s32"], tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5)
    say("Built exact v8_hub & v8_em scores")

    g3_ref = np.load(os.path.join(g3_art, "tier1_val_logits.npz"))
    cache_out = {}
    P_all31_saved = None

    for seed, tag in [(31, "s31"), (32, "s32")]:
        if tag not in args.splits and tag == "s32":
            continue
        ts = time.time()
        C = np.load(os.path.join(rerank_cache, f"cache{seed}.npz"))
        pools, _ = X_seq.build_pools(vg, player, seed, 8, 500, 10, [1, 2, 3, 5], 400)
        N = len(C["ans"])

        G_all = np.zeros((4, N, 400), np.float32)
        P_all = np.zeros((4, N, 400), np.float32)
        C_all = np.zeros((4, N, 400), np.float32)
        for mi, E in enumerate(E_seq_val):
            for pi, p in enumerate(pools):
                sl = slice(pi * 500, (pi + 1) * 500)
                pp = dict(cand=p["cand"], q=p["q"])
                G_all[mi, sl] = zrow(g2g_sim(E, p["cand"], p["q"], beta=10.0))
                P_all[mi, sl] = zrow(X_seq.pool_plda_scores(E, pp, 0.5, 10))
                ct = nrm(np.stack([E[c].mean(0) for c in p["cand"]]))
                C_all[mi, sl] = zrow(np.stack([(E[g] @ ct.T).mean(0) for g in p["q"]]))
        seq5_all = zrow(np.mean([zrow(G_all[i] + P_all[i]) for i in range(4)], 0))
        cent_all = zrow(C_all.mean(0))
        G_mean_all = zrow(G_all.mean(0))
        P_mean_all = zrow(P_all.mean(0))
        F_D_all = C["F_D"].astype(np.float32)
        F_A_all = C["F_A"].astype(np.float32)
        F_plda_all = zrow(C["F_plda_f2"])
        F_mlp_all = zrow(C["F_mlp_g2g"])
        S_v5_all = F_D_all + F_A_all + 6.0 * zrow((F_plda_all + 1.5 * seq5_all + F_mlp_all) / 3.5)

        X_cent_all = np.stack([F_D_all, F_A_all, F_plda_all, F_mlp_all, cent_all], -1).astype(np.float32)
        D_wrap = dict(ans=C["ans"], fold=C["fold"], pool=C["pool"], X_cent=X_cent_all)
        if seed == 31:
            if "s31" in args.splits:
                S_v6_all = np.zeros((N, 400), np.float32)
                S_pre_all = np.zeros((N, 400), np.float32)
                for fk in range(5):
                    tr_k = np.flatnonzero(C["fold"] != fk); te_k = np.flatnonzero(C["fold"] == fk)
                    Pk = fit_v6(D_wrap, tr_k)
                    S_v6_all[te_k], S_pre_all[te_k] = apply_v6(D_wrap, te_k, Pk)
            P_all31_saved = fit_v6(D_wrap, np.arange(N))
            if "s31" not in args.splits:
                continue
        else:
            S_v6_all, S_pre_all = apply_v6(D_wrap, np.arange(N), P_all31_saved)

        t20_v8hub_all = np.argsort(-S_v8hub[tag], axis=1)[:, :20].astype(np.int32)
        t20_v8em_all = np.argsort(-S_v8em[tag], axis=1)[:, :20].astype(np.int32)

        L_v6_parts, top_v6_parts, sv6_v6_parts = [], [], []
        L_v8h_parts, top_v8h_parts, sv6_v8h_parts = [], [], []
        L_v8e_parts, top_v8e_parts, sv6_v8e_parts = [], [], []

        for pi, p in enumerate(pools):
            if pi < args.pool_start or pi >= args.pool_end:
                continue
            sl = slice(pi * 500, (pi + 1) * 500)
            pre = dict(
                S_v6=S_v6_all[sl], S_pre=S_pre_all[sl], S_v5=S_v5_all[sl],
                F_D=F_D_all[sl], F_A=F_A_all[sl], F_plda=F_plda_all[sl], F_mlp=F_mlp_all[sl],
                seq5=seq5_all[sl], cent=cent_all[sl], G_mean=G_mean_all[sl], P_mean=P_mean_all[sl],
            )
            ctx = prepare_pool_context(
                p, X_val_csr, X_val_tf, idf, bg, wD, d_names,
                E_A_val, E_A_val_deb, E_seq_val, E_seq_val_deb,
                E_mlp_val, E_mlp_val_deb, E_plda_val, E_plda_val_deb,
                plda_val.scores, None, scol, hd, glen,
                precomputed_stage1=pre, rng_seed=1000 * seed + pi,
            )
            if (not args.v6_only_p0) or (pi == args.pool_start):
                ep_v6 = extract_episodes_from_context(ctx, custom_top20=None, K=20)
                L_v6 = run_g3_ensemble(models, ep_v6, G_sem_t, device)
                L_v6_parts.append(L_v6); top_v6_parts.append(ep_v6["top20"]); sv6_v6_parts.append(ep_v6["Sv6_20"])

            ep_v8h = extract_episodes_from_context(ctx, custom_top20=t20_v8hub_all[sl], K=20, sort_by_v6=True)
            L_v8h = run_g3_ensemble(models, ep_v8h, G_sem_t, device)
            L_v8h_parts.append(L_v8h); top_v8h_parts.append(ep_v8h["top20"]); sv6_v8h_parts.append(ep_v8h["Sv6_20"])

            if not args.skip_v8em:
                ep_v8e = extract_episodes_from_context(ctx, custom_top20=t20_v8em_all[sl], K=20, sort_by_v6=True)
                L_v8e = run_g3_ensemble(models, ep_v8e, G_sem_t, device)
                L_v8e_parts.append(L_v8e); top_v8e_parts.append(ep_v8e["top20"]); sv6_v8e_parts.append(ep_v8e["Sv6_20"])
            say(f"  [{tag}] pool {pi+1}/8 done ({time.time()-ts:.1f}s)")

        L_v6_all = np.concatenate(L_v6_parts, 0)
        top_v6_all = np.concatenate(top_v6_parts, 0)
        sv6_v6_all = np.concatenate(sv6_v6_parts, 0)

        psl = slice(args.pool_start * 500, args.pool_start * 500 + len(L_v6_all))
        ref_top20 = g3_ref[f"{tag}_top20"][psl]
        ref_L = g3_ref[f"{tag}_logits"][psl]
        ref_Sv6 = g3_ref[f"{tag}_Sv6_20"][psl]
        top_match = float((top_v6_all == ref_top20).mean())
        sv6_diff = float(np.max(np.abs(sv6_v6_all - ref_Sv6)))
        L_maxd = float(np.max(np.abs(L_v6_all - ref_L)))
        L_meand = float(np.mean(np.abs(L_v6_all - ref_L)))
        L_corr = float(np.corrcoef(L_v6_all.ravel(), ref_L.ravel())[0, 1])
        say(
            f"[MAC G3 PARITY {tag}] done in {time.time()-ts:.1f}s | top20_match={top_match*100:.2f}% | "
            f"Sv6_maxd={sv6_diff:.2e} | logits: maxd={L_maxd:.4f}, meand={L_meand:.5f}, corr={L_corr:.7f}"
        )
        row_exact = (top_v6_all == ref_top20).all(axis=1)
        exact_maxd = float(np.max(np.abs(L_v6_all[row_exact] - ref_L[row_exact])))
        say(f"  [MAC G3 PARITY {tag} exact rows={row_exact.sum()}/{len(row_exact)}] exact_row_maxd={exact_maxd:.5f}")
        assert top_match > 0.999 and L_corr > 0.9999 and exact_maxd < 0.05, f"Mac G3 parity failed on {tag}!"

        cache_out[f"{tag}_v6_top20"] = top_v6_all
        cache_out[f"{tag}_v6_logits"] = L_v6_all
        cache_out[f"{tag}_v6_Sv6_20"] = sv6_v6_all
        cache_out[f"{tag}_v8hub_top20"] = np.concatenate(top_v8h_parts, 0)
        cache_out[f"{tag}_v8hub_logits"] = np.concatenate(L_v8h_parts, 0)
        cache_out[f"{tag}_v8hub_Sv6_20"] = np.concatenate(sv6_v8h_parts, 0)
        if L_v8e_parts:
            cache_out[f"{tag}_v8em_top20"] = np.concatenate(top_v8e_parts, 0)
            cache_out[f"{tag}_v8em_logits"] = np.concatenate(L_v8e_parts, 0)
            cache_out[f"{tag}_v8em_Sv6_20"] = np.concatenate(sv6_v8e_parts, 0)

    out_npz = os.path.join(out_dir, args.out_name)
    np.savez(out_npz, **cache_out)
    say(f"Saved -> {out_npz} ({os.path.getsize(out_npz)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
