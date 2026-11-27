#!/usr/bin/env python3
"""Shared utilities for Mega-Fusion v10 (v8_stylo + G4 base35 + TacticalSeqNet + G3 Tier-1 + G3 Tier-2 -> Safe LOO-Soft-EM).

Guarantees:
  - Pure lightweight CPU (torch.set_num_threads(2), zero Mac MPS/Colab/remote GPU usage).
  - Exact bit-parity between batch s32 evaluation and single-pool deployment inference.
  - Strict anti-leakage helpers (5-fold player-disjoint OOF selection on s31 only).
"""
import os
import sys
import json
import pickle
import numpy as np
import torch

torch.set_num_threads(2)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))

RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
V9_WT = os.path.join(REPO_ROOT, ".worktrees", "fuse-v9-stylo-g3")

for _p in (
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(V9_WT, "player_id", "stylometry"),
    os.path.join(V9_WT, "player_id", "fusion_v9"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from player_id.rerank.harness import (
    SEQ_MODELS,
    ValAssets,
    load_or_build_split,
    zrow,
    l2norm,
    rr,
    paired_summary,
)
from player_id.rerank.exp1_calib_qmf import (
    fit_cl_torch,
    sweep_hub_fast,
    apply_hub_fast,
    compute_observable_meta,
)
from fuse_v8_stylo import (
    load_all_stylo_scores,
    build_stylo_composites,
)
import hsl_fuse
import hsl_infer
import hsl_submit_v7 as V7S

# Artifact paths (read-only inputs + v10 output dir)
PATHS = dict(
    rerank_cache=os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data"),
    v7_cache=os.path.join(REPO_ROOT, ".worktrees/v7-submit/.cache_data/test"),
    v7_sub_dir=os.path.join(REPO_ROOT, ".bot/artifacts/player-humansl/submission"),
    stylo_work=os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full"),
    v8_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-stylometry-full"),
    v9_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-v9-fusion"),
    v9_cache=os.path.join(REPO_ROOT, "work/.cache/exp-v9-fusion"),
    g4_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-g4-deploy"),
    ts_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-tactical-seq"),
    t2_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-g3-tier2"),
    v10_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-v10-fusion"),
)


def zK(x: np.ndarray) -> np.ndarray:
    """Row-wise z-score over shortlist dimension K."""
    return ((x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def top1_full(S: np.ndarray, ans: np.ndarray) -> np.ndarray:
    return (S.argmax(axis=1) == ans).astype(np.float32)


def add_topK_delta(
    S_base: np.ndarray,
    topK: np.ndarray,
    L_rerank: np.ndarray,
    S_ref_K: np.ndarray,
    kind: str,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Inject Top-K cross-encoder residual delta into full [N, nC] score matrix."""
    if alpha == 0.0:
        return S_base.astype(np.float32, copy=True)
    N = S_base.shape[0]
    rows = np.arange(N)[:, None]
    S_out = S_base.astype(np.float32, copy=True)
    S_sub = S_base[rows, topK]
    g_z = zK(L_rerank)
    r_z = zK(S_ref_K)
    if kind == "resid_z":
        delta = g_z - beta * r_z
    elif kind == "resid_z_sd":
        sd = S_sub.std(axis=1, keepdims=True) + 1e-6
        delta = sd * (g_z - beta * r_z)
    elif kind == "resid_orth":
        dot = (g_z * r_z).mean(axis=1, keepdims=True)
        delta = g_z - beta * dot * r_z
    elif kind == "raw_z":
        delta = g_z
    else:
        raise ValueError(f"Unknown residual kind: {kind}")
    S_out[rows, topK] = S_sub + alpha * delta
    return S_out.astype(np.float32)


def add_dual_topK_delta(
    S_base: np.ndarray,
    topK_a: np.ndarray,
    L_a: np.ndarray,
    S_ref_a: np.ndarray,
    topK_b: np.ndarray,
    L_b: np.ndarray,
    S_ref_b: np.ndarray,
    kind: str,
    alpha: float,
    beta: float,
    w_a: float = 0.5,
    mode: str = "union_avg",
) -> np.ndarray:
    """Inject Dual-Pass G3 Tier-2 residuals (v10hub Top-30 + v8hub Top-30) cleanly into [N, nC].

    Modes:
      - 'union_avg': On intersection (topK_a ∩ topK_b), weighted average w_a * d_a + (1 - w_a) * d_b;
        on symmetric difference, single pass d_a or d_b (unbiased, zero magnitude inflation!).
      - 'union_avg_damped': On intersection, w_a * d_a + (1 - w_a) * d_b; on (a \\ b) use d_a;
        on (b \\ a) use (1 - w_a) * d_b (conservative on extra v8-only candidates).
      - 'additive': S_base + alpha * (w_a * D_a + (1 - w_a) * D_b), where D_a, D_b are 0 outside Top-K.
    """
    if alpha == 0.0:
        return S_base.astype(np.float32, copy=True)
    N, nC = S_base.shape
    rows = np.arange(N)[:, None]

    def _compute_delta(topK, L, S_ref):
        g_z = zK(L)
        r_z = zK(S_ref)
        if kind == "resid_z":
            return (g_z - beta * r_z).astype(np.float32)
        elif kind == "resid_z_sd":
            sd = S_base[rows, topK].std(axis=1, keepdims=True) + 1e-6
            return (sd * (g_z - beta * r_z)).astype(np.float32)
        elif kind == "resid_orth":
            dot = (g_z * r_z).mean(axis=1, keepdims=True)
            return (g_z - beta * dot * r_z).astype(np.float32)
        else:
            raise ValueError(f"Unknown kind: {kind}")

    da = _compute_delta(topK_a, L_a, S_ref_a)
    db = _compute_delta(topK_b, L_b, S_ref_b)

    Da = np.zeros((N, nC), np.float32)
    Db = np.zeros((N, nC), np.float32)
    ma = np.zeros((N, nC), dtype=bool)
    mb = np.zeros((N, nC), dtype=bool)
    Da[rows, topK_a] = da
    Db[rows, topK_b] = db
    ma[rows, topK_a] = True
    mb[rows, topK_b] = True

    if mode == "union_avg":
        both = ma & mb
        only_a = ma & (~mb)
        only_b = (~ma) & mb
        D = np.zeros((N, nC), np.float32)
        D[both] = w_a * Da[both] + (1.0 - w_a) * Db[both]
        D[only_a] = Da[only_a]
        D[only_b] = Db[only_b]
    elif mode == "union_avg_damped":
        both = ma & mb
        only_a = ma & (~mb)
        only_b = (~ma) & mb
        D = np.zeros((N, nC), np.float32)
        D[both] = w_a * Da[both] + (1.0 - w_a) * Db[both]
        D[only_a] = Da[only_a]
        D[only_b] = (1.0 - w_a) * Db[only_b]
    elif mode == "additive":
        D = w_a * Da + (1.0 - w_a) * Db
    else:
        raise ValueError(f"Unknown dual mode: {mode}")

    return (S_base + alpha * D).astype(np.float32)


def precompute_pool_graphs_weighted(assets, split, extra_embs, extra_weights):
    """Build pool Q_cent / C_cent graphs with exact per-embedding weights AFTER l2norm.

    Matches apply_loo_soft_em_weighted_single_pool bit-for-bit!
    """
    base_parts = [l2norm(assets.E_seq[m].astype(np.float32)) for m in SEQ_MODELS] + [
        l2norm(assets.E_A.astype(np.float32)),
        l2norm(assets.E_mlp.astype(np.float32)),
    ]
    extra_parts = [float(w) * l2norm(e.astype(np.float32)) for e, w in zip(extra_embs, extra_weights)]
    E_cat = l2norm(np.concatenate(base_parts + extra_parts, axis=1))
    graphs = []
    for p in split.pools:
        cidx = assets.loc(np.stack(p["cand"]))
        q_list = [assets.loc(g) for g in p["q"]]
        C_cent = l2norm(E_cat[cidx].mean(1))
        Q_cent = l2norm(np.stack([E_cat[g].mean(0) for g in q_list]))
        q_sizes = np.array([len(g) for g in q_list], np.float32)
        graphs.append(dict(C_cent=C_cent, Q_cent=Q_cent, q_sizes=q_sizes, nc=float(cidx.shape[1])))
    return graphs


def _em_core_single(s0, C, Q, qn, nc, tau, conf_thr, weight, gamma, n_iters=1):
    """Pure float64 Safe LOO-Soft-EM core (fixed-point when n_iters >= 2)."""
    s0 = np.asarray(s0, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    qn = np.asarray(qn, dtype=np.float64)
    base_dot = Q @ C.T
    s_cur = s0
    for _ in range(int(n_iters)):
        z = s_cur / float(tau)
        z -= z.max(axis=1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(axis=1, keepdims=True)
        P_eff = np.where(P >= float(conf_thr), P, 0.0) * (float(weight) * qn[:, None])
        num_tot = float(nc) * C + P_eff.T @ Q
        dot_tot = Q @ num_tot.T
        dot_loo = dot_tot - P_eff
        n2_tot = (num_tot ** 2).sum(axis=1)[None, :]
        n2_loo = np.maximum(n2_tot - 2.0 * P_eff * dot_tot + P_eff ** 2, 1e-9)
        d_em = dot_loo / np.sqrt(n2_loo) - base_dot
        s_cur = s0 + float(gamma) * d_em
    return s_cur.astype(np.float32)


def apply_loo_soft_em_safe_batch(S, graphs, tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5, n_iters=1):
    n_pools = len(graphs)
    Sp = S.reshape(n_pools, -1, S.shape[1])
    out = np.empty_like(Sp, dtype=np.float32)
    for pi, g in enumerate(graphs):
        nc = g.get("nc", 10.0)
        out[pi] = _em_core_single(Sp[pi], g["C_cent"], g["Q_cent"], g["q_sizes"], nc, tau, conf_thr, weight, gamma, n_iters)
    return out.reshape(S.shape).astype(np.float32)


def apply_loo_soft_em_weighted_single_pool(
    S, E_list, weights, cidx, q_list, tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5, n_iters=1
):
    """Single-pool Safe LOO-Soft-EM with exact bit-parity vs batch version."""
    nc = float(cidx.shape[1])
    used = np.unique(np.concatenate([cidx.ravel(), np.concatenate(q_list)]))
    g2loc = np.searchsorted(used, cidx)
    q_loc = [np.searchsorted(used, g) for g in q_list]
    cat_parts = [float(w) * l2norm(E[used].astype(np.float32)) for E, w in zip(E_list, weights)]
    E_cat = l2norm(np.concatenate(cat_parts, axis=1))
    C_cent = l2norm(E_cat[g2loc].mean(1))
    Q_cent = l2norm(np.stack([E_cat[g].mean(0) for g in q_loc]))
    qn = np.array([len(g) for g in q_list], dtype=np.float32)
    return _em_core_single(S, C_cent, Q_cent, qn, nc, tau, conf_thr, weight, gamma, n_iters)


def load_val_embeddings(embs_z, g4_ve, ts_e):
    """Build aligned [N_val_games, D] embeddings for stylo, G4, and TacticalSeqNet."""
    vg = embs_z["val_games"].astype(np.int64)
    # G4 (30,163 -> 41,347 aligned)
    g4_map = np.full(int(max(vg.max(), g4_ve["games"].max())) + 1, -1, np.int32)
    g4_map[g4_ve["games"]] = np.arange(len(g4_ve["games"]), dtype=np.int32)
    idx_in_g4 = g4_map[vg]
    E_g4_val = np.zeros((len(vg), 768), np.float32)
    ok = idx_in_g4 >= 0
    E_g4_val[ok] = np.concatenate(
        [
            g4_ve["emb_s0"][idx_in_g4[ok]].astype(np.float32),
            g4_ve["emb_s1"][idx_in_g4[ok]].astype(np.float32),
            g4_ve["emb_s2"][idx_in_g4[ok]].astype(np.float32),
        ],
        axis=1,
    )
    E_g4_val = l2norm(E_g4_val)

    # TacticalSeqNet (already 41,347 aligned to val_games)
    E_ts_s0 = l2norm(ts_e["E_val_conv_tf_d192_s0"].astype(np.float32))
    E_ts_s1 = l2norm(ts_e["E_val_ecapa_tf_d192_s1"].astype(np.float32))
    E_ts_s2 = l2norm(ts_e["E_val_conv_tf_inv_d192_s2"].astype(np.float32))
    E_ts_ens = l2norm(np.concatenate([E_ts_s0, E_ts_s1, E_ts_s2], axis=1))

    return dict(
        E_st_full=embs_z["E_full_val"].astype(np.float32),
        E_st_inv=embs_z["E_inv_val"].astype(np.float32),
        E_g4=E_g4_val,
        E_ts_s0=E_ts_s0,
        E_ts_s1=E_ts_s1,
        E_ts_s2=E_ts_s2,
        E_ts_ens=E_ts_ens,
    )


def get_em_spec(graph_key, val_embs):
    """Return (extra_embs, extra_weights) for a named EM graph."""
    st = [val_embs["E_st_full"], val_embs["E_st_inv"]]
    if graph_key == "v8":
        return st, [1.0, 1.0]
    elif graph_key == "v10":
        return st + [val_embs["E_g4"]], [1.0, 1.0, 1.0]
    elif graph_key == "v10_ts05":
        return st + [val_embs["E_g4"], val_embs["E_ts_ens"]], [1.0, 1.0, 1.0, 0.5]
    elif graph_key == "v10_ts10":
        return st + [val_embs["E_g4"], val_embs["E_ts_ens"]], [1.0, 1.0, 1.0, 1.0]
    elif graph_key == "v10_ts3_05":
        return st + [val_embs["E_g4"], val_embs["E_ts_s0"], val_embs["E_ts_s1"], val_embs["E_ts_s2"]], [
            1.0, 1.0, 1.0, 0.5, 0.5, 0.5
        ]
    elif graph_key == "v10_g4_15":
        return st + [val_embs["E_g4"]], [1.0, 1.0, 1.5]
    else:
        raise ValueError(f"Unknown graph_key: {graph_key}")


def build_feature_matrix_val(split_name, splits, t2, S_raw, skeys_v8, g4_vs, ts_s, g4_keys, ts_keys):
    """Build Stage-1 feature tensor [N, nC, D] for s31 or s32."""
    sp = splits[split_name]
    parts = [
        sp.F["D"], sp.F["A"],
        t2[f"{split_name}_A_bal_l2"].astype(np.float32),
        t2[f"{split_name}_A_both"].astype(np.float32),
        t2[f"{split_name}_A_pplda_bal"].astype(np.float32),
        zrow(sp.F["plda_f2"]),
        t2[f"{split_name}_M_cent"].astype(np.float32),
        t2[f"{split_name}_M_pplda_bal"].astype(np.float32),
        t2[f"{split_name}_seq_bal_l2"].astype(np.float32),
        t2[f"{split_name}_seq_both"].astype(np.float32),
        t2[f"{split_name}_seq_pplda_bal"].astype(np.float32),
        sp.seq5,
    ]
    parts += [S_raw[split_name][sk].astype(np.float32) for sk in skeys_v8]
    parts += [g4_vs[f"{split_name}_{gk}"].astype(np.float32) for gk in g4_keys]
    parts += [ts_s[f"{split_name}_{tk}"].astype(np.float32) for tk in ts_keys]
    return np.stack(parts, axis=-1).astype(np.float32)


def rich_metrics(rk, t1, refs, split, meta, mult_mask):
    """Compute overall, top1, all slices, and strictly paired cluster-SE/z vs all references."""
    m1 = split.sizes == 1
    sc_ans = meta["same_col"][np.arange(split.N), split.ans]
    thr_hi = 0.6 if float(sc_ans.max()) <= 1.01 else 6.0
    thr_lo = 0.4 if float(sc_ans.max()) <= 1.01 else 4.0
    hi = m1 & (sc_ans >= thr_hi)
    lo = m1 & (sc_ans <= thr_lo)
    no_hd = ~meta["q_has_hd"]
    m_sing, m_rep = mult_mask

    out = dict(
        all=float(rk.mean()),
        top1=float(t1.mean()),
        nohd=float(rk[no_hd].mean()),
        n1=float(rk[split.sizes == 1].mean()),
        n2=float(rk[split.sizes == 2].mean()),
        n3=float(rk[split.sizes == 3].mean()),
        n5=float(rk[split.sizes == 5].mean()),
        n1_lo=float(rk[lo].mean()),
        n1_hi=float(rk[hi].mean()),
        n1_cliff=float(rk[lo].mean() - rk[hi].mean()),
        sing=float(rk[m_sing].mean()),
        rep=float(rk[m_rep].mean()),
        paired={},
    )
    for rname, rvec in refs.items():
        ps = paired_summary(rk, rvec, split.sizes, split.ans_player)
        out["paired"][rname] = dict(
            d=float(ps["d"]),
            cse=float(ps["cse"]),
            cz=float(ps["cz"]),
            dn1=float(ps["dn1"]),
            dn2=float(ps["dn2"]),
            dn3=float(ps["dn3"]),
            dn5=float(ps["dn5"]),
            d_nohd=float((rk[no_hd] - rvec[no_hd]).mean()),
            d_n1_lo=float((rk[lo] - rvec[lo]).mean()),
            d_n1_hi=float((rk[hi] - rvec[hi]).mean()),
            d_sing=float((rk[m_sing] - rvec[m_sing]).mean()),
            d_rep=float((rk[m_rep] - rvec[m_rep]).mean()),
        )
    return out


def compute_mult_masks(splits):
    mult_masks = {}
    for k, sp in splits.items():
        mult = np.zeros(sp.N, np.int32)
        nq = sp.N // 8
        for pi in range(8):
            sl = slice(pi * nq, (pi + 1) * nq)
            vc = np.bincount(sp.ans[sl], minlength=sp.n_cand)
            mult[sl] = vc[sp.ans[sl]]
        mult_masks[k] = (mult == 1, mult >= 2)
    return mult_masks
