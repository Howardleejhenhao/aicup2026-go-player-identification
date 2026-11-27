#!/usr/bin/env python3
"""Vectorized, scale-invariant Top-30 multi-pillar feature builder for exp-v11-plus-rerank.

Anchored on the upgraded `R1_6P_plus_StyloV2` Stage-1/Stage-2 backbone (Top-30 shortlist,
R@30 > 0.982). All features are strictly Top-30 local and scale-invariant (zero pool-size
or label leakage), organized into explicit ablation groups:
  - anchor       : R1_6P_plus_StyloV2 Stage-1 & Stage-2 shortlist geometry
  - pillars      : Original 5 v11_s1 pillars (v8 sub-pillars, G4, TacticalSeqNet, G2-A 4fam)
  - g3           : G3 Tier-2 (v10hub & v8hub dual-pass + 5-seed uncertainty) & G3 Tier-1
  - agree        : Original 5-pillar consensus + Stage-1 vs G3 agreement
  - context      : Observable query/candidate size, color, length, hd, intra-consistency & base interactions
  - joint_bc     : NEW 11 Method B/C joint cross-color & Woodbury covariance features + sub-composites/contrasts
  - stylo_v2     : NEW 7 Go Behavioral DNA V2_* features + solo CL & orthogonality contrasts
  - new_agree_ix : NEW 7-pillar consensus, cross-pillar V2/BC agreement, R1+V2 vs v11_s1 shift, & physics interactions
  - seq3         : Optional SeqNet3 local features (explicitly ablated ON vs OFF on s31)
"""
from __future__ import annotations

import numpy as np

from common_v11p import COL_BC, COL_V2, G3_T2_SKIP_ALPHA, zK

K_TOP = 30


def _z30(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float32)
    return ((A - A.mean(axis=1, keepdims=True)) / (A.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def _rank30(A: np.ndarray) -> np.ndarray:
    order = np.argsort(-A, axis=1, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float32)
    rows = np.arange(A.shape[0])[:, None]
    ranks[rows, order] = np.arange(A.shape[1], dtype=np.float32)[None, :] / float(A.shape[1] - 1)
    return ranks


def _softmax_rows(A: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = np.asarray(A, dtype=np.float64) / float(temp)
    x = x - x.max(axis=1, keepdims=True)
    ex = np.exp(x)
    return (ex / (ex.sum(axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def _entropy_rows(P: np.ndarray) -> np.ndarray:
    P64 = np.clip(np.asarray(P, dtype=np.float64), 1e-12, 1.0)
    return (-(P64 * np.log(P64)).sum(axis=1)).astype(np.float32)


def _sorted_topK(S: np.ndarray, K: int = K_TOP) -> np.ndarray:
    N = S.shape[0]
    part = np.argpartition(-S, K, axis=1)[:, :K]
    rows = np.arange(N)[:, None]
    vals = S[rows, part]
    ord_k = np.argsort(-vals, axis=1, kind="mergesort")
    return part[rows, ord_k].astype(np.int32)


def _map_shortlist_values(
    target_top: np.ndarray,
    src_top: np.ndarray,
    src_vals: dict[str, np.ndarray],
    defaults: dict[str, float | np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    N, Kt = target_top.shape
    match = target_top[:, :, None] == src_top[:, None, :]
    present = match.any(axis=2)
    idx = match.argmax(axis=2)
    rows = np.arange(N)[:, None]
    out = {}
    for k, arr in src_vals.items():
        dval = defaults[k]
        if isinstance(dval, np.ndarray):
            res = np.broadcast_to(dval, (N, Kt)).astype(np.float32).copy()
        else:
            res = np.full((N, Kt), float(dval), dtype=np.float32)
        gathered = arr[rows, idx].astype(np.float32)
        res[present] = gathered[present]
        out[k] = res
    return present.astype(np.float32), out


def build_top30_features_v11p(
    X_v8: np.ndarray,
    g4: dict[str, np.ndarray],
    ts: dict[str, np.ndarray],
    g2a: dict[str, np.ndarray],
    seq3: dict[str, np.ndarray],
    joint_bc: dict[str, np.ndarray],
    stylo_v2: dict[str, np.ndarray],
    g3_t2: dict[str, np.ndarray],
    g3_t1: dict[str, np.ndarray],
    meta: dict[str, np.ndarray],
    S_s1: np.ndarray,
    S_s2: np.ndarray,
    S_v11_s1: np.ndarray,
    S_v11_s2: np.ndarray,
    w_v11: np.ndarray,
    w_r1v2: np.ndarray,
    K: int = K_TOP,
) -> dict:
    """Build deterministic Top-30 upgraded multi-pillar feature tensor X [N, K, F]."""
    N = S_s1.shape[0]
    rows = np.arange(N)[:, None]
    topK = _sorted_topK(S_s1, K=K)

    feats: list[np.ndarray] = []
    names: list[str] = []
    groups: list[str] = []

    def add(name: str, arr: np.ndarray, grp: str):
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            a = np.broadcast_to(a[:, None], (N, K)).copy()
        assert a.shape == (N, K), f"Feature {name} bad shape {a.shape}"
        assert np.isfinite(a).all(), f"Feature {name} has non-finite values!"
        feats.append(a)
        names.append(name)
        groups.append(grp)

    def gK(M: np.ndarray) -> np.ndarray:
        return M[rows, topK].astype(np.float32)

    # -------------------------------------------------------------------------
    # 1. Anchor Geometry (R1_6P_plus_StyloV2 Stage-1 & Stage-2)
    # -------------------------------------------------------------------------
    s1_k = gK(S_s1)
    s2_k = gK(S_s2)

    s1_z = _z30(s1_k)
    s1_rk = _rank30(s1_k)
    s1_top1 = s1_k[:, 0:1]
    s1_top2 = s1_k[:, 1:2]
    s1_top5 = s1_k[:, 4:5]
    s1_med = np.median(s1_k, axis=1, keepdims=True).astype(np.float32)
    s1_p05 = _softmax_rows(s1_k, temp=0.5)
    s1_p10 = _softmax_rows(s1_k, temp=1.0)
    s1_ent05 = _entropy_rows(s1_p05)
    s1_ent10 = _entropy_rows(s1_p10)
    s1_m12 = (s1_top1[:, 0] - s1_top2[:, 0]).astype(np.float32)
    s1_m15 = (s1_top1[:, 0] - s1_top5[:, 0]).astype(np.float32)

    add("s1_z30", s1_z, "anchor")
    add("s1_gap_top1", s1_k - s1_top1, "anchor")
    add("s1_gap_top2", s1_k - s1_top2, "anchor")
    add("s1_gap_med30", s1_k - s1_med, "anchor")
    add("s1_rank30", s1_rk, "anchor")
    add("s1_p30_t05", s1_p05, "anchor")
    add("s1_p30_t10", s1_p10, "anchor")
    add("s1_row_margin12", s1_m12, "anchor")
    add("s1_row_margin15", s1_m15, "anchor")
    add("s1_row_ent05", s1_ent05, "anchor")
    add("s1_row_ent10", s1_ent10, "anchor")
    add("s1_row_std30", s1_k.std(axis=1), "anchor")

    s2_z = _z30(s2_k)
    s2_rk = _rank30(s2_k)
    s2_sorted = np.sort(s2_k, axis=1)[:, ::-1]
    s2_top1 = s2_sorted[:, 0:1]
    s2_top2 = s2_sorted[:, 1:2]
    s2_med = np.median(s2_k, axis=1, keepdims=True).astype(np.float32)
    s2_p05 = _softmax_rows(s2_k, temp=0.5)
    s2_ent05 = _entropy_rows(s2_p05)
    s2_m12 = (s2_top1[:, 0] - s2_top2[:, 0]).astype(np.float32)

    add("s2_z30", s2_z, "anchor")
    add("s2_gap_top1", s2_k - s2_top1, "anchor")
    add("s2_gap_top2", s2_k - s2_top2, "anchor")
    add("s2_gap_med30", s2_k - s2_med, "anchor")
    add("s2_rank30", s2_rk, "anchor")
    add("s2_p30_t05", s2_p05, "anchor")
    add("s2_row_margin12", s2_m12, "anchor")
    add("s2_row_ent05", s2_ent05, "anchor")
    add("s2_minus_s1_raw", s2_k - s1_k, "anchor")
    add("s2_minus_s1_z30", s2_z - s1_z, "anchor")
    add("s2_rank_shift", s1_rk - s2_rk, "anchor")

    # -------------------------------------------------------------------------
    # 2. Original 5 Stage-1 Pillars + Sub-Heads
    # -------------------------------------------------------------------------
    w = np.asarray(w_v11, dtype=np.float32)
    wr = np.asarray(w_r1v2, dtype=np.float32)
    X_v8_k = X_v8[rows, topK].astype(np.float32)

    p_v8_D = X_v8_k[:, :, 0]
    p_v8_A = np.einsum("ijk,k->ij", X_v8_k[:, :, 1:5], w[1:5])
    p_v8_plda = X_v8_k[:, :, 5]
    p_v8_mlp = np.einsum("ijk,k->ij", X_v8_k[:, :, 6:8], w[6:8])
    p_v8_seq = np.einsum("ijk,k->ij", X_v8_k[:, :, 8:12], w[8:12])
    p_v8_stylo = np.einsum("ijk,k->ij", X_v8_k[:, :, 12:18], w[12:18])
    p_v8_neural = np.einsum("ijk,k->ij", X_v8_k[:, :, 0:12], w[0:12])
    p_v8_all = np.einsum("ijk,k->ij", X_v8_k, w[0:18])

    p_g4_mix = gK(g4["mix_cb"])
    p_g4_plda = gK(g4["plda"])
    p_g4_g2g = gK(g4["mlp3_g2g"])
    p_g4_cbcent = gK(g4["mlp3_cbcent"])

    ts_cols = np.stack([
        gK(ts["conv_tf_d192_s0_pool_plda_bal"]),
        gK(ts["ecapa_tf_d192_s1_pool_plda_bal"]),
        gK(ts["conv_tf_inv_d192_s2_pool_plda_bal"]),
        gK(ts["pool_plda_bal"]),
    ], axis=-1)
    p_ts_all = np.einsum("ijk,k->ij", ts_cols, w[19:23])
    p_ts_ecapa = ts_cols[:, :, 1]
    p_ts_inv = ts_cols[:, :, 2]
    p_ts_s0 = ts_cols[:, :, 0]
    p_ts_g2g = gK(ts["g2g"])
    p_ts_bal = gK(ts["bal_l2"])

    g2a_cols = np.stack([
        gK(g2a["full5_bal_blend"]),
        gK(g2a["mp3_bal_blend"]),
        gK(g2a["inv3_bal_blend"]),
        gK(g2a["lda3_bal_blend"]),
    ], axis=-1)
    p_g2a_all = np.einsum("ijk,k->ij", g2a_cols, w[23:27])
    p_g2a_full5 = g2a_cols[:, :, 0]
    p_g2a_mp3 = g2a_cols[:, :, 1]
    p_g2a_inv3 = g2a_cols[:, :, 2]
    p_g2a_lda3 = g2a_cols[:, :, 3]
    p_g2a_g2g = gK(g2a["ens_all4_g2g"])
    p_g2a_cent = gK(g2a["ens_all4_cent"])
    p_g2a_plda = gK(g2a["ens_all4_pool_plda"])

    pillar_specs = [
        ("v8_D", p_v8_D),
        ("v8_A", p_v8_A),
        ("v8_plda", p_v8_plda),
        ("v8_mlp", p_v8_mlp),
        ("v8_seq", p_v8_seq),
        ("v8_stylo", p_v8_stylo),
        ("v8_neural", p_v8_neural),
        ("v8_all", p_v8_all),
        ("g4_mix", p_g4_mix),
        ("g4_plda", p_g4_plda),
        ("g4_g2g", p_g4_g2g),
        ("g4_cbcent", p_g4_cbcent),
        ("ts_all", p_ts_all),
        ("ts_ecapa", p_ts_ecapa),
        ("ts_inv", p_ts_inv),
        ("ts_g2g", p_ts_g2g),
        ("ts_bal", p_ts_bal),
        ("g2a_all", p_g2a_all),
        ("g2a_full5", p_g2a_full5),
        ("g2a_mp3", p_g2a_mp3),
        ("g2a_inv3", p_g2a_inv3),
        ("g2a_lda3", p_g2a_lda3),
        ("g2a_g2g", p_g2a_g2g),
        ("g2a_plda", p_g2a_plda),
    ]
    z_map: dict[str, np.ndarray] = {}
    r_map: dict[str, np.ndarray] = {}
    for pname, arr in pillar_specs:
        za = _z30(arr)
        ra = _rank30(arr)
        ga = za - za.max(axis=1, keepdims=True)
        z_map[pname] = za
        r_map[pname] = ra
        add(f"p_{pname}_z30", za, "pillars")
        add(f"p_{pname}_gap1", ga, "pillars")
        if pname in ("v8_neural", "v8_stylo", "g4_mix", "ts_all", "g2a_all", "g2a_mp3", "g2a_full5", "v8_seq", "v8_mlp"):
            add(f"p_{pname}_rk30", ra, "pillars")

    add("cnt_v8A_raw_vs_bal", _z30(X_v8_k[:, :, 1]) - _z30(X_v8_k[:, :, 2]), "pillars")
    add("cnt_v8seq_raw_vs_bal", _z30(X_v8_k[:, :, 11]) - _z30(X_v8_k[:, :, 8]), "pillars")
    add("cnt_g4_g2g_vs_cent", z_map["g4_g2g"] - z_map["g4_cbcent"], "pillars")
    add("cnt_ts_inv_vs_s0", z_map["ts_inv"] - _z30(p_ts_s0), "pillars")
    add("cnt_ts_g2g_vs_bal", z_map["ts_g2g"] - z_map["ts_bal"], "pillars")
    add("cnt_g2a_inv_vs_full", z_map["g2a_inv3"] - z_map["g2a_full5"], "pillars")
    add("cnt_g2a_g2g_vs_cent", z_map["g2a_g2g"] - _z30(p_g2a_cent), "pillars")

    # -------------------------------------------------------------------------
    # 3. G3 Tier-2 (dual-pass + 5-seed uncertainty) & G3 Tier-1
    # -------------------------------------------------------------------------
    def build_g3_t2_pass(prefix: str, top_g3: np.ndarray, L_g3: np.ndarray, L_seeds: np.ndarray, Sref_g3: np.ndarray):
        gz = zK(L_g3)
        rz = zK(Sref_g3)
        resid = (gz - 0.40 * rz).astype(np.float32)
        nn_delta = zK(L_g3 - G3_T2_SKIP_ALPHA * Sref_g3)
        rk = _rank30(L_g3)
        seed_zs = np.stack([zK(L_seeds[si]) for si in range(L_seeds.shape[0])], axis=0)
        seed_std = seed_zs.std(axis=0).astype(np.float32)
        seed_min = seed_zs.min(axis=0).astype(np.float32)
        seed_gap1 = gz - gz.max(axis=1, keepdims=True)
        med_std = np.median(seed_std, axis=1, keepdims=True).astype(np.float32)

        in_flag, mapped = _map_shortlist_values(
            topK,
            top_g3,
            dict(z=gz, resid=resid, nn_delta=nn_delta, rk=rk, seed_std=seed_std, seed_min=seed_min, gap1=seed_gap1),
            dict(z=-1.5, resid=0.0, nn_delta=0.0, rk=1.0, seed_std=med_std, seed_min=-1.8, gap1=-3.5),
        )
        add(f"{prefix}_in", in_flag, "g3")
        add(f"{prefix}_z", mapped["z"], "g3")
        add(f"{prefix}_resid", mapped["resid"], "g3")
        add(f"{prefix}_nn_delta", mapped["nn_delta"], "g3")
        add(f"{prefix}_rk", mapped["rk"], "g3")
        add(f"{prefix}_gap1", mapped["gap1"], "g3")
        add(f"{prefix}_seed_std", mapped["seed_std"], "g3")
        add(f"{prefix}_seed_min", mapped["seed_min"], "g3")
        return in_flag, mapped

    g3_v10_in, g3_v10 = build_g3_t2_pass(
        "g3t2_v10", g3_t2["v10_top"], g3_t2["v10_L"], g3_t2["v10_L_seeds"], g3_t2["v10_Sref"]
    )
    g3_v8_in, g3_v8 = build_g3_t2_pass(
        "g3t2_v8", g3_t2["v8_top"], g3_t2["v8_L"], g3_t2["v8_L_seeds"], g3_t2["v8_Sref"]
    )
    add("g3t2_pass_resid_diff", g3_v10["resid"] - g3_v8["resid"], "g3")
    add("g3t2_pass_z_mean", 0.5 * (g3_v10["z"] + g3_v8["z"]), "g3")
    add("g3t2_both_in", g3_v10_in * g3_v8_in, "g3")

    t1_z = zK(g3_t1["v8_L"])
    t1_rz = zK(g3_t1["v8_Sref"])
    t1_resid = (t1_z - 0.75 * t1_rz).astype(np.float32)
    t1_rk = _rank30(g3_t1["v8_L"])
    g3_t1_in, g3_t1_m = _map_shortlist_values(
        topK,
        g3_t1["v8_top"],
        dict(z=t1_z, resid=t1_resid, rk=t1_rk),
        dict(z=-1.5, resid=0.0, rk=1.0),
    )
    add("g3t1_v8_in", g3_t1_in, "g3")
    add("g3t1_v8_z", g3_t1_m["z"], "g3")
    add("g3t1_v8_resid", g3_t1_m["resid"], "g3")
    add("g3t1_v8_rk", g3_t1_m["rk"], "g3")

    # -------------------------------------------------------------------------
    # 4. Original 5-Pillar Consensus & Agreement
    # -------------------------------------------------------------------------
    pil5_names = ["v8_neural", "v8_stylo", "g4_mix", "ts_all", "g2a_all"]
    pil5_z = np.stack([z_map[p] for p in pil5_names], axis=-1)
    pil5_r = np.stack([r_map[p] for p in pil5_names], axis=-1)
    pil5_z_sorted = np.sort(pil5_z, axis=-1)
    pil5_r_sorted = np.sort(pil5_r, axis=-1)

    pw5 = np.array([0.30, 0.18, 0.08, 0.12, 0.32], dtype=np.float32)
    pil5_wmean = np.tensordot(pil5_z, pw5, axes=([-1], [0]))
    pil5_wvar = np.tensordot((pil5_z - pil5_wmean[:, :, None]) ** 2, pw5, axes=([-1], [0]))

    add("pil5_z_mean", pil5_z.mean(axis=-1), "agree")
    add("pil5_z_std", pil5_z.std(axis=-1), "agree")
    add("pil5_z_min", pil5_z_sorted[:, :, 0], "agree")
    add("pil5_z_max", pil5_z_sorted[:, :, -1], "agree")
    add("pil5_z_med", pil5_z_sorted[:, :, 2], "agree")
    add("pil5_z_iqr", pil5_z_sorted[:, :, 3] - pil5_z_sorted[:, :, 1], "agree")
    add("pil5_z_max_minus_2nd", pil5_z_sorted[:, :, 4] - pil5_z_sorted[:, :, 3], "agree")
    add("pil5_z_med_minus_min", pil5_z_sorted[:, :, 2] - pil5_z_sorted[:, :, 0], "agree")
    add("pil5_w_disagree", np.sqrt(pil5_wvar + 1e-6), "agree")

    add("pil5_rk_mean", pil5_r.mean(axis=-1), "agree")
    add("pil5_rk_std", pil5_r.std(axis=-1), "agree")
    add("pil5_rk_min", pil5_r_sorted[:, :, 0], "agree")
    add("pil5_rk_max", pil5_r_sorted[:, :, -1], "agree")
    add("pil5_rk_iqr", pil5_r_sorted[:, :, 3] - pil5_r_sorted[:, :, 1], "agree")
    add("pil5_cnt_top1", (pil5_r <= (0.5 / 29.0)).mean(axis=-1), "agree")
    add("pil5_cnt_top3", (pil5_r <= (2.5 / 29.0)).mean(axis=-1), "agree")
    add("pil5_cnt_top5", (pil5_r <= (4.5 / 29.0)).mean(axis=-1), "agree")

    add("agree_s1_g3v10_prod", s1_z * g3_v10["z"] * g3_v10_in, "agree")
    add("agree_s1_g3v10_absdiff", np.abs(s1_z - g3_v10["z"]) * g3_v10_in, "agree")
    add("agree_g2a_vs_v8", z_map["g2a_all"] - z_map["v8_all"], "agree")
    add("agree_g2a_vs_stylo", z_map["g2a_all"] - z_map["v8_stylo"], "agree")
    add("agree_ts_vs_v8seq", z_map["ts_all"] - z_map["v8_seq"], "agree")

    # -------------------------------------------------------------------------
    # 5. Observable Context + Base Domain Interactions
    # -------------------------------------------------------------------------
    q_size = meta["q_size"].astype(np.float32)
    inv_q_size = (1.0 / np.maximum(q_size, 1.0)).astype(np.float32)
    q_bfrac = meta["q_bfrac"].astype(np.float32)
    c_bfrac = gK(meta["c_bfrac"])
    same_col = gK(meta["same_col"])
    abs_col_diff = np.abs(q_bfrac[:, None] - c_bfrac)

    q_len = meta["q_len"].astype(np.float32)
    c_len = gK(meta["c_len"])
    abs_len_diff = np.abs(q_len[:, None] - c_len)
    signed_len_diff = q_len[:, None] - c_len

    q_hd_frac = meta["q_hd_frac"].astype(np.float32)
    c_hd_frac = gK(meta["c_hd_frac"])
    same_hd = gK(meta["same_hd"])
    abs_hd_diff = np.abs(q_hd_frac[:, None] - c_hd_frac)

    q_intra = meta["q_intra"].astype(np.float32)
    c_intra = gK(meta["c_intra"])

    add("ctx_q_size", q_size, "context")
    add("ctx_inv_q_size", inv_q_size, "context")
    add("ctx_same_col", same_col, "context")
    add("ctx_abs_col_diff", abs_col_diff, "context")
    add("ctx_q_len", q_len, "context")
    add("ctx_c_len", c_len, "context")
    add("ctx_abs_len_diff", abs_len_diff, "context")
    add("ctx_signed_len_diff", signed_len_diff, "context")
    add("ctx_q_hd_frac", q_hd_frac, "context")
    add("ctx_c_hd_frac", c_hd_frac, "context")
    add("ctx_same_hd", same_hd, "context")
    add("ctx_abs_hd_diff", abs_hd_diff, "context")
    add("ctx_q_intra", q_intra, "context")
    add("ctx_c_intra", c_intra, "context")

    add("ix_s1gap1_invq", (s1_k - s1_top1) * inv_q_size[:, None], "context")
    add("ix_g3resid_invq", g3_v10["resid"] * inv_q_size[:, None], "context")
    add("ix_g3resid_prec", g3_v10["resid"] / (g3_v10["seed_std"] + 0.15), "context")
    add("ix_g3resid_ent", g3_v10["resid"] * s1_ent05[:, None], "context")
    add("ix_samecol_g2acnt", same_col * (z_map["g2a_full5"] - z_map["g2a_inv3"]), "context")
    add("ix_samecol_v8cnt", same_col * (_z30(X_v8_k[:, :, 1]) - _z30(X_v8_k[:, :, 2])), "context")

    # -------------------------------------------------------------------------
    # 6. NEW GROUP: exp-joint-emb-metric 11 Method B/C Joint Space Features
    # -------------------------------------------------------------------------
    jbc_mats = [gK(joint_bc[c]) for c in COL_BC]
    jbc_stack = np.stack(jbc_mats, axis=-1)  # [N, K, 11]
    jbc_z: dict[str, np.ndarray] = {}
    jbc_r: dict[str, np.ndarray] = {}
    rk_bc_keys = {
        "B_cc_jplda", "B_coral_jplda", "B_nap_jplda", "B_proc_nap_jplda",
        "B_subcol_wcos", "C_s_topk", "C_s_het_iso", "C_s_het_wb",
    }
    for c, arr in zip(COL_BC, jbc_mats):
        za = _z30(arr)
        ra = _rank30(arr)
        ga = za - za.max(axis=1, keepdims=True)
        jbc_z[c] = za
        jbc_r[c] = ra
        add(f"jbc_{c}_z30", za, "joint_bc")
        add(f"jbc_{c}_gap1", ga, "joint_bc")
        if c in rk_bc_keys:
            add(f"jbc_{c}_rk30", ra, "joint_bc")

    # Frozen weighted Joint-BC composites (from R1_6P_plus_StyloV2 weights wr[27:38])
    p_jbc_all = np.einsum("ijk,k->ij", jbc_stack, wr[27:38])
    p_jbc_B = np.einsum("ijk,k->ij", jbc_stack[:, :, :6], wr[27:33])
    p_jbc_C = np.einsum("ijk,k->ij", jbc_stack[:, :, 6:11], wr[33:38])
    z_jbc_all = _z30(p_jbc_all)
    r_jbc_all = _rank30(p_jbc_all)
    z_jbc_B = _z30(p_jbc_B)
    z_jbc_C = _z30(p_jbc_C)
    z_jbc_solo = _z30(gK(joint_bc["joint_solo_cl"]))

    add("jbc_all_z30", z_jbc_all, "joint_bc")
    add("jbc_all_gap1", z_jbc_all - z_jbc_all.max(axis=1, keepdims=True), "joint_bc")
    add("jbc_all_rk30", r_jbc_all, "joint_bc")
    add("jbc_B_z30", z_jbc_B, "joint_bc")
    add("jbc_C_z30", z_jbc_C, "joint_bc")
    add("jbc_B_vs_C_diff", z_jbc_B - z_jbc_C, "joint_bc")
    add("jbc_hetwb_vs_cc", jbc_z["C_s_het_wb"] - jbc_z["B_cc_jplda"], "joint_bc")
    add("jbc_hetiso_vs_cc", jbc_z["C_s_het_iso"] - jbc_z["B_cc_jplda"], "joint_bc")
    add("jbc_procnap_vs_cc", jbc_z["B_proc_nap_jplda"] - jbc_z["B_cc_jplda"], "joint_bc")
    add("jbc_coral_vs_cc", jbc_z["B_coral_jplda"] - jbc_z["B_cc_jplda"], "joint_bc")
    add("jbc_subcol_vs_cc", jbc_z["B_subcol_wcos"] - jbc_z["B_cc_jplda"], "joint_bc")
    add("jbc_solo_cl_z30", z_jbc_solo, "joint_bc")
    add("jbc_solo_cl_gap1", z_jbc_solo - z_jbc_solo.max(axis=1, keepdims=True), "joint_bc")

    # -------------------------------------------------------------------------
    # 7. NEW GROUP: exp-stylometry-v2 7 Behavioral DNA V2_* Features
    # -------------------------------------------------------------------------
    v2_mats = [gK(stylo_v2[c]) for c in COL_V2]
    v2_z: dict[str, np.ndarray] = {}
    v2_r: dict[str, np.ndarray] = {}
    rk_v2_keys = {
        "V2_ext_rad3", "V2_micro_disp", "V2_dense_diff",
        "V2_dna_comb", "V2_open_fuseki", "V2_dna_noopen",
    }
    for c, arr in zip(COL_V2, v2_mats):
        za = _z30(arr)
        ra = _rank30(arr)
        ga = za - za.max(axis=1, keepdims=True)
        v2_z[c] = za
        v2_r[c] = ra
        add(f"v2_{c}_z30", za, "stylo_v2")
        add(f"v2_{c}_gap1", ga, "stylo_v2")
        if c in rk_v2_keys:
            add(f"v2_{c}_rk30", ra, "stylo_v2")

    p_v2_solo = gK(stylo_v2["stylo_v2_solo_cl"])
    z_v2_solo = _z30(p_v2_solo)
    r_v2_solo = _rank30(p_v2_solo)
    add("v2_solo_cl_z30", z_v2_solo, "stylo_v2")
    add("v2_solo_cl_gap1", z_v2_solo - z_v2_solo.max(axis=1, keepdims=True), "stylo_v2")
    add("v2_solo_cl_rk30", r_v2_solo, "stylo_v2")
    add("v2_noopen_vs_open", v2_z["V2_dna_noopen"] - v2_z["V2_open_fuseki"], "stylo_v2")
    add("v2_micro_rad3_mean", 0.5 * (v2_z["V2_ext_rad3"] + v2_z["V2_micro_disp"]), "stylo_v2")
    add("v2_comb_vs_v8stylo", v2_z["V2_dna_comb"] - z_map["v8_stylo"], "stylo_v2")
    add("v2_rad3_vs_v8stylo", v2_z["V2_ext_rad3"] - z_map["v8_stylo"], "stylo_v2")

    # -------------------------------------------------------------------------
    # 8. NEW GROUP: 7-Pillar Consensus, Cross-Pillar Agreement, Shift & Interactions
    # -------------------------------------------------------------------------
    pil7_z = np.stack([
        z_map["v8_neural"], z_map["v8_stylo"], z_map["g4_mix"],
        z_map["ts_all"], z_map["g2a_all"], z_jbc_all, z_v2_solo,
    ], axis=-1)
    pil7_r = np.stack([
        r_map["v8_neural"], r_map["v8_stylo"], r_map["g4_mix"],
        r_map["ts_all"], r_map["g2a_all"], r_jbc_all, r_v2_solo,
    ], axis=-1)
    pil7_zs = np.sort(pil7_z, axis=-1)
    pil7_rs = np.sort(pil7_r, axis=-1)

    add("pil7_z_mean", pil7_z.mean(axis=-1), "new_agree_ix")
    add("pil7_z_std", pil7_z.std(axis=-1), "new_agree_ix")
    add("pil7_z_min", pil7_zs[:, :, 0], "new_agree_ix")
    add("pil7_z_max", pil7_zs[:, :, -1], "new_agree_ix")
    add("pil7_z_med", pil7_zs[:, :, 3], "new_agree_ix")
    add("pil7_z_iqr", pil7_zs[:, :, 5] - pil7_zs[:, :, 1], "new_agree_ix")
    add("pil7_z_max_minus_2nd", pil7_zs[:, :, 6] - pil7_zs[:, :, 5], "new_agree_ix")
    add("pil7_z_med_minus_min", pil7_zs[:, :, 3] - pil7_zs[:, :, 0], "new_agree_ix")
    add("pil7_rk_mean", pil7_r.mean(axis=-1), "new_agree_ix")
    add("pil7_rk_std", pil7_r.std(axis=-1), "new_agree_ix")
    add("pil7_rk_min", pil7_rs[:, :, 0], "new_agree_ix")
    add("pil7_rk_max", pil7_rs[:, :, -1], "new_agree_ix")
    add("pil7_cnt_top1", (pil7_r <= (0.5 / 29.0)).mean(axis=-1), "new_agree_ix")
    add("pil7_cnt_top3", (pil7_r <= (2.5 / 29.0)).mean(axis=-1), "new_agree_ix")
    add("pil7_cnt_top5", (pil7_r <= (4.5 / 29.0)).mean(axis=-1), "new_agree_ix")

    # Cross-pillar contrasts with new pillars
    add("agree_g2a_vs_stylov2", z_map["g2a_all"] - z_v2_solo, "new_agree_ix")
    add("agree_jointBC_vs_stylov2", z_jbc_all - z_v2_solo, "new_agree_ix")
    add("agree_jointBC_vs_g2a", z_jbc_all - z_map["g2a_all"], "new_agree_ix")
    add("agree_jointBC_vs_v8", z_jbc_all - z_map["v8_all"], "new_agree_ix")
    add("agree_stylov2_vs_g3v10", (z_v2_solo - g3_v10["z"]) * g3_v10_in, "new_agree_ix")
    add("agree_jointBC_vs_g3v10", (z_jbc_all - g3_v10["z"]) * g3_v10_in, "new_agree_ix")
    add("agree_v2rad3_vs_g2a", v2_z["V2_ext_rad3"] - z_map["g2a_all"], "new_agree_ix")

    # Backbone upgrade shift: R1_6P_plus_StyloV2 vs old v11_s1
    s1_v11_k = gK(S_v11_s1)
    s2_v11_k = gK(S_v11_s2)
    s1_v11_z = _z30(s1_v11_k)
    s1_v11_rk = _rank30(s1_v11_k)
    add("s1_v11_z30", s1_v11_z, "new_agree_ix")
    add("s1_new_minus_v11_z30", s1_z - s1_v11_z, "new_agree_ix")
    add("s1_new_minus_v11_rk", s1_v11_rk - s1_rk, "new_agree_ix")
    add("s2_new_minus_v11s2_z30", s2_z - _z30(s2_v11_k), "new_agree_ix")

    # Physics-grounded cross-color & query-size interactions with new pillars
    cross_col = (1.0 - same_col).astype(np.float32)
    add("ix_crosscol_procnap", cross_col * jbc_z["B_proc_nap_jplda"], "new_agree_ix")
    add("ix_crosscol_hetwb", cross_col * jbc_z["C_s_het_wb"], "new_agree_ix")
    add("ix_crosscol_hetiso", cross_col * jbc_z["C_s_het_iso"], "new_agree_ix")
    add("ix_crosscol_procnap_diff", cross_col * (jbc_z["B_proc_nap_jplda"] - jbc_z["B_cc_jplda"]), "new_agree_ix")
    add("ix_crosscol_hetwb_diff", cross_col * (jbc_z["C_s_het_wb"] - jbc_z["B_cc_jplda"]), "new_agree_ix")
    add("ix_crosscol_v2noopen", cross_col * v2_z["V2_dna_noopen"], "new_agree_ix")
    add("ix_samecol_v2open", same_col * v2_z["V2_open_fuseki"], "new_agree_ix")
    add("ix_invq_hetwb", inv_q_size[:, None] * jbc_z["C_s_het_wb"], "new_agree_ix")
    add("ix_invq_hetiso", inv_q_size[:, None] * jbc_z["C_s_het_iso"], "new_agree_ix")
    add("ix_invq_procnap", inv_q_size[:, None] * jbc_z["B_proc_nap_jplda"], "new_agree_ix")
    add("ix_invq_v2rad3", inv_q_size[:, None] * v2_z["V2_ext_rad3"], "new_agree_ix")
    add("ix_invq_v2micro", inv_q_size[:, None] * v2_z["V2_micro_disp"], "new_agree_ix")
    add("ix_invq_v2comb", inv_q_size[:, None] * v2_z["V2_dna_comb"], "new_agree_ix")
    add("ix_invq_s1shift", inv_q_size[:, None] * (s1_z - s1_v11_z), "new_agree_ix")
    add("ix_ent_jbc", s1_ent05[:, None] * z_jbc_all, "new_agree_ix")
    add("ix_ent_v2", s1_ent05[:, None] * z_v2_solo, "new_agree_ix")

    # -------------------------------------------------------------------------
    # 9. Optional Group: SeqNet3 (explicitly ablated ON vs OFF on s31)
    # -------------------------------------------------------------------------
    s3_plda = gK(seq3["pool_plda_bal"])
    s3_mix = gK(seq3["mix_cb"])
    s3_cl = gK(seq3["cl_comp"])
    s3_inv = gK(seq3["colorinv_grl_pool_plda_bal"])
    s3_plda_z = _z30(s3_plda)
    add("seq3_plda_z30", s3_plda_z, "seq3")
    add("seq3_mix_z30", _z30(s3_mix), "seq3")
    add("seq3_cl_z30", _z30(s3_cl), "seq3")
    add("seq3_inv_z30", _z30(s3_inv), "seq3")
    add("seq3_plda_rk30", _rank30(s3_plda), "seq3")
    add("seq3_vs_ts_diff", s3_plda_z - z_map["ts_all"], "seq3")

    X = np.stack(feats, axis=-1).astype(np.float32)
    return dict(
        X=X,
        topK=topK,
        s1_k=s1_k,
        s2_k=s2_k,
        names=names,
        groups=groups,
    )
