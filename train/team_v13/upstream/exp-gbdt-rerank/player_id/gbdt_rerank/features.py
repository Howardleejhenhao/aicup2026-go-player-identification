#!/usr/bin/env python3
"""Vectorized, scale-invariant Top-30 cross-pillar feature builder for exp-gbdt-rerank.

All features are computed per-query (fixed K=30 shortlist) or via scale-invariant
per-pool unsupervised statistics, with explicit group tags for strict ablation:
  - anchor   : v11_s1 Stage-1 & Stage-2 shortlist geometry
  - pillars  : 5 Stage-1 pillars (v8 sub-pillars, G4, TacticalSeqNet, G2-A 4fam) + intra-pillar contrasts
  - g3       : G3 Tier-2 (v10hub & v8hub dual-pass + 5-seed uncertainty) & G3 Tier-1
  - agree    : cross-pillar rank/z consensus, outlier-spike & veto detectors
  - context  : query/candidate size, color, length, hd(bin), intra-consistency & domain interactions
  - col_bg   : multiplicity-safe background column stats (mean/std/q75/q90)
  - col_tail : scale-invariant column top-tail / dual-softmax column margin (explicitly ablated!)
  - seq3     : SeqNet3 non-linear interaction candidate features (explicitly ablated!)
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from common_rerank import G3_T2_SKIP_ALPHA, zK, zrow

K_TOP = 30


def _z30(A: np.ndarray) -> np.ndarray:
    """Row-wise z-score over shortlist K=30."""
    A = np.asarray(A, dtype=np.float32)
    return ((A - A.mean(axis=1, keepdims=True)) / (A.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def _rank30(A: np.ndarray) -> np.ndarray:
    """Normalized descending rank in [0, 1] over K=30 (0.0 = best, 1.0 = worst)."""
    order = np.argsort(-A, axis=1, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float32)
    rows = np.arange(A.shape[0])[:, None]
    ranks[rows, order] = np.arange(A.shape[1], dtype=np.float32)[None, :] / float(A.shape[1] - 1)
    return ranks


def _softmax_rows(A: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = (np.asarray(A, dtype=np.float64) / float(temp))
    x = x - x.max(axis=1, keepdims=True)
    ex = np.exp(x)
    return (ex / (ex.sum(axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def _entropy_rows(P: np.ndarray) -> np.ndarray:
    P64 = np.clip(np.asarray(P, dtype=np.float64), 1e-12, 1.0)
    return (-(P64 * np.log(P64)).sum(axis=1)).astype(np.float32)


def _sorted_topK(S: np.ndarray, K: int = K_TOP) -> np.ndarray:
    """Deterministic descending Top-K indices [N, K]."""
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
    """Vectorized exact lookup of src_top [N, Ks] values onto target_top [N, Kt]."""
    N, Kt = target_top.shape
    match = target_top[:, :, None] == src_top[:, None, :]  # [N, Kt, Ks]
    present = match.any(axis=2)  # [N, Kt]
    idx = match.argmax(axis=2)  # [N, Kt]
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


def _pool_col_stats(S: np.ndarray, topK: np.ndarray, n_pools: int) -> dict[str, np.ndarray]:
    """Compute scale-invariant per-pool column statistics gathered at topK [N, K]."""
    N, nC = S.shape
    K = topK.shape[1]
    nq = N // n_pools
    out = {
        "col_mean": np.empty((N, K), np.float32),
        "col_std": np.empty((N, K), np.float32),
        "col_z": np.empty((N, K), np.float32),
        "col_q75_diff": np.empty((N, K), np.float32),
        "col_q90_diff": np.empty((N, K), np.float32),
        "col_lme40_diff": np.empty((N, K), np.float32),
        "col_lme40_z30": np.empty((N, K), np.float32),
        "col_top2pct_diff": np.empty((N, K), np.float32),
        "col_rank_pct": np.empty((N, K), np.float32),
    }
    rows_p = np.arange(nq)[:, None]
    for pi in range(n_pools):
        sl = slice(pi * nq, (pi + 1) * nq)
        P = S[sl].astype(np.float64)
        tk = topK[sl]
        vals = P[rows_p, tk]

        cm = P.mean(axis=0)
        cs = P.std(axis=0) + 1e-6
        q75 = np.quantile(P, 0.75, axis=0)
        q90 = np.quantile(P, 0.90, axis=0)

        # Scale-invariant log-mean-exp at tau=0.40 (matches v11_s1 Dual-Softmax temp_c=0.40)
        lme40 = 0.40 * (logsumexp(P / 0.40, axis=0) - np.log(float(nq)))
        # Top-2% column mean (scale-invariant fraction)
        k2 = max(1, int(round(0.02 * nq)))
        top2m = np.partition(P, nq - k2, axis=0)[-k2:, :].mean(axis=0)
        # Scale-invariant rank percentile in column: fraction of queries strictly above P[q, c]
        col_ord = np.argsort(-P, axis=0, kind="mergesort")
        col_rk = np.empty_like(P, dtype=np.float32)
        col_rk[col_ord, np.arange(nC)[None, :]] = np.arange(nq, dtype=np.float32)[:, None] / float(max(nq - 1, 1))

        out["col_mean"][sl] = cm[tk].astype(np.float32)
        out["col_std"][sl] = cs[tk].astype(np.float32)
        out["col_z"][sl] = ((vals - cm[tk]) / cs[tk]).astype(np.float32)
        out["col_q75_diff"][sl] = (vals - q75[tk]).astype(np.float32)
        out["col_q90_diff"][sl] = (vals - q90[tk]).astype(np.float32)
        lme_diff = (vals - lme40[tk]).astype(np.float32)
        out["col_lme40_diff"][sl] = lme_diff
        out["col_lme40_z30"][sl] = _z30(lme_diff)
        out["col_top2pct_diff"][sl] = (vals - top2m[tk]).astype(np.float32)
        out["col_rank_pct"][sl] = col_rk[rows_p, tk]
    return out


def build_top30_features(
    X_v8: np.ndarray,
    g4: dict[str, np.ndarray],
    ts: dict[str, np.ndarray],
    g2a: dict[str, np.ndarray],
    seq3: dict[str, np.ndarray],
    g3_t2: dict[str, np.ndarray],
    g3_t1: dict[str, np.ndarray],
    meta: dict[str, np.ndarray],
    S_s1: np.ndarray,
    S_s2: np.ndarray,
    w_v11: np.ndarray,
    n_pools: int,
    K: int = K_TOP,
) -> dict:
    """Build deterministic Top-30 feature tensor X [N, K, F] + names + group map."""
    N, nC = S_s1.shape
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

    # -------------------------------------------------------------------------
    # 1. Anchor Geometry (Stage-1 & Stage-2, 100% K=30 scale-invariant)
    # -------------------------------------------------------------------------
    s1_k = S_s1[rows, topK].astype(np.float32)
    s2_k = S_s2[rows, topK].astype(np.float32)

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
    # 2. Five Stage-1 Pillars + Complementary Sub-Heads (all Top-30 z30 + rank30 + gap)
    # -------------------------------------------------------------------------
    w = np.asarray(w_v11, dtype=np.float32)
    X_v8_k = X_v8[rows, topK].astype(np.float32)  # [N, K, 18]

    def gK(M: np.ndarray) -> np.ndarray:
        return M[rows, topK].astype(np.float32)

    # Sub-pillars from v8 (using frozen v11_s1 weights within each logical group)
    p_v8_D = X_v8_k[:, :, 0]
    p_v8_A = np.einsum("ijk,k->ij", X_v8_k[:, :, 1:5], w[1:5])
    p_v8_plda = X_v8_k[:, :, 5]
    p_v8_mlp = np.einsum("ijk,k->ij", X_v8_k[:, :, 6:8], w[6:8])
    p_v8_seq = np.einsum("ijk,k->ij", X_v8_k[:, :, 8:12], w[8:12])
    p_v8_stylo = np.einsum("ijk,k->ij", X_v8_k[:, :, 12:18], w[12:18])
    p_v8_neural = np.einsum("ijk,k->ij", X_v8_k[:, :, 0:12], w[0:12])
    p_v8_all = np.einsum("ijk,k->ij", X_v8_k, w[0:18])

    # Pillar 2: G4 base35
    p_g4_mix = gK(g4["mix_cb"])
    p_g4_plda = gK(g4["plda"])
    p_g4_g2g = gK(g4["mlp3_g2g"])
    p_g4_cbcent = gK(g4["mlp3_cbcent"])

    # Pillar 3: TacticalSeqNet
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

    # Pillar 4: G2-A Stage 1 (4 families + g2g/plda/cent contrasts)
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

    # Within-pillar color & head contrasts (pure z30 differences)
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
        # Per-seed z-scored std and min (invariant to global logit offset)
        # L_seeds shape [5, N, 30]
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

    # G3 Tier-1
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
    # 4. Cross-Pillar Consensus, Outlier-Spike & Veto Detectors
    # -------------------------------------------------------------------------
    # 5 orthogonal Stage-1 pillars: [v8_neural, v8_stylo, g4_mix, ts_all, g2a_all]
    pil5_names = ["v8_neural", "v8_stylo", "g4_mix", "ts_all", "g2a_all"]
    pil5_z = np.stack([z_map[p] for p in pil5_names], axis=-1)  # [N, K, 5]
    pil5_r = np.stack([r_map[p] for p in pil5_names], axis=-1)  # [N, K, 5]
    pil5_z_sorted = np.sort(pil5_z, axis=-1)
    pil5_r_sorted = np.sort(pil5_r, axis=-1)

    # Approximate pillar weights (sum to 1, normalized from v11_s1 strengths)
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

    # Stage-1 vs G3 agreement / disagreement
    add("agree_s1_g3v10_prod", s1_z * g3_v10["z"] * g3_v10_in, "agree")
    add("agree_s1_g3v10_absdiff", np.abs(s1_z - g3_v10["z"]) * g3_v10_in, "agree")
    add("agree_g2a_vs_v8", z_map["g2a_all"] - z_map["v8_all"], "agree")
    add("agree_g2a_vs_stylo", z_map["g2a_all"] - z_map["v8_stylo"], "agree")
    add("agree_ts_vs_v8seq", z_map["ts_all"] - z_map["v8_seq"], "agree")

    # -------------------------------------------------------------------------
    # 5. Query & Candidate Observable Context + Key Domain Interactions
    # -------------------------------------------------------------------------
    q_size = meta["q_size"].astype(np.float32)  # [N]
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

    # Targeted domain interactions
    add("ix_s1gap1_invq", (s1_k - s1_top1) * inv_q_size[:, None], "context")
    add("ix_g3resid_invq", g3_v10["resid"] * inv_q_size[:, None], "context")
    add("ix_g3resid_prec", g3_v10["resid"] / (g3_v10["seed_std"] + 0.15), "context")
    add("ix_g3resid_ent", g3_v10["resid"] * s1_ent05[:, None], "context")
    add("ix_samecol_g2acnt", same_col * (z_map["g2a_full5"] - z_map["g2a_inv3"]), "context")
    add("ix_samecol_v8cnt", same_col * (_z30(X_v8_k[:, :, 1]) - _z30(X_v8_k[:, :, 2])), "context")

    # -------------------------------------------------------------------------
    # 6. Scale-Invariant Column / Background Hubness Stats (Split into bg vs tail!)
    # -------------------------------------------------------------------------
    cs_s1 = _pool_col_stats(S_s1, topK, n_pools)
    cs_s2 = _pool_col_stats(S_s2, topK, n_pools)

    # 6a. Multiplicity-safe background hubness (col_mean, col_std, col_q75, col_q90)
    add("cbg_s1_col_mean", cs_s1["col_mean"], "col_bg")
    add("cbg_s1_col_std", cs_s1["col_std"], "col_bg")
    add("cbg_s1_col_z", cs_s1["col_z"], "col_bg")
    add("cbg_s1_col_q75_diff", cs_s1["col_q75_diff"], "col_bg")
    add("cbg_s1_col_q90_diff", cs_s1["col_q90_diff"], "col_bg")
    add("cbg_s2_col_z", cs_s2["col_z"], "col_bg")
    add("cbg_s2_col_q90_diff", cs_s2["col_q90_diff"], "col_bg")
    # Row-z30 of col_q90_diff & col_z (pure relative hubness correction within Top-30!)
    add("cbg_s1_colz_z30", _z30(cs_s1["col_z"]), "col_bg")
    add("cbg_s2_colz_z30", _z30(cs_s2["col_z"]), "col_bg")
    add("cbg_s2_q90diff_z30", _z30(cs_s2["col_q90_diff"]), "col_bg")

    # 6b. Top-tail column stats (explicitly ablated because high-multiplicity pools can shift tail!)
    add("ctail_s1_lme40_diff", cs_s1["col_lme40_diff"], "col_tail")
    add("ctail_s1_lme40_z30", cs_s1["col_lme40_z30"], "col_tail")
    add("ctail_s2_lme40_diff", cs_s2["col_lme40_diff"], "col_tail")
    add("ctail_s2_lme40_z30", cs_s2["col_lme40_z30"], "col_tail")
    add("ctail_s2_top2pct_diff", cs_s2["col_top2pct_diff"], "col_tail")
    add("ctail_s2_col_rk_pct", cs_s2["col_rank_pct"], "col_tail")

    # -------------------------------------------------------------------------
    # 7. Optional Pillar: SeqNet3 (explicitly ablated ON vs OFF!)
    # -------------------------------------------------------------------------
    s3_plda = gK(seq3["pool_plda_bal"])
    s3_mix = gK(seq3["mix_cb"])
    s3_cl = gK(seq3["cl_comp"])
    s3_inv = gK(seq3["colorinv_grl_pool_plda_bal"])
    s3_plda_z = _z30(s3_plda)
    s3_mix_z = _z30(s3_mix)
    s3_cl_z = _z30(s3_cl)
    s3_inv_z = _z30(s3_inv)
    add("seq3_plda_z30", s3_plda_z, "seq3")
    add("seq3_mix_z30", s3_mix_z, "seq3")
    add("seq3_cl_z30", s3_cl_z, "seq3")
    add("seq3_inv_z30", s3_inv_z, "seq3")
    add("seq3_plda_rk30", _rank30(s3_plda), "seq3")
    add("seq3_vs_ts_diff", s3_plda_z - z_map["ts_all"], "seq3")

    X = np.stack(feats, axis=-1).astype(np.float32)  # [N, K, F]
    return dict(
        X=X,
        topK=topK,
        s1_k=s1_k,
        s2_k=s2_k,
        names=names,
        groups=groups,
    )
