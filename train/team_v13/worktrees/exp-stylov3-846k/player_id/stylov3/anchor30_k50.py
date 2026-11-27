"""Top-30 Anchor Standardization + Outer-20 Expansion (Gate A2 Fix) &
Stage-2 G3-T2 Scale-Aligned Color Conditioning (Gate A1 Fix) + StyloV3-846k Feature Appender.

Strict invariants:
  - Strictly <= 4 CPU threads (inherited from common_v3).
  - Zero s32 leakage: all hyperparameters, gates, and parity filters are locked strictly on s31.
  - Top-30 anchor geometry guarantees bit-for-bit identical feature distributions on ranks 1..30
    while extending smoothly to outer slots 31..50 (zero z-score / softmax / median dilution!).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from common_v3 import C11, CV, V12, say
from features_v11p import _rank30, _z30, build_top30_features_v11p
from step2_build_top30_features import append_v12_extra_features
import color_fusion as CF

COL_V3 = [
    "V3_p5_trans",
    "V3_ring7_mid",
    "V3_white_trie",
    "V3_yose_end",
    "V3_cross_tac",
    "V3_dense_plda",
    "V3_emb_full",
    "V3_emb_noopen",
]


def _z_anchor30(A: np.ndarray, k_anchor: int = 30, clip: float = 6.0) -> np.ndarray:
    """Row-wise z-score standardized strictly on the Top-30 anchor slots."""
    A = np.asarray(A, dtype=np.float32)
    ka = min(int(k_anchor), A.shape[1])
    mu = A[:, :ka].mean(axis=1, keepdims=True)
    sd = A[:, :ka].std(axis=1, keepdims=True) + 1e-6
    z = (A - mu) / sd
    if A.shape[1] > ka:
        z[:, ka:] = np.clip(z[:, ka:], -clip, clip)
    return z.astype(np.float32)


def append_v3_and_cc_features(
    built: dict[str, Any],
    S_s1_fixed: np.ndarray,
    S_s1_cc: np.ndarray | None,
    stylo_v3: dict[str, np.ndarray],
    stylo_v2: dict[str, np.ndarray],
    meta: dict[str, np.ndarray],
    k_anchor: int = 30,
) -> dict[str, Any]:
    """Append Top-30-anchored StyloV3-846k & gated cross-color residual features."""
    topK = built["topK"]
    N, K = topK.shape
    rows = np.arange(N)[:, None]

    def gK(M: np.ndarray) -> np.ndarray:
        return np.asarray(M, dtype=np.float32)[rows, topK]

    ex_feats: list[np.ndarray] = []
    ex_names: list[str] = []
    ex_groups: list[str] = []

    def add(name: str, arr: np.ndarray, grp: str):
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            a = np.broadcast_to(a[:, None], (N, K)).copy()
        assert a.shape == (N, K), f"Bad shape {name}: {a.shape}"
        assert np.isfinite(a).all(), f"Non-finite in {name}"
        ex_feats.append(a)
        ex_names.append(name)
        ex_groups.append(grp)

    s1_z = _z_anchor30(gK(S_s1_fixed), k_anchor=k_anchor)
    v3_z_list = []
    for c in COL_V3:
        z = _z_anchor30(gK(stylo_v3[c]), k_anchor=k_anchor)
        add(f"v3_{c}_z", z, "stylo_v3")
        v3_z_list.append(z)

    v3_solo_z = _z_anchor30(gK(stylo_v3["V3_solo_cl"]), k_anchor=k_anchor)
    v2_solo_z = _z_anchor30(gK(stylo_v2["stylo_v2_solo_cl"]), k_anchor=k_anchor)
    add("v3_solo_cl_z", v3_solo_z, "stylo_v3")
    add("v3_solo_rk", _rank30(gK(stylo_v3["V3_solo_cl"])), "stylo_v3")
    add("v3_vs_v2_solo_diff", v3_solo_z - v2_solo_z, "stylo_v3")
    add("v3_vs_s1_diff", v3_solo_z - s1_z, "stylo_v3")

    v3_stack = np.stack(v3_z_list, axis=-1)
    add("v3_comp_mean", v3_stack.mean(axis=-1), "stylo_v3")
    add("v3_comp_std", v3_stack.std(axis=-1), "stylo_v3")

    # White-conditioned opening & cross-color interactions (strictly observable!)
    qw = (1.0 - meta["q_bfrac"].astype(np.float32))[:, None]
    sc_k = gK(meta["same_col"])
    b_cross_k = np.clip((0.50 - sc_k) / 0.50, 0.0, 1.0).astype(np.float32)

    wtrie_z = v3_z_list[COL_V3.index("V3_white_trie")]
    p5_z = v3_z_list[COL_V3.index("V3_p5_trans")]
    noopen_z = v3_z_list[COL_V3.index("V3_emb_noopen")]
    add("v3_wtrie_x_white", wtrie_z * qw, "stylo_v3")
    add("v3_p5_x_cross", p5_z * b_cross_k, "stylo_v3")
    add("v3_noopen_x_cross", noopen_z * b_cross_k, "stylo_v3")

    # Gated cross-color Stage-1 residual (zero when same_col >= 0.50 -> zero drift on same-color!)
    if S_s1_cc is not None:
        cc_z = _z_anchor30(gK(S_s1_cc), k_anchor=k_anchor)
        raw_diff = np.clip(cc_z - s1_z, -4.0, 4.0)
        add("cc_gated_diff_z", b_cross_k * raw_diff, "color_cond")
        add("cc_b_cross", b_cross_k, "context")

    X_new = np.concatenate([built["X"], np.stack(ex_feats, axis=-1)], axis=-1).astype(np.float32)
    return dict(
        X=X_new,
        topK=topK,
        names=list(built["names"]) + ex_names,
        groups=list(built["groups"]) + ex_groups,
    )


def build_anchor30_k50_pack(
    X_v8: np.ndarray,
    g4: dict[str, np.ndarray],
    ts: dict[str, np.ndarray],
    g2a: dict[str, np.ndarray],
    seq3: dict[str, np.ndarray],
    joint_bc: dict[str, np.ndarray],
    stylo_v2: dict[str, np.ndarray],
    stylo_v3: dict[str, np.ndarray],
    g2a_s2: dict[str, np.ndarray],
    g3_t2: dict[str, np.ndarray],
    g3_t1: dict[str, np.ndarray],
    meta: dict[str, np.ndarray],
    S_s1: np.ndarray,
    S_s2: np.ndarray,
    S_s1_cc: np.ndarray | None,
    S_v11_s1: np.ndarray,
    S_v11_s2: np.ndarray,
    w_v11: np.ndarray,
    w_r1v2: np.ndarray,
    K_outer: int = 50,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build BOTH exact K=30 pack AND Top-30-Anchored K=50 pack.

    Guarantee:
      - `pack_k50["topK"][:, :30] == pack_k30["topK"]` bit-for-bit.
      - For every shared feature j, `pack_k50["X"][:, :30, j] == pack_k30["X"][:, :, j]` bit-for-bit!
      - Outer slots 30..K_outer-1 are affine-aligned per row to the Top-30 anchor statistics so
        there is ZERO resolution dilution on ranks 1..30.
    """
    b30 = build_top30_features_v11p(
        X_v8=X_v8, g4=g4, ts=ts, g2a=g2a, seq3=seq3,
        joint_bc=joint_bc, stylo_v2=stylo_v2, g3_t2=g3_t2, g3_t1=g3_t1,
        meta=meta, S_s1=S_s1, S_s2=S_s2, S_v11_s1=S_v11_s1, S_v11_s2=S_v11_s2,
        w_v11=w_v11, w_r1v2=w_r1v2, K=30,
    )
    b30 = append_v12_extra_features(b30, S_s1, g2a, joint_bc, g2a_s2=g2a_s2, g3_t3_split=None)
    b30 = append_v3_and_cc_features(b30, S_s1, S_s1_cc, stylo_v3, stylo_v2, meta, k_anchor=30)

    b50_raw = build_top30_features_v11p(
        X_v8=X_v8, g4=g4, ts=ts, g2a=g2a, seq3=seq3,
        joint_bc=joint_bc, stylo_v2=stylo_v2, g3_t2=g3_t2, g3_t1=g3_t1,
        meta=meta, S_s1=S_s1, S_s2=S_s2, S_v11_s1=S_v11_s1, S_v11_s2=S_v11_s2,
        w_v11=w_v11, w_r1v2=w_r1v2, K=K_outer,
    )
    b50_raw = append_v12_extra_features(b50_raw, S_s1, g2a, joint_bc, g2a_s2=g2a_s2, g3_t3_split=None)
    b50_raw = append_v3_and_cc_features(b50_raw, S_s1, S_s1_cc, stylo_v3, stylo_v2, meta, k_anchor=30)

    assert np.array_equal(b50_raw["topK"][:, :30], b30["topK"]), "topK50[:30] != topK30!"
    assert b50_raw["names"] == b30["names"], "Feature name mismatch between K=30 and K=50!"

    N, _, F = b30["X"].shape
    X30 = b30["X"]
    X50_r = b50_raw["X"]
    X50_a = np.empty((N, K_outer, F), dtype=np.float32)
    X50_a[:, :30, :] = X30

    # Vectorized per-row affine alignment of outer slots [30:K_outer] to exact Top-30 anchor scale!
    mu30 = X30.mean(axis=1, keepdims=True)
    sd30 = X30.std(axis=1, keepdims=True)
    mu50_in = X50_r[:, :30, :].mean(axis=1, keepdims=True)
    sd50_in = X50_r[:, :30, :].std(axis=1, keepdims=True)

    varying = (sd30 > 1e-6) & (sd50_in > 1e-6)
    scale = np.where(varying, sd30 / np.maximum(sd50_in, 1e-6), 0.0)
    shift = np.where(varying, mu30 - scale * mu50_in, mu30)
    outer_aligned = np.where(
        varying,
        np.clip(scale * X50_r[:, 30:, :] + shift, -6.0, 6.0),
        X30[:, 0:1, :],
    ).astype(np.float32)
    X50_a[:, 30:, :] = outer_aligned

    # Explicit outer-slot indicator & Stage-1 gap to rank-30 cutoff
    rows = np.arange(N)[:, None]
    s1_50 = S_s1[rows, b50_raw["topK"]].astype(np.float32)
    is_outer = np.zeros((N, K_outer), dtype=np.float32)
    is_outer[:, 30:] = 1.0
    gap_r30 = np.clip(s1_50 - s1_50[:, 29:30], -5.0, 5.0).astype(np.float32)
    X50_full = np.concatenate([X50_a, is_outer[:, :, None], gap_r30[:, :, None]], axis=-1).astype(np.float32)
    assert np.isfinite(X50_full).all(), "Non-finite in anchor30 K=50 features!"

    b50_out = dict(
        X=X50_full,
        topK=b50_raw["topK"],
        names=list(b30["names"]) + ["outer20_flag", "outer20_s1_gap_r30"],
        groups=list(b30["groups"]) + ["anchor", "anchor"],
    )
    return b30, b50_out


def apply_post_stage2_cross_gate(
    S2_fixed: np.ndarray,
    S1_fixed: np.ndarray,
    S1_cc: np.ndarray,
    same_col: np.ndarray,
    eta: float,
    thr: float = 0.50,
    clip_val: float = 3.0,
) -> np.ndarray:
    """Gate A1 Stage-2 alignment fix:
    Preserves 100% of G3-T2+T1 calibration on same-color pairs (same_col >= thr),
    while injecting a bounded, row-standardized cross-color residual delta ONLY when same_col < thr.
    """
    if abs(eta) < 1e-9:
        return np.asarray(S2_fixed, dtype=np.float32).copy()
    b_cross = np.clip((float(thr) - same_col.astype(np.float32)) / float(thr), 0.0, 1.0)
    # Row-level difference between color-conditioned and fixed Stage-1 (same units as S2_fixed!)
    diff = np.clip((S1_cc - S1_fixed).astype(np.float32), -clip_val, clip_val)
    return (np.asarray(S2_fixed, dtype=np.float32) + np.float32(eta) * b_cross * diff).astype(np.float32)
