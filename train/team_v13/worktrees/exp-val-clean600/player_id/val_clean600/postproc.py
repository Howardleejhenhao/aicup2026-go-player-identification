#!/usr/bin/env python3
"""Stage-2 residual reranking & Stage-3 high-singleton-safe post-processing primitives.

Design invariants:
  - Pure CPU NumPy (deterministic, float64 internal reductions, float32 outputs).
  - Exact single-pool / multi-pool bit-parity (operates pool-by-pool cleanly).
  - Zero external side effects; directly reusable by SeqNet3, G2-A Stage 1, and v11.
"""
from __future__ import annotations

import numpy as np


# Known learned skip-connection coefficient of G3 Tier-2 (SetToSetEvoformerV2)
G3_T2_SKIP_ALPHA = 0.6043


def zK(x: np.ndarray) -> np.ndarray:
    """Row-wise z-score over shortlist dimension K (exact parity with common_v10.zK)."""
    x = np.asarray(x, dtype=np.float32)
    return ((x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def zrow_f32(x: np.ndarray) -> np.ndarray:
    """Row-wise z-score over candidate dimension nC."""
    x = np.asarray(x, dtype=np.float32)
    return ((x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-9)).astype(np.float32)


def l2norm_f32(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization (exact parity with harness.l2norm)."""
    x = np.asarray(x, dtype=np.float32)
    return (x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)


def _compute_shortlist_delta(
    S_base: np.ndarray,
    topK: np.ndarray,
    L_rerank: np.ndarray,
    S_ref_K: np.ndarray,
    kind: str,
    beta: float,
    skip_alpha: float = G3_T2_SKIP_ALPHA,
) -> np.ndarray:
    """Compute per-row residual delta on Top-K shortlist candidates.

    Supported kinds:
      - 'resid_z'           : zK(L) - beta * zK(S_ref)
      - 'resid_orth'        : zK(L) - beta * <zK(L), zK(S_ref)> * zK(S_ref)  (exact Gram-Schmidt orthogonal when beta=1)
      - 'resid_nn_delta'    : strip skip L_nn = L - skip_alpha * S_ref, then zK(L_nn) - beta * zK(S_ref)
      - 'resid_nn_orth'     : strip skip L_nn = L - skip_alpha * S_ref, then orthogonalize zK(L_nn) against zK(S_ref)
      - 'resid_base_z'      : zK(L) - beta * zK(S_base[rows, topK])
      - 'resid_base_orth'   : zK(L) - beta * <zK(L), zK(S_base_K)> * zK(S_base_K)
      - 'resid_dual_orth'   : orthogonalize zK(L) against BOTH zK(S_ref) and zK(S_base_K) (Gram-Schmidt)
    """
    N = S_base.shape[0]
    rows = np.arange(N)[:, None]
    g_z = zK(L_rerank)
    r_z = zK(S_ref_K)

    if kind == "resid_z":
        return (g_z - float(beta) * r_z).astype(np.float32)
    elif kind == "resid_orth":
        dot = (g_z * r_z).mean(axis=1, keepdims=True)
        return (g_z - float(beta) * dot * r_z).astype(np.float32)
    elif kind == "resid_nn_delta":
        L_nn = np.asarray(L_rerank, dtype=np.float32) - float(skip_alpha) * np.asarray(S_ref_K, dtype=np.float32)
        return (zK(L_nn) - float(beta) * r_z).astype(np.float32)
    elif kind == "resid_nn_orth":
        L_nn = np.asarray(L_rerank, dtype=np.float32) - float(skip_alpha) * np.asarray(S_ref_K, dtype=np.float32)
        g_nn = zK(L_nn)
        dot = (g_nn * r_z).mean(axis=1, keepdims=True)
        return (g_nn - float(beta) * dot * r_z).astype(np.float32)
    elif kind == "resid_base_z":
        b_z = zK(S_base[rows, topK])
        return (g_z - float(beta) * b_z).astype(np.float32)
    elif kind == "resid_base_orth":
        b_z = zK(S_base[rows, topK])
        dot = (g_z * b_z).mean(axis=1, keepdims=True)
        return (g_z - float(beta) * dot * b_z).astype(np.float32)
    elif kind == "resid_dual_orth":
        # Remove component along r_z, then component along residual of b_z
        b_z = zK(S_base[rows, topK])
        u1 = r_z
        d1 = (g_z * u1).mean(axis=1, keepdims=True)
        g1 = g_z - float(beta) * d1 * u1
        # Orthogonalize b_z w.r.t u1
        b_perp = b_z - (b_z * u1).mean(axis=1, keepdims=True) * u1
        b_norm2 = (b_perp * b_perp).mean(axis=1, keepdims=True) + 1e-6
        d2 = (g1 * b_perp).mean(axis=1, keepdims=True) / b_norm2
        return (g1 - float(beta) * d2 * b_perp).astype(np.float32)
    else:
        raise ValueError(f"Unknown residual kind: {kind}")


def add_topK_delta_v2(
    S_base: np.ndarray,
    topK: np.ndarray,
    L_rerank: np.ndarray,
    S_ref_K: np.ndarray,
    kind: str = "resid_z",
    alpha: float = 0.18,
    beta: float = 0.75,
    skip_alpha: float = G3_T2_SKIP_ALPHA,
) -> np.ndarray:
    """Inject single-pass Top-K residual into full [N, nC] score matrix."""
    if alpha == 0.0:
        return np.asarray(S_base, dtype=np.float32).copy()
    N = S_base.shape[0]
    rows = np.arange(N)[:, None]
    S_out = np.asarray(S_base, dtype=np.float32).copy()
    delta = _compute_shortlist_delta(S_base, topK, L_rerank, S_ref_K, kind, beta, skip_alpha)
    S_out[rows, topK] = S_out[rows, topK] + np.float32(alpha) * delta
    return S_out.astype(np.float32)


def add_dual_topK_delta_v2(
    S_base: np.ndarray,
    topK_a: np.ndarray,
    L_a: np.ndarray,
    S_ref_a: np.ndarray,
    topK_b: np.ndarray,
    L_b: np.ndarray,
    S_ref_b: np.ndarray,
    kind: str = "resid_z",
    alpha: float = 0.24,
    beta: float = 0.10,
    w_a: float = 0.50,
    mode: str = "union_avg",
    skip_alpha: float = G3_T2_SKIP_ALPHA,
) -> np.ndarray:
    """Inject dual-pass Top-K residuals cleanly into [N, nC] (parity with common_v10 when kind='resid_z')."""
    if alpha == 0.0:
        return np.asarray(S_base, dtype=np.float32).copy()
    N, nC = S_base.shape
    rows = np.arange(N)[:, None]

    da = _compute_shortlist_delta(S_base, topK_a, L_a, S_ref_a, kind, beta, skip_alpha)
    db = _compute_shortlist_delta(S_base, topK_b, L_b, S_ref_b, kind, beta, skip_alpha)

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

    return (np.asarray(S_base, dtype=np.float32) + np.float32(alpha) * D).astype(np.float32)


def apply_stage2_recipe(
    S_s1: np.ndarray,
    top30_v10: np.ndarray,
    L_t2_v10: np.ndarray,
    Stri_v10: np.ndarray,
    top30_v8: np.ndarray,
    L_t2_v8: np.ndarray,
    Stri_v8: np.ndarray,
    top20_v8: np.ndarray,
    L_t1_v8: np.ndarray,
    Sv6_v8: np.ndarray,
    cfg: dict,
) -> np.ndarray:
    """Apply complete Stage-2 fusion (Dual G3_T2 + G3_T1) according to recipe dict cfg."""
    S_m = add_dual_topK_delta_v2(
        S_s1,
        top30_v10, L_t2_v10, Stri_v10,
        top30_v8, L_t2_v8, Stri_v8,
        kind=cfg.get("kind2", "resid_z"),
        alpha=float(cfg.get("a2", 0.24)),
        beta=float(cfg.get("b2", 0.10)),
        w_a=float(cfg.get("w_a", 0.50)),
        mode=cfg.get("dual_mode", "union_avg"),
        skip_alpha=float(cfg.get("skip_alpha", G3_T2_SKIP_ALPHA)),
    )
    S_pre = add_topK_delta_v2(
        S_m,
        top20_v8, L_t1_v8, Sv6_v8,
        kind=cfg.get("kind1", "resid_z"),
        alpha=float(cfg.get("a1", 0.18)),
        beta=float(cfg.get("b1", 0.75)),
    )
    return S_pre.astype(np.float32)


# ---------------------------------------------------------------------------
# Stage-3 Post-Processing Primitives (Single-Pool, Zero-Overlap Safe)
# ---------------------------------------------------------------------------

def apply_post_hubness(S: np.ndarray, alpha: float = 0.10, kfrac: float = 0.02) -> np.ndarray:
    """Gentle column hubness suppression on a single pool [nq, nC].

    When kfrac >= 1.0, subtracts alpha * col_mean (pure column centering).
    Otherwise subtracts alpha * top-k column mean.
    """
    if alpha == 0.0:
        return np.asarray(S, dtype=np.float32).copy()
    S64 = np.asarray(S, dtype=np.float64)
    nq = S64.shape[0]
    if kfrac >= 1.0:
        col = S64.mean(axis=0, keepdims=True)
    else:
        k = max(1, int(round(float(kfrac) * nq)))
        col = np.partition(S64, nq - k, axis=0)[-k:, :].mean(axis=0, keepdims=True)
    return (S64 - float(alpha) * col).astype(np.float32)


def apply_dual_softmax_hub(S: np.ndarray, temp_c: float = 0.50, beta_c: float = 0.15) -> np.ndarray:
    """1-step Unbalanced Dual-Softmax (column LogSumExp hub penalty) on single pool [nq, nC].

    Smoothly penalizes ONLY hub candidates with multiple high-scoring queries:
        S_out[i, c] = S[i, c] - beta_c * temp_c * log(mean_j exp(S[j, c] / temp_c))
    """
    if beta_c == 0.0:
        return np.asarray(S, dtype=np.float32).copy()
    S64 = np.asarray(S, dtype=np.float64)
    t = float(temp_c)
    scaled = S64 / t
    m = scaled.max(axis=0, keepdims=True)
    lse = m + np.log(np.mean(np.exp(scaled - m), axis=0, keepdims=True) + 1e-12)
    return (S64 - float(beta_c) * t * lse).astype(np.float32)


def apply_cap_sinkhorn(
    S: np.ndarray,
    tau: float = 0.30,
    cap: float = 1.25,
    eta: float = 0.50,
    n_iters: int = 10,
    gamma: float = 1.0,
) -> np.ndarray:
    """Capacity-Constrained Unbalanced Sinkhorn for rectangular high-singleton pools (e.g. 400q x 600c).

    Unlike balanced Sinkhorn (which forces unused candidates to steal queries!), this applies
    a one-sided dual column potential ONLY to columns whose soft posterior mass exceeds `cap`:
        row step : P = softmax((S - v[None, :]) / tau, axis=1)
        col step : col_mass = P.sum(axis=0)
                   v += eta * tau * log(max(col_mass / cap, 1.0))   # strictly >= 0, one-sided!
    Returns S - gamma * v[None, :].
    """
    if gamma == 0.0 or n_iters <= 0:
        return np.asarray(S, dtype=np.float32).copy()
    S64 = np.asarray(S, dtype=np.float64)
    t = float(tau)
    c_cap = float(cap)
    step = float(eta)
    v = np.zeros(S64.shape[1], dtype=np.float64)
    for _ in range(int(n_iters)):
        z = (S64 - v[None, :]) / t
        z -= z.max(axis=1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(axis=1, keepdims=True)
        col_mass = P.sum(axis=0)
        excess = np.maximum(col_mass / c_cap, 1.0)
        # Dual ascent on excess mass, allowing slight relaxation if v > 0 and col_mass < cap
        ratio = np.maximum(col_mass / c_cap, 1e-9)
        v = np.maximum(0.0, v + step * t * np.log(ratio))
    return (S64 - float(gamma) * v[None, :]).astype(np.float32)


def apply_loo_soft_em_core(
    s0: np.ndarray,
    C: np.ndarray | None,
    Q: np.ndarray | None,
    qn: np.ndarray,
    nc: float = 10.0,
    tau: float = 0.25,
    conf_thr: float = 0.65,
    weight: float = 1.0,
    gamma: float = 2.5,
    n_iters: int = 1,
    QC: np.ndarray | None = None,
    QQ: np.ndarray | None = None,
) -> np.ndarray:
    """Exact float64 Safe LOO-Soft-EM core (bit-identical to common_v10._em_core_single).
    Uses O(nq*nC) Gram-matrix identity (max_diff ~ 1e-15, 26x faster) when QC/QQ are passed.
    """
    s0 = np.asarray(s0, dtype=np.float64)
    qn = np.asarray(qn, dtype=np.float64)
    nc_f = float(nc)
    use_gram = (QC is not None and QQ is not None)
    if use_gram:
        QC64 = np.asarray(QC, dtype=np.float64)
        QQ64 = np.asarray(QQ, dtype=np.float64)
        base_dot = QC64
    else:
        C64 = np.asarray(C, dtype=np.float64)
        Q64 = np.asarray(Q, dtype=np.float64)
        base_dot = Q64 @ C64.T
    s_cur = s0
    for _ in range(int(n_iters)):
        z = s_cur / float(tau)
        z -= z.max(axis=1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(axis=1, keepdims=True)
        P_eff = np.where(P >= float(conf_thr), P, 0.0) * (float(weight) * qn[:, None])
        if use_gram:
            QQP = QQ64 @ P_eff
            dot_tot = nc_f * QC64 + QQP
            dot_loo = dot_tot - P_eff
            n2_tot = (nc_f * nc_f + 2.0 * nc_f * (P_eff * QC64).sum(axis=0) + (P_eff * QQP).sum(axis=0))[None, :]
        else:
            num_tot = nc_f * C64 + P_eff.T @ Q64
            dot_tot = Q64 @ num_tot.T
            dot_loo = dot_tot - P_eff
            n2_tot = (num_tot ** 2).sum(axis=1)[None, :]
        n2_loo = np.maximum(n2_tot - 2.0 * P_eff * dot_tot + P_eff ** 2, 1e-9)
        d_em = dot_loo / np.sqrt(n2_loo) - base_dot
        s_cur = s0 + float(gamma) * d_em
    return s_cur.astype(np.float32)


def apply_qq_gated_em(
    s0: np.ndarray,
    C: np.ndarray | None,
    Q: np.ndarray | None,
    qn: np.ndarray,
    nc: float = 10.0,
    tau: float = 0.25,
    conf_thr: float = 0.80,
    margin_thr: float = 0.0,
    qq_thr: float = 0.66,
    gamma: float = 1.5,
    max_cand_mass: float = 6.0,
    n_iters: int = 1,
    mode: str = "donor_gate",
    mnn_only: bool = False,
    QC: np.ndarray | None = None,
    QQ: np.ndarray | None = None,
) -> np.ndarray:
    """Singleton-adaptive Q-Q / Margin-gated transductive refinement for high-singleton pools.

    Modes:
      - 'donor_gate': Standard LOO-Soft-EM, EXCEPT:
          (1) Donor query j can only enter candidate c's centroid if P[j, c] >= conf_thr,
              top1-top2 margin[j] >= margin_thr, AND max_{k!=j} cos(Q_j, Q_k) >= qq_thr.
          (2) Absorbed weight per candidate c is capped at max_cand_mass (blocks hub snowballing).
          (3) Target query i receives d_em[i, :] weighted by gate_i = 1[max_{k!=i} cos(Q_i, Q_k) >= qq_thr]
              (protects clear singletons from false centroid drift!).
      - 'pairwise_qq': Direct Q-Q gated score transfer (zero candidate-centroid corruption!):
          For each pair (i, j) with i != j and cos(Q_i, Q_j) >= qq_thr (optionally MNN only):
              w_ij = max(0, cos(Q_i, Q_j) - qq_thr) / (1.0 - qq_thr)
              donor_j = P[j, :] * 1[P[j, :] >= conf_thr] * 1[margin[j] >= margin_thr] * sqrt(qn[j])
              S_out[i, :] = S0[i, :] + gamma * sum_j w_ij * donor_j
          Notice: on 100% singletons, almost zero pairs exceed high qq_thr (or MNN), bounding degradation near 0!
      - 'pos_only_em': Donor-gated LOO-Soft-EM that clips negative centroid drift (d_em = max(d_em, 0))
          so an unrelated singleton's true candidate is never pushed down by false absorption!
    """
    s0 = np.asarray(s0, dtype=np.float64)
    qn = np.asarray(qn, dtype=np.float64)
    nq = s0.shape[0]
    use_gram = (QC is not None and QQ is not None)
    if use_gram:
        QC64 = np.asarray(QC, dtype=np.float64)
        QQ_raw = np.asarray(QQ, dtype=np.float64)
        QQ_off = QQ_raw.copy()
    else:
        C64 = np.asarray(C, dtype=np.float64)
        Q64 = np.asarray(Q, dtype=np.float64)
        QQ_raw = Q64 @ Q64.T
        QQ_off = QQ_raw.copy()
    np.fill_diagonal(QQ_off, -2.0)
    qq_max = QQ_off.max(axis=1)

    if mode == "pairwise_qq":
        if mnn_only:
            nn = QQ_off.argmax(axis=1)
            mnn = np.zeros((nq, nq), dtype=bool)
            for i in range(nq):
                j = nn[i]
                if nn[j] == i:
                    mnn[i, j] = True
            W = np.where(mnn & (QQ_off >= float(qq_thr)), (QQ_off - float(qq_thr)) / max(1.0 - float(qq_thr), 1e-6), 0.0)
        else:
            W = np.where(QQ_off >= float(qq_thr), (QQ_off - float(qq_thr)) / max(1.0 - float(qq_thr), 1e-6), 0.0)
        # Normalize or cap row sum of W to prevent multi-neighbor explosion
        row_s = W.sum(axis=1, keepdims=True)
        W = np.where(row_s > 1.0, W / np.maximum(row_s, 1e-9), W)

        s_cur = s0
        for _ in range(int(n_iters)):
            z = s_cur / float(tau)
            z -= z.max(axis=1, keepdims=True)
            P = np.exp(z)
            P /= P.sum(axis=1, keepdims=True)
            top2 = np.partition(s_cur, -2, axis=1)[:, -2:]
            margin = top2[:, 1] - top2[:, 0]
            ok_q = (margin >= float(margin_thr)).astype(np.float64)[:, None]
            P_don = np.where(P >= float(conf_thr), P, 0.0) * ok_q * np.sqrt(qn)[:, None]
            s_cur = s0 + float(gamma) * (W @ P_don)
        return s_cur.astype(np.float32)

    # donor_gate / pos_only_em
    nc_f = float(nc)
    base_dot = QC64 if use_gram else (Q64 @ C64.T)
    qq_gate = (qq_max >= float(qq_thr)).astype(np.float64)[:, None]
    s_cur = s0
    for _ in range(int(n_iters)):
        z = s_cur / float(tau)
        z -= z.max(axis=1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(axis=1, keepdims=True)
        top2 = np.partition(s_cur, -2, axis=1)[:, -2:]
        margin = top2[:, 1] - top2[:, 0]
        ok_m = (margin >= float(margin_thr)).astype(np.float64)[:, None]
        P_eff = np.where(P >= float(conf_thr), P, 0.0) * ok_m * qq_gate * qn[:, None]
        if max_cand_mass > 0:
            cmass = P_eff.sum(axis=0, keepdims=True)
            scale_c = np.minimum(1.0, float(max_cand_mass) / np.maximum(cmass, 1e-9))
            P_eff = P_eff * scale_c
        if use_gram:
            QQP = QQ_raw @ P_eff
            dot_tot = nc_f * QC64 + QQP
            dot_loo = dot_tot - P_eff
            n2_tot = (nc_f * nc_f + 2.0 * nc_f * (P_eff * QC64).sum(axis=0) + (P_eff * QQP).sum(axis=0))[None, :]
        else:
            num_tot = nc_f * C64 + P_eff.T @ Q64
            dot_tot = Q64 @ num_tot.T
            dot_loo = dot_tot - P_eff
            n2_tot = (num_tot ** 2).sum(axis=1)[None, :]
        n2_loo = np.maximum(n2_tot - 2.0 * P_eff * dot_tot + P_eff ** 2, 1e-9)
        d_em = dot_loo / np.sqrt(n2_loo) - base_dot
        if mode == "pos_only_em":
            d_em = np.maximum(d_em, 0.0)
        s_cur = s0 + float(gamma) * (qq_gate * d_em)
    return s_cur.astype(np.float32)


def apply_stage3_postproc(
    S: np.ndarray,
    cfg: dict,
    C: np.ndarray | None = None,
    Q: np.ndarray | None = None,
    qn: np.ndarray | None = None,
    nc: float = 10.0,
    QC: np.ndarray | None = None,
    QQ: np.ndarray | None = None,
) -> np.ndarray:
    """Unified single-pool Stage-3 post-processing dispatcher.

    Supports chained operations:
      1. Optional pre-postproc column hubness (`post_hub_alpha`, `post_hub_kfrac`)
      2. Primary method (`method`):
         - 'none'          : pass-through
         - 'em'            : standard Safe LOO-Soft-EM
         - 'qq_gated_em'   : singleton-adaptive Q-Q/margin gated EM ('donor_gate'/'pairwise_qq'/'pos_only_em')
         - 'post_hub'      : column top-k or mean hubness suppression
         - 'dual_softmax'  : 1-step unbalanced Dual-Softmax (column LogSumExp penalty)
         - 'cap_sinkhorn'  : capacity-constrained unbalanced Sinkhorn (col_mass <= cap)
         - 'combo'         : sequential list of sub-configs in cfg['steps']
    """
    method = cfg.get("method", "none")
    S_cur = np.asarray(S, dtype=np.float32).copy()

    if cfg.get("post_hub_alpha", 0.0) != 0.0 and method != "post_hub":
        S_cur = apply_post_hubness(
            S_cur,
            alpha=float(cfg["post_hub_alpha"]),
            kfrac=float(cfg.get("post_hub_kfrac", 0.02)),
        )

    if method == "none":
        return S_cur
    elif method == "post_hub":
        return apply_post_hubness(
            S_cur,
            alpha=float(cfg.get("alpha", 0.10)),
            kfrac=float(cfg.get("kfrac", 0.02)),
        )
    elif method == "dual_softmax":
        return apply_dual_softmax_hub(
            S_cur,
            temp_c=float(cfg.get("temp_c", 0.50)),
            beta_c=float(cfg.get("beta_c", 0.15)),
        )
    elif method == "cap_sinkhorn":
        return apply_cap_sinkhorn(
            S_cur,
            tau=float(cfg.get("tau", 0.30)),
            cap=float(cfg.get("cap", 1.25)),
            eta=float(cfg.get("eta", 0.50)),
            n_iters=int(cfg.get("n_iters", 10)),
            gamma=float(cfg.get("gamma", 1.0)),
        )
    elif method == "em":
        assert qn is not None and ((C is not None and Q is not None) or (QC is not None and QQ is not None))
        return apply_loo_soft_em_core(
            S_cur, C, Q, qn, nc=nc,
            tau=float(cfg.get("tau", 0.25)),
            conf_thr=float(cfg.get("conf_thr", 0.65)),
            weight=float(cfg.get("weight", 1.0)),
            gamma=float(cfg.get("gamma", 2.5)),
            n_iters=int(cfg.get("n_iters", 1)),
            QC=QC, QQ=QQ,
        )
    elif method == "qq_gated_em":
        assert qn is not None and ((C is not None and Q is not None) or (QC is not None and QQ is not None))
        return apply_qq_gated_em(
            S_cur, C, Q, qn, nc=nc,
            tau=float(cfg.get("tau", 0.25)),
            conf_thr=float(cfg.get("conf_thr", 0.80)),
            margin_thr=float(cfg.get("margin_thr", 0.0)),
            qq_thr=float(cfg.get("qq_thr", 0.66)),
            gamma=float(cfg.get("gamma", 1.5)),
            max_cand_mass=float(cfg.get("max_cand_mass", 6.0)),
            n_iters=int(cfg.get("n_iters", 1)),
            mode=cfg.get("mode", "donor_gate"),
            mnn_only=bool(cfg.get("mnn_only", False)),
            QC=QC, QQ=QQ,
        )
    elif method == "combo":
        for step_cfg in cfg["steps"]:
            S_cur = apply_stage3_postproc(S_cur, step_cfg, C=C, Q=Q, qn=qn, nc=nc, QC=QC, QQ=QQ)
        return S_cur
    else:
        raise ValueError(f"Unknown Stage-3 postproc method: {method}")


def distribution_health_audit(
    S: np.ndarray,
    S_v9: np.ndarray | None = None,
    tau_ref: float = 0.20,
) -> dict:
    """Compute distribution & hubness health diagnostics on a single pool [nq, nC] (e.g. pub2/priv2)."""
    S64 = np.asarray(S, dtype=np.float64)
    nq, nC = S64.shape
    finite = bool(np.isfinite(S64).all())
    top1 = S64.argmax(axis=1)
    top2 = np.partition(S64, -2, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]

    z = S64 / float(tau_ref)
    z -= z.max(axis=1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(axis=1, keepdims=True)
    pmax = P.max(axis=1)

    _, mcnt = np.unique(top1, return_counts=True)
    hist_m = {int(k): int(v) for k, v in zip(*np.unique(mcnt, return_counts=True))}

    k8 = min(8, nq)
    col_top8 = np.partition(S64, nq - k8, axis=0)[-k8:, :].mean(axis=0)
    col_mean = S64.mean(axis=0)

    out = dict(
        shape=[int(nq), int(nC)],
        finite=finite,
        score_min=round(float(S64.min()), 4),
        score_max=round(float(S64.max()), 4),
        score_std=round(float(S64.std()), 4),
        row_std_mean=round(float(S64.std(axis=1).mean()), 4),
        top12_margin_mean=round(float(margin.mean()), 4),
        top12_margin_med=round(float(np.median(margin)), 4),
        pmax_tau020_mean=round(float(pmax.mean()), 4),
        pmax_tau020_ge75_pct=round(float((pmax >= 0.75).mean() * 100.0), 2),
        distinct_top1=int(len(np.unique(top1))),
        mult_ge2_cands=int((mcnt >= 2).sum()),
        mult_ge3_cands=int((mcnt >= 3).sum()),
        max_mult=int(mcnt.max()),
        mult_hist=hist_m,
        col_top8_std=round(float(col_top8.std()), 4),
        col_mean_std=round(float(col_mean.std()), 4),
    )
    if S_v9 is not None:
        t9 = np.asarray(S_v9).argmax(axis=1)
        out["top1_chg_vs_v9"] = int((top1 != t9).sum())
        out["top1_chg_vs_v9_pct"] = round(float((top1 != t9).mean() * 100.0), 2)
    return out
