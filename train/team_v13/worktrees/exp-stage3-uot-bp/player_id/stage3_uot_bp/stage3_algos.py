#!/usr/bin/env python3
"""Stage-3 Pool-Level Bayesian Assignment & Optimal Transport Inference Algorithms.

Implements four mathematically orthogonal, strictly label-free, pool-local Stage-3
inference families operating purely on a single pool score matrix S of shape [nq, nC]:

  0. Baseline:
       - dual_softmax     : Exact parity 1-step column LogSumExp penalty (temp_c=0.40, beta_c=0.20)
  1. Method 1 — Unbalanced Sinkhorn-Knopp Entropic Optimal Transport (UOT):
       - uot_kl           : Semi-unbalanced KL-regularized Sinkhorn (exact row simplex,
                            one-sided conic or two-sided KL column penalty, optional cavity readout)
  2. Method 2 — Factor-Graph Multiplicity-Prior Belief Propagation (Exact Soft-Bipartite BP):
       - bp_mult          : Closed-form exact Sum-Product BP for candidate multiplicity prior
                            w_0=1, w_1=1, w_2=rho2, w_k=rho2 * rho3^(k-2) (k>=2) with exact
                            cavity exclusion, zero overflow/cancellation, damped log-space updates.
  3. Method 3 — Confidence-Weighted Iterative Soft-Claiming & Cavity Dual-Softmax:
       - cavity_dualsm    : Exact cavity (leave-self-out) column LogSumExp penalty (1..T iters)
       - cw_soft_claim    : Confidence-weighted iterative cavity soft-claiming
       - factorized       : Sequential composition of background/hubness calibration + competition
  4. Method 4 — Pool-Adaptive Singleton-Rate Estimation + Safe High-Margin Blend:
       - pool_adaptive    : Estimates empirical high-confidence collision rate r_coll purely
                            from S (zero labels) to adapt multiplicity prior / competition strength
                            across sing100, sing83, sing78, and clean_max, with optional margin guard.

Design invariants:
  - Pure CPU NumPy (float64 internal arithmetic, float32 output).
  - Strictly deterministic (det_diff == 0.0) and finite for arbitrary [nq, nC] pools.
  - Zero access to labels or external pools.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Exact Numerically Stable Cavity Helpers (float64, zero precision loss)
# ---------------------------------------------------------------------------

def _logsumexp_rows(X: np.ndarray) -> np.ndarray:
    """Exact row-wise logsumexp, returning shape [nq, 1]."""
    m = X.max(axis=1, keepdims=True)
    return m + np.log(np.exp(X - m).sum(axis=1, keepdims=True))


def _cavity_row_lse(X: np.ndarray) -> np.ndarray:
    """Exact leave-one-out row logsumexp: out[q, c] = log sum_{c' != c} exp(X[q, c']).

    Uses exact top-1 / top-2 exclusion so there is ZERO catastrophic cancellation
    even when X[q, c*] >> X[q, c'].
    """
    nq, nC = X.shape
    rows = np.arange(nq)
    # Find top-1 and top-2 indices per row
    arg1 = X.argmax(axis=1)
    max1 = X[rows, arg1]

    # Temporarily mask top-1 to find exact top-2
    X_mask = X.copy()
    X_mask[rows, arg1] = -np.inf
    max2 = X_mask.max(axis=1)

    # For all c != arg1: shift by max1, subtract exp(X[q, c] - max1)
    # Since c != arg1, sum_{c' != c} exp(X[q, c'] - max1) >= 1.0 (contains arg1!),
    # so subtracting exp(X[q, c] - max1) is ALWAYS >= 1.0 (well-conditioned!).
    E1 = np.exp(X - max1[:, None])
    sum_all_1 = E1.sum(axis=1, keepdims=True)
    sum_excl = np.maximum(sum_all_1 - E1, 1e-300)
    out = max1[:, None] + np.log(sum_excl)

    # For c == arg1: shift by max2 (excluding arg1 completely!)
    E2 = np.exp(X_mask - max2[:, None])
    sum_excl_arg1 = np.maximum(E2.sum(axis=1), 1e-300)
    out[rows, arg1] = max2 + np.log(sum_excl_arg1)
    return out


def _cavity_col_lse(X: np.ndarray) -> np.ndarray:
    """Exact leave-one-out column logsumexp: out[q, c] = log sum_{q' != q} exp(X[q', c])."""
    return _cavity_row_lse(X.T).T


def _cavity_col_sum_nonpos(T: np.ndarray) -> np.ndarray:
    """Exact leave-one-out column sum for non-positive matrix T <= 0:
    out[q, c] = sum_{q' != q} T[q', c], avoiding float64 cancellation on the largest-magnitude entry.
    """
    nq, nC = T.shape
    cols = np.arange(nC)
    # Largest magnitude (most negative) entry per column
    arg_min = T.argmin(axis=0)
    total = T.sum(axis=0, keepdims=True)
    out = np.minimum(0.0, total - T)

    # Recompute exact sum for q == arg_min[c] without including T[arg_min[c], c]
    T_mask = T.copy()
    T_mask[arg_min, cols] = 0.0
    out[arg_min, cols] = np.minimum(0.0, T_mask.sum(axis=0))
    return out


def _softmax_rows(X: np.ndarray, tau: float) -> np.ndarray:
    z = X / float(tau)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _softplus(x: np.ndarray) -> np.ndarray:
    """Overflow-free log(1 + exp(x))."""
    return np.where(x > 0.0, x + np.log1p(np.exp(-np.abs(x))), np.log1p(np.exp(np.minimum(x, 0.0))))


# ---------------------------------------------------------------------------
# 0. Baseline: Exact Parity Dual-Softmax
# ---------------------------------------------------------------------------

def apply_dual_softmax(S: np.ndarray, temp_c: float = 0.40, beta_c: float = 0.20) -> np.ndarray:
    """Exact bit-parity 1-step Dual-Softmax (matches val_clean600.postproc.apply_dual_softmax_hub)."""
    if beta_c == 0.0:
        return np.asarray(S, dtype=np.float32).copy()
    S64 = np.asarray(S, dtype=np.float64)
    t = float(temp_c)
    scaled = S64 / t
    m = scaled.max(axis=0, keepdims=True)
    lse = m + np.log(np.mean(np.exp(scaled - m), axis=0, keepdims=True) + 1e-12)
    return (S64 - float(beta_c) * t * lse).astype(np.float32)


def apply_col_bg_hub(
    S: np.ndarray,
    alpha: float = 0.10,
    mode: str = "mean",
    temp_c: float = 0.60,
    kfrac: float = 0.05,
) -> np.ndarray:
    """Optional pool-local column background / hubness calibration (cavity-safe)."""
    if alpha == 0.0:
        return np.asarray(S, dtype=np.float32).copy()
    S64 = np.asarray(S, dtype=np.float64)
    nq = S64.shape[0]
    if mode == "mean":
        # Exact leave-self-out column mean
        col_sum = S64.sum(axis=0, keepdims=True)
        bg = (col_sum - S64) / max(nq - 1, 1)
        return (S64 - float(alpha) * bg).astype(np.float32)
    elif mode == "median":
        bg = np.median(S64, axis=0, keepdims=True)
        return (S64 - float(alpha) * bg).astype(np.float32)
    elif mode == "cavity_lse":
        t = float(temp_c)
        lse_cav = _cavity_col_lse(S64 / t) - np.log(max(nq - 1, 1))
        return (S64 - float(alpha) * t * lse_cav).astype(np.float32)
    elif mode == "topk":
        k = max(1, int(round(float(kfrac) * nq)))
        col = np.partition(S64, nq - k, axis=0)[-k:, :].mean(axis=0, keepdims=True)
        return (S64 - float(alpha) * col).astype(np.float32)
    elif mode == "dual_sm":
        return apply_dual_softmax(S64, temp_c=temp_c, beta_c=alpha)
    else:
        raise ValueError(f"Unknown col_bg_hub mode: {mode}")


# ---------------------------------------------------------------------------
# 1. Method 1 — Unbalanced Sinkhorn-Knopp Entropic Optimal Transport (UOT)
# ---------------------------------------------------------------------------

def apply_uot_kl(
    S: np.ndarray,
    eps: float = 0.35,
    tau_c: float = 0.50,
    cap: float = 1.0,
    n_iter: int = 15,
    onesided: bool = True,
    damp: float = 1.0,
    gamma: float = 1.0,
    cavity_readout: bool = False,
    cap_mode: str = "abs",
) -> np.ndarray:
    """Semi-Unbalanced Sinkhorn-Knopp Optimal Transport with exact row simplex (sum_c P_qc = 1)
    and KL-divergence column penalty tau_c against capacity `cap`.

    Objective (onesided=True):
        min_{P >= 0, P 1 = 1, u <= cap} <-S, P> + eps * H(P) + tau_c * KL(P^T 1 || u)
    Exact log-domain proximal Sinkhorn updates:
        Row step : f_q = -eps * log sum_c exp((S_qc + g_c) / eps)
        Col step : log_m_tilde_c = log sum_q exp((S_qc + f_q) / eps)
                   g_target = -(tau_c / (tau_c + eps)) * eps * (log_m_tilde_c - log(b_c))
                   if onesided: g_target = min(0, g_target)
                   g <- (1 - damp) * g + damp * g_target

    Args:
        eps           : Entropic regularization temperature.
        tau_c         : KL marginal relaxation weight (larger = stricter capacity cap).
        cap           : Column mass capacity. If cap_mode=='ratio', scaled by nq/nC.
        n_iter        : Number of Sinkhorn iterations.
        onesided      : True => conic upper bound (never rewards unused columns with m_c < cap).
                        False => standard Chizat two-sided KL-UOT.
        damp          : Damping factor in (0, 1] for g updates.
        gamma         : Output scaling of column dual potential g (1.0 = exact OT dual).
        cavity_readout: If True, recomputes final penalty per (q, c) from leave-self-out
                        column mass m_{c\\q} = m_c - P_{qc} so an uncontested query is not
                        self-penalized even when cap < 1.0.
    """
    if gamma == 0.0 or tau_c <= 0.0 or n_iter <= 0:
        return np.asarray(S, dtype=np.float32).copy()

    S64 = np.asarray(S, dtype=np.float64)
    nq, nC = S64.shape
    e = float(eps)
    tc = float(tau_c)
    b = float(cap) * (nq / nC) if cap_mode == "ratio" else float(cap)
    log_b = np.log(max(b, 1e-12))
    alpha = tc / (tc + e)
    d = float(damp)

    g = np.zeros(nC, dtype=np.float64)
    f = np.zeros(nq, dtype=np.float64)

    for _ in range(int(n_iter)):
        # Exact row normalization: sum_c P_qc = 1
        Z_row = (S64 + g[None, :]) / e
        f = -e * _logsumexp_rows(Z_row)[:, 0]

        # Column mass without g: log_m_tilde_c = log sum_q exp((S_qc + f_q) / e)
        Z_col = (S64 + f[:, None]) / e
        mc_max = Z_col.max(axis=0)
        log_m_tilde = mc_max + np.log(np.exp(Z_col - mc_max[None, :]).sum(axis=0))

        g_tgt = -alpha * e * (log_m_tilde - log_b)
        if onesided:
            g_tgt = np.minimum(0.0, g_tgt)
        g = (1.0 - d) * g + d * g_tgt

    if cavity_readout:
        # Compute converged P and leave-self-out column mass m_{c\q}
        Z_fin = (S64 + f[:, None] + g[None, :]) / e
        P = np.exp(Z_fin)
        P /= P.sum(axis=1, keepdims=True)
        m_tot = P.sum(axis=0, keepdims=True)
        m_cav = np.maximum(m_tot - P, 1e-12)
        # Penalty proportional to excess cavity mass over (cap - 1) or soft KL excess
        g_cav = -tc * np.log(m_cav / max(b, 1e-12))
        if onesided:
            g_cav = np.minimum(0.0, g_cav)
        return (S64 + float(gamma) * g_cav).astype(np.float32)

    return (S64 + float(gamma) * g[None, :]).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Method 2 — Exact Factor-Graph Multiplicity-Prior Belief Propagation (BP)
# ---------------------------------------------------------------------------

def apply_bp_mult(
    S: np.ndarray,
    tau: float = 0.35,
    rho2: float = 0.12,
    rho3: float | None = None,
    n_iter: int = 8,
    damp: float = 0.5,
    gamma: float = 1.0,
    u_clip: float = 40.0,
) -> np.ndarray:
    r"""Exact Closed-Form Factor-Graph Sum-Product Belief Propagation with Multiplicity Prior.

    Graphical model:
        P(y_1..y_nq) proportional to  prod_q exp(S_{q, y_q} / tau) * prod_c w(m_c)
    where m_c = #{q : y_q = c} and:
        w(0) = 1, w(1) = 1, w(2) = rho2, w(k) = rho2 * rho3^(k-2) for k >= 2.

    Special cases:
        - rho2 -> 0+ : Exact Bayati-Shah-Sharma 1-to-1 bipartite matching BP.
        - rho2 = rho3 = rho : Closed-form geometric multiplicity BP:
              v_{c->q} = rho / (rho + (1 - rho) * (1 - r0_{c\q})),
              log r0_{c\q} = -sum_{q' != q} softplus(log(rho) + log u_{q'->c}).
        - rho2 != rho3 : Closed-form 2-parameter multiplicity BP (distinct 2-repeat vs 3+ repeat priors).
        - rho2 = rho3 = 1 : Identity (no competition).

    Returns marginal log-belief scaled back to score units:
        S_out[q, c] = S[q, c] + gamma * tau * log v_{c->q}.
    """
    if gamma == 0.0 or n_iter <= 0 or (rho2 >= 1.0 and (rho3 is None or rho3 >= 1.0)):
        return np.asarray(S, dtype=np.float32).copy()

    S64 = np.asarray(S, dtype=np.float64)
    t = float(tau)
    r2 = float(np.clip(rho2, 1e-9, 1.0))
    r3 = r2 if rho3 is None else float(np.clip(rho3, 1e-9, 1.0))
    one_param = abs(r2 - r3) < 1e-12
    log_r2 = np.log(r2)
    log_r3 = np.log(r3)
    lam = float(damp)
    uc = float(u_clip)

    U_unary = S64 / t
    # Log candidate-to-query messages L[q, c] = log v_{c->q} <= 0
    L = np.zeros_like(S64, dtype=np.float64)

    for _ in range(int(n_iter)):
        # 1. Exact query-to-candidate cavity log-odds:
        #    log u_{q->c} = S_{qc}/tau - log sum_{c' != c} exp(S_{qc'}/tau + L_{qc'})
        B = U_unary + L
        Z_excl = _cavity_row_lse(B)
        log_u = np.clip(U_unary - Z_excl, -uc, uc)

        # 2. Exact candidate-to-query message log v_{c->q}
        if one_param:
            # t_qc = -softplus(log_r2 + log_u_qc) <= 0
            T = -_softplus(log_r2 + log_u)
            log_r0 = _cavity_col_sum_nonpos(T)
            # 1 - r0 = -expm1(log_r0) >= 0 (exact near r0=1)
            one_minus_r0 = np.maximum(0.0, -np.expm1(log_r0))
            den = r2 + (1.0 - r2) * one_minus_r0
            log_v = log_r2 - np.log(np.maximum(den, 1e-300))
        else:
            T = -_softplus(log_r3 + log_u)
            log_r0 = _cavity_col_sum_nonpos(T)
            log_U_cav = _cavity_col_lse(log_u)
            r0 = np.exp(log_r0)
            # r1 = exp(log_r0 + log_U_cav) <= 1 / r3
            r1 = np.exp(np.minimum(log_r0 + log_U_cav, 20.0))
            one_minus_r0 = np.maximum(0.0, -np.expm1(log_r0))
            rem = np.maximum(0.0, 1.0 - r0 - r3 * r1)
            num = r3 * (r2 * one_minus_r0 + r3 * r0)
            den = r2 * rem + (r3 * r3) * (r0 + r1)
            log_v = np.log(np.maximum(num, 1e-300)) - np.log(np.maximum(den, 1e-300))

        # Clamp log_v <= 0 (multiplicity penalty cannot reward collisions when r2, r3 <= 1)
        log_v = np.minimum(0.0, log_v)
        L = (1.0 - lam) * L + lam * log_v

    return (S64 + float(gamma) * t * L).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Method 3 — Cavity Dual-Softmax & Confidence-Weighted Soft-Claiming
# ---------------------------------------------------------------------------

def apply_cavity_dualsm(
    S: np.ndarray,
    temp_c: float = 0.40,
    beta_c: float = 0.20,
    n_iter: int = 1,
    damp: float = 1.0,
    use_row_norm: bool = False,
    tau_r: float = 0.35,
) -> np.ndarray:
    """Exact Cavity (leave-self-out) Dual-Softmax, optionally iterated with damping.

    Fixes Dual-Softmax's self-inclusion bias:
        pen[q, c] = temp_c * log( (1/(nq-1)) * sum_{q' != q} exp(X[q', c] / temp_c) )
    If use_row_norm=True, replaces raw S[q', c] in the column LSE with row-log-softmax
    log P[q', c] (so only queries that actually prefer c contribute to c's competition!).
    """
    if beta_c == 0.0 or n_iter <= 0:
        return np.asarray(S, dtype=np.float32).copy()

    S0 = np.asarray(S, dtype=np.float64)
    nq = S0.shape[0]
    t = float(temp_c)
    bc = float(beta_c)
    d = float(damp)
    log_denom = np.log(max(nq - 1, 1))

    S_cur = S0.copy()
    for _ in range(int(n_iter)):
        if use_row_norm:
            tr = float(tau_r)
            log_p = (S_cur / tr) - _logsumexp_rows(S_cur / tr)
            lse_cav = _cavity_col_lse(log_p * (tr / t)) - log_denom
        else:
            lse_cav = _cavity_col_lse(S_cur / t) - log_denom
        S_tgt = S0 - bc * t * lse_cav
        S_cur = (1.0 - d) * S_cur + d * S_tgt

    return S_cur.astype(np.float32)


def apply_cw_soft_claim(
    S: np.ndarray,
    tau: float = 0.35,
    beta: float = 0.80,
    conf_pow: float = 1.0,
    margin_m0: float | None = None,
    margin_scale: float = 0.40,
    pen_mode: str = "log1p",
    kappa: float = 3.0,
    cap_thresh: float = 0.0,
    n_iter: int = 3,
    damp: float = 0.6,
) -> np.ndarray:
    """Confidence-Weighted Iterative Cavity Soft-Claiming.

    At each iteration:
      1. P = softmax(S_cur / tau, axis=1)
      2. Confidence weight w_q:
           - if margin_m0 is None: w_q = (max_c P_{qc}) ** conf_pow
           - else                : w_q = sigmoid((margin_q - margin_m0) / margin_scale) * (max_c P_{qc}) ** conf_pow
      3. Cavity claim mass of OTHER queries on candidate c:
           M_{c\\q} = sum_{q' != q} w_{q'} * P_{q'c}
      4. Smooth penalty:
           - 'log1p'  : beta * log(1 + kappa * max(0, M_{c\\q} - cap_thresh))
           - 'linear' : beta * max(0, M_{c\\q} - cap_thresh)
           - 'power'  : beta * (max(0, M_{c\\q} - cap_thresh) ** 0.5)
      5. Damped fixed-point update: S_cur <- (1 - damp) * S_cur + damp * (S0 - pen)
    """
    if beta == 0.0 or n_iter <= 0:
        return np.asarray(S, dtype=np.float32).copy()

    S0 = np.asarray(S, dtype=np.float64)
    t = float(tau)
    b = float(beta)
    cp = float(conf_pow)
    kp = float(kappa)
    ct = float(cap_thresh)
    d = float(damp)

    S_cur = S0.copy()
    for _ in range(int(n_iter)):
        P = _softmax_rows(S_cur, t)
        pmax = P.max(axis=1)
        w = np.power(np.clip(pmax, 1e-12, 1.0), cp) if cp > 0.0 else np.ones_like(pmax)
        if margin_m0 is not None:
            top2 = np.partition(S_cur, -2, axis=1)[:, -2:]
            marg = top2[:, 1] - top2[:, 0]
            sig = 1.0 / (1.0 + np.exp(-np.clip((marg - float(margin_m0)) / max(float(margin_scale), 1e-6), -30.0, 30.0)))
            w = w * sig

        WP = w[:, None] * P
        col_tot = WP.sum(axis=0, keepdims=True)
        M_cav = np.maximum(0.0, col_tot - WP)
        excess = np.maximum(0.0, M_cav - ct)

        if pen_mode == "log1p":
            pen = b * np.log1p(kp * excess)
        elif pen_mode == "linear":
            pen = b * excess
        elif pen_mode == "power":
            pen = b * np.sqrt(excess)
        else:
            raise ValueError(f"Unknown pen_mode: {pen_mode}")

        S_tgt = S0 - pen
        S_cur = (1.0 - d) * S_cur + d * S_tgt

    return S_cur.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Method 4 — Pool-Adaptive Singleton-Rate Estimator & Safe Margin Blend
# ---------------------------------------------------------------------------

def estimate_pool_collision_stats(
    S: np.ndarray,
    tau_est: float = 0.25,
    p_thr: float = 0.75,
) -> dict[str, float]:
    """Purely label-free estimation of a pool's repeat/collision rate from S alone."""
    S64 = np.asarray(S, dtype=np.float64)
    nq, nC = S64.shape
    P = _softmax_rows(S64, tau_est)
    pmax = P.max(axis=1)
    top1 = S64.argmax(axis=1)

    hi = pmax >= float(p_thr)
    n_hi = int(hi.sum())
    if n_hi >= 20:
        t_hi = top1[hi]
        u_hi, c_hi = np.unique(t_hi, return_counts=True)
        r_coll_hi = 1.0 - (len(u_hi) / float(n_hi))
        r2_emp = float((c_hi >= 2).sum()) / max(float((c_hi == 1).sum()), 1.0)
        # Expected multiplicity among hi queries
        dup_q_frac_hi = float(c_hi[c_hi >= 2].sum()) / float(n_hi)
    else:
        u_all, c_all = np.unique(top1, return_counts=True)
        r_coll_hi = 1.0 - (len(u_all) / float(nq))
        r2_emp = float((c_all >= 2).sum()) / max(float((c_all == 1).sum()), 1.0)
        dup_q_frac_hi = float(c_all[c_all >= 2].sum()) / float(nq)

    # Also continuous soft-collision index: sum_c max(0, m_c - 1) / sum_c m_c (purely smooth!)
    # Wait: even better, expected pairwise collision sum_c sum_{q != q'} P_{qc} P_{q'c} / sum_q sum_c P_{qc}^2
    col_p = P.sum(axis=0)
    col_p2 = (P * P).sum(axis=0)
    soft_pair_coll = float((col_p * col_p - col_p2).sum()) / max(float(col_p2.sum()), 1e-9)
    # Soft excess mass over 1 per column, normalized by nq
    soft_excess_rate = float(np.maximum(0.0, col_p - 1.0).sum()) / float(nq)

    return dict(
        nq=float(nq),
        nC=float(nC),
        density=float(nq) / float(nC),
        n_hi=float(n_hi),
        hi_frac=float(n_hi) / float(nq),
        r_coll_hi=float(r_coll_hi),
        r2_emp=float(r2_emp),
        dup_q_frac_hi=float(dup_q_frac_hi),
        soft_pair_coll=float(soft_pair_coll),
        soft_excess_rate=float(soft_excess_rate),
    )


def apply_pool_adaptive(
    S: np.ndarray,
    base_method: str = "bp_mult",
    tau: float = 0.35,
    rho2_min: float = 0.04,
    rho2_max: float = 0.55,
    coll_gain: float = 1.5,
    rho3_ratio: float = 1.0,
    n_iter: int = 8,
    damp: float = 0.5,
    gamma: float = 1.0,
    stat_key: str = "soft_pair_coll",
    pre_bg_alpha: float = 0.0,
    pre_bg_mode: str = "cavity_lse",
    pre_bg_temp: float = 0.50,
    safe_margin_thr: float | None = None,
    safe_margin_scale: float = 0.30,
) -> np.ndarray:
    """Pool-Adaptive Stage-3 inference:
      1. Optional mild cavity background hubness calibration.
      2. Label-free collision-rate estimation from S -> adapts rho2 (or beta) smoothly.
      3. Runs BP / UOT / CW-SC with the pool-adapted parameter.
      4. Optional high-margin safety guard (smoothly attenuates delta on ultra-high-margin rows).
    """
    S0 = np.asarray(S, dtype=np.float64)
    S_work = S0
    if pre_bg_alpha > 0.0:
        S_work = apply_col_bg_hub(S0, alpha=pre_bg_alpha, mode=pre_bg_mode, temp_c=pre_bg_temp).astype(np.float64)

    stats = estimate_pool_collision_stats(S_work, tau_est=min(float(tau), 0.30), p_thr=0.75)
    c_val = float(stats[stat_key])

    if base_method == "bp_mult":
        rho2_adapt = float(np.clip(float(rho2_min) + float(coll_gain) * c_val, float(rho2_min), float(rho2_max)))
        rho3_adapt = float(np.clip(rho2_adapt * float(rho3_ratio), 1e-6, 1.0))
        S_out = apply_bp_mult(
            S_work, tau=tau, rho2=rho2_adapt, rho3=rho3_adapt,
            n_iter=n_iter, damp=damp, gamma=gamma,
        ).astype(np.float64)
    elif base_method == "uot_kl":
        # Higher collision rate -> softer tau_c (less strict 1-to-1) and/or higher cap
        tau_c_adapt = float(np.clip(float(rho2_max) / (1.0 + float(coll_gain) * c_val), float(rho2_min), float(rho2_max)))
        S_out = apply_uot_kl(
            S_work, eps=tau, tau_c=tau_c_adapt, cap=1.0,
            n_iter=n_iter, onesided=True, damp=damp, gamma=gamma,
        ).astype(np.float64)
    elif base_method == "cw_soft_claim":
        beta_adapt = float(np.clip(float(rho2_max) / (1.0 + float(coll_gain) * c_val), float(rho2_min), float(rho2_max)))
        S_out = apply_cw_soft_claim(
            S_work, tau=tau, beta=beta_adapt, conf_pow=1.0,
            pen_mode="log1p", kappa=3.0, n_iter=n_iter, damp=damp,
        ).astype(np.float64)
    else:
        raise ValueError(f"Unknown base_method for pool_adaptive: {base_method}")

    if safe_margin_thr is not None:
        top2 = np.partition(S_work, -2, axis=1)[:, -2:]
        marg = top2[:, 1] - top2[:, 0]
        # Gate approaches 1 when marg << thr, and 0 when marg >> thr
        gate = 1.0 / (1.0 + np.exp(np.clip((marg - float(safe_margin_thr)) / max(float(safe_margin_scale), 1e-6), -30.0, 30.0)))
        S_out = S_work + gate[:, None] * (S_out - S_work)

    return S_out.astype(np.float32)


# ---------------------------------------------------------------------------
# Unified Dispatcher (supports single methods + factorized pipelines)
# ---------------------------------------------------------------------------

def apply_stage3(S: np.ndarray, cfg: dict) -> np.ndarray:
    """Unified dispatcher for all Stage-3 methods (single pool [nq, nC])."""
    method = cfg.get("method", "none")
    if method == "none":
        return np.asarray(S, dtype=np.float32).copy()
    elif method == "dual_softmax":
        return apply_dual_softmax(
            S,
            temp_c=float(cfg.get("temp_c", 0.40)),
            beta_c=float(cfg.get("beta_c", 0.20)),
        )
    elif method == "col_bg_hub":
        return apply_col_bg_hub(
            S,
            alpha=float(cfg.get("alpha", 0.10)),
            mode=str(cfg.get("mode", "cavity_lse")),
            temp_c=float(cfg.get("temp_c", 0.50)),
            kfrac=float(cfg.get("kfrac", 0.05)),
        )
    elif method == "uot_kl":
        return apply_uot_kl(
            S,
            eps=float(cfg.get("eps", 0.35)),
            tau_c=float(cfg.get("tau_c", 0.50)),
            cap=float(cfg.get("cap", 1.0)),
            n_iter=int(cfg.get("n_iter", 15)),
            onesided=bool(cfg.get("onesided", True)),
            damp=float(cfg.get("damp", 1.0)),
            gamma=float(cfg.get("gamma", 1.0)),
            cavity_readout=bool(cfg.get("cavity_readout", False)),
            cap_mode=str(cfg.get("cap_mode", "abs")),
        )
    elif method == "bp_mult":
        return apply_bp_mult(
            S,
            tau=float(cfg.get("tau", 0.35)),
            rho2=float(cfg.get("rho2", 0.12)),
            rho3=cfg.get("rho3", None),
            n_iter=int(cfg.get("n_iter", 8)),
            damp=float(cfg.get("damp", 0.5)),
            gamma=float(cfg.get("gamma", 1.0)),
            u_clip=float(cfg.get("u_clip", 40.0)),
        )
    elif method == "cavity_dualsm":
        return apply_cavity_dualsm(
            S,
            temp_c=float(cfg.get("temp_c", 0.40)),
            beta_c=float(cfg.get("beta_c", 0.20)),
            n_iter=int(cfg.get("n_iter", 1)),
            damp=float(cfg.get("damp", 1.0)),
            use_row_norm=bool(cfg.get("use_row_norm", False)),
            tau_r=float(cfg.get("tau_r", 0.35)),
        )
    elif method == "cw_soft_claim":
        return apply_cw_soft_claim(
            S,
            tau=float(cfg.get("tau", 0.35)),
            beta=float(cfg.get("beta", 0.80)),
            conf_pow=float(cfg.get("conf_pow", 1.0)),
            margin_m0=cfg.get("margin_m0", None),
            margin_scale=float(cfg.get("margin_scale", 0.40)),
            pen_mode=str(cfg.get("pen_mode", "log1p")),
            kappa=float(cfg.get("kappa", 3.0)),
            cap_thresh=float(cfg.get("cap_thresh", 0.0)),
            n_iter=int(cfg.get("n_iter", 3)),
            damp=float(cfg.get("damp", 0.6)),
        )
    elif method == "pool_adaptive":
        return apply_pool_adaptive(
            S,
            base_method=str(cfg.get("base_method", "bp_mult")),
            tau=float(cfg.get("tau", 0.35)),
            rho2_min=float(cfg.get("rho2_min", 0.04)),
            rho2_max=float(cfg.get("rho2_max", 0.55)),
            coll_gain=float(cfg.get("coll_gain", 1.5)),
            rho3_ratio=float(cfg.get("rho3_ratio", 1.0)),
            n_iter=int(cfg.get("n_iter", 8)),
            damp=float(cfg.get("damp", 0.5)),
            gamma=float(cfg.get("gamma", 1.0)),
            stat_key=str(cfg.get("stat_key", "soft_pair_coll")),
            pre_bg_alpha=float(cfg.get("pre_bg_alpha", 0.0)),
            pre_bg_mode=str(cfg.get("pre_bg_mode", "cavity_lse")),
            pre_bg_temp=float(cfg.get("pre_bg_temp", 0.50)),
            safe_margin_thr=cfg.get("safe_margin_thr", None),
            safe_margin_scale=float(cfg.get("safe_margin_scale", 0.30)),
        )
    elif method == "pipeline":
        S_cur = np.asarray(S, dtype=np.float32).copy()
        for step_cfg in cfg["steps"]:
            S_cur = apply_stage3(S_cur, step_cfg)
        return S_cur
    elif method == "blend":
        # Weighted score blend of multiple Stage-3 outputs
        S_acc = np.zeros_like(S, dtype=np.float64)
        w_sum = 0.0
        for w, sub_cfg in cfg["components"]:
            S_acc += float(w) * apply_stage3(S, sub_cfg).astype(np.float64)
            w_sum += float(w)
        return (S_acc / max(w_sum, 1e-12)).astype(np.float32)
    else:
        raise ValueError(f"Unknown Stage-3 method: {method}")
