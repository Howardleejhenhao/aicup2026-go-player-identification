"""Regularized non-negative Simplex ensembling and residual diversity diagnostics.

Designed strictly for s31 OOF weight locking (zero s32 peeking) and direct reuse in v12_ultra.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    v = np.asarray(v, dtype=np.float64)
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    w = np.maximum(v - theta, 0.0)
    return w / w.sum()


def compute_residual_corr_matrix(deltas: Dict[str, np.ndarray], names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Compute pairwise Pearson correlation of centered Top-K residual deltas across models."""
    vecs = {}
    for nm in names:
        d = deltas[nm].astype(np.float64)
        d = d - d.mean(axis=1, keepdims=True)
        vecs[nm] = d.reshape(-1)
    out: Dict[str, Dict[str, float]] = {}
    for a in names:
        out[a] = {}
        for b in names:
            c = float(np.corrcoef(vecs[a], vecs[b])[0, 1])
            out[a][b] = round(c, 4)
    return out


def fit_simplex_nll_weights(
    s_base: np.ndarray,
    y_pos: np.ndarray,
    delta_list: Sequence[np.ndarray],
    reg_l2_uniform: float = 0.02,
    reg_entropy: float = 0.0,
    min_weight: float = 0.0,
) -> Tuple[np.ndarray, float, float, float]:
    """Optimize non-negative Simplex weights w (sum=1, w_i >= min_weight) + global scale alpha
    + base temperature tau by minimizing Top-K listwise NLL + uniform-prior / entropy regularization.

    Returns (w_simplex, alpha, tau, pure_nll).
    """
    m = y_pos >= 0
    S0 = s_base[m].astype(np.float64)
    y = y_pos[m].astype(np.int64)
    rows = np.arange(len(y))
    M = len(delta_list)
    Ds = np.stack(
        [(d[m].astype(np.float64) - d[m].astype(np.float64).mean(axis=1, keepdims=True)) for d in delta_list],
        axis=0,
    )
    u = np.full(M, 1.0 / M, dtype=np.float64)

    def unpack(theta: np.ndarray):
        z = theta[:M]
        z = z - z.max()
        p = np.exp(z)
        p = p / p.sum()
        if min_weight > 0.0:
            p = min_weight + (1.0 - M * min_weight) * p
        alpha = float(np.exp(np.clip(theta[M], -2.0, 1.5)))
        tau = float(np.exp(np.clip(theta[M + 1], -1.5, 2.0)))
        return p, alpha, tau

    def obj(theta: np.ndarray) -> float:
        w, alpha, tau = unpack(theta)
        d_blend = np.tensordot(w, Ds, axes=(0, 0))
        L = tau * (S0 + alpha * d_blend)
        nll = float(np.mean(logsumexp(L, axis=1) - L[rows, y]))
        pen = reg_l2_uniform * float(np.sum((w - u) ** 2))
        if reg_entropy > 0.0:
            ent = -float(np.sum(w * np.log(np.clip(w, 1e-12, 1.0))))
            pen += reg_entropy * (np.log(M) - ent)
        return nll + pen

    theta0 = np.zeros(M + 2, dtype=np.float64)
    theta0[M] = 0.0
    theta0[M + 1] = 0.3
    res = minimize(obj, theta0, method="BFGS", options={"maxiter": 200, "gtol": 1e-6})
    w, alpha, tau = unpack(res.x)

    d_blend = np.tensordot(w, Ds, axes=(0, 0))
    L = tau * (S0 + alpha * d_blend)
    pure_nll = float(np.mean(logsumexp(L, axis=1) - L[rows, y]))
    return w, alpha, tau, pure_nll
