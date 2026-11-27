"""Query-Aware Adaptive Belief Propagation (QA-ebBP) — Reusable Zero-Leakage Stage-3 Module.

Designed for direct reuse on LOCKED_SMOOTH_ENS, v11_plus, and future v12_ultra (846k games).
Zero query labels used anywhere:
  - Query-to-Query embedding space & PLDA fitted STRICTLY on candidate games of the pool.
  - Collision-conditioned embedding gate (`cond_emb_r2`): restricts twin detection to colliding
    query pairs (posterior overlap pdot >= p_cut), scores same-player evidence using candidate-only
    7-pillar cross-color NAP 2-query PLDA LLR (trimmed global z-score, zero score-circularity!),
    gates softly by pool empirical collision rate r2_emp, and enforces sparse cutoff (min_cut)
    to eliminate background tail leakage.
  - Exact identity degeneration: when S_qq == 0 (or S_qq_emb == 0, or beta_mask == 0 and gamma_att == 0),
    reduces bit-for-bit (max_abs_diff < 1e-12) to locked ebBP.
  - Deterministic (det_diff == 0.0) and permutation-equivariant w.r.t. both query and candidate order.
"""
from __future__ import annotations

import os
import sys
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
STAGE3_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-stage3-uot-bp", "player_id", "stage3_uot_bp")
JOINT_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-joint-emb", "player_id", "joint_emb")

for _p in (STAGE3_DIR, JOINT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common_joint as CJ  # noqa: E402
from stage3_algos import (  # noqa: E402
    _cavity_col_lse,
    _cavity_col_sum_nonpos,
    _cavity_row_lse,
    _softmax_rows,
    _softplus,
    estimate_pool_collision_stats,
)

# Exact locked ebBP config from exp-stage3-uot-bp (online #14 / 0.798167 on LOCKED_SMOOTH_ENS)
CFG_EBBP_LOCKED = dict(
    tau=0.25,
    rho2_min=0.02,
    rho2_max=0.80,
    coll_gain=1.0,
    rho3_ratio=1.0,
    n_iter=12,
    damp=0.5,
    gamma=1.0,
    stat_key="r2_emp",
    u_clip=40.0,
)

# 7-pillar preset: 6P_withSeq3 + Stylo-v2 dna_comb
PILLAR_PRESET_7P = dict(
    v6_A=1.0,
    v6_seq=1.1,
    stylo_full=1.2,
    stylo_inv=0.9,
    g4=0.8,
    g2a_full=1.3,
    g2a_mp=1.5,
    g2a_inv=1.2,
    g2a_lda=0.7,
    tacseq=1.0,
    seq3=0.7,
    stylo_v2_dna=1.4,
)


def _l2_rows(X: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(nrm, 1e-8)


def _exact_plda_two_query_llr(
    mq: np.ndarray,
    q_lens: np.ndarray,
    mu0: np.ndarray,
    Sw: np.ndarray,
    Sb: np.ndarray,
    min_el: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical 2-query Gaussian PLDA Same-Player Log-Likelihood Ratio (LLR)."""
    ew, Uw = np.linalg.eigh(0.5 * (Sw + Sw.T))
    ew = np.clip(ew, 1e-8, None)
    Sw_isqrt = (Uw * (1.0 / np.sqrt(ew))) @ Uw.T
    Sb_w = Sw_isqrt @ Sb @ Sw_isqrt
    el, Q = np.linalg.eigh(0.5 * (Sb_w + Sb_w.T))
    el = np.clip(el, 0.0, None)

    W_orth = Sw_isqrt @ Q
    Z = (mq - mu0[None, :]) @ W_orth

    snr_w = np.sqrt(el / (el + 1.0))
    Z_disc = _l2_rows(Z * snr_w[None, :])
    wcos = Z_disc @ Z_disc.T
    np.fill_diagonal(wcos, 0.0)

    keep = el > min_el
    Zk = Z[:, keep]
    sk = el[keep]
    nq = len(q_lens)
    llr = np.zeros((nq, nq), dtype=np.float64)

    uniq_n = np.unique(q_lens)
    idx_by_n = {int(n): np.flatnonzero(q_lens == n) for n in uniq_n}
    v_by_n = {int(n): sk + 1.0 / float(n) for n in uniq_n}
    u_by_n = {int(n): Zk[idx_by_n[int(n)]] / np.sqrt(v_by_n[int(n)])[None, :] for n in uniq_n}

    for i_a, na in enumerate(uniq_n):
        na = int(na)
        ia = idx_by_n[na]
        va = v_by_n[na]
        ua = u_by_n[na]
        ua2 = ua * ua
        for nb in uniq_n[i_a:]:
            nb = int(nb)
            ib = idx_by_n[nb]
            vb = v_by_n[nb]
            ub = u_by_n[nb]
            ub2 = ub * ub

            rho = np.clip(sk / np.sqrt(va * vb), 0.0, 1.0 - 1e-7)
            rho2 = rho * rho
            omr2 = 1.0 - rho2
            c_const = -0.5 * float(np.sum(np.log(omr2)))
            w_cross = rho / omr2
            w_self = 0.5 * rho2 / omr2

            cross_term = (ua * w_cross[None, :]) @ ub.T
            self_a = (ua2 @ w_self)[:, None]
            self_b = (ub2 @ w_self)[None, :]
            blk = c_const + cross_term - self_a - self_b

            llr[np.ix_(ia, ib)] = blk
            if na != nb:
                llr[np.ix_(ib, ia)] = blk.T

    np.fill_diagonal(llr, 0.0)
    return llr, wcos


def _fit_cand_plda_params(
    X: np.ndarray,
    c_p: np.ndarray,
    scol_p: np.ndarray,
    shrink: float = 0.40,
    shrink_b: float = 0.25,
    lam_bal: float = 0.5,
    extra_Sw: np.ndarray | None = None,
    extra_Sw_gamma: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Gaussian PLDA (mu0, Sw, Sb) STRICTLY on candidate games C_1..C_{nC}."""
    nC, nc = c_p.shape
    d = X.shape[1]
    Cg = X[c_p]
    c_scol = scol_p[c_p]
    mc_raw, mc = CJ._color_balanced_cand_means(Cg, c_scol, lam=lam_bal)

    dev = (Cg - mc_raw[:, None, :]).reshape(-1, d)
    Sw = (dev.T @ dev) / max(len(dev) - nC, 1)
    if extra_Sw is not None and extra_Sw_gamma > 0.0:
        Sw = Sw + extra_Sw_gamma * extra_Sw
    Sw = 0.5 * (Sw + Sw.T)
    Sw = (1.0 - shrink) * Sw + shrink * (np.trace(Sw) / d) * np.eye(d)

    mu0 = mc.mean(axis=0)
    Sb = np.cov(mc.T) - Sw / nc
    w_, U = np.linalg.eigh(0.5 * (Sb + Sb.T))
    Sb = (U * np.clip(w_, 1e-4 * max(float(w_.max()), 1e-8), None)) @ U.T
    if shrink_b > 0.0:
        Sb = (1.0 - shrink_b) * Sb + shrink_b * (np.trace(Sb) / d) * np.eye(d)
    return mu0, Sw, Sb


def _game_set2set_qq_lse(
    Z_games: np.ndarray,
    q_p_list: list[np.ndarray],
    tau: float = 0.20,
) -> np.ndarray:
    """Game-level set-to-set soft-max (logsumexp) cosine between two queries' game sets."""
    nq = len(q_p_list)
    q_lens = np.array([len(g) for g in q_p_list], dtype=np.int32)
    q_flat = np.concatenate(q_p_list)
    Zq = _l2_rows(Z_games[q_flat])
    G = Zq @ Zq.T
    offs = np.concatenate([[0], np.cumsum(q_lens)])
    out = np.zeros((nq, nq), dtype=np.float64)
    inv_t = 1.0 / float(tau)
    for i in range(nq):
        ai, bi = int(offs[i]), int(offs[i + 1])
        Gi = G[ai:bi]
        for j in range(i + 1, nq):
            aj, bj = int(offs[j]), int(offs[j + 1])
            blk = Gi[:, aj:bj]
            m1 = blk.max(axis=1)
            lse1 = m1 + tau * np.log(np.mean(np.exp((blk - m1[:, None]) * inv_t), axis=1))
            m2 = blk.max(axis=0)
            lse2 = m2 + tau * np.log(np.mean(np.exp((blk - m2[None, :]) * inv_t), axis=0))
            v = 0.5 * (float(lse1.mean()) + float(lse2.mean()))
            out[i, j] = v
            out[j, i] = v
    return out


def build_pool_query_affinity(
    emb_bundle: dict,
    cand_local_idx: np.ndarray,
    q_local_list: list[np.ndarray],
    joint_dim: int = 384,
    shrink: float = 0.40,
    shrink_b: float = 0.25,
    nap_gamma: float = 0.50,
    include_s2s: bool = True,
) -> dict[str, np.ndarray]:
    """Build strictly candidate-only fitted Query-to-Query affinity matrices for a single pool."""
    nC, nc = cand_local_idx.shape
    c_flat = cand_local_idx.reshape(-1)
    q_flat = np.concatenate(q_local_list) if len(q_local_list) else np.empty(0, np.int64)
    uniq, inv = np.unique(np.concatenate([c_flat, q_flat]), return_inverse=True)
    c_p = inv[: len(c_flat)].reshape(nC, nc)
    q_p_flat = inv[len(c_flat) :]
    q_lens = np.array([len(q) for q in q_local_list], dtype=np.int32)
    q_offs = np.concatenate([[0], np.cumsum(q_lens[:-1])])
    q_p_list = [q_p_flat[o : o + l] for o, l in zip(q_offs, q_lens)]

    M = len(uniq)
    cand_mask = np.zeros(M, dtype=bool)
    cand_mask[c_p.reshape(-1)] = True
    scol_p = emb_bundle["scol"][uniq]

    blocks = emb_bundle["blocks"]
    masks = emb_bundle["masks"]

    parts = []
    for bname, w_b in PILLAR_PRESET_7P.items():
        if bname not in blocks:
            continue
        Xb = blocks[bname][uniq].astype(np.float32)
        if bname in masks:
            bm = masks[bname][uniq]
            valid_c = cand_mask & bm
            if valid_c.sum() < 10:
                continue
            mu_b = Xb[valid_c].mean(axis=0, keepdims=True)
            Xb = Xb - mu_b
            Xb[~bm] = 0.0
            rms = float(np.sqrt(np.mean(np.sum(Xb[valid_c] ** 2, axis=1)))) + 1e-8
        else:
            mu_b = Xb[cand_mask].mean(axis=0, keepdims=True)
            Xb = Xb - mu_b
            rms = float(np.sqrt(np.mean(np.sum(Xb[cand_mask] ** 2, axis=1)))) + 1e-8
        parts.append(Xb * np.float32(np.sqrt(float(w_b)) / rms))

    X_cat = np.concatenate(parts, axis=1)
    X_joint = CJ._rsvd_project_cand(X_cat, cand_mask, joint_dim, n_iter=2, seed=42)
    X_joint = CJ._l2(X_joint).astype(np.float64)

    X_cc, S_dBW_cc = CJ._apply_cross_color_procrustes(X_joint, c_p, scol_p, mode="center_only")
    mu0, Sw, Sb = _fit_cand_plda_params(
        X_cc, c_p, scol_p,
        shrink=shrink, shrink_b=shrink_b, lam_bal=0.5,
        extra_Sw=S_dBW_cc, extra_Sw_gamma=nap_gamma,
    )
    mq = CJ._color_balanced_query_means(X_cc, q_p_list, scol_p)
    jplda_llr, jplda_wcos = _exact_plda_two_query_llr(mq, q_lens, mu0, Sw, Sb)

    out = dict(
        jplda_llr=jplda_llr.astype(np.float32),
        jplda_wcos=jplda_wcos.astype(np.float32),
    )

    if include_s2s:
        ew, Uw = np.linalg.eigh(0.5 * (Sw + Sw.T))
        ew = np.clip(ew, 1e-8, None)
        Sw_isqrt = (Uw * (1.0 / np.sqrt(ew))) @ Uw.T
        el, Q = np.linalg.eigh(0.5 * (Sw_isqrt @ Sb @ Sw_isqrt + (Sw_isqrt @ Sb @ Sw_isqrt).T))
        el = np.clip(el, 0.0, None)
        W_disc = (Sw_isqrt @ Q) * np.sqrt(el / (el + 1.0))[None, :]
        Z_games = _l2_rows((X_cc - mu0[None, :]) @ W_disc)
        out["jplda_s2s"] = _game_set2set_qq_lse(Z_games, q_p_list, tau=0.20).astype(np.float32)

    if "stylo_v2_dna" in blocks:
        Xv2 = blocks["stylo_v2_dna"][uniq].astype(np.float64)
        mu_v2 = Xv2[cand_mask].mean(axis=0, keepdims=True)
        Xv2 = _l2_rows(Xv2 - mu_v2)
        Xv2_cc, S_dBW_v2 = CJ._apply_cross_color_procrustes(Xv2, c_p, scol_p, mode="center_only")
        mu0_v2, Sw_v2, Sb_v2 = _fit_cand_plda_params(
            Xv2_cc, c_p, scol_p,
            shrink=0.30, shrink_b=0.20, lam_bal=0.5,
            extra_Sw=S_dBW_v2, extra_Sw_gamma=0.50,
        )
        mq_v2 = CJ._color_balanced_query_means(Xv2_cc, q_p_list, scol_p)
        v2_llr, v2_wcos = _exact_plda_two_query_llr(mq_v2, q_lens, mu0_v2, Sw_v2, Sb_v2)
        out["stylov2_llr"] = v2_llr.astype(np.float32)
        out["stylov2_wcos"] = v2_wcos.astype(np.float32)

    return out


def compute_score_profile_affinity(
    S: np.ndarray,
    tau_s: float = 0.25,
) -> dict[str, np.ndarray]:
    """Strictly pool-internal score-profile query-query affinities from S [nq, nC]."""
    S64 = np.asarray(S, dtype=np.float64)
    nq, nC = S64.shape
    P = _softmax_rows(S64, float(tau_s))
    pdot = P @ P.T
    np.fill_diagonal(pdot, 0.0)
    score_llr = np.log(np.maximum(float(nC) * pdot, 1e-9))
    np.fill_diagonal(score_llr, 0.0)

    Sc = S64 - S64.mean(axis=1, keepdims=True)
    Sc = _l2_rows(Sc)
    score_cos = Sc @ Sc.T
    np.fill_diagonal(score_cos, 0.0)

    return dict(
        score_llr=score_llr.astype(np.float32),
        score_cos=score_cos.astype(np.float32),
        score_pdot=pdot.astype(np.float32),
    )


def trimmed_gnorm(M: np.ndarray, trim_top_frac: float = 0.02) -> np.ndarray:
    """Pool-internal, permutation-equivariant trimmed Global Z-Score over off-diagonal pairs."""
    X = np.asarray(M, dtype=np.float64)
    nq = X.shape[0]
    if nq <= 2:
        return np.zeros_like(X, dtype=np.float64)
    iu = np.triu_indices(nq, k=1)
    v = X[iu]
    n_keep = max(2, int(np.floor((1.0 - float(trim_top_frac)) * len(v))))
    bg = np.partition(v, n_keep - 1)[:n_keep]
    mu = float(bg.mean())
    sd = max(float(bg.std()), 1e-6)
    Z = (X - mu) / sd
    Z = 0.5 * (Z + Z.T)
    np.fill_diagonal(Z, 0.0)
    return Z


def trimmed_snorm(M: np.ndarray, trim_top_frac: float = 0.05) -> np.ndarray:
    """Pool-internal, permutation-equivariant trimmed Symmetric S-Norm."""
    X = np.asarray(M, dtype=np.float64)
    nq = X.shape[0]
    if nq <= 4:
        return np.zeros_like(X, dtype=np.float64)
    mask = ~np.eye(nq, dtype=bool)
    off = X[mask].reshape(nq, nq - 1)
    k_trim = max(1, int(np.floor(float(trim_top_frac) * (nq - 1))))
    n_keep = max(2, (nq - 1) - k_trim)
    part = np.partition(off, n_keep - 1, axis=1)[:, :n_keep]
    mu = part.mean(axis=1)
    sd = np.maximum(part.std(axis=1), 1e-6)
    Z_row = (X - mu[:, None]) / sd[:, None]
    Z = 0.5 * (Z_row + Z_row.T)
    np.fill_diagonal(Z, 0.0)
    return Z


def compute_twin_weights(
    S_qq: np.ndarray,
    thr: float = 1.5,
    temp: float = 0.4,
    min_cut: float = 0.35,
    top_k_mutual: int | None = None,
    row_cap: float | None = None,
) -> np.ndarray:
    """Map calibrated affinity S_qq [nq, nq] to sparse symmetric twin weight W_same in [0, 1]."""
    X = np.asarray(S_qq, dtype=np.float64)
    nq = X.shape[0]
    if np.max(np.abs(X)) == 0.0:
        return np.zeros((nq, nq), dtype=np.float64)

    X = 0.5 * (X + X.T)
    z = np.clip((X - float(thr)) / max(float(temp), 1e-6), -35.0, 35.0)
    W = 1.0 / (1.0 + np.exp(-z))
    np.fill_diagonal(W, 0.0)

    if min_cut > 0.0:
        W[W < float(min_cut)] = 0.0

    if top_k_mutual is not None and top_k_mutual > 0 and top_k_mutual < nq - 1:
        k = int(top_k_mutual)
        X_nd = X.copy()
        np.fill_diagonal(X_nd, -np.inf)
        kth = np.partition(X_nd, -k, axis=1)[:, -k]
        in_topk = X_nd >= kth[:, None]
        W = np.where(in_topk & in_topk.T, W, 0.0)

    if row_cap is not None and row_cap > 0.0:
        rs = W.sum(axis=1)
        scale = np.minimum(1.0, float(row_cap) / np.maximum(rs, 1e-12))
        W = W * np.sqrt(scale[:, None] * scale[None, :])

    np.fill_diagonal(W, 0.0)
    return W


def _build_gated_weights(
    S64: np.ndarray,
    S_qq: np.ndarray | None,
    S_qq_emb: dict[str, np.ndarray] | None,
    c: dict,
    prefix: str,
    r2_emp_cached: float,
) -> np.ndarray | None:
    """Build sparse symmetric twin weight matrix W in [0, 1]."""
    if S_qq is not None:
        if float(np.max(np.abs(S_qq))) == 0.0:
            return None
        return compute_twin_weights(
            S_qq,
            thr=float(c.get(f"{prefix}_thr", 1.5)),
            temp=float(c.get(f"{prefix}_temp", 0.4)),
            min_cut=float(c.get(f"{prefix}_min_cut", 0.35)),
            top_k_mutual=c.get(f"{prefix}_topk_mutual", None),
            row_cap=c.get(f"{prefix}_row_cap", None),
        )

    if S_qq_emb is None:
        return None
    if all(float(np.max(np.abs(v))) == 0.0 for v in S_qq_emb.values()):
        return None

    gate_type = str(c.get(f"{prefix}_gate", c.get("gate_type", "cond_emb_r2")))
    tau_s = float(c.get("aff_tau_s", 0.25))

    if gate_type == "cond_emb_r2":
        # Smooth pool-level repeat gate: suppresses false positives on pure-singleton pools (sing100)
        r2_thr = float(c.get("r2_gate_thr", 0.045))
        r2_scale = float(c.get("r2_gate_scale", 0.010))
        g_pool = 1.0 / (1.0 + np.exp(-np.clip((r2_emp_cached - r2_thr) / max(r2_scale, 1e-6), -30.0, 30.0)))
        if g_pool < 0.05:
            return None

        sc = compute_score_profile_affinity(S64, tau_s=tau_s)
        pdot = sc["score_pdot"].astype(np.float64)

        # Candidate-only embedding score (zero score circularity!)
        w_j = float(c.get("emb_w_jplda", 1.0))
        w_v2 = float(c.get("emb_w_v2", 0.0))
        w_wc = float(c.get("emb_w_wcos", 0.0))
        E = np.zeros((S64.shape[0], S64.shape[0]), dtype=np.float64)
        w_sum = 0.0
        if w_j != 0.0 and "jplda_llr" in S_qq_emb:
            E += w_j * trimmed_gnorm(S_qq_emb["jplda_llr"], 0.02)
            w_sum += abs(w_j)
        if w_v2 != 0.0 and "stylov2_llr" in S_qq_emb:
            E += w_v2 * trimmed_gnorm(S_qq_emb["stylov2_llr"], 0.02)
            w_sum += abs(w_v2)
        if w_wc != 0.0 and "jplda_wcos" in S_qq_emb:
            E += w_wc * trimmed_gnorm(S_qq_emb["jplda_wcos"], 0.02)
            w_sum += abs(w_wc)
        if w_sum > 0.0:
            E /= w_sum

        e_thr = float(c.get(f"{prefix}_e_thr", 1.5))
        e_temp = float(c.get(f"{prefix}_e_temp", 0.4))
        p_cut = float(c.get(f"{prefix}_p_cut", 0.10))
        min_cut = float(c.get(f"{prefix}_min_cut", 0.35))

        z_e = np.clip((E - e_thr) / max(e_temp, 1e-6), -30.0, 30.0)
        W = (1.0 / (1.0 + np.exp(-z_e))) * (pdot >= p_cut) * g_pool
        W[W < min_cut] = 0.0
        np.fill_diagonal(W, 0.0)

        top_k = c.get(f"{prefix}_topk_mutual", None)
        if top_k is not None and top_k > 0 and top_k < S64.shape[0] - 1:
            E_nd = E.copy()
            np.fill_diagonal(E_nd, -np.inf)
            kth = np.partition(E_nd, -int(top_k), axis=1)[:, -int(top_k)]
            in_tk = E_nd >= kth[:, None]
            W = np.where(in_tk & in_tk.T, W, 0.0)

        row_cap = c.get(f"{prefix}_row_cap", None)
        if row_cap is not None and row_cap > 0.0:
            rs = W.sum(axis=1)
            scale = np.minimum(1.0, float(row_cap) / np.maximum(rs, 1e-12))
            W = W * np.sqrt(scale[:, None] * scale[None, :])
        np.fill_diagonal(W, 0.0)
        return W
    else:
        raise ValueError(f"Unknown gate_type: {gate_type}")


def apply_qa_ebbp(
    S: np.ndarray,
    S_qq: np.ndarray | None = None,
    cfg: dict | None = None,
    S_qq_emb: dict[str, np.ndarray] | None = None,
    return_diag: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Query-Aware Adaptive Belief Propagation (QA-ebBP)."""
    c = dict(CFG_EBBP_LOCKED)
    if cfg:
        c.update(cfg)

    S64 = np.asarray(S, dtype=np.float64)
    nq, _ = S64.shape
    t = float(c["tau"])
    n_iter = int(c["n_iter"])
    damp = float(c["damp"])
    gamma = float(c["gamma"])
    uc = float(c.get("u_clip", 40.0))

    beta_mask = float(c.get("beta_mask", 0.0))
    gamma_att = float(c.get("gamma_att", 0.0))
    att_mode = str(c.get("att_mode", "bp_logmix"))

    stats0 = estimate_pool_collision_stats(S64, tau_est=min(t, 0.30), p_thr=0.75)
    r2_emp0 = float(stats0["r2_emp"])

    W_mask = _build_gated_weights(S64, S_qq, S_qq_emb, c, "mask", r2_emp0) if beta_mask > 0.0 else None
    W_att = _build_gated_weights(S64, S_qq, S_qq_emb, c, "att", r2_emp0) if gamma_att > 0.0 else None

    conf_pow = float(c.get("att_conf_pow", 1.0))
    asym_weak_target = float(c.get("att_asym_weak", 1.5))

    S_work = S64
    c_val = float(stats0[str(c.get("stat_key", "r2_emp"))])
    twin_r2_discount = float(c.get("twin_r2_discount", 0.0))
    r2_twin_est = 0.0
    if W_mask is not None and twin_r2_discount > 0.0:
        r2_twin_est = float(W_mask.sum()) / (2.0 * float(nq))
        c_val = max(0.0, c_val - twin_r2_discount * r2_twin_est)

    r2 = float(np.clip(float(c["rho2_min"]) + float(c["coll_gain"]) * c_val, float(c["rho2_min"]), float(c["rho2_max"])))
    r3 = float(np.clip(r2 * float(c.get("rho3_ratio", 1.0)), 1e-6, 1.0))
    one_param = abs(r2 - r3) < 1e-12
    log_r2 = np.log(r2)
    log_r3 = np.log(r3)

    if gamma == 0.0 or n_iter <= 0 or (r2 >= 1.0 and r3 >= 1.0):
        S_out = S_work.astype(np.float32)
        return (S_out, dict(r2=r2, r2_emp0=r2_emp0, c_val=c_val)) if return_diag else S_out

    U_unary = S_work / t
    L = np.zeros_like(S_work, dtype=np.float64)
    A_msg = np.zeros_like(S_work, dtype=np.float64)

    use_inloop_att = (W_att is not None) and (att_mode == "bp_logmix")
    kappa = float(c.get("att_kappa", 25.0))
    att_tau = float(c.get("att_tau", t))
    att_damp = float(c.get("att_damp", damp))

    for _ in range(n_iter):
        B = U_unary + L + A_msg
        Z_excl = _cavity_row_lse(B)
        log_u = np.clip(U_unary + A_msg - Z_excl, -uc, uc)

        if one_param:
            T = -_softplus(log_r2 + log_u)
            log_r0 = _cavity_col_sum_nonpos(T)
            if W_mask is not None:
                log_r0 = np.minimum(0.0, log_r0 - beta_mask * (W_mask @ T))
            one_minus_r0 = np.maximum(0.0, -np.expm1(log_r0))
            den = r2 + (1.0 - r2) * one_minus_r0
            log_v = log_r2 - np.log(np.maximum(den, 1e-300))
        else:
            T = -_softplus(log_r3 + log_u)
            log_r0 = _cavity_col_sum_nonpos(T)
            if W_mask is not None:
                log_r0 = np.minimum(0.0, log_r0 - beta_mask * (W_mask @ T))
            log_U_cav = _cavity_col_lse(log_u)
            r0 = np.exp(log_r0)
            r1 = np.exp(np.minimum(log_r0 + log_U_cav, 20.0))
            one_minus_r0 = np.maximum(0.0, -np.expm1(log_r0))
            rem = np.maximum(0.0, 1.0 - r0 - r3 * r1)
            num = r3 * (r2 * one_minus_r0 + r3 * r0)
            den = r2 * rem + (r3 * r3) * (r0 + r1)
            log_v = np.log(np.maximum(num, 1e-300)) - np.log(np.maximum(den, 1e-300))

        log_v = np.minimum(0.0, log_v)
        L = (1.0 - damp) * L + damp * log_v

        if use_inloop_att:
            B_no_att = S_work + gamma * t * L
            P_cur = _softmax_rows(B_no_att, att_tau)
            pmax_cur = P_cur.max(axis=1)
            src_w = (pmax_cur ** conf_pow) if conf_pow > 0.0 else np.ones(nq, dtype=np.float64)
            tgt_w = ((1.0 - pmax_cur) ** asym_weak_target) if asym_weak_target > 0.0 else np.ones(nq, dtype=np.float64)
            W_dir = (tgt_w[:, None] * W_att) * src_w[None, :]
            A_new = gamma_att * (W_dir @ np.log1p(kappa * P_cur))
            A_msg = (1.0 - att_damp) * A_msg + att_damp * A_new

    S_out = S_work + gamma * t * L + t * A_msg

    if W_att is not None and att_mode == "post_logmix":
        P_post = _softmax_rows(S_out, att_tau)
        pmax_post = P_post.max(axis=1)
        src_w = (pmax_post ** conf_pow) if conf_pow > 0.0 else np.ones(nq, dtype=np.float64)
        tgt_w = ((1.0 - pmax_post) ** asym_weak_target) if asym_weak_target > 0.0 else np.ones(nq, dtype=np.float64)
        W_dir = (tgt_w[:, None] * W_att) * src_w[None, :]
        S_out = S_out + gamma_att * t * (W_dir @ np.log1p(kappa * P_post))

    S_out32 = S_out.astype(np.float32)
    if return_diag:
        diag = dict(
            r2=round(r2, 5),
            r2_emp0=round(r2_emp0, 5),
            c_val=round(c_val, 5),
            r2_twin_est=round(r2_twin_est, 5),
            n_mask_pairs=int((W_mask > 0.0).sum() // 2) if W_mask is not None else 0,
            n_att_pairs=int((W_att > 0.0).sum() // 2) if W_att is not None else 0,
            mask_sum_mean=round(float(W_mask.sum(axis=1).mean()), 4) if W_mask is not None else 0.0,
            att_sum_mean=round(float(W_att.sum(axis=1).mean()), 4) if W_att is not None else 0.0,
        )
        return S_out32, diag
    return S_out32
