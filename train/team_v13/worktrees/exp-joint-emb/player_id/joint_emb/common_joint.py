#!/usr/bin/env python3
"""Shared loaders, Joint 5-Pillar Metric Learning (Methods A/B/C), and eval helpers.

Guarantees:
  - Pure local Mac CPU (OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2, 0 CCU).
  - ZERO label leakage: ALL whitening, SVD/PCA, Joint-PLDA, Cross-Color alignment,
    and Set-to-Set kernels are fitted STRICTLY pool-locally on candidate games ONLY
    (identical math on s31, s32, pub2, priv2; NEVER touches query labels).
  - Strict disk discipline: read-only references to upstream embeddings, zero large copies.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")

import numpy as np
import torch

torch.set_num_threads(2)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))

OUT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-joint-emb")

# Read-only upstream worktrees for evaluator / harness / v11 / gbdt reuse
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
V9_WT = os.path.join(REPO_ROOT, ".worktrees", "fuse-v9-stylo-g3")
V10_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v10-mega")
V11_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v11")
VC600_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-val-clean600")
GBDT_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-gbdt-rerank")

for _p in (
    VC600_WT,
    os.path.join(V11_WT, "player_id", "fusion_v11"),
    os.path.join(V10_WT, "player_id", "fusion_v10"),
    os.path.join(GBDT_WT, "player_id", "gbdt_rerank"),
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(V9_WT, "player_id", "stylometry"),
    os.path.join(V9_WT, "player_id", "fusion_v9"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from player_id.rerank.harness import (  # noqa: E402
    ValAssets,
    load_or_build_split,
    zrow,
    l2norm,
    rr,
)
from player_id.rerank.exp1_calib_qmf import (  # noqa: E402
    fit_cl_torch,
    sweep_hub_fast,
    apply_hub_fast,
)
from player_id.val_clean600.evaluator import (  # noqa: E402
    ValClean600Evaluator,
    paired_stats_honest,
)
from player_id.val_clean600.postproc import (  # noqa: E402
    apply_stage2_recipe,
    apply_stage3_postproc,
    distribution_health_audit,
)
from common_v11 import (  # noqa: E402
    PATHS as V11_PATHS,
    load_val_pillar_scores,
    build_base_v8_val,
    build_feature_matrix_val_v11,
    fit_stage1_s31_oof_and_full,
    apply_stage1_frozen,
    recall_at_k,
    score_dist_summary,
    summarize_l1,
)

V11_S2_CFG = dict(kind2="resid_z", a2=0.12, b2=0.40, a1=0.12, b1=0.75)
V11_S3_CFG = dict(method="dual_softmax", temp_c=0.40, beta_c=0.20)
GBDT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-gbdt-rerank")


def update_state(stage: str, status: str = "in_progress", extra: dict | None = None) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, "state.json")
    st = json.load(open(p)) if os.path.exists(p) else {}
    st["track"] = "exp-joint-emb-metric"
    st["worktree"] = WORKTREE
    st["branch"] = "exp/joint-emb"
    st["status"] = status
    st["stage"] = stage
    st["updated_at"] = datetime.now().astimezone().isoformat()
    comp = list(st.get("completed", []))
    if stage not in comp and stage != "init":
        comp.append(stage)
    st["completed"] = comp
    if extra:
        st.update(extra)
    with open(p, "w") as f:
        json.dump(st, f, indent=2)
    return st


def _l2(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return (X / np.maximum(n, 1e-8)).astype(np.float32)


def load_pillar_embs_val(assets: ValAssets) -> dict:
    """Load read-only game-level embeddings for all 6 pillars aligned to assets.vg (41,347)."""
    vg = assets.vg
    N = len(vg)
    stylo = np.load(os.path.join(V11_PATHS["stylo_work"], "stylo_embs_full.npz"))
    assert np.array_equal(stylo["val_games"], vg), "stylo val_games mismatch"

    g2a = np.load(os.path.join(V11_PATHS["g2a_art"], "g2a_s1_val_embs.npz"))
    assert np.array_equal(g2a["games"], vg), "g2a val games mismatch"

    ts = np.load(os.path.join(V11_PATHS["ts_art"], "tactical_seq_embs_f32.npz"))

    seq3 = np.load(os.path.join(V11_PATHS["seq3_art"], "seqnet3_val_embs.npz"))
    assert np.array_equal(seq3["games"], vg), "seq3 val games mismatch"

    # G4 covers 30,163/41,347 games (100% of s31/s32!); map safely with boolean mask
    g4 = np.load(os.path.join(V11_PATHS["g4_art"], "g4_val_embs.npz"))
    g4_raw = _l2(
        np.concatenate(
            [
                _l2(g4["emb_s0"]),
                _l2(g4["emb_s1"]),
                _l2(g4["emb_s2"]),
                _l2(g4["emb_lda128"]),
            ],
            axis=1,
        )
    )
    g4_full = np.zeros((N, g4_raw.shape[1]), dtype=np.float32)
    g4_mask = np.zeros(N, dtype=bool)
    pos = np.searchsorted(vg, g4["games"])
    assert np.array_equal(vg[pos], g4["games"]), "g4 val games not subset of assets.vg"
    g4_full[pos] = g4_raw
    g4_mask[pos] = True

    blocks = dict(
        v6_A=_l2(assets.E_A),
        v6_seq=_l2(
            np.concatenate(
                [_l2(assets.E_seq[k]) for k in ("f_s0", "f_s1", "f_s2", "f_s3mn")],
                axis=1,
            )
        ),
        stylo_full=_l2(stylo["E_full_val"]),
        stylo_inv=_l2(stylo["E_inv_val"]),
        g4=g4_full,
        g2a_full=_l2(
            np.concatenate([_l2(g2a[f"full_s{i}"]) for i in range(5)], axis=1)
        ),
        g2a_mp=_l2(
            np.concatenate([_l2(g2a[f"mp_s{i}"]) for i in range(3)], axis=1)
        ),
        g2a_inv=_l2(
            np.concatenate([_l2(g2a[f"inv_s{i}"]) for i in range(3)], axis=1)
        ),
        g2a_lda=_l2(
            np.concatenate(
                [_l2(g2a["lda_full_256"]), _l2(g2a["lda_full_128"]), _l2(g2a["lda_mp_256"])],
                axis=1,
            )
        ),
        tacseq=_l2(
            np.concatenate(
                [
                    _l2(ts["E_val_conv_tf_d192_s0"]),
                    _l2(ts["E_val_ecapa_tf_d192_s1"]),
                    _l2(ts["E_val_conv_tf_inv_d192_s2"]),
                ],
                axis=1,
            )
        ),
        seq3=_l2(
            np.concatenate(
                [
                    _l2(seq3["emb_ecapa_conf"]),
                    _l2(seq3["emb_colorinv_grl"]),
                    _l2(seq3["emb_bigru_attn"]),
                ],
                axis=1,
            )
        ),
    )
    masks = dict(g4=g4_mask)
    return dict(blocks=blocks, masks=masks, games=vg, scol=assets.g_scol.astype(np.int8))


def load_pillar_embs_test() -> dict:
    """Load read-only game-level embeddings for all 6 pillars aligned to id2_games (14,200)."""
    stylo = np.load(os.path.join(V11_PATHS["stylo_work"], "stylo_embs_full.npz"))
    id2_games = stylo["id2_games"].astype(np.int64)
    N = len(id2_games)

    tout = np.load(os.path.join(V11_PATHS["v7_cache"], "test_out.npz"))
    seq_dir = os.path.join(V11_PATHS["v7_cache"], "seq_emb")
    seq_parts = []
    for k in ("f_s0", "f_s1", "f_s2", "f_s3mn"):
        zs = np.load(os.path.join(seq_dir, f"{k}_test_fp32.npz"))
        assert np.array_equal(zs["games"], id2_games), f"test seq {k} mismatch"
        seq_parts.append(_l2(zs["emb"]))

    g4 = np.load(os.path.join(V11_PATHS["g4_art"], "g4_test_embs.npz"))
    assert np.array_equal(g4["games"], id2_games), "g4 test games mismatch"

    g2a = np.load(os.path.join(V11_PATHS["g2a_art"], "g2a_s1_test_embs.npz"))
    assert np.array_equal(g2a["games"], id2_games), "g2a test games mismatch"

    ts = np.load(os.path.join(V11_PATHS["ts_art"], "tactical_seq_embs_f32.npz"))

    seq3 = np.load(os.path.join(V11_PATHS["seq3_art"], "seqnet3_test_embs.npz"))
    assert np.array_equal(seq3["games"], id2_games), "seq3 test games mismatch"

    with open(os.path.join(V11_PATHS["v7_cache"], "test.pkl"), "rb") as f:
        tp = pickle.load(f)

    blocks = dict(
        v6_A=_l2(tout["emb"][id2_games]),
        v6_seq=_l2(np.concatenate(seq_parts, axis=1)),
        stylo_full=_l2(stylo["E_full_test"]),
        stylo_inv=_l2(stylo["E_inv_test"]),
        g4=_l2(
            np.concatenate(
                [
                    _l2(g4["emb_s0"]),
                    _l2(g4["emb_s1"]),
                    _l2(g4["emb_s2"]),
                    _l2(g4["emb_lda128"]),
                ],
                axis=1,
            )
        ),
        g2a_full=_l2(
            np.concatenate([_l2(g2a[f"full_s{i}"]) for i in range(5)], axis=1)
        ),
        g2a_mp=_l2(
            np.concatenate([_l2(g2a[f"mp_s{i}"]) for i in range(3)], axis=1)
        ),
        g2a_inv=_l2(
            np.concatenate([_l2(g2a[f"inv_s{i}"]) for i in range(3)], axis=1)
        ),
        g2a_lda=_l2(
            np.concatenate(
                [_l2(g2a["lda_full_256"]), _l2(g2a["lda_full_128"]), _l2(g2a["lda_mp_256"])],
                axis=1,
            )
        ),
        tacseq=_l2(
            np.concatenate(
                [
                    _l2(ts["E_test_conv_tf_d192_s0"]),
                    _l2(ts["E_test_ecapa_tf_d192_s1"]),
                    _l2(ts["E_test_conv_tf_inv_d192_s2"]),
                ],
                axis=1,
            )
        ),
        seq3=_l2(
            np.concatenate(
                [
                    _l2(seq3["emb_ecapa_conf"]),
                    _l2(seq3["emb_colorinv_grl"]),
                    _l2(seq3["emb_bigru_attn"]),
                ],
                axis=1,
            )
        ),
    )
    masks = dict(g4=np.ones(N, dtype=bool))
    return dict(
        blocks=blocks,
        masks=masks,
        games=id2_games,
        scol=tp["scol"][id2_games].astype(np.int8),
        tp=tp,
    )


PILLAR_PRESETS = {
    "4P_noG4": {
        "v6_A": 1.0,
        "v6_seq": 1.1,
        "stylo_full": 1.2,
        "stylo_inv": 0.9,
        "g2a_full": 1.3,
        "g2a_mp": 1.5,
        "g2a_inv": 1.2,
        "g2a_lda": 0.7,
        "tacseq": 1.0,
    },
    "5P_withG4": {
        "v6_A": 1.0,
        "v6_seq": 1.1,
        "stylo_full": 1.2,
        "stylo_inv": 0.9,
        "g4": 0.8,
        "g2a_full": 1.3,
        "g2a_mp": 1.5,
        "g2a_inv": 1.2,
        "g2a_lda": 0.7,
        "tacseq": 1.0,
    },
    "5P_eq": {
        "v6_A": 1.0,
        "v6_seq": 1.0,
        "stylo_full": 1.0,
        "stylo_inv": 1.0,
        "g4": 1.0,
        "g2a_full": 1.0,
        "g2a_mp": 1.0,
        "g2a_inv": 1.0,
        "g2a_lda": 1.0,
        "tacseq": 1.0,
    },
    "6P_withSeq3": {
        "v6_A": 1.0,
        "v6_seq": 1.1,
        "stylo_full": 1.2,
        "stylo_inv": 0.9,
        "g4": 0.8,
        "g2a_full": 1.3,
        "g2a_mp": 1.5,
        "g2a_inv": 1.2,
        "g2a_lda": 0.7,
        "tacseq": 1.0,
        "seq3": 0.7,
    },
}

BLOCK_PCA_CAP = {
    "v6_A": 160,
    "v6_seq": 160,
    "stylo_full": 192,
    "stylo_inv": 144,
    "g4": 160,
    "g2a_full": 192,
    "g2a_mp": 160,
    "g2a_inv": 160,
    "g2a_lda": 144,
    "tacseq": 160,
    "seq3": 160,
}


def _rsvd_project_cand(X_all: np.ndarray, cand_mask: np.ndarray, d_out: int, n_iter: int = 2, seed: int = 42) -> np.ndarray:
    """Deterministic randomized SVD PCA fitted STRICTLY on candidate rows (float32 BLAS, ~14x faster)."""
    X_all = np.asarray(X_all, dtype=np.float32)
    Xc = X_all[cand_mask]
    mu = Xc.mean(axis=0, keepdims=True)
    Xc = Xc - mu
    N, D = Xc.shape
    if D <= d_out:
        return (X_all - mu).astype(np.float32)
    k = min(d_out + 24, min(N, D) - 1)
    rng = np.random.default_rng(seed)
    Omega = rng.standard_normal((D, k)).astype(np.float32)
    Y = Xc @ Omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(n_iter):
        Z = Xc.T @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = Xc @ Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B = Q.T @ Xc  # [k, D]
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    P = Vt[:d_out].T.astype(np.float32)  # [D, d_out]
    return ((X_all - mu) @ P).astype(np.float32)


def build_pool_joint_space(
    emb_bundle: dict,
    cand_local_idx: np.ndarray,
    q_local_list: list[np.ndarray],
    preset_name: str = "5P_withG4",
    joint_dim: int = 384,
    len_norm: bool = True,
) -> dict:
    """Build pool-local Joint Cross-Pillar representation fitted ONLY on candidate games.

    Uses deterministic 2-pass randomized Joint SVD directly on full balanced-energy
    cross-pillar concatenation (no per-block truncation loss, ~14x faster).
    """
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

    weights = PILLAR_PRESETS[preset_name]
    parts = []
    blocks = emb_bundle["blocks"]
    masks = emb_bundle["masks"]

    for bname, w_b in weights.items():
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
    X_joint = _rsvd_project_cand(X_cat, cand_mask, joint_dim, n_iter=2, seed=42)
    if len_norm:
        X_joint = _l2(X_joint)

    return dict(
        X=X_joint.astype(np.float64),
        c_p=c_p,
        q_p_list=q_p_list,
        q_p_flat=q_p_flat,
        q_lens=q_lens,
        q_offs=q_offs,
        cand_mask=cand_mask,
        scol_p=scol_p,
        nC=nC,
        nc=nc,
    )


def _color_balanced_cand_means(Cg: np.ndarray, c_scol: np.ndarray, lam: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw and color-balanced candidate means."""
    mc_raw = Cg.mean(axis=1)
    sub = []
    for col in (0, 1):
        m = (c_scol == col).astype(np.float64)
        n_col = m.sum(axis=1, keepdims=True)
        s_col = (Cg * m[:, :, None]).sum(axis=1)
        sub.append((s_col + lam * mc_raw) / (n_col + lam))
    mc_bal = 0.5 * sub[0] + 0.5 * sub[1]
    return mc_raw, mc_bal


def _color_balanced_query_means(X: np.ndarray, q_p_list: list[np.ndarray], scol_p: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    mq = np.empty((len(q_p_list), d), dtype=np.float64)
    for i, g in enumerate(q_p_list):
        eg = X[g]
        qs = scol_p[g]
        m0 = qs == 0
        m1 = qs == 1
        if m0.any() and m1.any():
            mq[i] = 0.5 * eg[m0].mean(axis=0) + 0.5 * eg[m1].mean(axis=0)
        else:
            mq[i] = eg.mean(axis=0)
    return mq


def _fit_and_score_plda(
    X: np.ndarray,
    c_p: np.ndarray,
    q_p_list: list[np.ndarray],
    q_lens: np.ndarray,
    scol_p: np.ndarray,
    shrink: float = 0.40,
    shrink_b: float = 0.25,
    lam_bal: float = 0.5,
    extra_Sw: np.ndarray | None = None,
    extra_Sw_gamma: float = 0.0,
    return_whitener: bool = False,
):
    """Gaussian Pool-PLDA fitted STRICTLY on candidate sets C_1..C_{nC}."""
    nC, nc = c_p.shape
    d = X.shape[1]
    Cg = X[c_p]  # [nC, nc, d]
    c_scol = scol_p[c_p]
    mc_raw, mc = _color_balanced_cand_means(Cg, c_scol, lam=lam_bal)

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

    Swi = np.linalg.inv(Sw)
    Sbi = np.linalg.inv(Sb)
    Sp = np.linalg.inv(Sbi + nc * Swi)
    muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T  # [nC, d]

    mq = _color_balanced_query_means(X, q_p_list, scol_p)
    out = np.empty((len(q_p_list), nC), dtype=np.float32)
    for nq in np.unique(q_lens):
        idx = np.flatnonzero(q_lens == nq)
        M = Sw / float(nq) + Sp
        M = 0.5 * (M + M.T)
        Li = np.linalg.inv(np.linalg.cholesky(M))
        qw = mq[idx] @ Li.T
        mw = muh @ Li.T
        out[idx] = (qw @ mw.T - 0.5 * (mw ** 2).sum(axis=1)[None, :]).astype(np.float32)

    if not return_whitener:
        return out

    # Build exact PLDA-discriminative whitener W_disc:
    # Diagonalize Sb in Sw-whitened coordinates: Sw^{-1/2} Sb Sw^{-1/2} = Q diag(lam) Q^T
    ew, Uw = np.linalg.eigh(Sw)
    ew = np.clip(ew, 1e-8, None)
    Sw_isqrt = (Uw * (1.0 / np.sqrt(ew))) @ Uw.T
    Sb_w = Sw_isqrt @ Sb @ Sw_isqrt
    el, Q = np.linalg.eigh(0.5 * (Sb_w + Sb_w.T))
    el = np.clip(el, 0.0, None)
    # SNR discriminative weighting sqrt(lam / (lam + 1)) suppresses pure noise axes!
    snr_w = np.sqrt(el / (el + 1.0))
    W_disc = (Sw_isqrt @ Q) * snr_w[None, :]  # [d, d]: x @ W_disc
    return out, dict(mu0=mu0, Sw=Sw, Sb=Sb, Sw_isqrt=Sw_isqrt, W_disc=W_disc, muh=muh, el=el)


def _apply_cross_color_coral(X: np.ndarray, cand_mask: np.ndarray, scol_p: np.ndarray, reg: float = 0.15) -> np.ndarray:
    """Method B1: Color-Conditional Centering + CORAL Covariance Alignment (candidate-only)."""
    d = X.shape[1]
    X_out = X.copy()
    mB = cand_mask & (scol_p == 0)
    mW = cand_mask & (scol_p == 1)
    if mB.sum() < 20 or mW.sum() < 20:
        return X_out
    muB = X[mB].mean(axis=0, keepdims=True)
    muW = X[mW].mean(axis=0, keepdims=True)
    XB = X[mB] - muB
    XW = X[mW] - muW
    CB = (XB.T @ XB) / max(len(XB) - 1, 1)
    CW = (XW.T @ XW) / max(len(XW) - 1, 1)
    trB = np.trace(CB) / d
    trW = np.trace(CW) / d
    CB = (1.0 - reg) * CB + reg * trB * np.eye(d)
    CW = (1.0 - reg) * CW + reg * trW * np.eye(d)
    Cavg = 0.5 * (CB + CW)

    def mat_pow(C, p):
        w, U = np.linalg.eigh(0.5 * (C + C.T))
        w = np.clip(w, 1e-8, None)
        return (U * (w ** p)) @ U.T

    Cavg_sqrt = mat_pow(Cavg, 0.5)
    TB = mat_pow(CB, -0.5) @ Cavg_sqrt
    TW = mat_pow(CW, -0.5) @ Cavg_sqrt

    allB = scol_p == 0
    allW = scol_p == 1
    X_out[allB] = (X[allB] - muB) @ TB
    X_out[allW] = (X[allW] - muW) @ TW
    # Re-normalize to unit sphere
    nrm = np.linalg.norm(X_out, axis=1, keepdims=True)
    return X_out / np.maximum(nrm, 1e-8)


def _apply_cross_color_procrustes(
    X: np.ndarray,
    c_p: np.ndarray,
    scol_p: np.ndarray,
    eta: float = 0.35,
    ridge_reg: float = 10.0,
    mode: str = "ridge",
) -> tuple[np.ndarray, np.ndarray]:
    """Method B2/B3: Same-Player Cross-Color Alignment + Same-Player Color-Diff Covariance S_dBW.

    Uses ONLY candidate players with both Black and White games (~96-98% of candidates).
    """
    nC, nc = c_p.shape
    d = X.shape[1]
    Cg = X[c_p]
    c_scol = scol_p[c_p]

    # Step 1: First-order color centering from candidate games
    cand_flat = c_p.reshape(-1)
    cand_col = scol_p[cand_flat]
    muB = X[cand_flat[cand_col == 0]].mean(axis=0)
    muW = X[cand_flat[cand_col == 1]].mean(axis=0)
    X_cent = X.copy()
    X_cent[scol_p == 0] -= muB
    X_cent[scol_p == 1] -= muW

    # Gather paired same-player (b_j, w_j) on color-centered candidate embeddings
    Cg_c = X_cent[c_p]
    B_list, W_list, wt_list = [], [], []
    for j in range(nC):
        mb = c_scol[j] == 0
        mw = c_scol[j] == 1
        nb, nw = int(mb.sum()), int(mw.sum())
        if nb > 0 and nw > 0:
            B_list.append(Cg_c[j, mb].mean(axis=0))
            W_list.append(Cg_c[j, mw].mean(axis=0))
            # Inverse variance weight: var(b_j - w_j) = (1/nb + 1/nw) * sigma^2
            wt_list.append(1.0 / (1.0 / nb + 1.0 / nw))

    B_mat = np.asarray(B_list, dtype=np.float64)
    W_mat = np.asarray(W_list, dtype=np.float64)
    wt = np.asarray(wt_list, dtype=np.float64)
    # Within-player cross-color difference covariance (variance-normalized to single-game scale!)
    diff_BW = B_mat - W_mat
    S_dBW = (diff_BW.T * wt[None, :]) @ diff_BW / max(len(B_mat), 1)
    S_dBW = 0.5 * (S_dBW + S_dBW.T)

    if mode == "center_only":
        nrm = np.linalg.norm(X_cent, axis=1, keepdims=True)
        return X_cent / np.maximum(nrm, 1e-8), S_dBW

    M_mid = 0.5 * (B_mat + W_mat)
    if mode == "procrustes":
        # Orthogonal Procrustes B -> M_mid and W -> M_mid, shrunk toward Identity via polar factor
        def _orth_shrunk(A, T):
            U, _, Vt = np.linalg.svd(A.T @ T, full_matrices=False)
            Q = U @ Vt
            H = (1.0 - eta) * np.eye(d) + eta * Q
            Uh, _, Vth = np.linalg.svd(H, full_matrices=False)
            return Uh @ Vth

        TB = _orth_shrunk(B_mat, M_mid)
        TW = _orth_shrunk(W_mat, M_mid)
    else:
        # Regularized residual Ridge toward midpoint: T = I + (A^T A + lam I)^{-1} A^T (M - A)
        I_d = np.eye(d)
        dB = M_mid - B_mat
        dW = M_mid - W_mat
        TB = I_d + eta * np.linalg.solve(B_mat.T @ B_mat + ridge_reg * I_d, B_mat.T @ dB)
        TW = I_d + eta * np.linalg.solve(W_mat.T @ W_mat + ridge_reg * I_d, W_mat.T @ dW)

    X_al = X_cent.copy()
    X_al[scol_p == 0] = X_cent[scol_p == 0] @ TB
    X_al[scol_p == 1] = X_cent[scol_p == 1] @ TW
    nrm = np.linalg.norm(X_al, axis=1, keepdims=True)
    return X_al / np.maximum(nrm, 1e-8), S_dBW


def _score_subcol_whitened(
    Z: np.ndarray,
    c_p: np.ndarray,
    q_p_list: list[np.ndarray],
    q_p_flat: np.ndarray,
    q_lens: np.ndarray,
    q_offs: np.ndarray,
    scol_p: np.ndarray,
    lam: float = 1.5,
    w_cross: float = 0.55,
) -> np.ndarray:
    """Method B4: Color-Stratified Sub-Profile Matching in Joint-Whitened Space."""
    nC, nc = c_p.shape
    Cg = Z[c_p]  # [nC, nc, d], unit-normed
    c_scol = scol_p[c_p]
    mu_all = Cg.mean(axis=1)
    sub_c = {}
    for col in (0, 1):
        m = (c_scol == col).astype(np.float64)
        n_col = m.sum(axis=1, keepdims=True)
        s_col = (Cg * m[:, :, None]).sum(axis=1)
        sc = (s_col + lam * mu_all) / (n_col + lam)
        sub_c[col] = sc / np.maximum(np.linalg.norm(sc, axis=1, keepdims=True), 1e-8)

    Eq = Z[q_p_flat]
    q_scol = scol_p[q_p_flat]
    Sg = np.empty((len(q_p_flat), nC), dtype=np.float32)
    for col in (0, 1):
        mq = q_scol == col
        if mq.any():
            s_same = zrow((Eq[mq] @ sub_c[col].T).astype(np.float32))
            s_cross = zrow((Eq[mq] @ sub_c[1 - col].T).astype(np.float32))
            Sg[mq] = s_same + np.float32(w_cross) * s_cross
    return (np.add.reduceat(Sg, q_offs, axis=0) / q_lens[:, None]).astype(np.float32)


def _score_set2set_kernels(
    Z: np.ndarray,
    c_p: np.ndarray,
    q_p_list: list[np.ndarray],
    q_p_flat: np.ndarray,
    q_lens: np.ndarray,
    q_offs: np.ndarray,
    scol_p: np.ndarray,
    tau_lse: float = 8.0,
    color_bonus: float = 0.08,
    topk: int = 3,
    ot_eps: float = 0.12,
    ot_iters: int = 12,
    het_alpha: float = 0.55,
    het_logdet_beta: float = 0.35,
    wb_gamma: float = 0.35,
) -> dict[str, np.ndarray]:
    """Method C: Set-to-Set Non-Average Kernels in Joint PLDA-Whitened + Color-Aligned Space."""
    nC, nc = c_p.shape
    nQ = len(q_p_list)
    d = Z.shape[1]
    Cg = Z[c_p].astype(np.float32)  # [nC, nc, d], unit-normed
    c_scol = scol_p[c_p]  # [nC, nc]
    Eq = Z[q_p_flat].astype(np.float32)  # [Nq_g, d]
    q_scol = scol_p[q_p_flat]

    # Game-to-game cosine matrix: [Nq_g, nC, nc]
    # Compute via single BLAS GEMM: Eq @ Cg_flat.T -> [Nq_g, nC*nc]
    M_all = (Eq @ Cg.reshape(nC * nc, d).T).reshape(len(q_p_flat), nC, nc)

    # C1a: Pure Soft-MaxSim (LSE)
    mx = M_all.max(axis=2, keepdims=True)
    lse_pure = (mx[:, :, 0] + np.log(np.exp(tau_lse * (M_all - mx)).mean(axis=2)) / tau_lse).astype(np.float32)
    s_lse_pure = (np.add.reduceat(lse_pure, q_offs, axis=0) / q_lens[:, None]).astype(np.float32)

    # C1b: Color-Stratified Soft-MaxSim (same-color bonus inside LSE)
    same_c = (q_scol[:, None, None] == c_scol[None, :, :]).astype(np.float32)
    M_col = M_all + np.float32(color_bonus) * same_c
    mx_c = M_col.max(axis=2, keepdims=True)
    lse_col = (mx_c[:, :, 0] + np.log(np.exp(tau_lse * (M_col - mx_c)).mean(axis=2)) / tau_lse).astype(np.float32)
    s_csoft = (np.add.reduceat(lse_col, q_offs, axis=0) / q_lens[:, None]).astype(np.float32)

    # C2: Top-k mean (top-3 of 10 games per query game, with color bonus)
    part_k = np.partition(M_col, nc - topk, axis=2)[:, :, nc - topk :].mean(axis=2).astype(np.float32)
    s_topk = (np.add.reduceat(part_k, q_offs, axis=0) / q_lens[:, None]).astype(np.float32)

    # C3: Full-Matrix Entropy-Regularized Sinkhorn-OT (chunked over queries for low RAM & fast CPU)
    s_ot = np.empty((nQ, nC), dtype=np.float32)
    for nq_val in np.unique(q_lens):
        q_idx = np.flatnonzero(q_lens == nq_val)
        if nq_val == 1:
            # For n=1, Sinkhorn reduces to soft-maxsim (use color-weighted LSE for seamless continuity)
            s_ot[q_idx] = s_csoft[q_idx]
            continue
        la = -np.log(float(nq_val))
        lb = -np.log(float(nc))
        chunk = 100
        for st in range(0, len(q_idx), chunk):
            sub_q = q_idx[st : st + chunk]
            B = len(sub_q)
            # Gather [B, nq_val, nC, nc] -> transpose to [B, nC, nq_val, nc]
            g_rows = np.concatenate([np.arange(q_offs[i], q_offs[i] + nq_val) for i in sub_q])
            M_sub = M_col[g_rows].reshape(B, nq_val, nC, nc).transpose(0, 2, 1, 3).astype(np.float64)
            K_log = M_sub / ot_eps
            u = np.zeros((B, nC, nq_val), dtype=np.float64)
            v = np.zeros((B, nC, nc), dtype=np.float64)
            for _ in range(ot_iters):
                kv = K_log + v[:, :, None, :]
                mx1 = kv.max(axis=-1, keepdims=True)
                u = la - (mx1[..., 0] + np.log(np.exp(kv - mx1).sum(axis=-1)))
                ku = K_log + u[:, :, :, None]
                mx2 = ku.max(axis=-2, keepdims=True)
                v = lb - (mx2[:, :, 0, :] + np.log(np.exp(ku - mx2).sum(axis=-2)))
            P_plan = np.exp(K_log + u[:, :, :, None] + v[:, :, None, :])
            s_ot[sub_q] = (P_plan * M_sub).sum(axis=(-1, -2)).astype(np.float32)

    # C4: Query-Adaptive Isotropic Heteroscedastic Likelihood (c_intra-scaled distance + log-det)
    Cg64 = Cg.astype(np.float64)
    mc_raw, mc_bal = _color_balanced_cand_means(Cg64, c_scol, lam=0.5)
    # Candidate intra-variance v_j = mean ||z_{j,b} - mc_raw_j||^2
    dev_c = Cg64 - mc_raw[:, None, :]  # [nC, nc, d]
    v_j = (dev_c ** 2).sum(axis=(1, 2)) / max(nc - 1, 1)  # [nC]
    v_bar = float(v_j.mean())
    v_hat = (1.0 - het_alpha) * v_bar + het_alpha * v_j  # [nC]
    # Color-balanced query mean in Z
    mq = _color_balanced_query_means(Z, q_p_list, scol_p)  # [nQ, d]
    # Squared Euclidean distance ||mq - mc_bal||^2
    sq_q = (mq ** 2).sum(axis=1, keepdims=True)
    sq_c = (mc_bal ** 2).sum(axis=1)[None, :]
    dist2 = np.maximum(sq_q + sq_c - 2.0 * (mq @ mc_bal.T), 0.0)
    # Effective degrees of freedom scaled so log-det balances dist2/v_hat cleanly
    d_eff = float(het_logdet_beta) * (v_bar / max(float(np.mean(dist2)), 1e-8)) * float(np.mean(dist2))
    # Actually use clean exact scale: -0.5 * dist2 / v_hat - 0.5 * beta * log(v_hat / v_bar)
    s_het_iso = (-0.5 * (dist2 / v_hat[None, :]) - 0.5 * float(het_logdet_beta) * np.log(v_hat / v_bar)[None, :]).astype(np.float32)

    # C5: Exact Low-Rank Woodbury Per-Candidate Covariance Mahalanobis Likelihood
    # Model Sigma_j = (1 - g) * s0 * I_d + g * (dev_c_j^T dev_c_j / (nc - 1))
    # where s0 = v_bar / d_eff_scale (use mean per-dim variance s0 = v_bar / d)
    s0 = max(v_bar / d, 1e-6)
    a = (1.0 - wb_gamma) * s0
    scale_u = np.sqrt(wb_gamma / max(nc - 1, 1))
    # For each candidate j: U_j = scale_u * dev_c[j] -> [nc, d]; G_j = I_nc + (1/a) U_j U_j^T -> [nc, nc]
    U_all = scale_u * dev_c  # [nC, nc, d]
    G_all = np.eye(nc, dtype=np.float64)[None, :, :] + (1.0 / a) * np.einsum("cid,cjd->cij", U_all, U_all)
    # Exact logdet and inverse of each 10x10 matrix!
    _, logdet_G = np.linalg.slogdet(G_all)  # [nC]
    G_inv = np.linalg.inv(G_all)  # [nC, nc, nc]
    # For query i, candidate j: diff = mq[i] - mc_bal[j]
    # diff^T Sigma_j^{-1} diff = (1/a) ||diff||^2 - (1/a^2) (U_j diff)^T G_j^{-1} (U_j diff)
    # Note U_j (mq_i - mc_j) = (U_j mq_i) - (U_j mc_j) -> vectorized!
    # U_mq: [nQ, nC, nc] = einsum("qd,cmd->qcm", mq, U_all)
    U_mq = np.einsum("qd,cmd->qcm", mq, U_all)
    U_mc = np.einsum("cd,cmd->cm", mc_bal, U_all)  # [nC, nc]
    U_diff = U_mq - U_mc[None, :, :]  # [nQ, nC, nc]
    quad_corr = np.einsum("qcm,cmn,qcn->qc", U_diff, G_inv, U_diff)
    mahal = (dist2 / a) - (quad_corr / (a * a))
    # Normalize scale by a so log-det and Mahalanobis are well-conditioned
    s_het_wb = (-0.5 * (mahal * a) - 0.5 * (logdet_G[None, :] * a)).astype(np.float32)

    return dict(
        s_lse_pure=s_lse_pure,
        s_csoft=s_csoft,
        s_topk=s_topk,
        s_ot=s_ot,
        s_het_iso=s_het_iso,
        s_het_wb=s_het_wb,
    )


def score_pool_all_methods(
    emb_bundle: dict,
    cand_local_idx: np.ndarray,
    q_local_list: list[np.ndarray],
    preset_name: str = "5P_withG4",
    joint_dim: int = 384,
    shrink: float = 0.40,
    shrink_b: float = 0.25,
    nap_gamma: float = 0.50,
    len_norm: bool = True,
    compute_s2s: bool = True,
    fast_only: bool = False,
) -> dict[str, np.ndarray]:
    """Compute Methods A, B, and C for a single pool (100% candidate-only, zero leakage)."""
    sp = build_pool_joint_space(
        emb_bundle,
        cand_local_idx,
        q_local_list,
        preset_name=preset_name,
        joint_dim=joint_dim,
        len_norm=len_norm,
    )
    X = sp["X"]
    c_p, q_p_list, q_p_flat = sp["c_p"], sp["q_p_list"], sp["q_p_flat"]
    q_lens, q_offs, cand_mask, scol_p = sp["q_lens"], sp["q_offs"], sp["cand_mask"], sp["scol_p"]

    out = {}

    # === Method A: Joint Multi-Pillar PLDA & Joint Discriminative Whitened Cosine ===
    s_A_jplda, w_A = _fit_and_score_plda(
        X, c_p, q_p_list, q_lens, scol_p, shrink=shrink, shrink_b=shrink_b, return_whitener=not fast_only
    ) if not fast_only else (_fit_and_score_plda(X, c_p, q_p_list, q_lens, scol_p, shrink=shrink, shrink_b=shrink_b, return_whitener=False), None)
    out["A_jplda"] = zrow(s_A_jplda)

    if fast_only:
        X_cc, S_dBW_cc = _apply_cross_color_procrustes(X, c_p, scol_p, mode="center_only")
        s_B_cc = _fit_and_score_plda(X_cc, c_p, q_p_list, q_lens, scol_p, shrink=shrink, shrink_b=shrink_b)
        s_B_nap = _fit_and_score_plda(
            X_cc, c_p, q_p_list, q_lens, scol_p, shrink=shrink, shrink_b=shrink_b, extra_Sw=S_dBW_cc, extra_Sw_gamma=nap_gamma
        )
        out["B_cc_jplda"] = zrow(s_B_cc)
        out["B_nap_jplda"] = zrow(s_B_nap)
        return out

    # A2: Joint PLDA-Discriminative Whitened + Length-Norm Cosine (color-balanced centroids)
    Z_A = (X - w_A["mu0"][None, :]) @ w_A["W_disc"]
    Z_A = Z_A / np.maximum(np.linalg.norm(Z_A, axis=1, keepdims=True), 1e-8)
    _, mc_ZA = _color_balanced_cand_means(Z_A[c_p], scol_p[c_p], lam=0.5)
    mc_ZA = mc_ZA / np.maximum(np.linalg.norm(mc_ZA, axis=1, keepdims=True), 1e-8)
    mq_ZA = _color_balanced_query_means(Z_A, q_p_list, scol_p)
    mq_ZA = mq_ZA / np.maximum(np.linalg.norm(mq_ZA, axis=1, keepdims=True), 1e-8)
    out["A_jlda_cos"] = zrow((mq_ZA @ mc_ZA.T).astype(np.float32))

    # === Method B: Explicit Cross-Color Alignment in Joint Space ===
    # B0: Color-Centered Joint-PLDA (first-order color shift removed)
    X_cc, S_dBW_cc = _apply_cross_color_procrustes(X, c_p, scol_p, mode="center_only")
    s_B_cc = _fit_and_score_plda(X_cc, c_p, q_p_list, q_lens, scol_p, shrink=shrink, shrink_b=shrink_b)
    out["B_cc_jplda"] = zrow(s_B_cc)

    # B1: Color-Conditional Centering + CORAL Covariance Alignment -> Joint-PLDA
    X_coral = _apply_cross_color_coral(X, cand_mask, scol_p, reg=0.25)
    s_B_coral = _fit_and_score_plda(X_coral, c_p, q_p_list, q_lens, scol_p, shrink=shrink, shrink_b=shrink_b)
    out["B_coral_jplda"] = zrow(s_B_coral)

    # B2: Same-Player Regularized Ridge Cross-Color Alignment -> Joint-PLDA
    X_ridge, S_dBW = _apply_cross_color_procrustes(
        X, c_p, scol_p, eta=0.35, ridge_reg=10.0, mode="ridge"
    )
    s_B_ridge = _fit_and_score_plda(X_ridge, c_p, q_p_list, q_lens, scol_p, shrink=shrink, shrink_b=shrink_b)
    out["B_ridge_jplda"] = zrow(s_B_ridge)

    # B3: Color-Centered + Color-Difference NAP Augmented Sw Joint-PLDA (also returns best whitener!)
    s_B_nap, w_B = _fit_and_score_plda(
        X_cc,
        c_p,
        q_p_list,
        q_lens,
        scol_p,
        shrink=shrink,
        shrink_b=shrink_b,
        extra_Sw=S_dBW_cc,
        extra_Sw_gamma=nap_gamma,
        return_whitener=True,
    )
    out["B_nap_jplda"] = zrow(s_B_nap)

    # B3b: Procrustes Orthogonal Cross-Color Alignment + NAP Joint-PLDA
    X_proc, S_dBW_p = _apply_cross_color_procrustes(
        X, c_p, scol_p, eta=0.30, mode="procrustes"
    )
    s_B_proc = _fit_and_score_plda(
        X_proc, c_p, q_p_list, q_lens, scol_p, shrink=shrink, shrink_b=shrink_b, extra_Sw=S_dBW_p, extra_Sw_gamma=nap_gamma
    )
    out["B_proc_nap_jplda"] = zrow(s_B_proc)

    # Joint Color-Aligned PLDA-Discriminative Whitened + Length-Normalized Space Z_B!
    Z_B = (X_cc - w_B["mu0"][None, :]) @ w_B["W_disc"]
    Z_B = Z_B / np.maximum(np.linalg.norm(Z_B, axis=1, keepdims=True), 1e-8)

    # B4: Explicit Color-Stratified Sub-Profile Matching in Z_B
    out["B_subcol_wcos"] = zrow(
        _score_subcol_whitened(Z_B, c_p, q_p_list, q_p_flat, q_lens, q_offs, scol_p, lam=1.5, w_cross=0.55)
    )

    # === Method C: Set-to-Set Non-Average Matching Kernels on Z_B ===
    if compute_s2s:
        s2s = _score_set2set_kernels(Z_B, c_p, q_p_list, q_p_flat, q_lens, q_offs, scol_p)
        for k, v in s2s.items():
            out[f"C_{k}"] = zrow(v)

    return out


def score_val_split_all_methods(
    assets: ValAssets,
    sp,
    emb_bundle: dict,
    preset_name: str = "5P_withG4",
    joint_dim: int = 384,
    shrink: float = 0.40,
    shrink_b: float = 0.25,
    nap_gamma: float = 0.50,
    len_norm: bool = True,
    compute_s2s: bool = True,
    fast_only: bool = False,
) -> dict[str, np.ndarray]:
    """Run score_pool_all_methods across all 8 pools of a val split (s31 or s32)."""
    n_pools = len(sp.pools)
    nq_per = sp.N // n_pools
    results: dict[str, np.ndarray] = {}
    for pi, pool in enumerate(sp.pools):
        cidx_local = np.stack([assets.loc(c) for c in pool["cand"]], axis=0)
        q_local = [assets.loc(q) for q in pool["q"]]
        res_p = score_pool_all_methods(
            emb_bundle,
            cidx_local,
            q_local,
            preset_name=preset_name,
            joint_dim=joint_dim,
            shrink=shrink,
            shrink_b=shrink_b,
            nap_gamma=nap_gamma,
            len_norm=len_norm,
            compute_s2s=compute_s2s,
            fast_only=fast_only,
        )
        sl = slice(pi * nq_per, (pi + 1) * nq_per)
        for k, v in res_p.items():
            if k not in results:
                results[k] = np.empty((sp.N, sp.n_cand), dtype=np.float32)
            results[k][sl] = v
    return results


def score_test_pool_all_methods(
    emb_bundle_test: dict,
    pool_idx: int,
    preset_name: str = "5P_withG4",
    joint_dim: int = 384,
    shrink: float = 0.40,
    shrink_b: float = 0.25,
    nap_gamma: float = 0.50,
    len_norm: bool = True,
    compute_s2s: bool = True,
    fast_only: bool = False,
) -> dict[str, np.ndarray]:
    """Run score_pool_all_methods on pub2 (pool_idx=1) or priv2 (pool_idx=3)."""
    tp = emb_bundle_test["tp"]
    id2_games = emb_bundle_test["games"]
    pl = tp["pools"][pool_idx]

    def to_local(arr):
        arr = np.asarray(arr, dtype=np.int64)
        pos = np.searchsorted(id2_games, arr)
        assert np.array_equal(id2_games[pos], arr), "test game id not found in id2_games"
        return pos

    cidx_local = np.stack([to_local(c) for c in pl["cand"]], axis=0)
    q_local = [to_local(q[1]) for q in pl["q"]]
    return score_pool_all_methods(
        emb_bundle_test,
        cidx_local,
        q_local,
        preset_name=preset_name,
        joint_dim=joint_dim,
        shrink=shrink,
        shrink_b=shrink_b,
        nap_gamma=nap_gamma,
        len_norm=len_norm,
        compute_s2s=compute_s2s,
        fast_only=fast_only,
    )


def inject_top30_delta(S_base: np.ndarray, topK: np.ndarray, delta: np.ndarray, alpha: float = 1.0, center: bool = True) -> np.ndarray:
    """Exact match to exp-gbdt-rerank inject_top30_delta."""
    S_out = S_base.astype(np.float32).copy()
    if alpha == 0.0:
        return S_out
    d = delta.astype(np.float32)
    if center:
        d = d - d.mean(axis=1, keepdims=True)
    rows = np.arange(S_base.shape[0])[:, None]
    S_out[rows, topK] = S_out[rows, topK] + np.float32(alpha) * d
    return S_out
