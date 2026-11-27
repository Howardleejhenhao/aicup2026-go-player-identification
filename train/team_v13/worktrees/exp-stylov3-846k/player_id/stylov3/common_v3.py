"""Shared utilities, strict 4-thread CPU guard, zero-leakage slice metrics,
and read-only upstream bridges for exp-stylov3-846k.

Strict invariants:
  - Local Mac CPU strictly capped at <= 4 threads (OMP/OPENBLAS/MKL/TORCH/NUMEXPR=4).
  - Read-only access to main checkout, .cache_data/, work/.cache/, and upstream worktrees.
  - All writes strictly inside .bot/artifacts/exp-stylov3-846k/.
  - ZERO s32 tuning: every hyperparameter, weight, and gate is locked strictly on s31.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from typing import Any

# Strict <= 4 CPU thread cap (must be set before numpy/torch heavy calls)
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "4"

import numpy as np
import torch

torch.set_num_threads(4)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-stylov3-846k")

# Full 846k read-only raw move arrays
RAW_PROC_DIR = os.path.join(REPO_ROOT, "work", ".cache", "exp-stylometry", "data", "proc")
G2A_INPUT_DIR = os.path.join(REPO_ROOT, ".cache_data", "g2a_full", "inputs")

# Read-only upstream worktrees
V12_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-v12-ultra")
V11_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v11")
V11P_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-v11-plus-rerank")
JOINT_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-joint-emb")
STR_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-set-transformer-rerank")
QA_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-query-aware-ebbp")
STAGE3_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-stage3-uot-bp")
VC600_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-val-clean600")
V10_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v10-mega")
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
V9_WT = os.path.join(REPO_ROOT, ".worktrees", "fuse-v9-stylo-g3")
STYLO_V2_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-stylometry-v2")

for _p in (
    WORKTREE,
    os.path.join(V12_WT, "player_id", "v12_ultra"),
    QA_WT,
    STR_WT,
    STAGE3_WT,
    VC600_WT,
    os.path.join(QA_WT, "player_id", "query_aware_ebbp"),
    os.path.join(STR_WT, "player_id", "set_transformer_rerank"),
    os.path.join(STAGE3_WT, "player_id", "stage3_uot_bp"),
    os.path.join(V11P_WT, "player_id", "v11_plus_rerank"),
    os.path.join(JOINT_WT, "player_id", "joint_emb"),
    os.path.join(V11_WT, "player_id", "fusion_v11"),
    os.path.join(V10_WT, "player_id", "fusion_v10"),
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(V9_WT, "player_id", "stylometry"),
    os.path.join(V9_WT, "player_id", "fusion_v9"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common_v12 as V12  # noqa: E402
from common_v12 import C11, CV, CJ, CQA, apply_stage3  # noqa: E402
from player_id.val_clean600.evaluator import honest_cluster_se, paired_stats_honest  # noqa: E402


def say(msg: str, t0: float | None = None):
    dt = "" if t0 is None else f" (+{time.time() - t0:.1f}s)"
    print(f"[{time.strftime('%H:%M:%S')}{dt}] {msg}", flush=True)


def update_state(stage: str, status: str = "in_progress", extra: dict[str, Any] | None = None) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, "state.json")
    st = json.load(open(p)) if os.path.exists(p) else {}
    st["track"] = "exp-stylov3-846k"
    st["worktree"] = WORKTREE
    st["branch"] = "exp/stylov3-846k"
    st["status"] = status
    st["stage"] = stage
    st["cpu_threads_cap"] = 4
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


def dir_size_mb(path: str) -> float:
    tot = 0
    if not os.path.exists(path):
        return 0.0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.isfile(fp):
                tot += os.path.getsize(fp)
    return tot / (1024.0 * 1024.0)


def compute_diagnostic_slices(assets, split, meta: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute exact audit slice masks for s31/s32:
      - all, n1, n_gt1
      - all_white_n1 (n=1, query plays white: q_bfrac == 0)
      - all_black_n1 (n=1, query plays black: q_bfrac == 1)
      - crosscol_lt25 (true answer candidate has same_col_prob < 0.25)
      - n1_cross_heavy (n=1 and <=3/10 same-color cand games)
      - rank_6d (rank == 9), rank_abc (rank in {1,2,3} i.e. C/B/A)
      - len_ge300 (mean query length >= 300 moves)
    """
    N = split.N
    n_pools = len(split.pools)
    nq_per = N // n_pools
    ans = split.ans
    rows = np.arange(N)

    q_bfrac = meta["q_bfrac"]
    same_col_true = meta["same_col"][rows, ans]

    ans_rank = np.full(N, -1, dtype=np.int32)
    q_mean_len = np.zeros(N, dtype=np.float32)
    same_cnt_n1 = np.full(N, -1, dtype=np.int32)

    m_raw = np.load(os.path.join(RAW_PROC_DIR, "meta.npz"))
    g_rank = m_raw["rank"]

    for pi, pool in enumerate(split.pools):
        base = pi * nq_per
        c_scols = [assets.scol[c] for c in pool["cand"]]
        for qi, qg in enumerate(pool["q"]):
            idx = base + qi
            qloc = assets.loc(qg)
            q_mean_len[idx] = float(assets.g_len[qloc].mean())
            ans_c = int(pool["ans"][qi])
            ans_rank[idx] = int(g_rank[int(qg[0])])
            if len(qg) == 1:
                qs = int(assets.scol[qg[0]])
                same_cnt_n1[idx] = int((c_scols[ans_c] == qs).sum())

    n1 = split.sizes == 1
    return dict(
        all=np.ones(N, dtype=bool),
        n1=n1,
        n_gt1=~n1,
        all_white_n1=n1 & (q_bfrac < 0.01),
        all_black_n1=n1 & (q_bfrac > 0.99),
        crosscol_lt25=same_col_true < 0.25,
        n1_cross_heavy=(same_cnt_n1 >= 0) & (same_cnt_n1 <= 3),
        n1_same_heavy=(same_cnt_n1 >= 7),
        rank_6d=(ans_rank == 9),
        rank_abc=(ans_rank >= 1) & (ans_rank <= 3),
        len_ge300=(q_mean_len >= 300.0),
    )


def eval_slices_paired(
    S: np.ndarray,
    S_ref: np.ndarray | None,
    split,
    slices: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    """Compute RR@5, Top-1, R@30, R@50, and player-clustered paired cz per slice."""
    r_vec = CV.rr(S, split.ans)
    r_ref = None if S_ref is None else CV.rr(S_ref, split.ans)
    t1_vec = (S.argmax(axis=1) == split.ans).astype(np.float64)
    ans_pl = np.concatenate([p["players"][p["ans"]] for p in split.pools])
    n_pools = len(split.pools)
    nq_per = split.N // n_pools
    pool_ids = np.repeat(np.arange(n_pools, dtype=np.int32), nq_per)

    top30 = np.argpartition(-S, 30, axis=1)[:, :30]
    r30_vec = (top30 == split.ans[:, None]).any(axis=1).astype(np.float64)
    top50 = np.argpartition(-S, 50, axis=1)[:, :50]
    r50_vec = (top50 == split.ans[:, None]).any(axis=1).astype(np.float64)

    out = {}
    for name, m in slices.items():
        cnt = int(m.sum())
        if cnt == 0:
            continue
        entry = dict(
            n=cnt,
            rr=round(float(r_vec[m].mean()), 6),
            top1=round(float(t1_vec[m].mean()), 6),
            r30=round(float(r30_vec[m].mean()), 6),
            r50=round(float(r50_vec[m].mean()), 6),
        )
        if r_ref is not None:
            st = paired_stats_honest(r_vec[m], r_ref[m], ans_pl[m], pool_ids[m])
            entry["delta_rr"] = round(float(st["d"]), 6)
            entry["cz"] = round(float(st["cz"]), 3)
        out[name] = entry
    return out


def compute_partial_corr_party(S_cand: np.ndarray, S_ctrl: np.ndarray, ans: np.ndarray) -> dict[str, float]:
    """Compute exact PartY: partial correlation between S_cand and true-label indicator Y,
    controlling for S_ctrl (row-zscored across candidates)."""
    def _z(M):
        M = M.astype(np.float64)
        return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-9)

    X = _z(S_cand).ravel()
    Z = _z(S_ctrl).ravel()
    Y = np.zeros_like(S_cand, dtype=np.float64)
    Y[np.arange(len(ans)), ans] = 1.0
    Y = _z(Y).ravel()

    r_xy = float(np.corrcoef(X, Y)[0, 1])
    r_xz = float(np.corrcoef(X, Z)[0, 1])
    r_yz = float(np.corrcoef(Y, Z)[0, 1])
    denom = float(np.sqrt(max(1e-12, (1.0 - r_xz * r_xz) * (1.0 - r_yz * r_yz))))
    part_y = (r_xy - r_xz * r_yz) / denom
    return dict(r_xy=round(r_xy, 5), r_xz=round(r_xz, 5), r_yz=round(r_yz, 5), part_y=round(part_y, 5))
