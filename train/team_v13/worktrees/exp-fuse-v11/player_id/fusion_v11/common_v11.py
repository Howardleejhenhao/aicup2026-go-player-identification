#!/usr/bin/env python3
"""Shared utilities for v11_s1 (5-Pillar Clean Fusion + De-based G3 + Unbalanced Dual-Softmax).

Guarantees:
  - Pure lightweight CPU (OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2, 0 CCU).
  - Exact parity with val_clean600 evaluator & v8/v9/v10_mega baselines.
  - Strict anti-overfitting discipline: all feature selection, L2 lambda, hubness,
    Stage-2, and Stage-3 hyperparams selected strictly on s31 / clean_sub_s31.
"""
from __future__ import annotations

import json
import os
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

RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
V9_WT = os.path.join(REPO_ROOT, ".worktrees", "fuse-v9-stylo-g3")
V10_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v10-mega")
VC600_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-val-clean600")

for _p in (
    VC600_WT,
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

from player_id.rerank.harness import (  # noqa: E402
    SEQ_MODELS,
    ValAssets,
    load_or_build_split,
    zrow,
    l2norm,
    rr,
    paired_summary,
)
from player_id.rerank.exp1_calib_qmf import (  # noqa: E402
    fit_cl_torch,
    sweep_hub_fast,
    apply_hub_fast,
    compute_observable_meta,
)
from fuse_v8_stylo import (  # noqa: E402
    load_all_stylo_scores,
    build_stylo_composites,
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
    g2a_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-g2a-scale-s1"),
    seq3_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-seqnet3"),
    vc600_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-val-clean600"),
    vc600_cache=os.path.join(REPO_ROOT, "work/.cache/val_clean600"),
    v11_art=os.path.join(REPO_ROOT, ".bot/artifacts/exp-v11-fusion"),
)

DEFAULT_S2_CFG = dict(kind2="resid_z", a2=0.20, b2=0.40, a1=0.18, b1=0.75)
DEFAULT_S3_CFG = dict(method="dual_softmax", temp_c=0.40, beta_c=0.20)


def update_state(stage: str, status: str = "in_progress", extra: dict | None = None) -> dict:
    os.makedirs(PATHS["v11_art"], exist_ok=True)
    p = os.path.join(PATHS["v11_art"], "state.json")
    st = json.load(open(p)) if os.path.exists(p) else {}
    st["track"] = "exp-fuse-v11-s1"
    st["worktree"] = WORKTREE
    st["branch"] = "exp/fuse-v11"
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


def load_val_pillar_scores():
    """Load read-only Stage-1 pillar score tables for s31 and s32."""
    t2 = np.load(os.path.join(PATHS["rerank_cache"], "track2_feats.npz"))
    S_raw = load_all_stylo_scores(PATHS["stylo_work"])
    for sn in ("s31", "s32"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))
    wp_v8 = json.load(open(os.path.join(PATHS["v8_art"], "v8_stylo_results.json")))["winner_params"]
    skeys_v8 = list(wp_v8["stylo_keys"])
    g4_vs = np.load(os.path.join(PATHS["g4_art"], "g4_val_scores.npz"))
    ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    g2a_vs = np.load(os.path.join(PATHS["g2a_art"], "g2a_s1_val_scores.npz"))
    seq3_vs = np.load(os.path.join(PATHS["seq3_art"], "seqnet3_val_scores.npz"))
    return dict(
        t2=t2,
        S_raw=S_raw,
        skeys_v8=skeys_v8,
        g4_vs=g4_vs,
        ts_s=ts_s,
        g2a_vs=g2a_vs,
        seq3_vs=seq3_vs,
    )


def build_base_v8_val(split_name: str, splits: dict, res: dict) -> np.ndarray:
    """Build exact 18-col v8 base feature tensor [N, nC, 18] for s31 or s32."""
    sp = splits[split_name]
    t2 = res["t2"]
    parts = [
        sp.F["D"],
        sp.F["A"],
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
    parts += [res["S_raw"][split_name][sk].astype(np.float32) for sk in res["skeys_v8"]]
    return np.stack(parts, axis=-1).astype(np.float32)


def build_feature_matrix_val_v11(
    split_name: str,
    X_v8: np.ndarray,
    res: dict,
    g4_keys: list[str],
    ts_keys: list[str],
    g2a_keys: list[str],
    seq3_keys: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Append selected G4, TacticalSeqNet, G2-A Stage 1, and SeqNet3 columns to X_v8."""
    extra = []
    names = [f"v8_{i}" for i in range(X_v8.shape[-1])]
    for gk in g4_keys:
        extra.append(res["g4_vs"][f"{split_name}_{gk}"].astype(np.float32))
        names.append(f"g4:{gk}")
    for tk in ts_keys:
        extra.append(res["ts_s"][f"{split_name}_{tk}"].astype(np.float32))
        names.append(f"ts:{tk}")
    for ak in g2a_keys:
        extra.append(res["g2a_vs"][f"{split_name}_{ak}"].astype(np.float32))
        names.append(f"g2a:{ak}")
    for qk in seq3_keys:
        extra.append(res["seq3_vs"][f"{split_name}_{qk}"].astype(np.float32))
        names.append(f"seq3:{qk}")
    if not extra:
        return X_v8.copy(), names
    X_ex = np.stack(extra, axis=-1).astype(np.float32)
    return np.concatenate([X_v8, X_ex], axis=-1).astype(np.float32), names


def fit_stage1_s31_oof_and_full(
    X31: np.ndarray,
    s31,
    lam: float = 0.01,
    max_iter: int = 50,
) -> dict:
    """Strictly 5-fold player-disjoint OOF Stage-1 CL + Hubness on s31, plus full s31 fit."""
    S31_oof = np.zeros((s31.N, s31.n_cand), np.float32)
    fold_params = []
    for fk in range(5):
        tr = np.flatnonzero(s31.fold != fk)
        te = np.flatnonzero(s31.fold == fk)
        wf = fit_cl_torch(X31[tr], s31.ans[tr], lam=lam, max_iter=max_iter)
        Sr = np.einsum("ijk,k->ij", X31, wf).astype(np.float32)
        scf = float(Sr[tr].std(1).mean())
        alf, kff = sweep_hub_fast(Sr, len(s31.pools), tr, s31.ans[tr], scf)
        S31_oof[te] = apply_hub_fast(Sr, len(s31.pools), alf, kff, scf)[te]
        fold_params.append(dict(fold=fk, scale=scf, hub=[float(alf), float(kff)]))

    w_all = fit_cl_torch(X31, s31.ans, lam=lam, max_iter=max_iter)
    Sr_all = np.einsum("ijk,k->ij", X31, w_all).astype(np.float32)
    sc_all = float(Sr_all.std(1).mean())
    al_all, kf_all = sweep_hub_fast(Sr_all, len(s31.pools), np.arange(s31.N), s31.ans, sc_all)
    S31_full = apply_hub_fast(Sr_all, len(s31.pools), al_all, kf_all, sc_all)

    return dict(
        S31_oof=S31_oof.astype(np.float32),
        S31_full=S31_full.astype(np.float32),
        w_all=w_all.astype(np.float32),
        scale_all=sc_all,
        hub_all=[float(al_all), float(kf_all)],
        fold_params=fold_params,
    )


def apply_stage1_frozen(X: np.ndarray, w: np.ndarray, scale: float, hub: list[float] | tuple[float, float], n_pools: int) -> np.ndarray:
    """Apply frozen Stage-1 CL weights + hubness across n_pools."""
    Sr = np.einsum("ijk,k->ij", X, np.asarray(w, dtype=np.float32)).astype(np.float32)
    return apply_hub_fast(Sr, n_pools, float(hub[0]), float(hub[1]), float(scale)).astype(np.float32)


def recall_at_k(S: np.ndarray, ans: np.ndarray, K: int) -> float:
    tk = np.argpartition(-S, K, axis=1)[:, :K]
    return float((tk == ans[:, None]).any(axis=1).mean())


def score_dist_summary(S: np.ndarray) -> dict:
    """Top-1, top1-top2 margin, and quantile distribution summary."""
    S = np.asarray(S, dtype=np.float64)
    top2 = np.partition(S, -2, axis=1)[:, -2:]
    top1 = top2[:, 1]
    margin = top2[:, 1] - top2[:, 0]
    return dict(
        mean=round(float(S.mean()), 4),
        std=round(float(S.std()), 4),
        top1_mean=round(float(top1.mean()), 4),
        margin_mean=round(float(margin.mean()), 4),
        margin_p50=round(float(np.median(margin)), 4),
        margin_p90=round(float(np.quantile(margin, 0.90)), 4),
    )


def summarize_l1(res_dict: dict) -> dict:
    """Compact summary of ValClean600Evaluator.eval_layer1_all_slices output."""
    s83 = res_dict["sing83"]["rr"]
    s78 = res_dict["sing78"]["rr"]
    s100 = res_dict["sing100"]["rr"]
    cmax = res_dict["clean_max"]["rr"]
    mean3 = (s83 + s78 + s100) / 3.0
    out = dict(
        mean3=round(float(mean3), 6),
        sing83=round(float(s83), 6),
        sing78=round(float(s78), 6),
        sing100=round(float(s100), 6),
        clean_max=round(float(cmax), 6),
    )
    if "paired" in res_dict["sing83"]:
        out["sing83_paired"] = res_dict["sing83"]["paired"]
    if "paired" in res_dict["sing100"]:
        out["sing100_paired"] = res_dict["sing100"]["paired"]
    return out
