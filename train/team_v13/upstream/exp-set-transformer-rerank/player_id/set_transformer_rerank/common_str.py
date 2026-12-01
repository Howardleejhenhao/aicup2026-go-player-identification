"""Shared paths, read-only upstream bridges, Stage-3 (NoPP / DualSM / ebBP) evaluators, and state persistence."""
from __future__ import annotations

import json
import os
import sys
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

V11P_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-v11-plus-rerank", "player_id", "v11_plus_rerank")
STAGE3_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-stage3-uot-bp", "player_id", "stage3_uot_bp")

for _p in (WORKTREE, V11P_DIR, STAGE3_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common_v11p as CV  # noqa: E402
from features_v11p import build_top30_features_v11p  # noqa: E402
from stage3_algos import apply_stage3  # noqa: E402

OUT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-set-transformer-rerank")
V11P_ART = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-v11-plus-rerank")
STAGE3_ART = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-stage3-uot-bp")

# Locked Stage-3 configurations
CFG_NOPP = dict(method="none")
CFG_DUALSM = dict(method="dual_softmax", temp_c=0.40, beta_c=0.20)
CFG_EBBP = dict(
    method="pool_adaptive",
    base_method="bp_mult",
    tau=0.25,
    rho2_min=0.02,
    rho2_max=0.8,
    coll_gain=1.0,
    rho3_ratio=1.0,
    n_iter=12,
    damp=0.5,
    gamma=1.0,
    stat_key="r2_emp",
)


def update_state(stage: str, status: str = "in_progress", extra: dict | None = None) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, "state.json")
    st = json.load(open(p)) if os.path.exists(p) else {}
    st["track"] = "exp-set-transformer-rerank"
    st["worktree"] = WORKTREE
    st["branch"] = "exp/set-transformer-rerank"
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


def eval_clean_split_stage3(ev, split_name: str, S_full: np.ndarray, cfg: dict) -> dict:
    """Evaluate S_full on clean_sub_{s31,s32} (sing83/sing78/sing100/clean_max + mean3) using stage3_algos.apply_stage3."""
    sp = ev.splits[split_name]
    out = {}
    for sname in ("sing83", "sing78", "sing100", "clean_max"):
        sl_data = ev.l1[split_name][sname]
        offsets = sl_data["offsets"]
        gidx = sl_data["global_q_idx"]
        n_sub = len(sl_data["base_pool"])
        rr_all = np.empty(len(gidx), dtype=np.float64)
        t1_all = np.empty(len(gidx), dtype=np.float64)
        for si in range(n_sub):
            a, b = int(offsets[si]), int(offsets[si + 1])
            gi = gidx[a:b]
            S_sub = S_full[gi]
            S_post = S_sub if cfg.get("method") == "none" else apply_stage3(S_sub, cfg)
            ans_s = sp.ans[gi]
            rr_all[a:b] = CV.rr(S_post, ans_s)
            t1_all[a:b] = (S_post.argmax(axis=1) == ans_s).astype(np.float64)
        out[sname] = dict(rr=float(rr_all.mean()), top1=float(t1_all.mean()), rr_vec=rr_all, t1_vec=t1_all)
    out["mean3"] = (out["sing83"]["rr"] + out["sing78"]["rr"] + out["sing100"]["rr"]) / 3.0
    return out


def summarize_eval(res: dict) -> dict:
    return dict(
        sing83=round(res["sing83"]["rr"], 6),
        sing78=round(res["sing78"]["rr"], 6),
        sing100=round(res["sing100"]["rr"], 6),
        mean3=round(res["mean3"], 6),
        clean_max=round(res["clean_max"]["rr"], 6),
        top1_sing83=round(res["sing83"]["top1"], 6),
    )


def paired_vs_ref(ev, split_name: str, res_cand: dict, res_ref: dict) -> dict:
    sp = ev.splits[split_name]
    out = dict(mean3_d=round(res_cand["mean3"] - res_ref["mean3"], 6))
    for sn in ("sing83", "sing78", "sing100", "clean_max"):
        sl_d = ev.l1[split_name][sn]
        ans_pl = sp.ans_player[sl_d["global_q_idx"]]
        bpool = np.repeat(sl_d["base_pool"], np.diff(sl_d["offsets"]))
        ps = CV.paired_stats_honest(res_cand[sn]["rr_vec"], res_ref[sn]["rr_vec"], ans_pl, bpool)
        out[sn] = dict(
            d=round(float(ps["d"]), 6),
            cse=round(float(ps["cse"]), 6),
            cz=round(float(ps["cz"]), 2),
            top1_d=round(float(res_cand[sn]["top1"] - res_ref[sn]["top1"]), 6),
        )
    return out


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total / 1e6
