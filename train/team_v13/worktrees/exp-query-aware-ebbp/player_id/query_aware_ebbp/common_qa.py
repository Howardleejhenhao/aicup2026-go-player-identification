"""Shared read-only upstream loaders, exact baseline reconstructors, evaluators, and state persistence."""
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

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))

V11P_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-v11-plus-rerank", "player_id", "v11_plus_rerank")
STAGE3_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-stage3-uot-bp", "player_id", "stage3_uot_bp")
JOINT_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-joint-emb", "player_id", "joint_emb")
STR_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-set-transformer-rerank", "player_id", "set_transformer_rerank")

for _p in (WORKTREE, THIS_DIR, V11P_DIR, STAGE3_DIR, JOINT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common_v11p as CV  # noqa: E402
import common_joint as CJ  # noqa: E402
from stage3_algos import apply_stage3  # noqa: E402

OUT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-query-aware-ebbp")
STR_ART = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-set-transformer-rerank")
STAGE3_ART = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-stage3-uot-bp")
STYLO_V2_ART = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-stylometry-v2")
GBDT_ART = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-gbdt-rerank")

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
    st["track"] = "exp-query-aware-ebbp"
    st["worktree"] = WORKTREE
    st["branch"] = "exp/query-aware-ebbp"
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


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total / 1e6


def load_val_score_matrices(ev) -> dict[str, dict[str, np.ndarray]]:
    """Reconstruct exact pre-Stage3 (4000, 400) matrices for s31 and s32 for both:
      - smooth: LOCKED_SMOOTH_ENS (latest GO king, 0.798167 with ebBP)
      - king:   v11_plus (online #14 king, 0.795709 with ebBP)
      - base:   R1_6P_plus_StyloV2 Stage-2 base
    """
    v2_v = np.load(os.path.join(STYLO_V2_ART, "stylo_v2_val_scores.npz"))
    gb_v = np.load(os.path.join(GBDT_ART, "gbdt_rerank_val_logits.npz"))
    sm_v = np.load(os.path.join(STR_ART, "smooth_rerank_val_logits.npz"))

    out = {}
    for split_name in ("s31", "s32"):
        sp = ev.splits[split_name]
        rows = np.arange(sp.N)[:, None]
        if split_name == "s31":
            S_s1 = v2_v["s31_primary_s1_oof"].astype(np.float32)
            S_base = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S_s1).astype(np.float32)
        else:
            S_base = v2_v["s32_primary_s2"].astype(np.float32)

        tk_gb = gb_v[f"{split_name}_top30"].astype(np.int32)
        gb_d = (gb_v[f"{split_name}_ens3fam_logits"] - gb_v[f"{split_name}_s2_30"]).astype(np.float32)
        S_king = S_base.copy()
        S_king[rows, tk_gb] += gb_d

        tk_sm = sm_v[f"{split_name}_top30"].astype(np.int32)
        sm_d = (sm_v[f"{split_name}_ens_logits"] - sm_v[f"{split_name}_s2_30"]).astype(np.float32)
        S_smooth = S_base.copy()
        S_smooth[rows, tk_sm] += sm_d

        out[split_name] = dict(base=S_base, king=S_king, smooth=S_smooth)
    return out


def load_test_score_matrices() -> dict[str, dict[str, np.ndarray]]:
    """Load exact pre-Stage3 (400, 600) matrices and reference ebBP outputs for pub2 and priv2."""
    v2_t = np.load(os.path.join(STYLO_V2_ART, "stylo_v2_test_scores.npz"))
    sm_t = np.load(os.path.join(STR_ART, "smooth_rerank_test_logits.npz"))
    out = {}
    for pk in ("pub2", "priv2"):
        out[pk] = dict(
            qids=sm_t[f"{pk}_qids"],
            cand_ids=sm_t[f"{pk}_cand_ids"],
            base=v2_t[f"{pk}_r1_stylov2_s2"].astype(np.float32),
            king=v2_t[f"{pk}_r1_stylov2_gbdt_s2"].astype(np.float32),
            smooth=sm_t[f"{pk}_full_s2"].astype(np.float32),
            smooth_ebbp_ref=sm_t[f"{pk}_full_ebbp"].astype(np.float32),
            king_ebbp_ref=np.load(os.path.join(STAGE3_ART, f"{pk}_stage3_ebbp_score.npy")).astype(np.float32),
        )
    return out


def eval_clean_split_with_fn(
    ev,
    split_name: str,
    S_full: np.ndarray,
    stage3_fn,
    S_qq_by_base_pool: list[dict[str, np.ndarray]] | None = None,
    extra_by_base_pool: list[dict] | None = None,
) -> dict:
    """Evaluate S_full on clean_sub_{s31,s32} (sing83/sing78/sing100/clean_max + mean3)."""
    sp = ev.splits[split_name]
    out = {}
    for sname in ("sing83", "sing78", "sing100", "clean_max"):
        sl_data = ev.l1[split_name][sname]
        offsets = sl_data["offsets"]
        gidx = sl_data["global_q_idx"]
        bpools = sl_data["base_pool"]
        n_sub = len(bpools)
        rr_all = np.empty(len(gidx), dtype=np.float64)
        t1_all = np.empty(len(gidx), dtype=np.float64)
        is_rep_all = np.zeros(len(gidx), dtype=bool)
        q_size_all = np.empty(len(gidx), dtype=np.int32)
        for si in range(n_sub):
            a, b = int(offsets[si]), int(offsets[si + 1])
            gi = gidx[a:b]
            bp = int(bpools[si])
            lqi = gi - bp * 500
            S_sub = S_full[gi]
            q_sz = sp.sizes[gi].astype(np.int32)
            q_size_all[a:b] = q_sz

            # Ground-truth repeat vs singleton label strictly for evaluation slicing (NEVER passed to stage3_fn!)
            ans_s = sp.ans[gi]
            u, c = np.unique(ans_s, return_counts=True)
            rep_ans = set(u[c > 1].tolist())
            is_rep_all[a:b] = np.array([int(x) in rep_ans for x in ans_s], dtype=bool)

            sub_ctx = dict(
                base_pool=bp,
                local_q_idx=lqi,
                global_q_idx=gi,
                q_sizes=q_sz,
            )
            if S_qq_by_base_pool is not None:
                pool_d = S_qq_by_base_pool[bp]
                sub_ctx["S_qq_dict"] = {
                    k: v[np.ix_(lqi, lqi)] for k, v in pool_d.items()
                }
            if extra_by_base_pool is not None:
                sub_ctx["extra_pool"] = extra_by_base_pool[bp]

            S_post = stage3_fn(S_sub, sub_ctx)
            rr_all[a:b] = CV.rr(S_post, ans_s)
            t1_all[a:b] = (S_post.argmax(axis=1) == ans_s).astype(np.float64)

        out[sname] = dict(
            rr=float(rr_all.mean()),
            top1=float(t1_all.mean()),
            rr_vec=rr_all,
            t1_vec=t1_all,
            is_rep=is_rep_all,
            q_size=q_size_all,
        )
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


def slice_breakdown(ev, split_name: str, sname: str, res_cand: dict, res_ref: dict) -> dict:
    """Detailed sing_true vs rep_true and n=1 vs n>1 breakdown with honest paired cz."""
    sp = ev.splits[split_name]
    sl_d = ev.l1[split_name][sname]
    ans_pl = sp.ans_player[sl_d["global_q_idx"]]
    bpool = np.repeat(sl_d["base_pool"], np.diff(sl_d["offsets"]))

    rv = res_cand[sname]["rr_vec"]
    ref_v = res_ref[sname]["rr_vec"]
    t1 = res_cand[sname]["t1_vec"]
    t1_ref = res_ref[sname]["t1_vec"]
    is_rep = res_cand[sname]["is_rep"]
    q_sz = res_cand[sname]["q_size"]

    masks = {
        "all": np.ones(len(rv), dtype=bool),
        "sing_true": ~is_rep,
        "rep_true": is_rep,
        "n=1": q_sz == 1,
        "n>1": q_sz > 1,
        "rep_n=1": is_rep & (q_sz == 1),
        "rep_n>1": is_rep & (q_sz > 1),
        "sing_n=1": (~is_rep) & (q_sz == 1),
        "sing_n>1": (~is_rep) & (q_sz > 1),
    }
    out = {}
    for k, m in masks.items():
        n = int(m.sum())
        if n == 0:
            continue
        ps = CV.paired_stats_honest(rv[m], ref_v[m], ans_pl[m], bpool[m])
        out[k] = dict(
            n=n,
            cand=round(float(rv[m].mean()), 6),
            ref=round(float(ref_v[m].mean()), 6),
            d=round(float(ps["d"]), 6),
            cse=round(float(ps["cse"]), 6),
            cz=round(float(ps["cz"]), 2),
            top1_d=round(float(t1[m].mean() - t1_ref[m].mean()), 6),
        )
    return out


def pool_health_stats(S_post: np.ndarray, S_ref: np.ndarray | None = None) -> dict:
    top1 = S_post.argmax(axis=1)
    u, c = np.unique(top1, return_counts=True)
    top2 = np.partition(S_post, -2, axis=1)[:, -2:]
    marg = top2[:, 1] - top2[:, 0]
    d = dict(
        nq=int(S_post.shape[0]),
        nC=int(S_post.shape[1]),
        distinct_top1=int(len(u)),
        max_mult=int(c.max()),
        n_mult2p=int((c >= 2).sum()),
        n_q_in_mult2p=int(c[c >= 2].sum()),
        margin_mean=round(float(marg.mean()), 5),
        margin_p10=round(float(np.percentile(marg, 10)), 5),
        margin_p50=round(float(np.percentile(marg, 50)), 5),
        margin_p90=round(float(np.percentile(marg, 90)), 5),
        finite_ok=bool(np.isfinite(S_post).all()),
    )
    if S_ref is not None:
        ref_t1 = S_ref.argmax(axis=1)
        d["top1_changed_vs_ref"] = int((top1 != ref_t1).sum())
        d["top1_changed_frac"] = round(float((top1 != ref_t1).mean()), 4)
        d["max_abs_diff_vs_ref"] = round(float(np.max(np.abs(S_post - S_ref))), 6)
    return d
