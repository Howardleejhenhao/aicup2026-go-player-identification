#!/usr/bin/env python3
"""Shared paths, state persistence, and read-only upstream loaders for exp-gbdt-rerank.

Strict invariants:
  - Pure local CPU, 2 threads (OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2, 0 CCU).
  - Read-only access to upstream artifacts and caches; all writes go ONLY to
    .bot/artifacts/exp-gbdt-rerank/ (and worktree local code).
  - Zero-leakage discipline: s31 (5-fold player-disjoint OOF) + clean_sub_s31 for all
    feature selection, model tuning, and blending; s32 & clean_sub_s32 strictly frozen.
"""
from __future__ import annotations

import json
import os
import pickle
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

V11_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v11")
VC600_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-val-clean600")
V10_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v10-mega")
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
V9_WT = os.path.join(REPO_ROOT, ".worktrees", "fuse-v9-stylo-g3")

for _p in (
    os.path.join(V11_WT, "player_id", "fusion_v11"),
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

from common_v11 import (  # noqa: E402
    DEFAULT_S2_CFG,
    DEFAULT_S3_CFG,
    PATHS as V11_PATHS,
    SEQ_MODELS,
    ValClean600Evaluator,
    apply_stage1_frozen,
    apply_stage2_recipe,
    apply_stage3_postproc,
    build_base_v8_val,
    build_stylo_composites,
    compute_observable_meta,
    distribution_health_audit,
    l2norm,
    load_all_stylo_scores,
    load_val_pillar_scores,
    paired_stats_honest,
    recall_at_k,
    rr,
    score_dist_summary,
    summarize_l1,
    zrow,
)
from player_id.val_clean600.postproc import zK, G3_T2_SKIP_ALPHA  # noqa: E402
import hsl_fuse  # noqa: E402
import hsl_infer  # noqa: E402
import hsl_submit_v7 as V7S  # noqa: E402

OUT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-gbdt-rerank")
V11_RECIPE_PATH = os.path.join(V11_PATHS["v11_art"], "v11_s1_selected_recipe.json")

V11_S2_CFG = dict(kind2="resid_z", a2=0.12, b2=0.40, a1=0.12, b1=0.75)
V11_S3_CFG = dict(method="dual_softmax", temp_c=0.40, beta_c=0.20)


def update_state(stage: str, status: str = "in_progress", extra: dict | None = None) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, "state.json")
    st = json.load(open(p)) if os.path.exists(p) else {}
    st["track"] = "exp-gbdt-meta-reranker"
    st["worktree"] = WORKTREE
    st["branch"] = "exp/gbdt-rerank"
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


def load_v11_recipe() -> dict:
    return json.load(open(V11_RECIPE_PATH))


def apply_s3_pools(S_full: np.ndarray, n_pools: int, cfg: dict) -> np.ndarray:
    """Apply Stage-3 post-processing pool-by-pool on stacked [n_pools*nq, nC] matrix."""
    if cfg.get("method", "none") == "none":
        return np.asarray(S_full, dtype=np.float32).copy()
    nq = S_full.shape[0] // n_pools
    out = np.empty_like(S_full, dtype=np.float32)
    for pi in range(n_pools):
        sl = slice(pi * nq, (pi + 1) * nq)
        out[sl] = apply_stage3_postproc(S_full[sl], cfg)
    return out


def compute_val_meta_extended(assets, split) -> dict:
    """Compute observable metadata on val split with exact parity to test pools."""
    base = compute_observable_meta(assets, split)
    N, nC = split.N, split.n_cand
    q_hd_frac = np.zeros(N, np.float32)
    c_hd_frac = np.zeros((N, nC), np.float32)
    nq_pool = N // len(split.pools)
    for pi, p in enumerate(split.pools):
        sl = slice(pi * nq_pool, (pi + 1) * nq_pool)
        cidx = assets.loc(np.stack(p["cand"]))
        chd = (assets.g_hd[cidx] >= 1).mean(axis=1).astype(np.float32)
        q_list = [assets.loc(g) for g in p["q"]]
        qhd = np.array([(assets.g_hd[g] >= 1).mean() for g in q_list], np.float32)
        q_hd_frac[sl] = qhd
        c_hd_frac[sl] = chd[None, :]
    base["q_hd_frac"] = q_hd_frac
    base["c_hd_frac"] = c_hd_frac
    base["same_hd"] = q_hd_frac[:, None] * c_hd_frac + (1.0 - q_hd_frac[:, None]) * (1.0 - c_hd_frac)
    base["q_size"] = split.sizes.astype(np.float32)
    return base


def load_test_id2_raw(say=print) -> dict:
    """Load exact id2 (pub2, priv2) pillar score tables, G3 logits, and observable metadata."""
    recipe = load_v11_recipe()
    s1_rec = recipe["stage1"]
    wp_v8 = json.load(open(os.path.join(V11_PATHS["v8_art"], "v8_stylo_results.json")))["winner_params"]
    skeys_v8 = list(wp_v8["stylo_keys"])

    S_raw_t = load_all_stylo_scores(V11_PATHS["stylo_work"])
    for sn in ("pub2", "priv2"):
        S_raw_t[sn].update(build_stylo_composites(S_raw_t[sn]))

    embs_z = np.load(os.path.join(V11_PATHS["stylo_work"], "stylo_embs_full.npz"))
    g4_ts = np.load(os.path.join(V11_PATHS["g4_art"], "g4_test_scores.npz"))
    ts_s = np.load(os.path.join(V11_PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    g2a_ts = np.load(os.path.join(V11_PATHS["g2a_art"], "g2a_s1_test_scores.npz"))
    seq3_ts = np.load(os.path.join(V11_PATHS["seq3_art"], "seqnet3_test_scores.npz"))
    g3_t1_test = np.load(os.path.join(V11_PATHS["v9_art"], "test_g3_logits_v6_and_v8hub.npz"))
    g3_t2_test = np.load(os.path.join(V11_PATHS["t2_art"], "g3_t2_test_logits.npz"))

    T = pickle.load(open(os.path.join(V11_PATHS["v7_cache"], "test.pkl"), "rb"))
    n_test = len(T["hd"])
    scol_t = T["scol"].astype(np.int8)
    hd_t = T["hd"].astype(np.int8)
    len_t = np.diff(T["offs"]).astype(np.float32)

    E_seq_test = []
    for m in SEQ_MODELS:
        z = np.load(os.path.join(V11_PATHS["v7_cache"], "seq_emb", f"{m}_test_fp32.npz"))
        E_seq_test.append(hsl_fuse.l2_table(n_test, z["games"].astype(np.int64), z["emb"]))
    E_avg_test = l2norm(np.concatenate(E_seq_test, axis=1).astype(np.float32))

    ta = np.load(os.path.join(V11_PATHS["v7_cache"], "test_out.npz"))
    E_A_test = l2norm(ta["emb"].astype(np.float32))

    meta_tr = np.load(os.path.join(V11_PATHS["rerank_cache"], "meta.npz"))
    val_pkl = pickle.load(open(os.path.join(V11_PATHS["rerank_cache"], "val.pkl"), "rb"))
    pl_tr = meta_tr["player"]
    n_all = len(pl_tr)
    isv = np.zeros(int(pl_tr.max()) + 1, dtype=bool)
    isv[val_pkl["val_players"]] = True
    gf = np.load(os.path.join(V11_PATHS["v7_cache"], "gf2_target.npz"))
    m_tr = gf["gidx"] < n_all
    gids, Fm = gf["gidx"][m_tr], gf["F"][m_tr]
    trm = ~isv[pl_tr[gids]]
    plda = hsl_fuse.PLDA(Fm[trm], pl_tr[gids][trm])

    tgf = np.load(os.path.join(V11_PATHS["v7_cache"], "test_gf2.npz"))
    t_ids, Ft = tgf["gidx"].astype(np.int64), tgf["F"].astype(np.float32)
    ZG_test = np.zeros((n_test, Fm.shape[1]), np.float32)
    ZG_test[t_ids] = plda.transform(Ft)
    E_mlp_test = hsl_fuse.l2_table(
        n_test, t_ids, hsl_infer.mlp_embed(os.path.join(V11_PATHS["stylo_work"], "test_assets", "mlp_f2_v2.pt"), Ft)
    )

    sub_scores_dir = os.path.join(V11_PATHS["rerank_cache"], "sub")
    out = {}
    for p in T["pools"]:
        if p["kind"] != "id2":
            continue
        pname = p["name"]
        q_list = [np.asarray(g, dtype=np.int64) for _, g in p["q"]]
        cidx = np.stack(p["cand"]).astype(np.int64)
        N, nC = len(q_list), cidx.shape[0]

        d3 = np.load(os.path.join(sub_scores_dir, f"sub_d3_alarge_{pname}_score.npy")).astype(np.float32)
        Dd = zrow(np.load(os.path.join(sub_scores_dir, f"sub_d1_{pname}_score.npy")).astype(np.float32))
        Aa = (d3 - Dd).astype(np.float32)
        plda_raw = plda.scores(ZG_test, p["cand"], q_list, 10)
        _, v7_inter = V7S.score_id2_pool_v7(
            D_z=Dd, A_z=Aa, plda_z=plda_raw,
            E_seq_list=E_seq_test, E_A=E_A_test, E_mlp=E_mlp_test,
            scol=scol_t, cidx=cidx, q_list=q_list,
            return_intermediates=True,
        )
        Xs_v8 = np.stack([S_raw_t[pname][k] for k in skeys_v8], -1).astype(np.float32)
        X_v8 = np.concatenate([v7_inter["X"], Xs_v8], -1).astype(np.float32)

        # Observable metadata (exact parity with compute_val_meta_extended)
        cb = (scol_t[cidx] == 0).mean(1).astype(np.float32)
        cl = np.log1p(len_t[cidx].mean(1)).astype(np.float32)
        chd = (hd_t[cidx] >= 1).mean(1).astype(np.float32)
        Ec = E_avg_test[cidx]
        gram = np.einsum("cid,cjd->cij", Ec, Ec)
        ci = ((gram.sum((1, 2)) - 10.0) / 90.0).astype(np.float32)

        qb = np.array([(scol_t[g] == 0).mean() for g in q_list], np.float32)
        ql = np.array([np.log1p(len_t[g].mean()) for g in q_list], np.float32)
        qhd = np.array([(hd_t[g] >= 1).mean() for g in q_list], np.float32)
        qsz = np.array([len(g) for g in q_list], np.float32)
        qi = np.zeros(N, np.float32)
        for i, g in enumerate(q_list):
            if len(g) > 1:
                eg = E_avg_test[g]
                gr = eg @ eg.T
                qi[i] = (gr.sum() - len(g)) / (len(g) * (len(g) - 1))

        meta = dict(
            q_bfrac=qb,
            q_len=ql,
            q_has_hd=np.zeros(N, dtype=bool),
            q_intra=qi,
            c_bfrac=np.broadcast_to(cb[None, :], (N, nC)).copy(),
            c_len=np.broadcast_to(cl[None, :], (N, nC)).copy(),
            c_intra=np.broadcast_to(ci[None, :], (N, nC)).copy(),
            same_col=(qb[:, None] * cb[None, :] + (1.0 - qb[:, None]) * (1.0 - cb[None, :])).astype(np.float32),
            q_hd_frac=qhd,
            c_hd_frac=np.broadcast_to(chd[None, :], (N, nC)).copy(),
            same_hd=(qhd[:, None] * chd[None, :] + (1.0 - qhd[:, None]) * (1.0 - chd[None, :])).astype(np.float32),
            q_size=qsz,
        )

        # Load frozen v11_s1 Stage-1 and recompute exact Stage-2
        S_s1 = np.load(os.path.join(V11_PATHS["v11_art"], f"{pname}_v11_s1_stage1_score.npy")).astype(np.float32)
        S_s2 = apply_stage2_recipe(
            S_s1,
            g3_t2_test[f"{pname}_v10hub_top30"],
            g3_t2_test[f"{pname}_v10hub_logits"],
            g3_t2_test[f"{pname}_v10hub_Stri_30"],
            g3_t2_test[f"{pname}_v8hub_top30"],
            g3_t2_test[f"{pname}_v8hub_logits"],
            g3_t2_test[f"{pname}_v8hub_Stri_30"],
            g3_t1_test[f"{pname}_v8hub_top20"],
            g3_t1_test[f"{pname}_v8hub_logits"],
            g3_t1_test[f"{pname}_v8hub_Sv6_20"],
            V11_S2_CFG,
        ).astype(np.float32)
        S_fin_saved = np.load(os.path.join(V11_PATHS["v11_art"], f"{pname}_v11_s1_score.npy")).astype(np.float32)
        S_fin_chk = apply_stage3_postproc(S_s2, V11_S3_CFG)
        max_d = float(np.max(np.abs(S_fin_chk - S_fin_saved)))
        assert max_d < 1e-4, f"v11_s1 test Stage-2/3 parity failed on {pname}: {max_d}"

        out[pname] = dict(
            X_v8=X_v8,
            g4={k[len(pname) + 1:]: g4_ts[k].astype(np.float32) for k in g4_ts.keys() if k.startswith(f"{pname}_") and k not in (f"{pname}_qids", f"{pname}_cand_ids")},
            ts={k[len(pname) + 1:]: ts_s[k].astype(np.float32) for k in ts_s.keys() if k.startswith(f"{pname}_")},
            g2a={k[len(pname) + 1:]: g2a_ts[k].astype(np.float32) for k in g2a_ts.keys() if k.startswith(f"{pname}_") and k not in (f"{pname}_qids", f"{pname}_cand_ids")},
            seq3={k[len(pname) + 1:]: seq3_ts[k].astype(np.float32) for k in seq3_ts.keys() if k.startswith(f"{pname}_") and k not in (f"{pname}_qids", f"{pname}_cand_ids")},
            g3_t2=dict(
                v10_top=g3_t2_test[f"{pname}_v10hub_top30"].astype(np.int32),
                v10_L=g3_t2_test[f"{pname}_v10hub_logits"].astype(np.float32),
                v10_L_seeds=g3_t2_test[f"{pname}_v10hub_logits_per_seed"].astype(np.float32),
                v10_Sref=g3_t2_test[f"{pname}_v10hub_Stri_30"].astype(np.float32),
                v8_top=g3_t2_test[f"{pname}_v8hub_top30"].astype(np.int32),
                v8_L=g3_t2_test[f"{pname}_v8hub_logits"].astype(np.float32),
                v8_L_seeds=g3_t2_test[f"{pname}_v8hub_logits_per_seed"].astype(np.float32),
                v8_Sref=g3_t2_test[f"{pname}_v8hub_Stri_30"].astype(np.float32),
            ),
            g3_t1=dict(
                v8_top=g3_t1_test[f"{pname}_v8hub_top20"].astype(np.int32),
                v8_L=g3_t1_test[f"{pname}_v8hub_logits"].astype(np.float32),
                v8_Sref=g3_t1_test[f"{pname}_v8hub_Sv6_20"].astype(np.float32),
            ),
            meta=meta,
            S_s1=S_s1,
            S_s2=S_s2,
            S_fin=S_fin_saved,
            n_pools=1,
            qids=np.array([qid for qid, _ in p["q"]]),
            cand_ids=np.array(p["cand_ids"]),
        )
        say(f"[test:{pname}] loaded X_v8={X_v8.shape}, S_s1={S_s1.shape}, v11_s1 parity max_diff={max_d:.2e}")
    return out
