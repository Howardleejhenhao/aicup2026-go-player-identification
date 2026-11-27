#!/usr/bin/env python3
"""Full-Scale Stylometry + v7_clean + Safe LOO-Soft-EM Fusion, Multi-Seed Frozen Eval,
Test Parity Cross-Check, Reusable Score Export, and Candidate CSV Generator (NO upload!).

Evaluates strictly paired on:
  - s31 (5-fold player-disjoint OOF, used exclusively to fit & select)
  - FROZEN s32 (overall, HD==0, n=1/2/3/5, n=1 color-mismatch/match, singletons/repeats)
  - FROZEN s33, s34_tm (333q x 500c), s35_subp (333q x 500c, max_mult=2)

Cross-checks test `v7_clean + Safe EM` reconstruction against verified `pub2_v7_score.npy`
and `priv2_v7_score.npy`, exports reusable float32 val/test stylometry component matrices,
and writes a fully verified candidate CSV `submission_player_d3_hsl_v8_stylo.csv` (id1 Hungarian + best id2).
"""
import os
import sys
import json
import math
import time
import pickle
import argparse
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")

for p in (
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    THIS_DIR,
):
    if p not in sys.path:
        sys.path.insert(0, p)

from player_id.rerank.harness import (
    SZ,
    SEQ_MODELS,
    ValAssets,
    load_or_build_split,
    zrow,
    l2norm,
    rr,
    paired_summary,
)
from player_id.rerank.exp1_calib_qmf import (
    fit_cl_torch,
    sweep_hub_fast,
    apply_hub_fast,
    compute_observable_meta,
)
from player_id.rerank.exp3_transductive import precompute_pool_graphs
from player_id.rerank.exp4_id1_and_stack import apply_loo_soft_em_safe
import hsl_fuse
import hsl_infer
import hsl_submit_v7 as V7S


def load_all_stylo_scores(work_dir):
    """Load all full-scale stylometry scores into nested dict: S[split_name][feat_name] = float32[N, nC]."""
    files = [
        "scores_sparse_full.npz",
        "scores_tac_full.npz",
        "scores_svd_local.npz",
        "scores_svd_midinv.npz",
        "scores_svd_joseki.npz",
        "scores_mlp_full.npz",
    ]
    S = {}
    for fn in files:
        path = os.path.join(work_dir, fn)
        z = np.load(path)
        for k in z.files:
            sn, feat = k.split("__", 1)
            S.setdefault(sn, {})[feat] = z[k].astype(np.float32)
    return S


def build_stylo_composites(S_split):
    """Build deterministic z-averaged stylometry composites for one split (val or test)."""
    def zm(keys):
        return zrow(np.mean([S_split[k] for k in keys], axis=0))

    comp = {
        "COMP_shape_resid": zm([
            "sp_p3_lib_resid", "sp_p3_last_resid", "sp_p3_ph_resid",
            "sp_d12_canon_resid", "sp_p5_canon_resid", "sp_p3_post_resid",
            "sp_shape_chain_resid", "sp_rhythm_resid",
        ]),
        "COMP_mid_inv": zm([
            "sp_p3_lib_mid_resid", "sp_p3_last_mid_resid", "sp_p3_ph_mid_resid",
            "sp_d12_mid_resid", "sp_p5_mid_resid",
        ]),
        "COMP_joseki_open": zm([
            "sp_corner_seq_resid", "sp_corner_seq_cmatch",
            "sp_canon_open_cmatch", "sp_canon_open_bm25",
        ]),
        "COMP_tactical": zm(["tac_plda", "tac_pool_plda", "tac_cent"]),
        "COMP_tactical_bal": zm(["tac_plda", "tac_plda_bal", "tac_pool_plda_bal", "tac_bal_l2"]),
        "COMP_svd_plda": zm([
            "svd_local_plda", "svd_local_pool_plda",
            "svd_midinv_plda", "svd_midinv_pool_plda",
            "svd_joseki_plda", "svd_joseki_pool_plda",
        ]),
        "COMP_svd_bal": zm([
            "svd_local_plda", "svd_local_plda_bal", "svd_local_pool_plda_bal",
            "svd_midinv_plda", "svd_midinv_plda_bal", "svd_midinv_pool_plda_bal",
            "svd_joseki_plda", "svd_joseki_plda_bal", "svd_joseki_pool_plda_bal",
        ]),
        "COMP_ccmlp": zm(["ccmlp_cent", "ccmlp_pool_plda", "ccmlp_inv_cent", "ccmlp_inv_pool_plda"]),
        "COMP_ccmlp_bal": zm([
            "ccmlp_cent", "ccmlp_bal_l2", "ccmlp_both", "ccmlp_pool_plda_bal",
            "ccmlp_inv_cent", "ccmlp_inv_bal_l2", "ccmlp_inv_pool_plda_bal",
        ]),
        "COMP_ccmlp_subc": zm(["ccmlp_bal_l2", "ccmlp_both", "ccmlp_pool_plda_bal"]),
        "COMP_ccmlp_inv_subc": zm(["ccmlp_inv_bal_l2", "ccmlp_inv_both", "ccmlp_inv_pool_plda_bal"]),
    }
    return comp


def precompute_pool_graphs_with_stylo(assets, split, E_stylo_val, stylo_weight=1.0):
    """Build pool Q_cent / C_cent graphs concatenating v7's 6 embeddings + stylometry CrossColorMLP embeddings."""
    E_cat = l2norm(np.concatenate(
        [assets.E_seq[m] for m in SEQ_MODELS] + [assets.E_A, assets.E_mlp]
        + [stylo_weight * l2norm(e) for e in E_stylo_val],
        axis=1,
    ))
    graphs = []
    for p in split.pools:
        cidx = assets.loc(np.stack(p["cand"]))
        q_list = [assets.loc(g) for g in p["q"]]
        C_cent = l2norm(E_cat[cidx].mean(1))
        Q_cent = l2norm(np.stack([E_cat[g].mean(0) for g in q_list]))
        q_sizes = np.array([len(g) for g in q_list], np.float32)
        graphs.append(dict(C_cent=C_cent, Q_cent=Q_cent, q_sizes=q_sizes))
    return graphs


def apply_loo_soft_em_single_pool_ext(S, E_list, weights, cidx, q_list, tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5):
    """Single-pool Safe LOO-Soft-EM supporting arbitrary weighted embedding list (exact parity with batch version)."""
    nc = float(cidx.shape[1])
    used = np.unique(np.concatenate([cidx.ravel(), np.concatenate(q_list)]))
    g2loc = np.searchsorted(used, cidx)
    q_loc = [np.searchsorted(used, g) for g in q_list]
    cat_parts = [w * l2norm(E[used]) for E, w in zip(E_list, weights)]
    E_cat = l2norm(np.concatenate(cat_parts, axis=1))
    C_cent = l2norm(E_cat[g2loc].mean(1)).astype(np.float64)
    Q_cent = l2norm(np.stack([E_cat[g].mean(0) for g in q_loc])).astype(np.float64)
    qn = np.array([len(g) for g in q_list], dtype=np.float64)

    s = np.asarray(S, dtype=np.float64)
    z = s / float(tau)
    z -= z.max(axis=1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(axis=1, keepdims=True)
    P_eff = np.where(P >= float(conf_thr), P, 0.0) * (float(weight) * qn[:, None])

    num_tot = nc * C_cent + P_eff.T @ Q_cent
    dot_tot = Q_cent @ num_tot.T
    dot_loo = dot_tot - P_eff
    n2_tot = (num_tot ** 2).sum(axis=1)[None, :]
    n2_loo = np.maximum(n2_tot - 2.0 * P_eff * dot_tot + P_eff ** 2, 1e-9)
    d_em = dot_loo / np.sqrt(n2_loo) - (Q_cent @ C_cent.T)
    return (s + float(gamma) * d_em).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="work/.cache/exp-stylometry-full")
    ap.add_argument("--out_dir", default=".bot/artifacts/exp-stylometry-full")
    ap.add_argument("--rerank_cache", default=".worktrees/exp-rerank/.cache_data")
    ap.add_argument("--v7_cache", default=".worktrees/v7-submit/.cache_data/test")
    ap.add_argument("--v7_sub_dir", default=".bot/artifacts/player-humansl/submission")
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load Validation Assets, Splits s31..s35, v7 Track2, and Full Stylometry Scores
    # ------------------------------------------------------------------
    assets = ValAssets(args.rerank_cache)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(args.rerank_cache, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(args.rerank_cache, "cache32.npz")),
        "s33": load_or_build_split(assets, "seed33", 33, reps=8, nq=500, maxcand=400, max_mult=0),
        "s34": load_or_build_split(assets, "seed34_tm", 34, reps=8, nq=333, maxcand=500, max_mult=0),
        "s35": load_or_build_split(assets, "seed35_subp", 35, reps=8, nq=333, maxcand=500, max_mult=2),
    }
    metas = {k: compute_observable_meta(assets, sp) for k, sp in splits.items()}
    t2 = np.load(os.path.join(args.rerank_cache, "track2_feats.npz"))

    # Precompute multiplicity masks
    mult_masks = {}
    for k, sp in splits.items():
        mult = np.zeros(sp.N, np.int32)
        nq = sp.N // 8
        for pi in range(8):
            sl = slice(pi * nq, (pi + 1) * nq)
            vc = np.bincount(sp.ans[sl], minlength=sp.n_cand)
            mult[sl] = vc[sp.ans[sl]]
        mult_masks[k] = (mult == 1, mult >= 2)

    S_raw = load_all_stylo_scores(args.work_dir)
    S_comp = {sn: build_stylo_composites(S_raw[sn]) for sn in S_raw}
    for sn in S_raw:
        S_raw[sn].update(S_comp[sn])
    say(f"Loaded stylometry scores across {sorted(S_raw.keys())} ({len(S_raw['s31'])} features each)")

    # Load stylometry embeddings for LOO-Soft-EM graph comparison
    embs_z = np.load(os.path.join(args.work_dir, "stylo_embs_full.npz"))
    assert np.array_equal(embs_z["val_games"], assets.vg), "val_games ordering mismatch!"
    E_st_full_val = embs_z["E_full_val"].astype(np.float32)
    E_st_inv_val = embs_z["E_inv_val"].astype(np.float32)
    E_st_full_test = embs_z["E_full_test"].astype(np.float32)
    E_st_inv_test = embs_z["E_inv_test"].astype(np.float32)
    id2_games = embs_z["id2_games"].astype(np.int64)

    graphs_v7 = {k: precompute_pool_graphs(assets, splits[k])[1] for k in splits}
    graphs_v8 = {k: precompute_pool_graphs_with_stylo(assets, splits[k], [E_st_full_val, E_st_inv_val], stylo_weight=1.0) for k in splits}
    say("Precomputed v7 and v8 (+stylo emb) LOO-Soft-EM pool graphs for s31..s35")

    # ------------------------------------------------------------------
    # 2. Exact v6 Baseline Reproduction
    # ------------------------------------------------------------------
    s31 = splits["s31"]
    S_v6_oof31 = np.zeros((s31.N, s31.n_cand), np.float32)
    for f in range(5):
        tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
        wf = fit_cl_torch(s31.X_v6[tr], s31.ans[tr], max_iter=30)
        Sr = s31.X_v6 @ wf; sc = float(Sr[tr].std(1).mean())
        hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc)
        S_v6_oof31[te] = apply_hub_fast(Sr, 8, hb[0], hb[1], sc)[te]
    w_v6 = fit_cl_torch(s31.X_v6, s31.ans, max_iter=30)
    Sr31_v6 = s31.X_v6 @ w_v6; sc_v6 = float(Sr31_v6.std(1).mean()); hb_v6 = (0.4, 0.02)
    base_rr = {"s31": rr(S_v6_oof31, s31.ans)}
    for k in ("s32", "s33", "s34", "s35"):
        base_rr[k] = rr(apply_hub_fast(splits[k].X_v6 @ w_v6, 8, hb_v6[0], hb_v6[1], sc_v6), splits[k].ans)
    say("v6 BASE: " + " | ".join(f"{k}={base_rr[k].mean():.4f}" for k in ("s31", "s32", "s33", "s34", "s35")))
    assert abs(base_rr["s31"].mean() - 0.6667) < 0.0005
    assert abs(base_rr["s32"].mean() - 0.6517) < 0.0005

    # Standalone full-scale stylometry summary on s32 (for report comparison vs 160k pilot!)
    standalone_s32 = {}
    for fn in (
        "sp_p5_canon_resid", "sp_d12_canon_resid", "sp_corner_seq_resid", "sp_canon_open_cmatch",
        "tac_plda", "tac_plda_bal", "tac_pool_plda",
        "svd_local_plda", "svd_midinv_plda", "svd_joseki_plda",
        "ccmlp_cent", "ccmlp_bal_l2", "ccmlp_both", "ccmlp_pool_plda", "ccmlp_pool_plda_bal",
        "ccmlp_inv_cent", "ccmlp_inv_bal_l2", "ccmlp_inv_pool_plda", "ccmlp_inv_pool_plda_bal",
        "COMP_shape_resid", "COMP_mid_inv", "COMP_joseki_open",
        "COMP_tactical", "COMP_tactical_bal", "COMP_svd_plda", "COMP_svd_bal",
        "COMP_ccmlp", "COMP_ccmlp_bal",
    ):
        if fn in S_raw["s32"]:
            r32 = rr(S_raw["s32"][fn], splits["s32"].ans)
            m1 = splits["s32"].sizes == 1
            sc_ans = metas["s32"]["same_col"][np.arange(splits["s32"].N), splits["s32"].ans]
            standalone_s32[fn] = dict(
                s32_all=round(float(r32.mean()), 4),
                s32_n1_mis=round(float(r32[m1 & (sc_ans <= 0.4)].mean()), 4),
                s32_n1_mat=round(float(r32[m1 & (sc_ans >= 0.6)].mean()), 4),
            )
    say("Key full-scale standalone s32 scores:")
    for fn in ("tac_plda", "svd_local_plda", "svd_midinv_plda", "svd_joseki_plda",
               "ccmlp_cent", "ccmlp_bal_l2", "ccmlp_both", "ccmlp_pool_plda", "ccmlp_pool_plda_bal",
               "ccmlp_inv_cent", "ccmlp_inv_bal_l2", "COMP_ccmlp", "COMP_ccmlp_bal"):
        if fn in standalone_s32:
            v = standalone_s32[fn]
            say(f"  {fn:24s}: s32={v['s32_all']:.4f} (n1_mis={v['s32_n1_mis']:.4f}, n1_mat={v['s32_n1_mat']:.4f})")

    # ------------------------------------------------------------------
    # 3. Feature Builders & Strictly Paired Multi-Seed Evaluation
    # ------------------------------------------------------------------
    def get_v7_clean_X(k):
        return np.stack([
            splits[k].F["D"], splits[k].F["A"],
            t2[f"{k}_A_bal_l2"].astype(np.float32), t2[f"{k}_A_both"].astype(np.float32), t2[f"{k}_A_pplda_bal"].astype(np.float32),
            zrow(splits[k].F["plda_f2"]),
            t2[f"{k}_M_cent"].astype(np.float32), t2[f"{k}_M_pplda_bal"].astype(np.float32),
            t2[f"{k}_seq_bal_l2"].astype(np.float32), t2[f"{k}_seq_both"].astype(np.float32), t2[f"{k}_seq_pplda_bal"].astype(np.float32),
            splits[k].seq5,
        ], -1).astype(np.float32)

    STYLO_6_STD = ["COMP_shape_resid", "COMP_mid_inv", "COMP_joseki_open", "COMP_tactical", "COMP_svd_plda", "COMP_ccmlp"]
    STYLO_6_BAL = ["COMP_shape_resid", "COMP_mid_inv", "COMP_joseki_open", "COMP_tactical", "COMP_svd_plda", "COMP_ccmlp_bal"]
    STYLO_11_RICH = [
        "COMP_shape_resid", "COMP_mid_inv", "COMP_joseki_open",
        "tac_plda", "tac_pool_plda",
        "svd_local_plda", "svd_midinv_plda", "svd_joseki_plda",
        "ccmlp_cent", "ccmlp_bal_l2", "ccmlp_pool_plda",
        "ccmlp_inv_cent", "ccmlp_inv_pool_plda",
    ]
    STYLO_10_CLEAN = [
        "COMP_shape_resid", "COMP_mid_inv", "COMP_joseki_open",
        "tac_plda",
        "svd_local_plda", "svd_midinv_plda", "svd_joseki_plda",
        "ccmlp_cent", "ccmlp_pool_plda", "ccmlp_inv_cent",
    ]

    def build_stack(base_mode, stylo_keys):
        def _fn(k):
            Xb = splits[k].X_v6 if base_mode == "v6" else get_v7_clean_X(k)
            if not stylo_keys:
                return Xb
            Xs = np.stack([S_raw[k][f] for f in stylo_keys], -1).astype(np.float32)
            return np.concatenate([Xb, Xs], -1)
        return _fn

    results = {}
    v7_em_rr = {}

    def eval_config(label, base_mode, stylo_keys, lam=5e-2, em_cfg=None, em_graph_kind="v7"):
        build_fn = build_stack(base_mode, stylo_keys)
        Xmap = {k: build_fn(k) for k in ("s31", "s32", "s33", "s34", "s35")}
        X31 = Xmap["s31"]
        gmap = graphs_v7 if em_graph_kind == "v7" else graphs_v8

        def apply_all(S_raw_m, k, hb, sc):
            Sh = apply_hub_fast(S_raw_m, 8, hb[0], hb[1], sc)
            if em_cfg is not None:
                tau, thr, gm = em_cfg
                Sh = apply_loo_soft_em_safe(Sh, gmap[k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm)
            return Sh

        # 5-fold player-disjoint OOF on s31
        S_oof = np.zeros((s31.N, s31.n_cand), np.float32)
        for f in range(5):
            tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
            wf = fit_cl_torch(X31[tr], s31.ans[tr], lam=lam, max_iter=50)
            Sr = X31 @ wf; sc = float(Sr[tr].std(1).mean())
            hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc)
            S_oof[te] = apply_all(Sr, "s31", hb, sc)[te]
        r31 = rr(S_oof, s31.ans)

        # Fit once on ALL s31 -> FROZEN eval on s32, s33, s34, s35
        wall = fit_cl_torch(X31, s31.ans, lam=lam, max_iter=50)
        Sr31 = X31 @ wall; sc31 = float(Sr31.std(1).mean())
        hb31 = sweep_hub_fast(Sr31, 8, np.arange(s31.N), s31.ans, sc31)

        row = dict(
            base_mode=base_mode,
            stylo_keys=list(stylo_keys),
            lam=lam,
            em_cfg=em_cfg,
            em_graph_kind=em_graph_kind,
            w31=[float(x) for x in wall],
            scale31=float(sc31),
            hub31=list(hb31),
        )
        S32_frozen = None
        for k, rk_ov in [("s31", r31)] + [(k, None) for k in ("s32", "s33", "s34", "s35")]:
            if rk_ov is None:
                Sk = apply_all(Xmap[k] @ wall, k, hb31, sc31)
                if k == "s32":
                    S32_frozen = Sk
                rk = rr(Sk, splits[k].ans)
            else:
                rk = rk_ov
            ps = paired_summary(rk, base_rr[k], splits[k].sizes, splits[k].ans_player)
            m1 = splits[k].sizes == 1
            sc_ans = metas[k]["same_col"][np.arange(splits[k].N), splits[k].ans]
            no_hd = ~metas[k]["q_has_hd"]
            m_sing, m_rep = mult_masks[k]
            ps["nohd"] = float(rk[no_hd].mean())
            ps["d_nohd"] = float((rk[no_hd] - base_rr[k][no_hd]).mean())
            ps["n1_lo"] = float(rk[m1 & (sc_ans <= 0.4)].mean())
            ps["n1_hi"] = float(rk[m1 & (sc_ans >= 0.6)].mean())
            ps["d_n1_lo"] = float((rk[m1 & (sc_ans <= 0.4)] - base_rr[k][m1 & (sc_ans <= 0.4)]).mean())
            ps["d_sing"] = float((rk[m_sing] - base_rr[k][m_sing]).mean())
            ps["d_rep"] = float((rk[m_rep] - base_rr[k][m_rep]).mean())
            if k in v7_em_rr:
                ps["d_vs_v7em"] = float((rk - v7_em_rr[k]).mean())
            row[k] = ps
            if label == "v7_clean + SafeEM(g=2.5)":
                v7_em_rr[k] = rk

        results[label] = row
        s_str = " | ".join(f"{k}:{row[k]['all']:.4f}({row[k]['d']:+.4f},cz={row[k]['cz']:+.1f})" for k in ("s31", "s32", "s33", "s34", "s35"))
        say(f"{label:38s} | {s_str}")
        r32 = row["s32"]
        say(f"   s32: n1={r32['n1']:.4f}({r32['dn1']:+.4f}) n2={r32['n2']:.4f}({r32['dn2']:+.4f}) n3={r32['n3']:.4f}({r32['dn3']:+.4f}) n5={r32['n5']:.4f}({r32['dn5']:+.4f}) | HD0={r32['nohd']:.4f}({r32['d_nohd']:+.4f}) | lo={r32['n1_lo']:.4f}({r32['d_n1_lo']:+.4f}) | sing={r32['d_sing']:+.4f} rep={r32['d_rep']:+.4f}")
        return row, S32_frozen

    say("\n=== PAIRED MULTI-SEED EVALUATION (s31=5f-OOF, s32..s35=FROZEN) ===")
    eval_config("v7_clean (12f)", "v7", [], lam=5e-2, em_cfg=None)
    eval_config("v7_clean + SafeEM(g=2.5)", "v7", [], lam=5e-2, em_cfg=(0.25, 0.65, 2.5), em_graph_kind="v7")
    eval_config("v6 + FullStylo_6std", "v6", STYLO_6_STD, lam=5e-2, em_cfg=None)
    eval_config("v6 + FullStylo_6bal", "v6", STYLO_6_BAL, lam=5e-2, em_cfg=None)
    eval_config("v7_clean + FullStylo_6std", "v7", STYLO_6_STD, lam=5e-2, em_cfg=None)
    eval_config("v7_clean + FullStylo_6bal", "v7", STYLO_6_BAL, lam=5e-2, em_cfg=None)
    eval_config("v7_clean + FullStylo_10clean", "v7", STYLO_10_CLEAN, lam=1e-1, em_cfg=None)
    eval_config("v7_clean + FullStylo_13rich", "v7", STYLO_11_RICH, lam=1e-1, em_cfg=None)

    # Test Safe LOO-Soft-EM on top of the top v7+FullStylo configs (comparing v7 graph vs v8 +stylo graph!)
    cand_no_em = [
        ("v7_clean + FullStylo_6std", STYLO_6_STD, 5e-2),
        ("v7_clean + FullStylo_6bal", STYLO_6_BAL, 5e-2),
        ("v7_clean + FullStylo_10clean", STYLO_10_CLEAN, 1e-1),
        ("v7_clean + FullStylo_13rich", STYLO_11_RICH, 1e-1),
    ]
    best_no_em = max(cand_no_em, key=lambda x: results[x[0]]["s31"]["all"])
    say(f"\nBest pre-EM config by STRICT s31 5f-OOF: {best_no_em[0]} (s31={results[best_no_em[0]]['s31']['all']:.4f})")

    # Evaluate Safe LOO-Soft-EM on both 6bal and best_no_em (with v7 graph & v8 graph)
    em_candidates = []
    for base_lbl, skeys, lam_v in ([("6bal", STYLO_6_BAL, 5e-2)] + ([(best_no_em[0].split("FullStylo_")[1], best_no_em[1], best_no_em[2])] if best_no_em[0] != "v7_clean + FullStylo_6bal" else [])):
        for gkind in ("v7", "v8"):
            for gm in (2.5,):
                lbl = f"v7+Stylo_{base_lbl}+EM({gkind},g={gm})"
                row, S32_f = eval_config(lbl, "v7", skeys, lam=lam_v, em_cfg=(0.25, 0.65, gm), em_graph_kind=gkind)
                em_candidates.append((lbl, row, S32_f))

    # Select FINAL winner strictly by s31 5-fold OOF!
    all_selectable = [(lbl, results[lbl], None) for lbl, _, _ in cand_no_em] + em_candidates
    win_lbl, win_row, win_S32_ref = max(all_selectable, key=lambda x: x[1]["s31"]["all"])
    if win_S32_ref is None:
        _, win_S32_ref = eval_config(win_lbl, win_row["base_mode"], win_row["stylo_keys"], lam=win_row["lam"], em_cfg=win_row["em_cfg"], em_graph_kind=win_row["em_graph_kind"])
    say(f"\n>>> STRICT s31-OOF WINNER: {win_lbl}")
    say(f"    s31-OOF={win_row['s31']['all']:.4f} | s32-frz={win_row['s32']['all']:.4f} ({win_row['s32']['d']:+.4f} vs v6, cz={win_row['s32']['cz']:+.1f}) | s33={win_row['s33']['all']:.4f} | s34={win_row['s34']['all']:.4f} | s35={win_row['s35']['all']:.4f}")
    say(f"    hub31={win_row['hub31']}, scale31={win_row['scale31']:.6f}, len(w31)={len(win_row['w31'])}")

    # ------------------------------------------------------------------
    # 4. End-to-End Single-Pool s32 Parity & Determinism Check
    # ------------------------------------------------------------------
    say("\n=== END-TO-END SINGLE-POOL s32 PARITY & DETERMINISM CHECK ===")
    w_win = np.array(win_row["w31"], np.float32)
    sc_win = float(win_row["scale31"])
    hb_win = tuple(win_row["hub31"])
    em_win = win_row["em_cfg"]
    gkind_win = win_row["em_graph_kind"]
    skeys_win = win_row["stylo_keys"]

    def score_single_pool_v8(X_v7_p, S_st_p, E_seq_list, E_A, E_mlp, E_st_list, cidx, q_list):
        Xs = np.stack([S_st_p[k] for k in skeys_win], -1).astype(np.float32)
        X = np.concatenate([X_v7_p, Xs], -1).astype(np.float32)
        S_lin = (X @ w_win).astype(np.float32)
        S_hub = V7S.apply_hub_single_pool(S_lin, alpha=hb_win[0], kfrac=hb_win[1], scale=sc_win)
        if em_win is None:
            return S_hub
        tau, thr, gm = em_win
        if gkind_win == "v7":
            E_list = list(E_seq_list) + [E_A, E_mlp]
            wts = [1.0] * len(E_list)
        else:
            E_list = list(E_seq_list) + [E_A, E_mlp] + list(E_st_list)
            wts = [1.0] * len(E_list)
        return apply_loo_soft_em_single_pool_ext(S_hub, E_list, wts, cidx, q_list, tau=tau, conf_thr=thr, weight=1.0, gamma=gm)

    s32 = splits["s32"]
    X_v7_s32 = get_v7_clean_X("s32")
    E_seq_val_list = [assets.E_seq[m] for m in SEQ_MODELS]
    S32_run1_parts, S32_run2_parts = [], []
    nq32 = s32.N // 8
    for pi, p in enumerate(s32.pools):
        sl = slice(pi * nq32, (pi + 1) * nq32)
        cidx = assets.loc(np.stack(p["cand"]))
        q_list = [assets.loc(g) for g in p["q"]]
        S_st_p = {k: S_raw["s32"][k][sl] for k in skeys_win}
        sp1 = score_single_pool_v8(X_v7_s32[sl], S_st_p, E_seq_val_list, assets.E_A, assets.E_mlp, [E_st_full_val, E_st_inv_val], cidx, q_list)
        sp2 = score_single_pool_v8(X_v7_s32[sl], S_st_p, E_seq_val_list, assets.E_A, assets.E_mlp, [E_st_full_val, E_st_inv_val], cidx, q_list)
        S32_run1_parts.append(sp1)
        S32_run2_parts.append(sp2)
    S32_run1 = np.concatenate(S32_run1_parts, axis=0)
    S32_run2 = np.concatenate(S32_run2_parts, axis=0)
    det_diff = float(np.max(np.abs(S32_run1 - S32_run2)))
    par_diff = float(np.max(np.abs(S32_run1 - win_S32_ref)))
    rr_s32_sp = float(rr(S32_run1, s32.ans).mean())
    say(f"s32 single-pool parity: max|diff|={par_diff:.2e}, determinism max|diff|={det_diff:.2e}, rr={rr_s32_sp:.6f} vs ref={win_row['s32']['all']:.6f}")
    assert det_diff == 0.0, f"Non-deterministic! {det_diff}"
    assert par_diff < 1e-4, f"s32 single-pool parity failed: {par_diff}"

    # ------------------------------------------------------------------
    # 5. Reconstruct Test v7_clean Features, Cross-Check vs Verified pub2/priv2_v7_score.npy,
    #    Score Winning v8_stylo, Export Reusable Float32 Scores & Verified Candidate CSV (NO UPLOAD!)
    # ------------------------------------------------------------------
    say("\n=== TEST SCORING & v7 PARITY CROSS-CHECK ===")
    T = pickle.load(open(os.path.join(args.v7_cache, "test.pkl"), "rb"))
    n_test = len(T["hd"])
    test_scol = T["scol"].astype(np.int8)

    # Load verified cached fp32 MPS sequence embeddings from v7-submit cache
    E_seq_test = []
    for m in SEQ_MODELS:
        z = np.load(os.path.join(args.v7_cache, "seq_emb", f"{m}_test_fp32.npz"))
        E_seq_test.append(hsl_fuse.l2_table(n_test, z["games"].astype(np.int64), z["emb"]))

    # Load A_large test embeddings
    ta = np.load(os.path.join(args.v7_cache, "test_out.npz"))
    E_A_test = l2norm(ta["emb"].astype(np.float32))

    # Fit exact train PLDA & MLP test embeddings (identical to hsl_submit_v7.py)
    meta_tr = np.load(os.path.join(args.rerank_cache, "meta.npz"))
    val_pkl = pickle.load(open(os.path.join(args.rerank_cache, "val.pkl"), "rb"))
    pl_tr = meta_tr["player"]
    n_all = len(pl_tr)
    isv = np.zeros(pl_tr.max() + 1, bool)
    isv[val_pkl["val_players"]] = True
    gf = np.load(os.path.join(args.v7_cache, "gf2_target.npz"))
    m_tr = gf["gidx"] < n_all
    gids, Fm = gf["gidx"][m_tr], gf["F"][m_tr]
    trm = ~isv[pl_tr[gids]]
    plda = hsl_fuse.PLDA(Fm[trm], pl_tr[gids][trm])
    tgf = np.load(os.path.join(args.v7_cache, "test_gf2.npz"))
    t_ids, Ft = tgf["gidx"].astype(np.int64), tgf["F"].astype(np.float32)
    ZG_test = np.zeros((n_test, Fm.shape[1]), np.float32)
    ZG_test[t_ids] = plda.transform(Ft)
    E_mlp_test = hsl_fuse.l2_table(n_test, t_ids, hsl_infer.mlp_embed(os.path.join(args.work_dir, "test_assets", "mlp_f2_v2.pt"), Ft))

    # Map stylometry test embeddings into full [n_test, d] tables
    E_st_full_tbl = hsl_fuse.l2_table(n_test, id2_games, E_st_full_test)
    E_st_inv_tbl = hsl_fuse.l2_table(n_test, id2_games, E_st_inv_test)

    sub_scores_dir = os.path.join(args.rerank_cache, "sub")
    rows = []
    test_audit = {}
    v8_test_scores = {}

    for p in T["pools"]:
        pname = p["name"]
        q_list = [np.asarray(g, dtype=np.int64) for _, g in p["q"]]
        d3 = np.load(os.path.join(sub_scores_dir, f"sub_d3_alarge_{pname}_score.npy")).astype(np.float32)
        assert d3.shape == (len(q_list), len(p["cand"]))

        if p["kind"] == "id1":
            S_out = V7S.hungarian_rerank(d3, boost=1e3)
            top5 = np.argsort(-S_out, axis=1)[:, :5]
            t_base = np.argsort(-d3, axis=1)[:, :5]
            test_audit[pname] = dict(
                kind="id1",
                top1_changed_vs_d3=int((top5[:, 0] != t_base[:, 0]).sum()),
                distinct_top1=int(len(set(top5[:, 0].tolist()))),
            )
            say(f"  [test:{pname:5s}] id1 Hungarian: distinct={test_audit[pname]['distinct_top1']}/400, changed={test_audit[pname]['top1_changed_vs_d3']}")
        else:
            Dd = zrow(np.load(os.path.join(sub_scores_dir, f"sub_d1_{pname}_score.npy")).astype(np.float32))
            Aa = (d3 - Dd).astype(np.float32)
            assert float(np.abs(Aa.mean(1)).max()) < 1e-3 and float(np.abs(Aa.std(1) - 1.0).max()) < 1e-2
            cidx = np.stack(p["cand"]).astype(np.int64)
            plda_raw = plda.scores(ZG_test, p["cand"], q_list, 10)

            # Build exact v7_clean 12 features & cross-check against verified pub2/priv2_v7_score.npy!
            S_v7_chk, v7_inter = V7S.score_id2_pool_v7(
                D_z=Dd, A_z=Aa, plda_z=plda_raw,
                E_seq_list=E_seq_test, E_A=E_A_test, E_mlp=E_mlp_test,
                scol=test_scol, cidx=cidx, q_list=q_list,
                return_intermediates=True,
            )
            S_v7_ref = np.load(os.path.join(args.v7_sub_dir, f"{pname}_v7_score.npy")).astype(np.float32)
            v7_maxd = float(np.max(np.abs(S_v7_chk - S_v7_ref)))
            v7_corr = float(np.corrcoef(S_v7_chk.ravel(), S_v7_ref.ravel())[0, 1])
            say(f"  [test:{pname:5s}] v7_clean parity vs verified {pname}_v7_score.npy: max|diff|={v7_maxd:.2e}, corr={v7_corr:.8f}")
            assert v7_maxd < 1e-3 and v7_corr > 0.999999, f"v7 parity mismatch on {pname}: {v7_maxd}, {v7_corr}"

            # Score winning v8_stylo!
            S_out = score_single_pool_v8(
                v7_inter["X"], S_raw[pname], E_seq_test, E_A_test, E_mlp_test,
                [E_st_full_tbl, E_st_inv_tbl], cidx, q_list,
            )
            assert np.isfinite(S_out).all(), f"Non-finite v8 scores on {pname}!"
            v8_test_scores[pname] = S_out
            np.save(os.path.join(args.out_dir, f"{pname}_v8_stylo_score.npy"), S_out.astype(np.float32))

            top5 = np.argsort(-S_out, axis=1)[:, :5]
            t_v7 = np.argsort(-S_v7_ref, axis=1)[:, :5]
            S_v6_ref = np.load(os.path.join(sub_scores_dir, f"sub_d3_hsl_v6_{pname}_score.npy")).astype(np.float32)
            t_v6 = np.argsort(-S_v6_ref, axis=1)[:, :5]
            qlens = np.array([len(g) for g in q_list])
            _, mcnt = np.unique(top5[:, 0], return_counts=True)
            hist_m = {int(k): int(v) for k, v in zip(*np.unique(mcnt, return_counts=True))}
            by_n = {f"n{n}": int((top5[qlens == n, 0] != t_v7[qlens == n, 0]).sum()) for n in (1, 2, 3, 5)}
            test_audit[pname] = dict(
                kind="id2",
                v7_parity_max_diff=v7_maxd,
                v7_parity_corr=v7_corr,
                score_min=round(float(S_out.min()), 4),
                score_max=round(float(S_out.max()), 4),
                score_std=round(float(S_out.std()), 4),
                top1_changed_vs_v7=int((top5[:, 0] != t_v7[:, 0]).sum()),
                top5_set_changed_vs_v7=int(sum(set(a) != set(b) for a, b in zip(top5, t_v7))),
                top1_changed_vs_v6=int((top5[:, 0] != t_v6[:, 0]).sum()),
                distinct_top1=int(len(set(top5[:, 0].tolist()))),
                top1_mult_hist=hist_m,
                top1_changed_vs_v7_by_n=by_n,
            )
            say(f"  [test:{pname:5s}] v8_stylo: distinct_top1={test_audit[pname]['distinct_top1']}/400, changed_vs_v7={test_audit[pname]['top1_changed_vs_v7']}/400 ({by_n}), changed_vs_v6={test_audit[pname]['top1_changed_vs_v6']}/400, mult={hist_m}")

        for (qid, _), tt in zip(p["q"], top5):
            assert all(p["cand_ids"][j].split("_p_")[0] == qid.split("_q_")[0] for j in tt)
            rows.append([qid] + [p["cand_ids"][j] for j in tt])

    # Write & strictly verify candidate CSV (NO UPLOAD!)
    csv_path = os.path.join(args.out_dir, "submission_player_d3_hsl_v8_stylo.csv")
    sub = pd.DataFrame(rows, columns=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
    ref_sample = pd.read_csv(os.path.join(args.v7_cache, "sample_submission_player_v2.csv"))
    ref_v7 = pd.read_csv(os.path.join(args.v7_sub_dir, "submission_player_d3_hsl_v7.csv"))
    ref_v6 = pd.read_csv(os.path.join(args.v7_sub_dir, "submission_player_d3_hsl_v6.csv"))

    assert len(sub) == 1600
    assert list(sub.columns) == list(ref_sample.columns)
    assert set(sub.question_id) == set(ref_sample.question_id)
    assert (sub.question_id.values == ref_v7.question_id.values).all()
    assert (sub.question_id.values == ref_v6.question_id.values).all()
    assert not sub.isna().any().any()
    assert all(len(set(r[1:])) == 5 for r in rows)

    # Verify id1 rows are 100% identical to v7 (exact 6/6 Hungarian fixes)
    is_id1 = np.array([q.startswith("pub_q_") or q.startswith("priv_q_") for q in sub.question_id.values])
    assert (sub.values[is_id1] == ref_v7.values[is_id1]).all(), "id1 rows differ from v7 Hungarian!"
    sub.to_csv(csv_path, index=False)

    # Re-read CSV and verify 800/800 id2 rows match saved score matrices
    sub_r = pd.read_csv(csv_path)
    for p in T["pools"]:
        if p["kind"] == "id2":
            pname = p["name"]
            S_saved = np.load(os.path.join(args.out_dir, f"{pname}_v8_stylo_score.npy"))
            t_exp = np.argsort(-S_saved, axis=1)[:, :5]
            qids = [qid for qid, _ in p["q"]]
            sub_p = sub_r.set_index("question_id").loc[qids].values
            for qi in range(len(qids)):
                exp_ids = [p["cand_ids"][j] for j in t_exp[qi]]
                assert list(sub_p[qi]) == exp_ids, f"CSV row mismatch on {pname} q={qi}"
    say(f"CSV INTEGRITY & SCORE-MATRIX PARITY 100% PASS -> {csv_path}")

    # ------------------------------------------------------------------
    # 6. Export Compact Reusable Float32 Val & Test Stylometry Component Matrices
    #    (for downstream G3 Cross-Encoder, G2 KataGo, G4 Teachers stacking!)
    # ------------------------------------------------------------------
    export_keys = sorted(set(
        STYLO_6_STD + STYLO_6_BAL + STYLO_11_RICH + ["COMP_tactical_bal", "COMP_svd_bal", "COMP_ccmlp_subc", "COMP_ccmlp_inv_subc"]
    ))
    export_dict = {}
    for sn in ("s31", "s32", "s33", "s34", "s35", "pub2", "priv2"):
        for k in export_keys:
            export_dict[f"{sn}__{k}"] = S_raw[sn][k].astype(np.float32)
    comp_path = os.path.join(args.out_dir, "stylo_full_components_f32.npz")
    np.savez(comp_path, **export_dict)
    say(f"Saved reusable float32 stylometry components ({len(export_keys)} features x 7 splits) -> {comp_path} ({os.path.getsize(comp_path)/1e6:.1f} MB)")

    summary = dict(
        winner=win_lbl,
        winner_params=dict(
            base_mode=win_row["base_mode"],
            stylo_keys=win_row["stylo_keys"],
            lam=win_row["lam"],
            w31=win_row["w31"],
            scale31=win_row["scale31"],
            hub31=win_row["hub31"],
            em_cfg=win_row["em_cfg"],
            em_graph_kind=win_row["em_graph_kind"],
        ),
        v6_base={k: float(base_rr[k].mean()) for k in ("s31", "s32", "s33", "s34", "s35")},
        standalone_s32=standalone_s32,
        configs=results,
        s32_single_pool_parity=dict(max_diff=par_diff, det_diff=det_diff, rr=rr_s32_sp),
        test_audit=test_audit,
        exported_component_keys=export_keys,
        csv_path=os.path.abspath(csv_path),
    )
    out_json = os.path.join(args.out_dir, "v8_stylo_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    say(f"ALL DONE -> {out_json}")


if __name__ == "__main__":
    main()
