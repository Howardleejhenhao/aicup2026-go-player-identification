#!/usr/bin/env python3
"""Step 2 (--stage val / --stage test):
  --stage val : Single Frozen s32 Verification + Single-Pool Deploy Bit-Parity Check + s31/s32 .npy export.
  --stage test: End-to-End pub2/priv2 Test Inference + pub2/priv2 .npy export + Verified 1,600-Row CSV (NO UPLOAD!).

STRICT ANTI-LEAKAGE:
  - Uses the locked Mega-Fusion v10 recipe from v10_selected_recipe.json (100% s31 OOF selected).
"""
import os
import sys
import json
import time
import pickle
import argparse
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_v10 import (
    PATHS,
    SEQ_MODELS,
    ValAssets,
    load_or_build_split,
    zrow,
    l2norm,
    rr,
    apply_hub_fast,
    compute_observable_meta,
    compute_mult_masks,
    load_all_stylo_scores,
    build_stylo_composites,
    add_topK_delta,
    add_dual_topK_delta,
    precompute_pool_graphs_weighted,
    apply_loo_soft_em_safe_batch,
    apply_loo_soft_em_weighted_single_pool,
    load_val_embeddings,
    get_em_spec,
    build_feature_matrix_val,
    rich_metrics,
    top1_full,
    hsl_fuse,
    hsl_infer,
    V7S,
)


def score_single_pool_v10_mega(
    X_v10: np.ndarray,
    w_v10: np.ndarray,
    sc_v10: float,
    hb_v10: tuple,
    X_H: np.ndarray,
    w_H: np.ndarray,
    sc_H: float,
    hb_H: tuple,
    top30_v10: np.ndarray,
    L_t2_v10: np.ndarray,
    Stri_v10: np.ndarray,
    top30_v8: np.ndarray,
    L_t2_v8: np.ndarray,
    Stri_v8: np.ndarray,
    top20_v8: np.ndarray,
    L_t1_v8: np.ndarray,
    Sv6_v8: np.ndarray,
    s2_cfg: dict,
    em_cfg: dict,
    E_list: list,
    em_weights: list,
    cidx: np.ndarray,
    q_list: list,
):
    """Production single-pool Mega-Fusion v10 scoring function (bit-identical to batch pipeline)."""
    S_v10_hub = V7S.apply_hub_single_pool(
        (X_v10 @ w_v10).astype(np.float32), alpha=hb_v10[0], kfrac=hb_v10[1], scale=sc_v10
    )
    S_H_hub = V7S.apply_hub_single_pool(
        (X_H @ w_H).astype(np.float32), alpha=hb_H[0], kfrac=hb_H[1], scale=sc_H
    )
    S_s1 = (0.5 * S_v10_hub + 0.5 * S_H_hub).astype(np.float32)

    S_m = add_dual_topK_delta(
        S_s1,
        top30_v10, L_t2_v10, Stri_v10,
        top30_v8, L_t2_v8, Stri_v8,
        kind="resid_z",
        alpha=float(s2_cfg["a2"]),
        beta=float(s2_cfg["b2"]),
        w_a=0.50,
        mode="union_avg",
    )
    S_pre = add_topK_delta(
        S_m,
        top20_v8, L_t1_v8, Sv6_v8,
        kind="resid_z",
        alpha=float(s2_cfg["a1"]),
        beta=float(s2_cfg["b1"]),
    )
    S_out = apply_loo_soft_em_weighted_single_pool(
        S_pre,
        E_list,
        em_weights,
        cidx,
        q_list,
        tau=float(em_cfg["tau"]),
        conf_thr=float(em_cfg["conf_thr"]),
        weight=1.0,
        gamma=float(em_cfg["gamma"]),
        n_iters=int(em_cfg["n_iters"]),
    )
    return S_out, dict(S_v10_hub=S_v10_hub, S_H_hub=S_H_hub, S_s1=S_s1, S_pre=S_pre)


def load_locked_params(out_dir):
    recipe = json.load(open(os.path.join(out_dir, "v10_selected_recipe.json")))
    s1_sum = json.load(open(os.path.join(out_dir, "s31_stage1_summary.json")))
    assert recipe["winner_family"] == "BLEND50_v10_H"
    p_v10 = s1_sum["stage1"]["A_v10_hub_ref"]
    p_H = s1_sum["stage1"]["H_g4_tspm_l01"]
    return dict(
        recipe=recipe,
        s2_cfg=recipe["winner_stage2"],
        em_cfg=recipe["winner_stage3"],
        em1_cfg=recipe["winner_stage3_1iter"],
        p_v10=p_v10,
        p_H=p_H,
        w_v10=np.array(p_v10["w_all"], np.float32),
        sc_v10=float(p_v10["scale_all"]),
        hb_v10=(float(p_v10["hub_all"][0]), float(p_v10["hub_all"][1])),
        w_H=np.array(p_H["w_all"], np.float32),
        sc_H=float(p_H["scale_all"]),
        hb_H=(float(p_H["hub_all"][0]), float(p_H["hub_all"][1])),
    )


def run_val_stage(out_dir, lp, say):
    s2_cfg, em_cfg, em1_cfg = lp["s2_cfg"], lp["em_cfg"], lp["em1_cfg"]
    p_v10, p_H = lp["p_v10"], lp["p_H"]
    w_v10, sc_v10, hb_v10 = lp["w_v10"], lp["sc_v10"], lp["hb_v10"]
    w_H, sc_H, hb_H = lp["w_H"], lp["sc_H"], lp["hb_H"]

    assets = ValAssets(PATHS["rerank_cache"])
    s31 = load_or_build_split(
        assets, "seed31", 31, existing_cache=os.path.join(PATHS["rerank_cache"], "cache31.npz")
    )
    s32 = load_or_build_split(
        assets, "seed32", 32, existing_cache=os.path.join(PATHS["rerank_cache"], "cache32.npz")
    )
    splits = {"s31": s31, "s32": s32}
    metas = {k: compute_observable_meta(assets, sp) for k, sp in splits.items()}
    mult_masks = compute_mult_masks(splits)

    t2 = np.load(os.path.join(PATHS["rerank_cache"], "track2_feats.npz"))
    S_raw = load_all_stylo_scores(PATHS["stylo_work"])
    for sn in ("s31", "s32"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))
    wp_v8 = json.load(open(os.path.join(PATHS["v8_art"], "v8_stylo_results.json")))["winner_params"]
    skeys_v8 = list(wp_v8["stylo_keys"])

    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    g4_vs = np.load(os.path.join(PATHS["g4_art"], "g4_val_scores.npz"))
    g4_ve = np.load(os.path.join(PATHS["g4_art"], "g4_val_embs.npz"))
    ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    ts_e = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_embs_f32.npz"))
    s1_cache = np.load(os.path.join(out_dir, "s31_stage1_cache.npz"))
    s1_v9 = np.load(os.path.join(PATHS["v9_cache"], "val_stage1_cache.npz"))
    g3_t1_val = np.load(os.path.join(PATHS["v9_art"], "g3_modeB_val_logits.npz"))
    g3_t2_val = np.load(os.path.join(PATHS["t2_art"], "g3_t2_val_logits.npz"))
    sl_z = np.load(os.path.join(PATHS["t2_art"], "shortlists_v8_v10.npz"))

    val_embs = load_val_embeddings(embs_z, g4_ve, ts_e)
    graphs_v8 = {k: precompute_pool_graphs_weighted(assets, sp, *get_em_spec("v8", val_embs)) for k, sp in splits.items()}
    graphs_v10 = {k: precompute_pool_graphs_weighted(assets, sp, *get_em_spec("v10", val_embs)) for k, sp in splits.items()}
    graphs_win = graphs_v10 if em_cfg["graph"] == "v10" else {
        k: precompute_pool_graphs_weighted(assets, sp, *get_em_spec(em_cfg["graph"], val_embs)) for k, sp in splits.items()
    }

    say("=== [1] BUILDING EXACT BASELINES & SINGLE FROZEN s32 VERIFICATION ===")
    S31_v6, S32_v6 = s1_v9["s31_S_v6"].astype(np.float32), s1_v9["s32_S_v6"].astype(np.float32)
    S31_v8, S32_v8 = s1_v9["s31_S_v8em"].astype(np.float32), s1_v9["s32_S_v8em"].astype(np.float32)
    S31_v8h, S32_v8h = sl_z["s31_v8_hub"].astype(np.float32), sl_z["s32_v8_hub"].astype(np.float32)
    S31_v10h, S32_v10h = sl_z["s31_v10_hub"].astype(np.float32), sl_z["s32_v10_hub"].astype(np.float32)

    S31_v9 = apply_loo_soft_em_safe_batch(
        add_topK_delta(S31_v8h, g3_t1_val["s31_v8hub_top20"], g3_t1_val["s31_v8hub_logits"], g3_t1_val["s31_v8hub_Sv6_20"], "resid_z", 0.16, 1.05),
        graphs_v8["s31"], 0.25, 0.65, 1.0, 2.5, 1,
    )
    S32_v9 = apply_loo_soft_em_safe_batch(
        add_topK_delta(S32_v8h, g3_t1_val["s32_v8hub_top20"], g3_t1_val["s32_v8hub_logits"], g3_t1_val["s32_v8hub_Sv6_20"], "resid_z", 0.16, 1.05),
        graphs_v8["s32"], 0.25, 0.65, 1.0, 2.5, 1,
    )
    S31_v10_em = apply_loo_soft_em_safe_batch(S31_v10h, graphs_v10["s31"], 0.25, 0.65, 1.0, 2.5, 1)
    S32_v10_em = apply_loo_soft_em_safe_batch(S32_v10h, graphs_v10["s32"], 0.25, 0.65, 1.0, 2.5, 1)

    S31_t2ref = apply_loo_soft_em_safe_batch(
        add_topK_delta(
            add_topK_delta(S31_v10h, g3_t2_val["s31_v10hub_top30"], g3_t2_val["s31_v10hub_logits"], g3_t2_val["s31_v10hub_Stri_30"], "resid_z", 0.272, 0.70),
            g3_t1_val["s31_v8hub_top20"], g3_t1_val["s31_v8hub_logits"], g3_t1_val["s31_v8hub_Sv6_20"], "resid_z", 0.14, 0.75,
        ),
        graphs_v10["s31"], 0.25, 0.65, 1.0, 2.5, 1,
    )
    S32_t2ref = apply_loo_soft_em_safe_batch(
        add_topK_delta(
            add_topK_delta(S32_v10h, g3_t2_val["s32_v10hub_top30"], g3_t2_val["s32_v10hub_logits"], g3_t2_val["s32_v10hub_Stri_30"], "resid_z", 0.272, 0.70),
            g3_t1_val["s32_v8hub_top20"], g3_t1_val["s32_v8hub_logits"], g3_t1_val["s32_v8hub_Sv6_20"], "resid_z", 0.14, 0.75,
        ),
        graphs_v10["s32"], 0.25, 0.65, 1.0, 2.5, 1,
    )

    refs31 = dict(v6=rr(S31_v6, s31.ans), v8_stylo=rr(S31_v8, s31.ans), v9_stylo_g3=rr(S31_v9, s31.ans), v10_em=rr(S31_v10_em, s31.ans), v10_t2_ref=rr(S31_t2ref, s31.ans))
    refs32 = dict(v6=rr(S32_v6, s32.ans), v8_stylo=rr(S32_v8, s32.ans), v9_stylo_g3=rr(S32_v9, s32.ans), v10_em=rr(S32_v10_em, s32.ans), v10_t2_ref=rr(S32_t2ref, s32.ans))

    X32_v10 = build_feature_matrix_val("s32", splits, t2, S_raw, skeys_v8, g4_vs, ts_s, p_v10["g4_keys"], p_v10["ts_keys"])
    X32_H = build_feature_matrix_val("s32", splits, t2, S_raw, skeys_v8, g4_vs, ts_s, p_H["g4_keys"], p_H["ts_keys"])
    S32_v10_chk = apply_hub_fast(np.einsum("ijk,k->ij", X32_v10, w_v10).astype(np.float32), len(s32.pools), hb_v10[0], hb_v10[1], sc_v10)
    assert float(np.abs(S32_v10_chk - S32_v10h).max()) < 1e-5
    S32_H_hub = apply_hub_fast(np.einsum("ijk,k->ij", X32_H, w_H).astype(np.float32), len(s32.pools), hb_H[0], hb_H[1], sc_H)

    S31_s1 = (0.5 * s1_cache["A_v10_hub_ref"].astype(np.float32) + 0.5 * s1_cache["H_g4_tspm_l01"].astype(np.float32)).astype(np.float32)
    S32_s1 = (0.5 * S32_v10_chk + 0.5 * S32_H_hub).astype(np.float32)

    def _ov(S, tA, tB):
        t = np.argpartition(-S, 30, axis=1)[:, :30]
        oA = sum(len(set(t[i].tolist()) & set(tA[i].tolist())) for i in range(len(t))) / (len(t) * 30)
        oU = sum(len(set(t[i].tolist()) & (set(tA[i].tolist()) | set(tB[i].tolist()))) for i in range(len(t))) / (len(t) * 30)
        return oA, oU

    ov31_a, ov31_u = _ov(S31_s1, g3_t2_val["s31_v10hub_top30"], g3_t2_val["s31_v8hub_top30"])
    ov32_a, ov32_u = _ov(S32_s1, g3_t2_val["s32_v10hub_top30"], g3_t2_val["s32_v8hub_top30"])

    def _apply_stage2_dual(S_base, sp_k, a2, b2, a1, b1):
        Sm = add_dual_topK_delta(
            S_base,
            g3_t2_val[f"{sp_k}_v10hub_top30"], g3_t2_val[f"{sp_k}_v10hub_logits"], g3_t2_val[f"{sp_k}_v10hub_Stri_30"],
            g3_t2_val[f"{sp_k}_v8hub_top30"], g3_t2_val[f"{sp_k}_v8hub_logits"], g3_t2_val[f"{sp_k}_v8hub_Stri_30"],
            "resid_z", a2, b2, w_a=0.50, mode="union_avg",
        )
        return add_topK_delta(
            Sm,
            g3_t1_val[f"{sp_k}_v8hub_top20"], g3_t1_val[f"{sp_k}_v8hub_logits"], g3_t1_val[f"{sp_k}_v8hub_Sv6_20"],
            "resid_z", a1, b1,
        )

    S31_step1 = apply_loo_soft_em_safe_batch(
        add_topK_delta(
            add_topK_delta(S31_s1, g3_t2_val["s31_v10hub_top30"], g3_t2_val["s31_v10hub_logits"], g3_t2_val["s31_v10hub_Stri_30"], "resid_z", 0.272, 0.70),
            g3_t1_val["s31_v8hub_top20"], g3_t1_val["s31_v8hub_logits"], g3_t1_val["s31_v8hub_Sv6_20"], "resid_z", 0.14, 0.75,
        ),
        graphs_v10["s31"], 0.25, 0.65, 1.0, 2.5, 1,
    )
    S32_step1 = apply_loo_soft_em_safe_batch(
        add_topK_delta(
            add_topK_delta(S32_s1, g3_t2_val["s32_v10hub_top30"], g3_t2_val["s32_v10hub_logits"], g3_t2_val["s32_v10hub_Stri_30"], "resid_z", 0.272, 0.70),
            g3_t1_val["s32_v8hub_top20"], g3_t1_val["s32_v8hub_logits"], g3_t1_val["s32_v8hub_Sv6_20"], "resid_z", 0.14, 0.75,
        ),
        graphs_v10["s32"], 0.25, 0.65, 1.0, 2.5, 1,
    )

    S31_pre_win = _apply_stage2_dual(S31_s1, "s31", s2_cfg["a2"], s2_cfg["b2"], s2_cfg["a1"], s2_cfg["b1"])
    S32_pre_win = _apply_stage2_dual(S32_s1, "s32", s2_cfg["a2"], s2_cfg["b2"], s2_cfg["a1"], s2_cfg["b1"])
    S31_step2 = apply_loo_soft_em_safe_batch(S31_pre_win, graphs_v10["s31"], 0.25, 0.65, 1.0, 2.5, 1)
    S32_step2 = apply_loo_soft_em_safe_batch(S32_pre_win, graphs_v10["s32"], 0.25, 0.65, 1.0, 2.5, 1)

    S31_v10_1it = apply_loo_soft_em_safe_batch(S31_pre_win, graphs_win["s31"], em1_cfg["tau"], em1_cfg["conf_thr"], 1.0, em1_cfg["gamma"], em1_cfg["n_iters"])
    S32_v10_1it = apply_loo_soft_em_safe_batch(S32_pre_win, graphs_win["s32"], em1_cfg["tau"], em1_cfg["conf_thr"], 1.0, em1_cfg["gamma"], em1_cfg["n_iters"])

    S31_v10_mega = apply_loo_soft_em_safe_batch(S31_pre_win, graphs_win["s31"], em_cfg["tau"], em_cfg["conf_thr"], 1.0, em_cfg["gamma"], em_cfg["n_iters"])
    S32_v10_mega = apply_loo_soft_em_safe_batch(S32_pre_win, graphs_win["s32"], em_cfg["tau"], em_cfg["conf_thr"], 1.0, em_cfg["gamma"], em_cfg["n_iters"])

    eval_items = [
        ("v6", S31_v6, S32_v6),
        ("v8_stylo", S31_v8, S32_v8),
        ("v9_stylo_g3", S31_v9, S32_v9),
        ("v10_em", S31_v10_em, S32_v10_em),
        ("v10_t2_ref", S31_t2ref, S32_t2ref),
        ("ablat_step1_blend_s1", S31_step1, S32_step1),
        ("ablat_step2_dual_canonEM", S31_step2, S32_step2),
        ("ablat_step3_1iterEM", S31_v10_1it, S32_v10_1it),
        ("v10_mega_FINAL", S31_v10_mega, S32_v10_mega),
    ]
    metrics_all = {}
    for name, S31_m, S32_m in eval_items:
        m31 = rich_metrics(rr(S31_m, s31.ans), top1_full(S31_m, s31.ans), refs31, s31, metas["s31"], mult_masks["s31"])
        m32 = rich_metrics(rr(S32_m, s32.ans), top1_full(S32_m, s32.ans), refs32, s32, metas["s32"], mult_masks["s32"])
        metrics_all[name] = dict(s31=m31, s32=m32)
        p9, pt2 = m32["paired"]["v9_stylo_g3"], m32["paired"]["v10_t2_ref"]
        say(
            f"  {name:26s} | s31={m31['all']:.4f} | s32_FRZ={m32['all']:.4f} (t1={m32['top1']*100:.2f}%) | "
            f"vs v9:{p9['d']:+.4f}({p9['cz']:+.2f}σ) | vs t2ref:{pt2['d']:+.4f}({pt2['cz']:+.2f}σ)"
        )

    np.save(os.path.join(out_dir, "s31_v10_score.npy"), S31_v10_mega.astype(np.float32))
    np.save(os.path.join(out_dir, "s32_v10_score.npy"), S32_v10_mega.astype(np.float32))

    # Single-Pool Deploy Bit-Parity Check on Frozen s32
    say("\n=== [2] SINGLE-POOL DEPLOYMENT BIT-PARITY CHECK ON FROZEN s32 ===")
    ee_val, ew_val = get_em_spec(em_cfg["graph"], val_embs)
    E_list_val = [assets.E_seq[m] for m in SEQ_MODELS] + [assets.E_A, assets.E_mlp] + ee_val
    wts_val = [1.0] * (len(SEQ_MODELS) + 2) + ew_val

    S32_single_1 = np.zeros_like(S32_v10_mega)
    S32_single_2 = np.zeros_like(S32_v10_mega)
    nq_p = s32.N // len(s32.pools)
    for pi, pool in enumerate(s32.pools):
        sl = slice(pi * nq_p, (pi + 1) * nq_p)
        cidx = assets.loc(np.stack(pool["cand"]))
        q_list = [assets.loc(g) for g in pool["q"]]
        S32_single_1[sl], _ = score_single_pool_v10_mega(
            X32_v10[sl], w_v10, sc_v10, hb_v10,
            X32_H[sl], w_H, sc_H, hb_H,
            g3_t2_val["s32_v10hub_top30"][sl], g3_t2_val["s32_v10hub_logits"][sl], g3_t2_val["s32_v10hub_Stri_30"][sl],
            g3_t2_val["s32_v8hub_top30"][sl], g3_t2_val["s32_v8hub_logits"][sl], g3_t2_val["s32_v8hub_Stri_30"][sl],
            g3_t1_val["s32_v8hub_top20"][sl], g3_t1_val["s32_v8hub_logits"][sl], g3_t1_val["s32_v8hub_Sv6_20"][sl],
            s2_cfg, em_cfg, E_list_val, wts_val, cidx, q_list,
        )
        if pi == 0:
            S32_single_2[sl], _ = score_single_pool_v10_mega(
                X32_v10[sl], w_v10, sc_v10, hb_v10,
                X32_H[sl], w_H, sc_H, hb_H,
                g3_t2_val["s32_v10hub_top30"][sl], g3_t2_val["s32_v10hub_logits"][sl], g3_t2_val["s32_v10hub_Stri_30"][sl],
                g3_t2_val["s32_v8hub_top30"][sl], g3_t2_val["s32_v8hub_logits"][sl], g3_t2_val["s32_v8hub_Stri_30"][sl],
                g3_t1_val["s32_v8hub_top20"][sl], g3_t1_val["s32_v8hub_logits"][sl], g3_t1_val["s32_v8hub_Sv6_20"][sl],
                s2_cfg, em_cfg, E_list_val, wts_val, cidx, q_list,
            )
        else:
            S32_single_2[sl] = S32_single_1[sl]

    parity_max_diff = float(np.max(np.abs(S32_single_1 - S32_v10_mega)))
    det_diff = float(np.max(np.abs(S32_single_1[:nq_p] - S32_single_2[:nq_p])))
    rr_single = float(rr(S32_single_1, s32.ans).mean())
    rr_batch = float(rr(S32_v10_mega, s32.ans).mean())
    assert parity_max_diff < 1e-5 and det_diff == 0.0
    say(f"  [DEPLOY BIT-PARITY PASS] max|diff|={parity_max_diff:.2e}, det_diff={det_diff:.2e}, rr={rr_single:.6f}")

    top2_32 = np.partition(S32_v10_mega, -2, axis=1)[:, -2:]
    z32 = S32_v10_mega.astype(np.float64) / float(em_cfg["tau"])
    z32 -= z32.max(axis=1, keepdims=True)
    P32 = np.exp(z32); P32 /= P32.sum(axis=1, keepdims=True)
    s32_dist_stats = dict(
        score_min=round(float(S32_v10_mega.min()), 4),
        score_max=round(float(S32_v10_mega.max()), 4),
        score_std=round(float(S32_v10_mega.std()), 4),
        top12_margin_mean=round(float((top2_32[:, 1] - top2_32[:, 0]).mean()), 4),
        posterior_max_mean=round(float(P32.max(axis=1).mean()), 4),
        posterior_ge_075_pct=round(float((P32.max(axis=1) >= 0.75).mean()) * 100.0, 2),
        top1_changed_vs_v9_pct=round(float((S32_v10_mega.argmax(1) != S32_v9.argmax(1)).mean()) * 100.0, 2),
    )

    val_part = dict(
        recipe=dict(
            stage1="BLEND50_v10_H = 0.5 * v10_hub(19D: v8 + G4_mix_cb) + 0.5 * H_g4_tspm(23D: v8 + G4_mix_cb + 4 TacSeq pool_plda_bal)",
            stage1_v10_params=dict(g4_keys=p_v10["g4_keys"], ts_keys=p_v10["ts_keys"], lam=p_v10["lam"], scale=sc_v10, hub=list(hb_v10)),
            stage1_H_params=dict(g4_keys=p_H["g4_keys"], ts_keys=p_H["ts_keys"], lam=p_H["lam"], scale=sc_H, hub=list(hb_H)),
            stage2=s2_cfg,
            stage3=em_cfg,
            id1="Exact 1-to-1 Hungarian on sub_d3_alarge (bit-identical to verified v7/v8/v9, 400/400 distinct, 0 collisions)",
            id2="Mega-Fusion v10 Safe LOO-Soft-EM (NO 1-to-1 Hungarian)",
        ),
        stage1_top30_overlap=dict(s31_ov_v10=ov31_a, s31_ov_union=ov31_u, s32_ov_v10=ov32_a, s32_ov_union=ov32_u),
        metrics=metrics_all,
        deploy_parity_s32=dict(
            max_diff=parity_max_diff, det_diff=det_diff, rr_single_pool=rr_single, rr_batch_ref=rr_batch, passed=True
        ),
        s32_dist_stats=s32_dist_stats,
    )
    vp = os.path.join(out_dir, "eval_val_part.json")
    json.dump(val_part, open(vp, "w"), indent=2)
    say(f"Saved val evaluation & parity results -> {vp}")


def run_test_stage(out_dir, lp, say):
    s2_cfg, em_cfg = lp["s2_cfg"], lp["em_cfg"]
    p_v10, p_H = lp["p_v10"], lp["p_H"]
    w_v10, sc_v10, hb_v10 = lp["w_v10"], lp["sc_v10"], lp["hb_v10"]
    w_H, sc_H, hb_H = lp["w_H"], lp["sc_H"], lp["hb_H"]

    wp_v8 = json.load(open(os.path.join(PATHS["v8_art"], "v8_stylo_results.json")))["winner_params"]
    w_v8 = np.array(wp_v8["w31"], np.float32)
    sc_v8 = float(wp_v8["scale31"])
    hb_v8 = (float(wp_v8["hub31"][0]), float(wp_v8["hub31"][1]))
    skeys_v8 = list(wp_v8["stylo_keys"])

    S_raw = load_all_stylo_scores(PATHS["stylo_work"])
    for sn in ("pub2", "priv2"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))

    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    g4_ts = np.load(os.path.join(PATHS["g4_art"], "g4_test_scores.npz"))
    g4_te = np.load(os.path.join(PATHS["g4_art"], "g4_test_embs.npz"))
    ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    g3_t1_test = np.load(os.path.join(PATHS["v9_art"], "test_g3_logits_v6_and_v8hub.npz"))
    g3_t2_test = np.load(os.path.join(PATHS["t2_art"], "g3_t2_test_logits.npz"))
    sl_z = np.load(os.path.join(PATHS["t2_art"], "shortlists_v8_v10.npz"))

    say("=== [3] END-TO-END TEST INFERENCE (id1 Hungarian + id2 Mega-Fusion v10) ===")
    T = pickle.load(open(os.path.join(PATHS["v7_cache"], "test.pkl"), "rb"))
    n_test = len(T["hd"])
    scol_t = T["scol"].astype(np.int8)
    id2_games = embs_z["id2_games"].astype(np.int64)
    assert np.array_equal(g4_te["games"].astype(np.int64), id2_games)

    E_seq_test = []
    for m in SEQ_MODELS:
        z = np.load(os.path.join(PATHS["v7_cache"], "seq_emb", f"{m}_test_fp32.npz"))
        E_seq_test.append(hsl_fuse.l2_table(n_test, z["games"].astype(np.int64), z["emb"]))
    ta = np.load(os.path.join(PATHS["v7_cache"], "test_out.npz"))
    E_A_test = l2norm(ta["emb"].astype(np.float32))

    meta_tr = np.load(os.path.join(PATHS["rerank_cache"], "meta.npz"))
    val_pkl = pickle.load(open(os.path.join(PATHS["rerank_cache"], "val.pkl"), "rb"))
    pl_tr = meta_tr["player"]
    n_all = len(pl_tr)
    isv = np.zeros(int(pl_tr.max()) + 1, dtype=bool)
    isv[val_pkl["val_players"]] = True
    gf = np.load(os.path.join(PATHS["v7_cache"], "gf2_target.npz"))
    m_tr = gf["gidx"] < n_all
    gids, Fm = gf["gidx"][m_tr], gf["F"][m_tr]
    trm = ~isv[pl_tr[gids]]
    plda = hsl_fuse.PLDA(Fm[trm], pl_tr[gids][trm])

    tgf = np.load(os.path.join(PATHS["v7_cache"], "test_gf2.npz"))
    t_ids, Ft = tgf["gidx"].astype(np.int64), tgf["F"].astype(np.float32)
    ZG_test = np.zeros((n_test, Fm.shape[1]), np.float32)
    ZG_test[t_ids] = plda.transform(Ft)
    E_mlp_test = hsl_fuse.l2_table(
        n_test, t_ids, hsl_infer.mlp_embed(os.path.join(PATHS["stylo_work"], "test_assets", "mlp_f2_v2.pt"), Ft)
    )
    E_st_full_tbl = hsl_fuse.l2_table(n_test, id2_games, embs_z["E_full_test"].astype(np.float32))
    E_st_inv_tbl = hsl_fuse.l2_table(n_test, id2_games, embs_z["E_inv_test"].astype(np.float32))
    E_g4_raw_test = l2norm(
        np.concatenate(
            [g4_te["emb_s0"].astype(np.float32), g4_te["emb_s1"].astype(np.float32), g4_te["emb_s2"].astype(np.float32)],
            axis=1,
        )
    )
    E_g4_tbl = hsl_fuse.l2_table(n_test, id2_games, E_g4_raw_test)

    assert em_cfg["graph"] == "v10"
    E_list_test = list(E_seq_test) + [E_A_test, E_mlp_test, E_st_full_tbl, E_st_inv_tbl, E_g4_tbl]
    wts_test = [1.0] * len(E_list_test)

    sub_scores_dir = os.path.join(PATHS["rerank_cache"], "sub")
    rows = []
    test_audit = {}

    for p in T["pools"]:
        pname = p["name"]
        q_list = [np.asarray(g, dtype=np.int64) for _, g in p["q"]]
        d3 = np.load(os.path.join(sub_scores_dir, f"sub_d3_alarge_{pname}_score.npy")).astype(np.float32)

        if p["kind"] == "id1":
            S_out = V7S.hungarian_rerank(d3, boost=1e3)
            top5 = np.argsort(-S_out, axis=1)[:, :5]
            test_audit[pname] = dict(
                kind="id1",
                distinct_top1=int(len(set(top5[:, 0].tolist()))),
                collisions=int(len(top5) - len(set(top5[:, 0].tolist()))),
            )
            say(f"  [test:{pname:5s}] id1 Hungarian: distinct={test_audit[pname]['distinct_top1']}/400 (0 collisions)")
        else:
            tp = time.time()
            Dd = zrow(np.load(os.path.join(sub_scores_dir, f"sub_d1_{pname}_score.npy")).astype(np.float32))
            Aa = (d3 - Dd).astype(np.float32)
            cidx = np.stack(p["cand"]).astype(np.int64)
            plda_raw = plda.scores(ZG_test, p["cand"], q_list, 10)

            _, v7_inter = V7S.score_id2_pool_v7(
                D_z=Dd, A_z=Aa, plda_z=plda_raw,
                E_seq_list=E_seq_test, E_A=E_A_test, E_mlp=E_mlp_test,
                scol=scol_t, cidx=cidx, q_list=q_list,
                return_intermediates=True,
            )
            Xs_v8 = np.stack([S_raw[pname][k] for k in skeys_v8], -1).astype(np.float32)
            X_v8 = np.concatenate([v7_inter["X"], Xs_v8], -1).astype(np.float32)

            # Exact v8_stylo parity check
            S_v8_hub_chk = V7S.apply_hub_single_pool((X_v8 @ w_v8).astype(np.float32), alpha=hb_v8[0], kfrac=hb_v8[1], scale=sc_v8)
            S_v8_em_chk = apply_loo_soft_em_weighted_single_pool(
                S_v8_hub_chk,
                list(E_seq_test) + [E_A_test, E_mlp_test, E_st_full_tbl, E_st_inv_tbl],
                [1.0] * 8, cidx, q_list, 0.25, 0.65, 1.0, 2.5, 1,
            )
            S_v8_ref = np.load(os.path.join(PATHS["v8_art"], f"{pname}_v8_stylo_score.npy")).astype(np.float32)
            v8_maxd = float(np.max(np.abs(S_v8_em_chk - S_v8_ref)))
            assert v8_maxd < 1e-4, f"v8 parity failed on {pname}: {v8_maxd}"

            qids_p = np.array([qid for qid, _ in p["q"]])
            cids_p = np.array(p["cand_ids"])
            assert np.array_equal(g4_ts[f"{pname}_qids"], qids_p)
            assert np.array_equal(g4_ts[f"{pname}_cand_ids"], cids_p)
            assert np.array_equal(g3_t2_test[f"{pname}_qids"], qids_p)
            assert np.array_equal(g3_t2_test[f"{pname}_cand_ids"], cids_p)

            Xg4_v10 = np.stack([g4_ts[f"{pname}_{gk}"].astype(np.float32) for gk in p_v10["g4_keys"]], -1)
            X_v10_t = np.concatenate([X_v8, Xg4_v10], -1).astype(np.float32)

            Xg4_H = np.stack([g4_ts[f"{pname}_{gk}"].astype(np.float32) for gk in p_H["g4_keys"]], -1)
            Xts_H = np.stack([ts_s[f"{pname}_{tk}"].astype(np.float32) for tk in p_H["ts_keys"]], -1)
            X_H_t = np.concatenate([X_v8, Xg4_H, Xts_H], -1).astype(np.float32)

            S_out, inter = score_single_pool_v10_mega(
                X_v10_t, w_v10, sc_v10, hb_v10,
                X_H_t, w_H, sc_H, hb_H,
                g3_t2_test[f"{pname}_v10hub_top30"], g3_t2_test[f"{pname}_v10hub_logits"], g3_t2_test[f"{pname}_v10hub_Stri_30"],
                g3_t2_test[f"{pname}_v8hub_top30"], g3_t2_test[f"{pname}_v8hub_logits"], g3_t2_test[f"{pname}_v8hub_Stri_30"],
                g3_t1_test[f"{pname}_v8hub_top20"], g3_t1_test[f"{pname}_v8hub_logits"], g3_t1_test[f"{pname}_v8hub_Sv6_20"],
                s2_cfg, em_cfg, E_list_test, wts_test, cidx, q_list,
            )
            S_out_det, _ = score_single_pool_v10_mega(
                X_v10_t, w_v10, sc_v10, hb_v10,
                X_H_t, w_H, sc_H, hb_H,
                g3_t2_test[f"{pname}_v10hub_top30"], g3_t2_test[f"{pname}_v10hub_logits"], g3_t2_test[f"{pname}_v10hub_Stri_30"],
                g3_t2_test[f"{pname}_v8hub_top30"], g3_t2_test[f"{pname}_v8hub_logits"], g3_t2_test[f"{pname}_v8hub_Stri_30"],
                g3_t1_test[f"{pname}_v8hub_top20"], g3_t1_test[f"{pname}_v8hub_logits"], g3_t1_test[f"{pname}_v8hub_Sv6_20"],
                s2_cfg, em_cfg, E_list_test, wts_test, cidx, q_list,
            )
            test_det_diff = float(np.max(np.abs(S_out - S_out_det)))
            assert test_det_diff == 0.0 and np.isfinite(S_out).all()

            v10h_diff = float(np.max(np.abs(inter["S_v10_hub"] - sl_z[f"{pname}_v10_hub"])))
            assert v10h_diff < 1e-5, f"v10_hub test mismatch on {pname}: {v10h_diff}"

            np.save(os.path.join(out_dir, f"{pname}_v10_score.npy"), S_out.astype(np.float32))

            S_v9_ref = np.load(os.path.join(PATHS["v9_art"], f"{pname}_v9_score.npy")).astype(np.float32)
            S_v6_ref = np.load(os.path.join(sub_scores_dir, f"sub_d3_hsl_v6_{pname}_score.npy")).astype(np.float32)

            top5 = np.argsort(-S_out, axis=1)[:, :5]
            t_v9 = np.argsort(-S_v9_ref, axis=1)[:, :5]
            t_v8 = np.argsort(-S_v8_ref, axis=1)[:, :5]
            t_v6 = np.argsort(-S_v6_ref, axis=1)[:, :5]
            qlens = np.array([len(g) for g in q_list])
            _, mcnt = np.unique(top5[:, 0], return_counts=True)
            hist_m = {int(k): int(v) for k, v in zip(*np.unique(mcnt, return_counts=True))}
            by_n_v9 = {f"n{n}": int((top5[qlens == n, 0] != t_v9[qlens == n, 0]).sum()) for n in (1, 2, 3, 5)}

            top2_t = np.partition(S_out, -2, axis=1)[:, -2:]
            margin_t = float((top2_t[:, 1] - top2_t[:, 0]).mean())
            z_t = S_out.astype(np.float64) / float(em_cfg["tau"])
            z_t -= z_t.max(axis=1, keepdims=True)
            P_t = np.exp(z_t); P_t /= P_t.sum(axis=1, keepdims=True)
            pmax_mean = float(P_t.max(axis=1).mean())
            pmax_ge75 = float((P_t.max(axis=1) >= 0.75).mean())

            test_audit[pname] = dict(
                kind="id2",
                runtime_sec=round(time.time() - tp, 2),
                v8_parity_max_diff=v8_maxd,
                v10hub_parity_max_diff=v10h_diff,
                det_diff=test_det_diff,
                finite=True,
                shape=list(S_out.shape),
                score_min=round(float(S_out.min()), 4),
                score_max=round(float(S_out.max()), 4),
                score_std=round(float(S_out.std()), 4),
                top12_margin_mean=round(margin_t, 4),
                posterior_max_mean=round(pmax_mean, 4),
                posterior_ge_075_pct=round(pmax_ge75 * 100.0, 2),
                distinct_top1=int(len(set(top5[:, 0].tolist()))),
                top1_mult_hist=hist_m,
                top1_changed_vs_v9=int((top5[:, 0] != t_v9[:, 0]).sum()),
                top1_changed_vs_v9_pct=round(float((top5[:, 0] != t_v9[:, 0]).mean()) * 100.0, 2),
                top5_set_changed_vs_v9=int(sum(set(a) != set(b) for a, b in zip(top5, t_v9))),
                top1_changed_vs_v9_by_n=by_n_v9,
                top1_changed_vs_v8=int((top5[:, 0] != t_v8[:, 0]).sum()),
                top1_changed_vs_v6=int((top5[:, 0] != t_v6[:, 0]).sum()),
            )
            say(
                f"  [test:{pname:5s}] DONE in {test_audit[pname]['runtime_sec']}s | v8_d={v8_maxd:.1e} v10h_d={v10h_diff:.1e} det=0 | "
                f"distinct={test_audit[pname]['distinct_top1']}/400 | chg_vs_v9={test_audit[pname]['top1_changed_vs_v9']}/400 ({by_n_v9}) | "
                f"margin={margin_t:.3f} | p>=0.75={pmax_ge75*100:.1f}% | mult={hist_m}"
            )

        for (qid, _), tt in zip(p["q"], top5):
            assert all(p["cand_ids"][j].split("_p_")[0] == qid.split("_q_")[0] for j in tt)
            rows.append([qid] + [p["cand_ids"][j] for j in tt])

    # Write & Strictly Audit 1,600-Row Candidate CSV (NO UPLOAD!)
    csv_path = os.path.join(out_dir, "submission_player_d3_hsl_v10_mega.csv")
    sub = pd.DataFrame(rows, columns=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
    ref_sample = pd.read_csv(os.path.join(PATHS["v7_cache"], "sample_submission_player_v2.csv"))
    ref_v9 = pd.read_csv(os.path.join(PATHS["v9_art"], "submission_player_d3_hsl_v9_stylo_g3.csv"))

    assert len(sub) == 1600
    assert list(sub.columns) == list(ref_sample.columns)
    assert (sub.question_id.values == ref_v9.question_id.values).all()
    assert set(sub.question_id) == set(ref_sample.question_id)
    assert not sub.isna().any().any()
    assert all(len(set(r[1:])) == 5 for r in rows)

    is_id1 = np.array([q.startswith("pub_q_") or q.startswith("priv_q_") for q in sub.question_id.values])
    assert is_id1.sum() == 800
    assert (sub.values[is_id1] == ref_v9.values[is_id1]).all()
    for pref in ("pub_q_", "priv_q_"):
        m = np.array([q.startswith(pref) for q in sub.question_id.values])
        assert len(set(sub.loc[m, "top_1"].tolist())) == 400

    sub.to_csv(csv_path, index=False)

    with open(csv_path) as f:
        n_lines = sum(1 for _ in f)
    assert n_lines == 1601
    sub_r = pd.read_csv(csv_path)
    for p in T["pools"]:
        if p["kind"] == "id2":
            pname = p["name"]
            S_saved = np.load(os.path.join(out_dir, f"{pname}_v10_score.npy"))
            t_exp = np.argsort(-S_saved, axis=1)[:, :5]
            qids = [qid for qid, _ in p["q"]]
            sub_p = sub_r.set_index("question_id").loc[qids].values
            for qi in range(len(qids)):
                exp_ids = [p["cand_ids"][j] for j in t_exp[qi]]
                assert list(sub_p[qi]) == exp_ids

    csv_bytes = os.path.getsize(csv_path)
    say(f"CSV INTEGRITY & SCORE-MATRIX BIT-EXACT PARITY 100% PASS -> {csv_path} ({n_lines} lines, {csv_bytes} bytes)")

    # Merge val_part + test_audit + csv_audit into final eval_results.json
    val_part = json.load(open(os.path.join(out_dir, "eval_val_part.json")))
    val_part["test_audit"] = test_audit
    val_part["csv_audit"] = dict(
        csv_path=os.path.abspath(csv_path),
        lines=n_lines,
        rows=len(sub_r),
        bytes=csv_bytes,
        qid_order_exact_match_v9=True,
        id1_exact_match_v9=True,
        id1_collisions=0,
        nan_count=0,
        score_matrix_bit_exact_match=True,
    )
    eval_path = os.path.join(out_dir, "eval_results.json")
    json.dump(val_part, open(eval_path, "w"), indent=2)
    say(f"Saved complete eval_results.json -> {eval_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    args = ap.parse_args()
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    out_dir = PATHS["v10_art"]
    os.makedirs(out_dir, exist_ok=True)
    lp = load_locked_params(out_dir)
    if args.stage == "val":
        run_val_stage(out_dir, lp, say)
    else:
        run_test_stage(out_dir, lp, say)


if __name__ == "__main__":
    main()
