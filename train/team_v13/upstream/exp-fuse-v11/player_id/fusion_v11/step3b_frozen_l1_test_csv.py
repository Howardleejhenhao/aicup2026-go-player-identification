#!/usr/bin/env python3
"""Step 3b: One-Shot Frozen Dual-Layer Acceptance (clean_sub_s32 & orig s32),
End-to-End Test Inference (id1 Hungarian + id2 v11_s1), Health Checks, and Audited CSV.

STRICTLY NO UPLOAD TO AIDEA!
"""
from __future__ import annotations

import json
import os
import pickle
import time
from datetime import datetime
import numpy as np
import pandas as pd

from common_v11 import (
    DEFAULT_S2_CFG,
    DEFAULT_S3_CFG,
    PATHS,
    SEQ_MODELS,
    ValClean600Evaluator,
    apply_stage1_frozen,
    apply_stage2_recipe,
    apply_stage3_postproc,
    build_base_v8_val,
    build_feature_matrix_val_v11,
    compute_observable_meta,
    distribution_health_audit,
    l2norm,
    load_all_stylo_scores,
    load_val_pillar_scores,
    paired_stats_honest,
    paired_summary,
    recall_at_k,
    rr,
    score_dist_summary,
    summarize_l1,
    update_state,
    zrow,
    build_stylo_composites,
)

import hsl_fuse
import hsl_infer
import hsl_submit_v7 as V7S
from common_v10 import compute_mult_masks, rich_metrics, apply_loo_soft_em_weighted_single_pool


def build_clean_sub_slice_breakdown(ev: ValClean600Evaluator, split_name: str, slice_name: str, S_full: np.ndarray, s3_cfg: dict, ref_vec: np.ndarray, meta: dict) -> dict:
    """Slice breakdown (HD==0, n=1..5, sing, rep) on clean_sub_{s32}/{sing83}."""
    sp = ev.splits[split_name]
    sl_data = ev.l1[split_name][slice_name]
    gidx = sl_data["global_q_idx"]
    offsets = sl_data["offsets"]
    r = ev.eval_layer1_slice(split_name, slice_name, S_full, stage3_cfg=s3_cfg, compute_paired=False)
    rv = r["rr_vec"]
    ans_pl = sp.ans_player[gidx]
    bpool = np.repeat(sl_data["base_pool"], np.diff(offsets))

    # Compute singleton vs repeated within each clean sub-pool
    is_sing = np.zeros(len(gidx), dtype=bool)
    for si in range(len(offsets) - 1):
        a, b = int(offsets[si]), int(offsets[si + 1])
        ans_s = sp.ans[gidx[a:b]]
        vc = np.bincount(ans_s, minlength=sp.n_cand)
        is_sing[a:b] = vc[ans_s] == 1

    sizes = sp.sizes[gidx]
    no_hd = ~meta["q_has_hd"][gidx]

    slices = {
        "all": np.ones(len(gidx), dtype=bool),
        "HD==0": no_hd,
        "n=1": sizes == 1,
        "n=2": sizes == 2,
        "n=3": sizes == 3,
        "n=5": sizes == 5,
        "sing": is_sing,
        "rep": ~is_sing,
    }
    out = {}
    for sname, m in slices.items():
        if m.sum() == 0:
            continue
        ps = paired_stats_honest(rv[m], ref_vec[m], ans_pl[m], bpool[m])
        out[sname] = dict(
            n=int(m.sum()),
            rr=round(float(rv[m].mean()), 6),
            ref_rr=round(float(ref_vec[m].mean()), 6),
            d=ps["d"],
            cse=ps["cse"],
            cz=ps["cz"],
        )
    return out


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    out_dir = PATHS["v11_art"]
    os.makedirs(out_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Lock Selected Recipe (strictly from s31 + Layer 2 hard safety gate)
    # -------------------------------------------------------------------------
    s1_data = json.load(open(os.path.join(out_dir, "step1_s31_results.json")))
    s2_data = json.load(open(os.path.join(out_dir, "step2_s31_stage2_stage3.json")))
    l2_data = json.load(open(os.path.join(out_dir, "step3a_layer2_frozen_results.json")))

    s1_name = "B9_H_g2a_4bb_l01"
    s1_rec = s1_data["stage1"][s1_name]
    w_v11 = np.array(s1_rec["w_all"], dtype=np.float32)
    sc_v11 = float(s1_rec["scale_all"])
    hub_v11 = [float(s1_rec["hub_all"][0]), float(s1_rec["hub_all"][1])]

    s2_name = "residz_a12_b40_a12_b75"
    s2_cfg = dict(kind2="resid_z", a2=0.12, b2=0.40, a1=0.12, b1=0.75)

    # Layer 2 gate check: tc035_bc025 turned negative on full600 (-0.00066),
    # so pre-committed fallback selects cross-layer-verified 3b_dualsm_tc040_bc020.
    s3_name = "3b_dualsm_tc040_bc020"
    s3_cfg = dict(method="dual_softmax", temp_c=0.40, beta_c=0.20)

    recipe = dict(
        version="v11_s1",
        generated_at=datetime.now().astimezone().isoformat(),
        selection_discipline="Stage-1 & Stage-2 selected strictly on s31/clean_sub_s31; Stage-3 verified by Layer-2 hard non-negativity gate; s32 & clean_sub_s32 strictly frozen one-shot.",
        stage1=dict(
            name=s1_name,
            pillars=["v6/v7", "Full Stylometry v8 (6 composites)", "G4 base35 (mix_cb)", "TacticalSeqNet H (4 color-debiased cols)", "G2-A Stage 1 (4fam bal_blend)"],
            seqnet3_included=False,
            seqnet3_verdict="Honest exclusion: negative on clean_sub_s31 Pure Stage-1 (-0.00207, cz=-1.96) and Layer 2 full600 (-0.00317, cz=-2.59) once TacticalSeqNet H + G2-A S1 are present.",
            dim=int(s1_rec["dim"]),
            lam=float(s1_rec["lam"]),
            g4_keys=s1_rec["g4_keys"],
            ts_keys=s1_rec["ts_keys"],
            g2a_keys=s1_rec["g2a_keys"],
            seq3_keys=s1_rec["seq3_keys"],
            col_names=s1_rec["col_names"],
            w_all=s1_rec["w_all"],
            scale_all=sc_v11,
            hub_all=hub_v11,
        ),
        stage2=dict(
            name=s2_name,
            cfg=s2_cfg,
            note="Adapted from val_clean600 residz_a20_b40 (a2=0.20, a1=0.18) down to interior s31 optimum (a2=0.12, a1=0.12) because v11_s1 Stage-1 is +0.031 stronger than v10_hub.",
        ),
        stage3=dict(
            name=s3_name,
            cfg=s3_cfg,
            note="Pre-committed cross-layer-safe Unbalanced Dual-Softmax default; strictly positive on both Layer 2 full520_g4 (+0.00341, cz=+3.18) and full600 (+0.00043), whereas s31 argmax tc035_bc025 turned negative on full600 (-0.00066).",
        ),
        id1="Exact 1-to-1 Hungarian on sub_d3_alarge (bit-identical to verified v7/v8/v9/v10_mega, 400+400 distinct, 0 collisions)",
    )
    recipe_path = os.path.join(out_dir, "v11_s1_selected_recipe.json")
    with open(recipe_path, "w") as f:
        json.dump(recipe, f, indent=2)
    say(f"Locked recipe -> {recipe_path}")

    # -------------------------------------------------------------------------
    # 2. ONE-SHOT FROZEN EVALUATION ON clean_sub_s32 & ORIGINAL s32
    # -------------------------------------------------------------------------
    say("\n=== [STEP 3.1] ONE-SHOT FROZEN EVALUATION ON clean_sub_s32 & ORIGINAL s32 ===")
    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=say)
    res = load_val_pillar_scores()
    s31 = ev.splits["s31"]
    s32 = ev.splits["s32"]

    X31_v8 = build_base_v8_val("s31", ev.splits, res)
    X32_v8 = build_base_v8_val("s32", ev.splits, res)
    X31, _ = build_feature_matrix_val_v11("s31", X31_v8, res, s1_rec["g4_keys"], s1_rec["ts_keys"], s1_rec["g2a_keys"], s1_rec["seq3_keys"])
    X32, _ = build_feature_matrix_val_v11("s32", X32_v8, res, s1_rec["g4_keys"], s1_rec["ts_keys"], s1_rec["g2a_keys"], s1_rec["seq3_keys"])

    # Compute Stage-1 scores (s31 OOF for clean eval + s31 full + frozen s32)
    S31_s1_oof = np.load(os.path.join(out_dir, "oof_cache", f"{s1_name}.npy")).astype(np.float32)
    S31_s1_full = apply_stage1_frozen(X31, w_v11, sc_v11, hub_v11, len(s31.pools))
    S32_s1 = apply_stage1_frozen(X32, w_v11, sc_v11, hub_v11, len(s32.pools))

    # Compute Stage-2 scores (adapted s2_cfg + reference default s2_cfg)
    S31_s2_oof = ev.build_stage2_val("s31", s2_cfg, S_s1_override=S31_s1_oof)
    S32_s2 = ev.build_stage2_val("s32", s2_cfg, S_s1_override=S32_s1)
    S32_s2_def = ev.build_stage2_val("s32", DEFAULT_S2_CFG, S_s1_override=S32_s1)

    # Apply Stage-3 Dual-Softmax pool-by-pool on original 8 pools of s31/s32
    def apply_s3_pools(S_full: np.ndarray, n_pools: int, cfg: dict) -> np.ndarray:
        nq = S_full.shape[0] // n_pools
        out = np.empty_like(S_full, dtype=np.float32)
        for pi in range(n_pools):
            sl = slice(pi * nq, (pi + 1) * nq)
            out[sl] = apply_stage3_postproc(S_full[sl], cfg)
        return out

    S31_final_oof = apply_s3_pools(S31_s2_oof, len(s31.pools), s3_cfg)
    S32_final = apply_s3_pools(S32_s2, len(s32.pools), s3_cfg)

    # Save val score matrices for G3 Tier-3 hot-swap!
    np.save(os.path.join(out_dir, "s31_v11_s1_stage1_score.npy"), S31_s1_oof.astype(np.float32))
    np.save(os.path.join(out_dir, "s32_v11_s1_stage1_score.npy"), S32_s1.astype(np.float32))
    np.save(os.path.join(out_dir, "s31_v11_s1_score.npy"), S31_final_oof.astype(np.float32))
    np.save(os.path.join(out_dir, "s32_v11_s1_score.npy"), S32_final.astype(np.float32))

    # --- A) Frozen clean_sub_s32 evaluation ---
    say("\n--- [A] FROZEN clean_sub_s32 (4 ZERO-OVERLAP SLICES) ---")
    S32_v10_clean_s2 = ev.build_stage2_val("s32", DEFAULT_S2_CFG)
    l1_v10_clean_fixed = ev.eval_layer1_all_slices("s32", S32_v10_clean_s2, stage3_cfg=DEFAULT_S3_CFG)
    l1_v11_s1_only = ev.eval_layer1_all_slices("s32", S32_s1, stage3_cfg=dict(method="none"))
    l1_v11_s1_ds = ev.eval_layer1_all_slices("s32", S32_s1, stage3_cfg=s3_cfg)
    l1_v11_s2_nopp = ev.eval_layer1_all_slices("s32", S32_s2, stage3_cfg=dict(method="none"))
    l1_v11_s2def_ds = ev.eval_layer1_all_slices("s32", S32_s2_def, stage3_cfg=s3_cfg)
    l1_v11_final = ev.eval_layer1_all_slices("s32", S32_s2, stage3_cfg=s3_cfg)
    # Also report s31-argmax tc035_bc025 purely as frozen diagnostic row
    l1_v11_tc35_diag = ev.eval_layer1_all_slices("s32", S32_s2, stage3_cfg=dict(method="dual_softmax", temp_c=0.35, beta_c=0.25))

    # Add paired stats vs v10_clean_fixed on every clean_sub_s32 slice
    l1_clean_s32_summary = {}
    for tag, l1_obj in [
        ("v10_clean_fixed", l1_v10_clean_fixed),
        ("v11_s1_stage1_only", l1_v11_s1_only),
        ("v11_s1_stage1_ds", l1_v11_s1_ds),
        ("v11_s1_stage2_nopp", l1_v11_s2_nopp),
        ("v11_s1_s2def_ds_diag", l1_v11_s2def_ds),
        ("v11_s1_FINAL", l1_v11_final),
        ("v11_s1_tc35bc25_diag", l1_v11_tc35_diag),
    ]:
        sm = summarize_l1(l1_obj)
        vs_v10cf = {}
        for sn in ("sing83", "sing78", "sing100", "clean_max"):
            sl_d = ev.l1["s32"][sn]
            ans_pl = s32.ans_player[sl_d["global_q_idx"]]
            bpool = np.repeat(sl_d["base_pool"], np.diff(sl_d["offsets"]))
            vs_v10cf[sn] = paired_stats_honest(l1_obj[sn]["rr_vec"], l1_v10_clean_fixed[sn]["rr_vec"], ans_pl, bpool)
        sm["vs_v10_clean_fixed"] = vs_v10cf
        l1_clean_s32_summary[tag] = sm
        p_v10m = l1_obj["sing83"]["paired"]["v10_mega"]
        p_v10c = vs_v10cf["sing83"]
        p_v9 = l1_obj["sing83"]["paired"]["v9_stylo_g3"]
        say(
            f"  {tag:24s} | m3={sm['mean3']:.5f} s83={sm['sing83']:.5f} s78={sm['sing78']:.5f} s100={sm['sing100']:.5f} cmax={sm['clean_max']:.5f} | "
            f"vs v10_mega={p_v10m['d']:+.5f}±{p_v10m['cse']:.5f} (cz={p_v10m['cz']:+.2f}) | "
            f"vs v10_clean={p_v10c['d']:+.5f}±{p_v10c['cse']:.5f} (cz={p_v10c['cz']:+.2f}) | vs v9={p_v9['d']:+.5f}"
        )

    # Detailed slice breakdown on clean_sub_s32/sing83 (HD==0, n=1..5, sing, rep)
    meta32 = compute_observable_meta(ev.assets, s32)
    s32_clean_s83_vs_v10mega = build_clean_sub_slice_breakdown(
        ev, "s32", "sing83", S32_s2, s3_cfg, ev.l1_refs["s32"]["sing83"]["v10_mega"], meta32
    )
    s32_clean_s83_vs_v10clean = build_clean_sub_slice_breakdown(
        ev, "s32", "sing83", S32_s2, s3_cfg, l1_v10_clean_fixed["sing83"]["rr_vec"], meta32
    )
    say("\n  [clean_sub_s32/sing83 Slice Breakdown: v11_s1 FINAL vs v10_mega & vs v10_clean_fixed]")
    for sname, d_m in s32_clean_s83_vs_v10mega.items():
        d_c = s32_clean_s83_vs_v10clean[sname]
        say(
            f"    {sname:6s} (n={d_m['n']:4d}): v11={d_m['rr']:.5f} | "
            f"vs v10_mega={d_m['d']:+.5f}±{d_m['cse']:.5f} (cz={d_m['cz']:+.2f}) | "
            f"vs v10_clean={d_c['d']:+.5f}±{d_c['cse']:.5f} (cz={d_c['cz']:+.2f})"
        )

    # --- B) Frozen Original s32 (4,000 queries) ---
    say("\n--- [B] FROZEN ORIGINAL s32 (4,000 queries, No-EM & Final side-by-side) ---")
    mult_masks = compute_mult_masks(ev.splits)
    S32_v8_em = ev.val_s1["s32"]["v8_em_orig"]
    S32_v9_em = apply_s3_pools(ev.val_pre["s32"]["v9_pre"], 8, dict(method="none"))  # v9 no-em
    S32_v10_saved = np.load(os.path.join(PATHS["v10_art"], "s32_v10_score.npy")).astype(np.float32)
    S32_v10_clean_orig = apply_s3_pools(S32_v10_clean_s2, 8, DEFAULT_S3_CFG)
    S32_v8_hub = ev.val_s1["s32"]["v8_hub"]
    S32_v10_hub = ev.val_s1["s32"]["v10_hub"]

    # Compute exact v9_stylo_g3 (with EM) from ev
    v9_cfg = dict(method="em", tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5, n_iters=1)
    S32_v9_with_em = np.zeros_like(S32_v9_em)
    nq32 = s32.N // 8
    for pi in range(8):
        sl = slice(pi * nq32, (pi + 1) * nq32)
        g8 = ev.graphs_v8["s32"][pi]
        S32_v9_with_em[sl] = apply_stage3_postproc(ev.val_pre["s32"]["v9_pre"][sl], v9_cfg, g8["C_cent"], g8["Q_cent"], g8["q_sizes"], g8["nc"])

    refs_orig32 = dict(
        v8_stylo=rr(S32_v8_em, s32.ans),
        v9_no_em=rr(S32_v9_em, s32.ans),
        v9_stylo_g3=rr(S32_v9_with_em, s32.ans),
        v10_hub_noem=rr(S32_v10_hub, s32.ans),
        v10_mega=rr(S32_v10_saved, s32.ans),
        v10_clean_fixed=rr(S32_v10_clean_orig, s32.ans),
    )

    orig_s32_metrics = {}
    for tag, Sm in [
        ("v11_s1_stage1_noem", S32_s1),
        ("v11_s1_stage2_noem", S32_s2),
        ("v11_s1_FINAL_dualsm", S32_final),
    ]:
        rk = rr(Sm, s32.ans)
        t1 = (Sm.argmax(axis=1) == s32.ans).astype(np.float32)
        rm = rich_metrics(rk, t1, refs_orig32, s32, meta32, mult_masks["s32"])
        rm["r20"] = round(recall_at_k(Sm, s32.ans, 20), 6)
        rm["r30"] = round(recall_at_k(Sm, s32.ans, 30), 6)
        orig_s32_metrics[tag] = rm
        say(
            f"  {tag:22s} | all={rm['all']:.5f} top1={rm['top1']:.4f} hd0={rm['nohd']:.5f} "
            f"n1={rm['n1']:.4f} n2={rm['n2']:.4f} n3={rm['n3']:.4f} n5={rm['n5']:.4f} "
            f"lo={rm['n1_lo']:.4f} hi={rm['n1_hi']:.4f} sing={rm['sing']:.4f} rep={rm['rep']:.4f} "
            f"R20={rm['r20']:.4f} R30={rm['r30']:.4f}"
        )
        say(
            f"    vs v10_mega={rm['paired']['v10_mega']['d']:+.5f}±{rm['paired']['v10_mega']['cse']:.5f} (cz={rm['paired']['v10_mega']['cz']:+.2f}) | "
            f"vs v10_clean={rm['paired']['v10_clean_fixed']['d']:+.5f}±{rm['paired']['v10_clean_fixed']['cse']:.5f} (cz={rm['paired']['v10_clean_fixed']['cz']:+.2f}) | "
            f"vs v9_em={rm['paired']['v9_stylo_g3']['d']:+.5f} (cz={rm['paired']['v9_stylo_g3']['cz']:+.2f})"
        )

    recall_refs = dict(
        v8_hub=dict(r20=round(recall_at_k(S32_v8_hub, s32.ans, 20), 6), r30=round(recall_at_k(S32_v8_hub, s32.ans, 30), 6)),
        v10_hub=dict(r20=round(recall_at_k(S32_v10_hub, s32.ans, 20), 6), r30=round(recall_at_k(S32_v10_hub, s32.ans, 30), 6)),
        v11_s1_stage1=dict(r20=orig_s32_metrics["v11_s1_stage1_noem"]["r20"], r30=orig_s32_metrics["v11_s1_stage1_noem"]["r30"]),
    )
    say(f"  [Recall@20/30 s32] v8_hub={recall_refs['v8_hub']} -> v10_hub={recall_refs['v10_hub']} -> v11_s1={recall_refs['v11_s1_stage1']}")

    # -------------------------------------------------------------------------
    # 3. END-TO-END TEST INFERENCE (id1 Hungarian + id2 v11_s1) & CSV AUDIT
    # -------------------------------------------------------------------------
    say("\n=== [STEP 3.2] END-TO-END TEST INFERENCE (id1 Hungarian + id2 v11_s1) ===")
    wp_v8 = json.load(open(os.path.join(PATHS["v8_art"], "v8_stylo_results.json")))["winner_params"]
    w_v8 = np.array(wp_v8["w31"], np.float32)
    sc_v8 = float(wp_v8["scale31"])
    hb_v8 = (float(wp_v8["hub31"][0]), float(wp_v8["hub31"][1]))
    skeys_v8 = list(wp_v8["stylo_keys"])

    S_raw_t = load_all_stylo_scores(PATHS["stylo_work"])
    for sn in ("pub2", "priv2"):
        S_raw_t[sn].update(build_stylo_composites(S_raw_t[sn]))

    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    g4_ts = np.load(os.path.join(PATHS["g4_art"], "g4_test_scores.npz"))
    ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    g2a_ts = np.load(os.path.join(PATHS["g2a_art"], "g2a_s1_test_scores.npz"))
    g3_t1_test = np.load(os.path.join(PATHS["v9_art"], "test_g3_logits_v6_and_v8hub.npz"))
    g3_t2_test = np.load(os.path.join(PATHS["t2_art"], "g3_t2_test_logits.npz"))

    T = pickle.load(open(os.path.join(PATHS["v7_cache"], "test.pkl"), "rb"))
    n_test = len(T["hd"])
    scol_t = T["scol"].astype(np.int8)
    id2_games = embs_z["id2_games"].astype(np.int64)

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

    sub_scores_dir = os.path.join(PATHS["rerank_cache"], "sub")
    rows = []
    test_audit = {}
    dist_parity = dict(
        s32_hd0_stage1=score_dist_summary(S32_s1[~meta32["q_has_hd"]]),
        s32_hd0_final=score_dist_summary(S32_final[~meta32["q_has_hd"]]),
    )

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
            Xs_v8 = np.stack([S_raw_t[pname][k] for k in skeys_v8], -1).astype(np.float32)
            X_v8 = np.concatenate([v7_inter["X"], Xs_v8], -1).astype(np.float32)

            # Exact v8_stylo parity check on test pool
            S_v8_hub_chk = V7S.apply_hub_single_pool((X_v8 @ w_v8).astype(np.float32), alpha=hb_v8[0], kfrac=hb_v8[1], scale=sc_v8)
            S_v8_em_chk = apply_loo_soft_em_weighted_single_pool(
                S_v8_hub_chk,
                list(E_seq_test) + [E_A_test, E_mlp_test, E_st_full_tbl, E_st_inv_tbl],
                [1.0] * 8, cidx, q_list, 0.25, 0.65, 1.0, 2.5, 1,
            )
            S_v8_ref = np.load(os.path.join(PATHS["v8_art"], f"{pname}_v8_stylo_score.npy")).astype(np.float32)
            v8_maxd = float(np.max(np.abs(S_v8_em_chk - S_v8_ref)))
            assert v8_maxd < 1e-4, f"v8 test parity failed on {pname}: {v8_maxd}"

            qids_p = np.array([qid for qid, _ in p["q"]])
            cids_p = np.array(p["cand_ids"])
            assert np.array_equal(g4_ts[f"{pname}_qids"], qids_p)
            assert np.array_equal(g4_ts[f"{pname}_cand_ids"], cids_p)
            assert np.array_equal(g2a_ts[f"{pname}_qids"], qids_p)
            assert np.array_equal(g2a_ts[f"{pname}_cand_ids"], cids_p)
            assert np.array_equal(g3_t2_test[f"{pname}_qids"], qids_p)
            assert np.array_equal(g3_t2_test[f"{pname}_cand_ids"], cids_p)

            extra_t = (
                [g4_ts[f"{pname}_{gk}"].astype(np.float32) for gk in s1_rec["g4_keys"]]
                + [ts_s[f"{pname}_{tk}"].astype(np.float32) for tk in s1_rec["ts_keys"]]
                + [g2a_ts[f"{pname}_{ak}"].astype(np.float32) for ak in s1_rec["g2a_keys"]]
            )
            X_v11_t = np.concatenate([X_v8, np.stack(extra_t, axis=-1)], axis=-1).astype(np.float32)
            assert X_v11_t.shape[-1] == len(w_v11)

            def score_pool_v11(X_in):
                Sr = np.einsum("ijk,k->ij", X_in, w_v11).astype(np.float32)
                S_s1 = V7S.apply_hub_single_pool(Sr, alpha=hub_v11[0], kfrac=hub_v11[1], scale=sc_v11).astype(np.float32)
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
                    s2_cfg,
                )
                S_s3 = apply_stage3_postproc(S_s2, s3_cfg)
                return S_s1, S_s2, S_s3

            S_s1_t, S_s2_t, S_out = score_pool_v11(X_v11_t)
            _, _, S_out_det = score_pool_v11(X_v11_t)
            det_diff = float(np.max(np.abs(S_out - S_out_det)))
            assert det_diff == 0.0 and np.isfinite(S_out).all() and np.isfinite(S_s1_t).all()

            # Save both Stage-1 and Final test scores for G3 Tier-3 hot-swap!
            np.save(os.path.join(out_dir, f"{pname}_v11_s1_stage1_score.npy"), S_s1_t.astype(np.float32))
            np.save(os.path.join(out_dir, f"{pname}_v11_s1_score.npy"), S_out.astype(np.float32))

            dist_parity[f"{pname}_stage1"] = score_dist_summary(S_s1_t)
            dist_parity[f"{pname}_final"] = score_dist_summary(S_out)

            # Health & flip audit vs v9 and v10_mega
            S_v9_ref = np.load(os.path.join(PATHS["v9_art"], f"{pname}_v9_score.npy")).astype(np.float32)
            S_v10_ref = np.load(os.path.join(PATHS["v10_art"], f"{pname}_v10_score.npy")).astype(np.float32)
            health_s1 = distribution_health_audit(S_s1_t)
            health_s2 = distribution_health_audit(S_s2_t)
            health_final = distribution_health_audit(S_out)
            health_v9 = distribution_health_audit(S_v9_ref)
            health_v10 = distribution_health_audit(S_v10_ref)

            top5 = np.argsort(-S_out, axis=1)[:, :5]
            t_v9 = np.argsort(-S_v9_ref, axis=1)[:, :5]
            t_v10 = np.argsort(-S_v10_ref, axis=1)[:, :5]
            qlens = np.array([len(g) for g in q_list])
            by_n_v9 = {f"n{n}": int((top5[qlens == n, 0] != t_v9[qlens == n, 0]).sum()) for n in (1, 2, 3, 5)}
            by_n_v10 = {f"n{n}": int((top5[qlens == n, 0] != t_v10[qlens == n, 0]).sum()) for n in (1, 2, 3, 5)}

            test_audit[pname] = dict(
                kind="id2",
                runtime_sec=round(time.time() - tp, 2),
                v8_parity_max_diff=v8_maxd,
                det_diff=det_diff,
                finite=True,
                shape=list(S_out.shape),
                health_stage1=health_s1,
                health_stage2=health_s2,
                health_final=health_final,
                health_ref_v9=health_v9,
                health_ref_v10_mega=health_v10,
                top1_changed_vs_v9=int((top5[:, 0] != t_v9[:, 0]).sum()),
                top1_changed_vs_v9_pct=round(float((top5[:, 0] != t_v9[:, 0]).mean()) * 100.0, 2),
                top1_changed_vs_v9_by_n=by_n_v9,
                top1_changed_vs_v10_mega=int((top5[:, 0] != t_v10[:, 0]).sum()),
                top1_changed_vs_v10_mega_pct=round(float((top5[:, 0] != t_v10[:, 0]).mean()) * 100.0, 2),
                top1_changed_vs_v10_mega_by_n=by_n_v10,
                top5_set_changed_vs_v9=int(sum(set(a) != set(b) for a, b in zip(top5, t_v9))),
                top5_set_changed_vs_v10_mega=int(sum(set(a) != set(b) for a, b in zip(top5, t_v10))),
            )
            say(
                f"  [test:{pname:5s}] DONE {test_audit[pname]['runtime_sec']}s | v8_d={v8_maxd:.1e} det=0 | "
                f"std8={health_final['col_top8_std']:.4f} (v9={health_v9['col_top8_std']:.4f}, v10={health_v10['col_top8_std']:.4f}) | "
                f"dist={health_final['distinct_top1']}/400 mult>=3={health_final['mult_ge3_cands']} p>=0.75={health_final['pmax_tau020_ge75_pct']:.1f}% | "
                f"flips vs v9={test_audit[pname]['top1_changed_vs_v9']}/400 {by_n_v9} | "
                f"flips vs v10={test_audit[pname]['top1_changed_vs_v10_mega']}/400 {by_n_v10}"
            )

        for (qid, _), tt in zip(p["q"], top5):
            assert all(p["cand_ids"][j].split("_p_")[0] == qid.split("_q_")[0] for j in tt)
            rows.append([qid] + [p["cand_ids"][j] for j in tt])

    # -------------------------------------------------------------------------
    # 4. WRITE & STRICTLY AUDIT 1,600-ROW SUBMISSION CSV (STRICTLY NO UPLOAD!)
    # -------------------------------------------------------------------------
    csv_path = os.path.join(out_dir, "submission_player_d3_hsl_v11_s1.csv")
    sub = pd.DataFrame(rows, columns=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
    ref_sample = pd.read_csv(os.path.join(PATHS["v7_cache"], "sample_submission_player_v2.csv"))
    ref_v9 = pd.read_csv(os.path.join(PATHS["v9_art"], "submission_player_d3_hsl_v9_stylo_g3.csv"))
    ref_v10 = pd.read_csv(os.path.join(PATHS["v10_art"], "submission_player_d3_hsl_v10_mega.csv"))

    assert len(sub) == 1600
    assert list(sub.columns) == list(ref_sample.columns)
    assert (sub.question_id.values == ref_v9.question_id.values).all()
    assert (sub.question_id.values == ref_v10.question_id.values).all()
    assert set(sub.question_id) == set(ref_sample.question_id)
    assert not sub.isna().any().any()
    assert all(len(set(r[1:])) == 5 for r in rows)

    is_id1 = np.array([q.startswith("pub_q_") or q.startswith("priv_q_") for q in sub.question_id.values])
    assert int(is_id1.sum()) == 800
    assert (sub.values[is_id1] == ref_v9.values[is_id1]).all(), "id1 mismatch vs v9!"
    assert (sub.values[is_id1] == ref_v10.values[is_id1]).all(), "id1 mismatch vs v10_mega!"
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
            S_saved = np.load(os.path.join(out_dir, f"{pname}_v11_s1_score.npy"))
            t_exp = np.argsort(-S_saved, axis=1)[:, :5]
            qids = [qid for qid, _ in p["q"]]
            sub_p = sub_r.set_index("question_id").loc[qids].values
            for qi in range(len(qids)):
                exp_ids = [p["cand_ids"][j] for j in t_exp[qi]]
                assert list(sub_p[qi]) == exp_ids

    csv_bytes = os.path.getsize(csv_path)
    say(f"\n[CSV AUDIT 100% PASS] {csv_path} ({n_lines} lines, {csv_bytes} bytes, 800/800 id1 exact match vs v9 & v10_mega, 0 NaN, 0 collisions)")
    say(f"[DIST PARITY] s32_hd0_s1={dist_parity['s32_hd0_stage1']} | pub2_s1={dist_parity['pub2_stage1']} | priv2_s1={dist_parity['priv2_stage1']}")
    say(f"[DIST PARITY] s32_hd0_fin={dist_parity['s32_hd0_final']} | pub2_fin={dist_parity['pub2_final']} | priv2_fin={dist_parity['priv2_final']}")

    eval_out = dict(
        version="v11_s1",
        generated_at=datetime.now().astimezone().isoformat(),
        recipe=recipe,
        parity_gate=s1_data["parity_gate"],
        frozen_clean_sub_s32=l1_clean_s32_summary,
        frozen_clean_sub_s32_s83_slices_vs_v10mega=s32_clean_s83_vs_v10mega,
        frozen_clean_sub_s32_s83_slices_vs_v10clean=s32_clean_s83_vs_v10clean,
        frozen_orig_s32=orig_s32_metrics,
        frozen_orig_s32_recall=recall_refs,
        frozen_layer2=l2_data["layer2"],
        dist_parity=dist_parity,
        test_audit=test_audit,
        csv_audit=dict(
            csv_path=os.path.abspath(csv_path),
            lines=n_lines,
            rows=len(sub_r),
            bytes=csv_bytes,
            qid_order_exact_match_v9_and_v10=True,
            id1_800_rows_exact_match_v9=True,
            id1_800_rows_exact_match_v10_mega=True,
            id1_collisions=0,
            nan_count=0,
            score_matrix_bit_exact_match=True,
            uploaded_to_aidea=False,
        ),
    )
    eval_path = os.path.join(out_dir, "eval_results.json")
    with open(eval_path, "w") as f:
        json.dump(eval_out, f, indent=2)
    update_state(
        "step3b_frozen_eval_and_csv_done",
        "in_progress",
        {
            "recipe_path": recipe_path,
            "eval_results_path": eval_path,
            "csv_path": os.path.abspath(csv_path),
            "frozen_s32_clean_sing83": l1_clean_s32_summary["v11_s1_FINAL"]["sing83"],
            "frozen_s32_clean_sing78": l1_clean_s32_summary["v11_s1_FINAL"]["sing78"],
            "frozen_s32_clean_sing100": l1_clean_s32_summary["v11_s1_FINAL"]["sing100"],
            "frozen_s32_clean_max": l1_clean_s32_summary["v11_s1_FINAL"]["clean_max"],
            "frozen_orig_s32_noem_s2": orig_s32_metrics["v11_s1_stage2_noem"]["all"],
            "frozen_orig_s32_final": orig_s32_metrics["v11_s1_FINAL_dualsm"]["all"],
        },
    )
    say(f"Saved complete eval_results.json -> {eval_path}")


if __name__ == "__main__":
    main()
