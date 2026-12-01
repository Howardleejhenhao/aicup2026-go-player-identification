#!/usr/bin/env python3
"""Step 1 (<= 65s): Compute Joint-Emb Methods A/B/C on s31, run full ablation, & lock recipe.

STRICT ZERO-LEAKAGE:
  - s32 is NEVER loaded or evaluated here.
  - All Joint-PLDA / Cross-Color Alignment / Set-to-Set Kernels fit strictly pool-locally
    on candidate games ONLY (0 query labels).
  - Stage-1 CL fits use strict 5-fold player-disjoint OOF on s31.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
import numpy as np

from common_joint import (
    GBDT_DIR,
    OUT_DIR,
    V11_PATHS,
    V11_S3_CFG,
    ValClean600Evaluator,
    build_base_v8_val,
    build_feature_matrix_val_v11,
    fit_stage1_s31_oof_and_full,
    load_pillar_embs_val,
    load_val_pillar_scores,
    paired_stats_honest,
    rr,
    score_val_split_all_methods,
    summarize_l1,
    update_state,
    zrow,
)


def compute_cross_color_masks(assets, sp):
    n_pools = len(sp.pools)
    nq_per = sp.N // n_pools
    same_cnt = np.full(sp.N, -1, dtype=np.int32)
    for pi, pool in enumerate(sp.pools):
        base = pi * nq_per
        c_scols = [assets.scol[c] for c in pool["cand"]]
        for qi, qg in enumerate(pool["q"]):
            if len(qg) == 1:
                qs = int(assets.scol[qg[0]])
                ans_c = int(pool["ans"][qi])
                same_cnt[base + qi] = int((c_scols[ans_c] == qs).sum())
    return dict(
        n1=sp.sizes == 1,
        n1_cross_heavy=(same_cnt >= 0) & (same_cnt <= 3),
        n1_balanced=(same_cnt >= 4) & (same_cnt <= 6),
        n1_same_heavy=(same_cnt >= 7),
    )


def eval_clean_s31_paired(ev, S_s2: np.ndarray, ref_np: dict, ref_ds: dict, s31):
    l1_np = ev.eval_layer1_all_slices("s31", S_s2, stage3_cfg=dict(method="none"))
    l1_ds = ev.eval_layer1_all_slices("s31", S_s2, stage3_cfg=V11_S3_CFG)

    def pack(lo, ro):
        sm = summarize_l1(lo)
        vs = {}
        for sn in ("sing83", "sing78", "sing100", "clean_max"):
            sl_d = ev.l1["s31"][sn]
            ans_pl = s31.ans_player[sl_d["global_q_idx"]]
            bpool = np.repeat(sl_d["base_pool"], np.diff(sl_d["offsets"]))
            ps = paired_stats_honest(lo[sn]["rr_vec"], ro[sn]["rr_vec"], ans_pl, bpool)
            vs[sn] = dict(d=round(ps["d"], 6), cse=round(ps["cse"], 6), cz=round(ps["cz"], 2))
        sm["vs_ref"] = vs
        return sm

    return dict(nopp=pack(l1_np, ref_np), dualsm=pack(l1_ds, ref_ds))


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    update_state("step1_s31_lock_start", "in_progress", dict(s32_frozen_untouched=True))

    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s31 = ev.splits["s31"]
    cc31 = compute_cross_color_masks(ev.assets, s31)
    emb_val = load_pillar_embs_val(ev.assets)

    S31_v11_s1 = np.load(os.path.join(V11_PATHS["v11_art"], "s31_v11_s1_stage1_score.npy")).astype(np.float32)
    S31_v11_s2 = np.load(os.path.join(V11_PATHS["v11_art"], "s31_v11_s1_score.npy")).astype(np.float32)
    delta_g3_s31 = (S31_v11_s2 - S31_v11_s1).astype(np.float32)

    gbdt_v = np.load(os.path.join(GBDT_DIR, "gbdt_rerank_val_logits.npz"))
    rows31 = np.arange(s31.N)[:, None]
    tk31 = gbdt_v["s31_top30"].astype(np.int32)
    S31_gbdt_s2 = S31_v11_s2.copy()
    S31_gbdt_s2[rows31, tk31] = gbdt_v["s31_ens3fam_logits"].astype(np.float32)
    gbdt_delta_s31 = (gbdt_v["s31_ens3fam_logits"] - gbdt_v["s31_s2_30"]).astype(np.float32)

    ref_v11_np = ev.eval_layer1_all_slices("s31", S31_v11_s2, stage3_cfg=dict(method="none"))
    ref_v11_ds = ev.eval_layer1_all_slices("s31", S31_v11_s2, stage3_cfg=V11_S3_CFG)
    ref_gbdt_np = ev.eval_layer1_all_slices("s31", S31_gbdt_s2, stage3_cfg=dict(method="none"))
    ref_gbdt_ds = ev.eval_layer1_all_slices("s31", S31_gbdt_s2, stage3_cfg=V11_S3_CFG)

    hp = dict(joint_dim=256, shrink=0.45, shrink_b=0.30, nap_gamma=0.50, len_norm=True)

    # Compute 6P_withSeq3 (primary selected on s31) on s31
    tp = time.time()
    S31_6p = score_val_split_all_methods(ev.assets, s31, emb_val, preset_name="6P_withSeq3", compute_s2s=True, **hp)
    say(f"Computed 6P_withSeq3 (14 methods) on s31 in {time.time()-tp:.1f}s.")

    # Save standalone s31 diagnostics
    v11_flat = zrow(S31_v11_s1).ravel()
    rv_v11 = rr(S31_v11_s1, s31.ans)
    standalone_s31 = dict(
        v11_s1_Stage1=dict(
            all=round(float(rv_v11.mean()), 6),
            n1=round(float(rv_v11[cc31["n1"]].mean()), 6),
            n1_cross_heavy=round(float(rv_v11[cc31["n1_cross_heavy"]].mean()), 6),
            n1_same_heavy=round(float(rv_v11[cc31["n1_same_heavy"]].mean()), 6),
            corr_v11_s1=1.0,
        )
    )
    for k, M in S31_6p.items():
        rv = rr(M, s31.ans)
        standalone_s31[k] = dict(
            all=round(float(rv.mean()), 6),
            n1=round(float(rv[cc31["n1"]].mean()), 6),
            n1_cross_heavy=round(float(rv[cc31["n1_cross_heavy"]].mean()), 6),
            n1_same_heavy=round(float(rv[cc31["n1_same_heavy"]].mean()), 6),
            corr_v11_s1=round(float(np.corrcoef(M.ravel(), v11_flat)[0, 1]), 4),
        )

    # Load v11_s1 27-col base matrix
    v11_recipe = json.load(open(os.path.join(V11_PATHS["v11_art"], "v11_s1_selected_recipe.json")))["stage1"]
    res_pillars = load_val_pillar_scores()
    X31_v11, _ = build_feature_matrix_val_v11(
        "s31", build_base_v8_val("s31", ev.splits, res_pillars), res_pillars,
        g4_keys=v11_recipe["g4_keys"], ts_keys=v11_recipe["ts_keys"],
        g2a_keys=v11_recipe["g2a_keys"], seq3_keys=v11_recipe["seq3_keys"],
    )

    all_keys = list(S31_6p.keys())
    col_A = ["A_jplda", "A_jlda_cos"]
    col_B = ["B_cc_jplda", "B_coral_jplda", "B_ridge_jplda", "B_nap_jplda", "B_proc_nap_jplda", "B_subcol_wcos"]
    col_C = ["C_s_lse_pure", "C_s_csoft", "C_s_topk", "C_s_ot", "C_s_het_iso", "C_s_het_wb"]
    col_BC = col_B + ["C_s_csoft", "C_s_topk", "C_s_ot", "C_s_het_iso", "C_s_het_wb"]

    # Fit 6 clean models strictly on s31 (5-fold OOF + full s31) -> ~36s total!
    specs = [
        ("R1_6P_plus_A", np.concatenate([X31_v11, np.stack([S31_6p[c] for c in col_A], axis=-1)], axis=-1), col_A, 0.02, "full_stage1"),
        ("R1_6P_plus_B", np.concatenate([X31_v11, np.stack([S31_6p[c] for c in col_B], axis=-1)], axis=-1), col_B, 0.02, "full_stage1"),
        ("R1_6P_plus_C", np.concatenate([X31_v11, np.stack([S31_6p[c] for c in col_C], axis=-1)], axis=-1), col_C, 0.02, "full_stage1"),
        ("R1_6P_plus_BC", np.concatenate([X31_v11, np.stack([S31_6p[c] for c in col_BC], axis=-1)], axis=-1), col_BC, 0.02, "full_stage1"),
        ("R1_6P_plus_ABC", np.concatenate([X31_v11, np.stack([S31_6p[c] for c in all_keys], axis=-1)], axis=-1), all_keys, 0.02, "full_stage1"),
        ("R1b_resid_v11_plus_BC", np.concatenate([zrow(S31_v11_s1)[..., None], np.stack([S31_6p[c] for c in col_BC], axis=-1)], axis=-1), col_BC, 0.05, "resid_stage1"),
        ("Joint_Solo_CL", np.stack([S31_6p[c] for c in all_keys], axis=-1), all_keys, 0.05, "solo_joint"),
    ]

    say("\n=== s31 5-Fold OOF Ablation & Recipe Lock (clean_sub_s31) ===")
    s31_models = {}
    recipe_models = {}
    oof_save = {}

    for name, X_in, cols, lam, kind in specs:
        fit = fit_stage1_s31_oof_and_full(X_in.astype(np.float32), s31, lam=lam)
        S_s2_oof = (fit["S31_oof"] + delta_g3_s31).astype(np.float32)
        ev_v11 = eval_clean_s31_paired(ev, S_s2_oof, ref_v11_np, ref_v11_ds, s31)
        S_s2_gb = S_s2_oof.copy()
        S_s2_gb[rows31, tk31] += gbdt_delta_s31
        ev_gb = eval_clean_s31_paired(ev, S_s2_gb, ref_gbdt_np, ref_gbdt_ds, s31)

        s31_models[name] = dict(
            kind=kind, cols=cols, lam=lam,
            s31_s1_oof_rr=round(float(rr(fit["S31_oof"], s31.ans).mean()), 6),
            vs_v11=ev_v11, plus_gbdt_vs_gbdt=ev_gb,
        )
        recipe_models[name] = dict(
            kind=kind, cols=cols, lam=lam,
            w_all=fit["w_all"].tolist(),
            scale_all=float(fit["scale_all"]),
            hub_all=fit["hub_all"],
        )
        oof_save[f"s31_{name}_s1_oof"] = fit["S31_oof"].astype(np.float32)
        d1 = ev_v11["dualsm"]["vs_ref"]["sing83"]
        d2 = ev_gb["dualsm"]["vs_ref"]["sing83"]
        say(
            f"  {name:22s}: s83={ev_v11['dualsm']['sing83']:.6f} ({d1['d']:+.5f}, cz={d1['cz']:+.2f}) m3={ev_v11['dualsm']['mean3']:.6f} | "
            f"+GBDT s83={ev_gb['dualsm']['sing83']:.6f} ({d2['d']:+.5f}, cz={d2['cz']:+.2f})"
        )

    # Also evaluate Route 2 Post-Stage-1 blend (beta=0.20) on s31 OOF
    S_r2_s2 = (0.80 * S31_v11_s1 + 0.20 * oof_save["s31_Joint_Solo_CL_s1_oof"] + delta_g3_s31).astype(np.float32)
    ev_r2_v11 = eval_clean_s31_paired(ev, S_r2_s2, ref_v11_np, ref_v11_ds, s31)
    S_r2_gb = S_r2_s2.copy()
    S_r2_gb[rows31, tk31] += gbdt_delta_s31
    ev_r2_gb = eval_clean_s31_paired(ev, S_r2_gb, ref_gbdt_np, ref_gbdt_ds, s31)
    s31_models["R2_postS1_b20"] = dict(kind="post_stage1_blend", beta=0.20, vs_v11=ev_r2_v11, plus_gbdt_vs_gbdt=ev_r2_gb)
    say(
        f"  {'R2_postS1_b20':22s}: s83={ev_r2_v11['dualsm']['sing83']:.6f} ({ev_r2_v11['dualsm']['vs_ref']['sing83']['d']:+.5f}, "
        f"cz={ev_r2_v11['dualsm']['vs_ref']['sing83']['cz']:+.2f}) | +GBDT s83={ev_r2_gb['dualsm']['sing83']:.6f} "
        f"({ev_r2_gb['dualsm']['vs_ref']['sing83']['d']:+.5f}, cz={ev_r2_gb['dualsm']['vs_ref']['sing83']['cz']:+.2f})"
    )

    # Save locked recipe & s31 results
    recipe = dict(
        generated_at=datetime.now().astimezone().isoformat(),
        selection_discipline="100% locked strictly on s31 / clean_sub_s31; s32 strictly untouched.",
        preset="6P_withSeq3",
        joint_hp=hp,
        all_keys=all_keys,
        col_B=col_B,
        col_BC=col_BC,
        primary_route1="R1_6P_plus_BC",
        primary_plugplay="R1b_resid_v11_plus_BC",
        models=recipe_models,
    )
    with open(os.path.join(OUT_DIR, "selected_recipe.json"), "w") as f:
        json.dump(recipe, f, indent=2)

    s31_out = dict(
        generated_at=datetime.now().astimezone().isoformat(),
        preset="6P_withSeq3",
        joint_hp=hp,
        baselines_clean_s31=dict(
            v11_s1=dict(nopp=summarize_l1(ref_v11_np), dualsm=summarize_l1(ref_v11_ds)),
            v11_s1_plus_gbdt=dict(nopp=summarize_l1(ref_gbdt_np), dualsm=summarize_l1(ref_gbdt_ds)),
        ),
        standalone_s31=standalone_s31,
        s31_models=s31_models,
    )
    with open(os.path.join(OUT_DIR, "s31_ablation_results.json"), "w") as f:
        json.dump(s31_out, f, indent=2)

    # Save compact s31 raw + OOF scores for final export (~34 MB)
    for k in all_keys:
        oof_save[f"s31_{k}"] = S31_6p[k].astype(np.float16)
    tmp_p = os.path.join(OUT_DIR, "_tmp_s31_scores.npz")
    np.savez_compressed(tmp_p, **oof_save)
    say(f"Saved _tmp_s31_scores.npz ({os.path.getsize(tmp_p)/1e6:.2f} MB)")

    update_state(
        "step1_s31_locked",
        "in_progress",
        dict(
            s32_frozen_untouched=True,
            primary_route1="R1_6P_plus_BC",
            primary_plugplay="R1b_resid_v11_plus_BC",
            s31_r1_bc_s83=s31_models["R1_6P_plus_BC"]["vs_v11"]["dualsm"]["sing83"],
            s31_r1b_s83=s31_models["R1b_resid_v11_plus_BC"]["vs_v11"]["dualsm"]["sing83"],
            elapsed_sec=round(time.time() - t0, 1),
        ),
    )
    say(f"Step 1 COMPLETE in {time.time()-t0:.1f}s! s32 remains untouched.")


if __name__ == "__main__":
    main()
