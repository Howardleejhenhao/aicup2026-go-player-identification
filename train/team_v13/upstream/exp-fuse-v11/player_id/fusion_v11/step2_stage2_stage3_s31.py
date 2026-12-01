#!/usr/bin/env python3
"""Step 2: Joint Stage-2 (De-based G3_T2 + G3_T1) & Stage-3 (Unbalanced Dual-Softmax)
Tuning & Nested 5-Fold CV Selection — STRICTLY on clean_sub_s31 ONLY (s32 100% frozen!).
"""
from __future__ import annotations

import json
import os
import time
import numpy as np

from common_v11 import (
    DEFAULT_S2_CFG,
    DEFAULT_S3_CFG,
    PATHS,
    ValClean600Evaluator,
    paired_stats_honest,
    summarize_l1,
    update_state,
)


def eval_on_s31_slices_with_folds(ev: ValClean600Evaluator, S_full: np.ndarray, s3_cfg: dict) -> dict:
    """Evaluate S_full + s3_cfg on clean_sub_s31 slices and return per-slice mean & per-fold vectors."""
    s31 = ev.splits["s31"]
    out = {}
    for sn in ("sing83", "sing78", "sing100", "clean_max"):
        r = ev.eval_layer1_slice("s31", sn, S_full, stage3_cfg=s3_cfg, compute_paired=False)
        gidx = ev.l1["s31"][sn]["global_q_idx"]
        f_ids = s31.fold[gidx]
        fold_means = [float(r["rr_vec"][f_ids == fk].mean()) for fk in range(5)]
        out[sn] = dict(rr=float(r["rr"]), fold_means=fold_means, rr_vec=r["rr_vec"])
    mean3 = (out["sing83"]["rr"] + out["sing78"]["rr"] + out["sing100"]["rr"]) / 3.0
    fold_mean3 = [
        (out["sing83"]["fold_means"][fk] + out["sing78"]["fold_means"][fk] + out["sing100"]["fold_means"][fk]) / 3.0
        for fk in range(5)
    ]
    return dict(
        mean3=float(mean3),
        sing83=out["sing83"]["rr"],
        sing78=out["sing78"]["rr"],
        sing100=out["sing100"]["rr"],
        clean_max=out["clean_max"]["rr"],
        fold_mean3=fold_mean3,
        _raw=out,
    )


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=say)
    s31 = ev.splits["s31"]

    s1_json = json.load(open(os.path.join(PATHS["v11_art"], "step1_s31_results.json")))
    oof_dir = os.path.join(PATHS["v11_art"], "oof_cache")

    # -------------------------------------------------------------------------
    # 2.0 Audit Stage-1 finalists weight L2 norms & clean_sub_s31 comparison
    # -------------------------------------------------------------------------
    say("\n=== [STEP 2.0] STAGE-1 FINALIST AUDIT (clean_sub_s31 ONLY) ===")
    finalists = ["B9_H_g2a_4bb_l01", "B13_H_g2a_4bb_l005", "B2_ts1_g2a_4bb_l01", "C1_seq3_ens_mix_l01", "D4_BLEND50_B9_50_C1"]
    for nm in finalists:
        r = s1_json["stage1"][nm]
        w_l2 = float(np.linalg.norm(r["w_all"])) if "w_all" in r else -1.0
        w_max = float(np.max(np.abs(r["w_all"]))) if "w_all" in r else -1.0
        say(
            f"  {nm:24s} | ||w||2={w_l2:.3f} max|w|={w_max:.3f} | "
            f"L1_s1 m3={r['l1_s1']['mean3']:.5f} (s83={r['l1_s1']['sing83']:.5f}, s100={r['l1_s1']['sing100']:.5f}) | "
            f"L1_full m3={r['l1_full']['mean3']:.5f} (s83={r['l1_full']['sing83']:.5f}, s100={r['l1_full']['sing100']:.5f})"
        )

    # Lock Stage-1 primary candidate: B9_H_g2a_4bb_l01 (best Pure Stage-1 L1 mean3=0.77577,
    # clean single-model D=27, well-regularized lam=0.01, zero redundant SeqNet3 bloat).
    # Also check whether B13 or D4 holds up across Stage-2 grid for transparency.
    s1_name = "B9_H_g2a_4bb_l01"
    S31_s1 = np.load(os.path.join(oof_dir, f"{s1_name}.npy")).astype(np.float32)

    sl83 = ev.l1["s31"]["sing83"]
    ans_pl83 = s31.ans_player[sl83["global_q_idx"]]
    bpool83 = np.repeat(sl83["base_pool"], np.diff(sl83["offsets"]))
    sl100 = ev.l1["s31"]["sing100"]
    ans_pl100 = s31.ans_player[sl100["global_q_idx"]]
    bpool100 = np.repeat(sl100["base_pool"], np.diff(sl100["offsets"]))

    # -------------------------------------------------------------------------
    # 2.1 Stage-2 (G3_T2 + G3_T1 de-based residual) ablation on clean_sub_s31
    # -------------------------------------------------------------------------
    say(f"\n=== [STEP 2.1] STAGE-2 G3_T2 + G3_T1 ABLATION ON {s1_name} (clean_sub_s31 ONLY) ===")
    s2_grid = [
        ("s2_none", dict(kind2="resid_z", a2=0.0, b2=0.0, a1=0.0, b1=0.0)),
        ("s2_default_a20_b40_a18_b75", dict(kind2="resid_z", a2=0.20, b2=0.40, a1=0.18, b1=0.75)),
        # Scale down a2/a1 since v11 Stage-1 is much stronger than v10_hub
        ("s2_a12_b40_a10_b75", dict(kind2="resid_z", a2=0.12, b2=0.40, a1=0.10, b1=0.75)),
        ("s2_a12_b55_a10_b75", dict(kind2="resid_z", a2=0.12, b2=0.55, a1=0.10, b1=0.75)),
        ("s2_a16_b40_a12_b75", dict(kind2="resid_z", a2=0.16, b2=0.40, a1=0.12, b1=0.75)),
        ("s2_a16_b55_a12_b75", dict(kind2="resid_z", a2=0.16, b2=0.55, a1=0.12, b1=0.75)),
        ("s2_a16_b70_a12_b75", dict(kind2="resid_z", a2=0.16, b2=0.70, a1=0.12, b1=0.75)),
        ("s2_a16_b40_a16_b75", dict(kind2="resid_z", a2=0.16, b2=0.40, a1=0.16, b1=0.75)),
        ("s2_a20_b55_a14_b75", dict(kind2="resid_z", a2=0.20, b2=0.55, a1=0.14, b1=0.75)),
        ("s2_a20_b55_a18_b75", dict(kind2="resid_z", a2=0.20, b2=0.55, a1=0.18, b1=0.75)),
        ("s2_a20_b70_a14_b75", dict(kind2="resid_z", a2=0.20, b2=0.70, a1=0.14, b1=0.75)),
        ("s2_a20_b40_a12_b75", dict(kind2="resid_z", a2=0.20, b2=0.40, a1=0.12, b1=0.75)),
        ("s2_a20_b40_a14_b90", dict(kind2="resid_z", a2=0.20, b2=0.40, a1=0.14, b1=0.90)),
        ("s2_a24_b40_a18_b75", dict(kind2="resid_z", a2=0.24, b2=0.40, a1=0.18, b1=0.75)),
        ("s2_a24_b55_a18_b75", dict(kind2="resid_z", a2=0.24, b2=0.55, a1=0.18, b1=0.75)),
        ("s2_t2only_a20_b40", dict(kind2="resid_z", a2=0.20, b2=0.40, a1=0.00, b1=0.75)),
        ("s2_t1only_a18_b75", dict(kind2="resid_z", a2=0.00, b2=0.40, a1=0.18, b1=0.75)),
        # De-base against v11 Stage-1 itself (resid_base_z) or orthogonalized (resid_orth)
        ("s2_basez_a16_b40_a12_b75", dict(kind2="resid_base_z", a2=0.16, b2=0.40, a1=0.12, b1=0.75)),
        ("s2_basez_a20_b40_a18_b75", dict(kind2="resid_base_z", a2=0.20, b2=0.40, a1=0.18, b1=0.75)),
        ("s2_basez_a20_b55_a14_b75", dict(kind2="resid_base_z", a2=0.20, b2=0.55, a1=0.14, b1=0.75)),
        ("s2_orth_a20_b55_a14_b75", dict(kind2="resid_orth", a2=0.20, b2=0.55, a1=0.14, b1=0.75)),
    ]

    s2_results = {}
    ref_no_g3_noem = None
    ref_def_noem = None
    ref_no_g3_ds = None
    ref_def_ds = None

    for name, cfg in s2_grid:
        S_s2 = ev.build_stage2_val("s31", cfg, S_s1_override=S31_s1)
        r_no = eval_on_s31_slices_with_folds(ev, S_s2, dict(method="none"))
        r_ds = eval_on_s31_slices_with_folds(ev, S_s2, DEFAULT_S3_CFG)
        if name == "s2_none":
            ref_no_g3_noem = r_no["_raw"]["sing83"]["rr_vec"]
            ref_no_g3_ds = r_ds["_raw"]["sing83"]["rr_vec"]
        if name == "s2_default_a20_b40_a18_b75":
            ref_def_noem = r_no["_raw"]["sing83"]["rr_vec"]
            ref_def_ds = r_ds["_raw"]["sing83"]["rr_vec"]

        p_vs_none_no = paired_stats_honest(r_no["_raw"]["sing83"]["rr_vec"], ref_no_g3_noem, ans_pl83, bpool83)
        p_vs_none_ds = paired_stats_honest(r_ds["_raw"]["sing83"]["rr_vec"], ref_no_g3_ds, ans_pl83, bpool83)
        s2_results[name] = dict(
            cfg=cfg,
            no_post=dict(
                mean3=round(r_no["mean3"], 6),
                sing83=round(r_no["sing83"], 6),
                sing78=round(r_no["sing78"], 6),
                sing100=round(r_no["sing100"], 6),
                clean_max=round(r_no["clean_max"], 6),
                fold_mean3=[round(x, 6) for x in r_no["fold_mean3"]],
                vs_none_s83=p_vs_none_no,
            ),
            with_def_s3=dict(
                mean3=round(r_ds["mean3"], 6),
                sing83=round(r_ds["sing83"], 6),
                sing78=round(r_ds["sing78"], 6),
                sing100=round(r_ds["sing100"], 6),
                clean_max=round(r_ds["clean_max"], 6),
                fold_mean3=[round(x, 6) for x in r_ds["fold_mean3"]],
                vs_none_s83=p_vs_none_ds,
            ),
            _vec_no=r_no["_raw"]["sing83"]["rr_vec"],
            _vec_ds=r_ds["_raw"]["sing83"]["rr_vec"],
        )

    for name, rec in s2_results.items():
        p_def_no = paired_stats_honest(rec["_vec_no"], ref_def_noem, ans_pl83, bpool83)
        p_def_ds = paired_stats_honest(rec["_vec_ds"], ref_def_ds, ans_pl83, bpool83)
        rec["no_post"]["vs_default_s83"] = p_def_no
        rec["with_def_s3"]["vs_default_s83"] = p_def_ds
        del rec["_vec_no"], rec["_vec_ds"]
        say(
            f"  {name:28s} | NoPost m3={rec['no_post']['mean3']:.5f} s83={rec['no_post']['sing83']:.5f} "
            f"(vsNone={rec['no_post']['vs_none_s83']['d']:+.5f}, cz={rec['no_post']['vs_none_s83']['cz']:+.2f}) | "
            f"+DefDS m3={rec['with_def_s3']['mean3']:.5f} s83={rec['with_def_s3']['sing83']:.5f} "
            f"s100={rec['with_def_s3']['sing100']:.5f} cmax={rec['with_def_s3']['clean_max']:.5f} "
            f"(vsDef={p_def_ds['d']:+.5f}, cz={p_def_ds['cz']:+.2f})"
        )

    # Nested 5-fold CV check for Stage-2 selection (with default S3)
    s2_names = list(s2_results.keys())
    nested_s2_folds = []
    fold_picks_s2 = []
    for fk in range(5):
        best_tr = max(
            s2_names,
            key=lambda n: float(np.mean([s2_results[n]["with_def_s3"]["fold_mean3"][j] for j in range(5) if j != fk])),
        )
        fold_picks_s2.append(best_tr)
        nested_s2_folds.append(s2_results[best_tr]["with_def_s3"]["fold_mean3"][fk])
    nested_s2_m3 = float(np.mean(nested_s2_folds))
    best_s2_name = max(s2_names, key=lambda n: s2_results[n]["with_def_s3"]["mean3"])
    best_s2_nopost = max(s2_names, key=lambda n: s2_results[n]["no_post"]["mean3"])
    say(
        f"\n  [Stage-2 Nested 5-Fold CV] nested_mean3={nested_s2_m3:.5f} vs default={s2_results['s2_default_a20_b40_a18_b75']['with_def_s3']['mean3']:.5f} | "
        f"fold_picks={fold_picks_s2}"
    )
    say(f"  [Stage-2 Winners] best_with_def_s3={best_s2_name} ({s2_results[best_s2_name]['with_def_s3']['mean3']:.5f}) | "
        f"best_no_post={best_s2_nopost} ({s2_results[best_s2_nopost]['no_post']['mean3']:.5f})")

    # -------------------------------------------------------------------------
    # 2.2 Stage-3 (Unbalanced Dual-Softmax) ablation on top of selected Stage-2
    # -------------------------------------------------------------------------
    # Check Stage-3 on BOTH default Stage-2 and best Stage-2 (if different)
    s2_to_test = [best_s2_name]
    if "s2_default_a20_b40_a18_b75" not in s2_to_test:
        s2_to_test.append("s2_default_a20_b40_a18_b75")

    s3_grid = [
        ("0_no_postproc", dict(method="none")),
        ("dualsm_tc035_bc015", dict(method="dual_softmax", temp_c=0.35, beta_c=0.15)),
        ("dualsm_tc035_bc020", dict(method="dual_softmax", temp_c=0.35, beta_c=0.20)),
        ("dualsm_tc035_bc025", dict(method="dual_softmax", temp_c=0.35, beta_c=0.25)),
        ("dualsm_tc040_bc015", dict(method="dual_softmax", temp_c=0.40, beta_c=0.15)),
        ("dualsm_tc040_bc020_def", dict(method="dual_softmax", temp_c=0.40, beta_c=0.20)),
        ("dualsm_tc040_bc025", dict(method="dual_softmax", temp_c=0.40, beta_c=0.25)),
        ("dualsm_tc045_bc015", dict(method="dual_softmax", temp_c=0.45, beta_c=0.15)),
        ("dualsm_tc045_bc020", dict(method="dual_softmax", temp_c=0.45, beta_c=0.20)),
        ("dualsm_tc045_bc025", dict(method="dual_softmax", temp_c=0.45, beta_c=0.25)),
    ]

    s3_all_results = {}
    for s2n in s2_to_test:
        say(f"\n=== [STEP 2.2] STAGE-3 DUAL-SOFTMAX GRID ON {s1_name} + {s2n} (clean_sub_s31 ONLY) ===")
        S_s2 = ev.build_stage2_val("s31", s2_results[s2n]["cfg"], S_s1_override=S31_s1)
        s3_res = {}
        ref83 = None
        ref100 = None
        ref_cmax = None
        for s3n, s3c in s3_grid:
            r = eval_on_s31_slices_with_folds(ev, S_s2, s3c)
            if s3n == "0_no_postproc":
                ref83 = r["_raw"]["sing83"]["rr_vec"]
                ref100 = r["_raw"]["sing100"]["rr_vec"]
                ref_cmax = r["clean_max"]
            p83 = paired_stats_honest(r["_raw"]["sing83"]["rr_vec"], ref83, ans_pl83, bpool83)
            p100 = paired_stats_honest(r["_raw"]["sing100"]["rr_vec"], ref100, ans_pl100, bpool100)
            safe_s100 = bool(p100["d"] >= 0.0)
            safe_cmax = bool((r["clean_max"] - ref_cmax) >= -0.003)
            s3_res[s3n] = dict(
                cfg=s3c,
                mean3=round(r["mean3"], 6),
                sing83=round(r["sing83"], 6),
                sing78=round(r["sing78"], 6),
                sing100=round(r["sing100"], 6),
                clean_max=round(r["clean_max"], 6),
                d_cmax_vs_nopost=round(float(r["clean_max"] - ref_cmax), 6),
                fold_mean3=[round(x, 6) for x in r["fold_mean3"]],
                vs_nopost_s83=p83,
                vs_nopost_s100=p100,
                safe_s100=safe_s100,
                safe_cmax=safe_cmax,
            )
            say(
                f"  {s3n:24s} | m3={r['mean3']:.5f} s83={r['sing83']:.5f} ({p83['d']:+.5f}, cz={p83['cz']:+.2f}) | "
                f"s78={r['sing78']:.5f} s100={r['sing100']:.5f} ({p100['d']:+.5f}) | "
                f"cmax={r['clean_max']:.5f} ({r['clean_max']-ref_cmax:+.5f}) | safe={safe_s100 and safe_cmax}"
            )
        s3_all_results[s2n] = s3_res

    # Also test sensitivity of the other Stage-1 finalists (B13, D4, B2) under the selected Stage-2 + Stage-3
    best_s3_name = max(
        [k for k, v in s3_all_results[best_s2_name].items() if v["safe_s100"] and v["safe_cmax"]],
        key=lambda k: s3_all_results[best_s2_name][k]["mean3"],
    )
    say(f"\n=== [STEP 2.3] CROSS-CHECK FINALIST STAGE-1 CANDIDATES WITH ({best_s2_name} + {best_s3_name}) ===")
    s2_best_cfg = s2_results[best_s2_name]["cfg"]
    s3_best_cfg = s3_all_results[best_s2_name][best_s3_name]["cfg"]
    finalist_check = {}
    for nm in finalists:
        S_f = np.load(os.path.join(oof_dir, f"{nm}.npy")).astype(np.float32)
        S_f_s2 = ev.build_stage2_val("s31", s2_best_cfg, S_s1_override=S_f)
        r_f = eval_on_s31_slices_with_folds(ev, S_f_s2, s3_best_cfg)
        finalist_check[nm] = dict(
            mean3=round(r_f["mean3"], 6),
            sing83=round(r_f["sing83"], 6),
            sing78=round(r_f["sing78"], 6),
            sing100=round(r_f["sing100"], 6),
            clean_max=round(r_f["clean_max"], 6),
            fold_mean3=[round(x, 6) for x in r_f["fold_mean3"]],
        )
        say(
            f"  {nm:24s} | m3={r_f['mean3']:.5f} s83={r_f['sing83']:.5f} s78={r_f['sing78']:.5f} "
            f"s100={r_f['sing100']:.5f} cmax={r_f['clean_max']:.5f} | folds={[round(x,4) for x in r_f['fold_mean3']]}"
        )

    out = dict(
        stage1_primary=s1_name,
        stage2_ablation=s2_results,
        stage2_nested_cv=dict(nested_mean3=round(nested_s2_m3, 6), fold_picks=fold_picks_s2),
        stage2_best_name=best_s2_name,
        stage3_ablation=s3_all_results,
        stage3_best_name=best_s3_name,
        finalist_check_s31=finalist_check,
    )
    out_p = os.path.join(PATHS["v11_art"], "step2_s31_stage2_stage3.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)

    update_state(
        "step2_stage2_stage3_s31_done",
        "in_progress",
        {
            "stage1_primary": s1_name,
            "stage2_best_s31": best_s2_name,
            "stage3_best_s31": best_s3_name,
        },
    )
    say(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
