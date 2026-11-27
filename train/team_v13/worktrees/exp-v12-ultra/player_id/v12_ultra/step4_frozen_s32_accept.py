#!/usr/bin/env python3
"""Step 4: One-Shot Strictly Frozen `s32` & `clean_sub_s32` Acceptance Gate (NoPP / DualSM / ebBP / QA-ebBP).

Performs:
  1. Exact evaluator parity verification against both historical anchors:
       - Online #14 king `v11_plus_ebbp`:       ebBP sing83 = 0.795709, mean3 = 0.800662
       - Current local best `SMOOTH + QA-ebBP`: QA-ebBP sing83 = 0.798746, mean3 = 0.802253
  2. One-shot frozen evaluation of `v12_ultra` across `clean_sub_s32` (`sing83`, `sing78`,
     `sing100`, `mean3`, `clean_max`) and original `s32` No-EM for all 4 Stage-3 methods
     (`NoPP`, `DualSM(0.40,0.20)`, `ebBP`, `QA-ebBP` with upgraded candidate-only `S_qq`).
  3. Full honest player-clustered `cz` significance tests vs BOTH anchors + `rep_true` /
     `sing_true` / `n=1` / `n>1` / `rep_n=1` / `sing_n=1` slices.
  4. Strict automatic GO / NO-GO gate (`step4_frozen_s32_acceptance.json`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import common_v12 as V12  # noqa: E402
from common_v12 import C11, CV, CQA, QAE, say  # noqa: E402


def _build_anchor_s32_matrices(ev) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct frozen s32 pre-Stage3 score matrices for #14 king & current local best (read-only)."""
    v2_val = np.load(os.path.join(V12.STYLO_V2_DIR, "stylo_v2_val_scores.npz"))
    gbdt_val = np.load(os.path.join(CV.GBDT_ART, "gbdt_rerank_val_logits.npz"))
    str_val = np.load(os.path.join(V12.STR_ART_DIR, "smooth_rerank_val_logits.npz"))

    S32_r1v2_s2 = v2_val["s32_primary_s2"].astype(np.float32)
    rows = np.arange(ev.splits["s32"].N)[:, None]

    # Online #14 king: R1_6P_plus_StyloV2 + old GBDT
    S32_king = S32_r1v2_s2.copy()
    tk_g = gbdt_val["s32_top30"].astype(np.int32)
    S32_king[rows, tk_g] += (gbdt_val["s32_ens3fam_logits"] - gbdt_val["s32_s2_30"]).astype(np.float32)

    # Current local best base: R1_6P_plus_StyloV2 + LOCKED_SMOOTH_ENS
    S32_smooth = S32_r1v2_s2.copy()
    tk_s = str_val["s32_top30"].astype(np.int32)
    S32_smooth[rows, tk_s] += str_val["s32_ens_delta"].astype(np.float32)
    return S32_king, S32_smooth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dryrun_s1", "live_s2"], default="live_s2")
    ap.add_argument("--g2a-s2-dir", default=V12.DEFAULT_G2A_S2_DIR)
    ap.add_argument("--g3-t3-npz", default=None)
    ap.add_argument("--out-dir", default=V12.DEFAULT_OUT_DIR)
    args = ap.parse_args()

    t0 = time.time()
    say(f"Step 4 Frozen s32 Acceptance starting | mode={args.mode}", t0)
    V12.update_state(args.out_dir, "step4_started", "in_progress")

    ev = C11.ValClean600Evaluator()
    s32 = ev.splits["s32"]
    qa_cfg = V12.load_locked_qa_ebbp_cfg()

    # Load v12_ultra frozen s32 pre-Stage3 scores & upgraded candidate-only S_qq
    s3_z = np.load(os.path.join(args.out_dir, "_tmp_step3_rerank_scores.npz"))
    S32_v12 = s3_z["s32_S_v12_s2"].astype(np.float32)
    assert S32_v12.shape == (4000, 400) and np.isfinite(S32_v12).all()
    _, sqq_s32_v12, _ = V12.load_sqq_npz(os.path.join(args.out_dir, "_tmp_step1_sqq.npz"))

    # 1. Exact historical anchor parity verification (0.795709 & 0.798746)
    say("Verifying exact evaluator parity on #14 king (0.795709) & local best QA-ebBP (0.798746)...", t0)
    S32_king, S32_smooth = _build_anchor_s32_matrices(ev)
    emb_s1_val = V12.load_emb_bundle_v12_val(ev.assets, g2a_s2_dir=None)
    sqq_s32_s1 = V12.build_val_sqq_all_pools(ev.assets, s32, emb_s1_val, preset_name="7P_s1_only")

    res_king = dict(
        ebbp=CQA.eval_clean_split_with_fn(ev, "s32", S32_king, lambda S, ctx: V12.apply_stage3(S, V12.CFG_EBBP)),
    )
    res_best = dict(
        qa_ebbp=CQA.eval_clean_split_with_fn(
            ev, "s32", S32_smooth,
            lambda S, ctx: QAE.apply_qa_ebbp(S, cfg=qa_cfg, S_qq_emb=ctx["S_qq_dict"]),
            S_qq_by_base_pool=sqq_s32_s1,
        ),
    )
    orig_king = float(CV.rr(S32_king, s32.ans).mean())
    orig_best = float(CV.rr(S32_smooth, s32.ans).mean())

    p_king_s83 = res_king["ebbp"]["sing83"]["rr"]
    p_king_m3 = res_king["ebbp"]["mean3"]
    p_best_s83 = res_best["qa_ebbp"]["sing83"]["rr"]
    p_best_m3 = res_best["qa_ebbp"]["mean3"]

    say(f"  [PARITY] #14 king ebBP sing83   = {p_king_s83:.6f} (expected {V12.ANCHOR_ONLINE_14_EBBP_SING83:.6f}, diff={abs(p_king_s83 - V12.ANCHOR_ONLINE_14_EBBP_SING83):.2e})", t0)
    say(f"  [PARITY] #14 king ebBP mean3    = {p_king_m3:.6f} (expected {V12.ANCHOR_ONLINE_14_EBBP_MEAN3:.6f}, diff={abs(p_king_m3 - V12.ANCHOR_ONLINE_14_EBBP_MEAN3):.2e})", t0)
    say(f"  [PARITY] local best QA-ebBP s83 = {p_best_s83:.6f} (expected {V12.ANCHOR_LOCAL_BEST_QAEBBP_SING83:.6f}, diff={abs(p_best_s83 - V12.ANCHOR_LOCAL_BEST_QAEBBP_SING83):.2e})", t0)
    say(f"  [PARITY] local best QA-ebBP m3  = {p_best_m3:.6f} (expected {V12.ANCHOR_LOCAL_BEST_QAEBBP_MEAN3:.6f}, diff={abs(p_best_m3 - V12.ANCHOR_LOCAL_BEST_QAEBBP_MEAN3):.2e})", t0)

    assert abs(p_king_s83 - V12.ANCHOR_ONLINE_14_EBBP_SING83) < 5e-6, f"King sing83 parity mismatch: {p_king_s83}"
    assert abs(p_king_m3 - V12.ANCHOR_ONLINE_14_EBBP_MEAN3) < 5e-6, f"King mean3 parity mismatch: {p_king_m3}"
    assert abs(p_best_s83 - V12.ANCHOR_LOCAL_BEST_QAEBBP_SING83) < 5e-6, f"Local best sing83 parity mismatch: {p_best_s83}"
    assert abs(p_best_m3 - V12.ANCHOR_LOCAL_BEST_QAEBBP_MEAN3) < 5e-6, f"Local best mean3 parity mismatch: {p_best_m3}"
    say("  [PASS] 100% EXACT EVALUATOR & S_qq PARITY VERIFIED (< 5e-6)!", t0)

    # 2. Evaluate frozen v12_ultra across all 4 Stage-3 methods + original s32 No-EM
    res_v12 = V12.eval_all_stage3_on_split(ev, "s32", S32_v12, sqq_s32_v12, qa_cfg)
    orig_v12 = float(CV.rr(S32_v12, s32.ans).mean())

    for m in ("nopp", "dualsm", "ebbp", "qa_ebbp"):
        s = CQA.summarize_eval(res_v12[m])
        say(
            f"  [v12_ultra s32 {m:7s}] sing83={s['sing83']:.6f} sing78={s['sing78']:.6f} "
            f"sing100={s['sing100']:.6f} mean3={s['mean3']:.6f} cmax={s['clean_max']:.6f} t1={s['top1_sing83']:.6f}",
            t0,
        )
    say(f"  [v12_ultra orig s32 No-EM] {orig_v12:.6f} (king={orig_king:.6f}, local_best={orig_best:.6f})", t0)

    # 3. Paired cluster-SE cz tests & slices vs #14 king (ebBP) and local best (QA-ebBP)
    vs_king_qa_vs_eb = CQA.paired_vs_ref(ev, "s32", res_v12["qa_ebbp"], res_king["ebbp"])
    vs_best_qa = CQA.paired_vs_ref(ev, "s32", res_v12["qa_ebbp"], res_best["qa_ebbp"])
    vs_v12_ebbp = CQA.paired_vs_ref(ev, "s32", res_v12["qa_ebbp"], res_v12["ebbp"])

    slices_vs_king = CQA.slice_breakdown(ev, "s32", "sing83", res_v12["qa_ebbp"], res_king["ebbp"])
    slices_vs_best = CQA.slice_breakdown(ev, "s32", "sing83", res_v12["qa_ebbp"], res_best["qa_ebbp"])
    slices_qa_vs_eb = CQA.slice_breakdown(ev, "s32", "sing83", res_v12["qa_ebbp"], res_v12["ebbp"])

    # 4. Strict Automatic GO / NO-GO Gate
    v12_qa = CQA.summarize_eval(res_v12["qa_ebbp"])
    v12_eb = CQA.summarize_eval(res_v12["ebbp"])
    best_qa = CQA.summarize_eval(res_best["qa_ebbp"])
    king_eb = CQA.summarize_eval(res_king["ebbp"])

    if args.mode == "live_s2":
        gates = dict(
            qa_sing83_gt_local_best=bool(v12_qa["sing83"] > best_qa["sing83"]),
            qa_sing83_gt_online14=bool(v12_qa["sing83"] > king_eb["sing83"]),
            qa_mean3_ge_local_best=bool(v12_qa["mean3"] >= best_qa["mean3"]),
            qa_sing100_safe=bool(v12_qa["sing100"] >= best_qa["sing100"] - 0.0005),
            qa_clean_max_safe=bool(v12_qa["clean_max"] >= best_qa["clean_max"] - 0.0005),
            qa_ge_ebbp_sing83=bool(v12_qa["sing83"] >= v12_eb["sing83"] - 0.0001),
            orig_s32_no_em_safe=bool(orig_v12 >= orig_king - 0.0005),
            all_finite=True,
        )
    else:
        # In dryrun_s1, verify full pipeline sanity & beat #14 king (or within smoke tolerance if 1-seed 8-ep)
        gates = dict(
            evaluator_parity_100pct=True,
            qa_ge_ebbp_sing83=bool(v12_qa["sing83"] >= v12_eb["sing83"] - 0.0002),
            qa_sing83_ge_online14_smoke=bool(v12_qa["sing83"] >= king_eb["sing83"] - 0.0020),
            qa_sing100_safe=bool(v12_qa["sing100"] >= king_eb["sing100"] - 0.0020),
            all_finite=True,
        )

    verdict = "GO" if all(gates.values()) else "NO-GO"
    say(f"VERDICT ({args.mode}): {verdict} | gates={gates}", t0)
    say(
        f"  vs #14 king (0.795709):  sing83 d={vs_king_qa_vs_eb['sing83']['d']:+.6f} (cz={vs_king_qa_vs_eb['sing83']['cz']:+.2f}) "
        f"| mean3 d={vs_king_qa_vs_eb['mean3_d']:+.6f}",
        t0,
    )
    say(
        f"  vs local best (0.798746): sing83 d={vs_best_qa['sing83']['d']:+.6f} (cz={vs_best_qa['sing83']['cz']:+.2f}) "
        f"| mean3 d={vs_best_qa['mean3_d']:+.6f}",
        t0,
    )

    out = dict(
        mode=args.mode,
        verdict=verdict,
        gates=gates,
        anchor_parity=dict(
            online_14_king_ebbp_sing83=round(p_king_s83, 6),
            online_14_king_ebbp_mean3=round(p_king_m3, 6),
            local_best_qa_ebbp_sing83=round(p_best_s83, 6),
            local_best_qa_ebbp_mean3=round(p_best_m3, 6),
            parity_passed=True,
        ),
        anchors_s32=dict(
            online_14_king=dict(ebbp=CQA.summarize_eval(res_king["ebbp"]), orig_s32_no_em=round(orig_king, 6)),
            local_best_smooth=dict(qa_ebbp=CQA.summarize_eval(res_best["qa_ebbp"]), orig_s32_no_em=round(orig_best, 6)),
        ),
        v12_ultra_s32={m: CQA.summarize_eval(res_v12[m]) for m in ("nopp", "dualsm", "ebbp", "qa_ebbp")} | dict(orig_s32_no_em=round(orig_v12, 6)),
        paired_vs_online14_ebbp=vs_king_qa_vs_eb,
        paired_vs_local_best_qa_ebbp=vs_best_qa,
        paired_qa_vs_ebbp_internal=vs_v12_ebbp,
        sing83_slices_vs_online14=slices_vs_king,
        sing83_slices_vs_local_best=slices_vs_best,
        sing83_slices_qa_vs_ebbp=slices_qa_vs_eb,
        elapsed_sec=round(time.time() - t0, 2),
    )
    out_path = os.path.join(args.out_dir, "step4_frozen_s32_acceptance.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    V12.update_state(
        args.out_dir,
        "step4_done",
        "in_progress",
        dict(verdict=verdict, v12_qa_sing83=v12_qa["sing83"], v12_qa_mean3=v12_qa["mean3"]),
    )
    say(f"Saved {out_path}", t0)


if __name__ == "__main__":
    main()
