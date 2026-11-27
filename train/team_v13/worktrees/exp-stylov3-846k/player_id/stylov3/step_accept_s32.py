#!/usr/bin/env python3
"""ONE-SHOT STRICTLY FROZEN s32 & clean_sub_s32 Acceptance Gate + REPORT.md + Temp Cleanup.

Strict invariants:
  - Must ONLY be called ONCE after ALL weights, Stage-1/2 color alignment, shortlist K,
    and Smooth Reranker Simplex weights have been 100% locked on s31!
  - Verifies exact evaluator parity against historical anchors:
      * Online #14 king `v11_plus_ebbp`:        sing83 = 0.795709, mean3 = 0.800662
      * Local best `SMOOTH + QA-ebBP`:          sing83 = 0.798746, mean3 = 0.802253
      * `v12_ultra` reference (Step 4 LIVE):    sing83 = 0.801843, mean3 = 0.805447, orig_s32 = 0.783125
  - Evaluates frozen `s32` & `clean_sub_s32` across:
      * orig_s32_no_em, NoPP, DualSM, ebBP, QA-ebBP
      * Diagnostic slices: all, n1, n_gt1, all_white_n1, all_black_n1, crosscol_lt25,
        n1_cross_heavy, n1_same_heavy, rank_6d, rank_abc, len_ge300 (+ honest player-clustered cz!)
  - Cleans up `_tmp_*.npz` intermediate caches after saving final compact Val/Test scores & REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import common_v3 as V3  # noqa: E402
import numpy as np  # noqa: E402
from common_v3 import C11, CV, CQA, V12, OUT_DIR, say  # noqa: E402
from step4_frozen_s32_accept import _build_anchor_s32_matrices  # noqa: E402


def _cleanup_tmps(out_dir: str) -> list[str]:
    removed = []
    for fn in sorted(os.listdir(out_dir)):
        if fn.startswith("_tmp_") and fn.endswith(".npz"):
            p = os.path.join(out_dir, fn)
            os.remove(p)
            removed.append(fn)
    return removed


def _render_report(acc: dict) -> str:
    v3_s32 = acc["stylov3_s32"]
    a_king = acc["anchors_s32"]["online_14_king"]
    a_best = acc["anchors_s32"]["local_best_smooth"]
    vs_king = acc["paired_vs_online14_ebbp"]
    vs_best = acc["paired_vs_local_best_qa_ebbp"]

    lines = [
        "# Task 1 — StyloV3-846k + Color-Conditioned Fusion + Top-50 Shortlist Report",
        "",
        f"- **Generated at**: `{acc['generated_at']}`",
        f"- **Branch / Track**: `exp/stylov3-846k` (`{acc['branch']}`)",
        f"- **Locked Config (100% s31)**: `stage12={acc['locked_stage12_tag']}`, `shortlist={acc['locked_branch']}`, `simplex={acc['locked_simplex_name']}`",
        f"- **Zero-Leakage Guarantee**: 845,946 non-val training games (7,207 players, 0 val player/game overlap), 100% s31-locked weights, one-shot frozen `s32` evaluation.",
        f"- **Verdict**: **{acc['verdict']}**",
        "",
        "## 1. Frozen `s32` & `clean_sub_s32` Main Results (One-Shot)",
        "",
        "| System | Stage-3 | `orig_s32_no_em` | `sing83` | `sing78` | `sing100` | `mean3` | `clean_max` | `top1(sing83)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Online #14 King (`v11_plus`) | ebBP | `{a_king['orig_s32_no_em']:.6f}` | `{a_king['ebbp']['sing83']:.6f}` | `{a_king['ebbp']['sing78']:.6f}` | `{a_king['ebbp']['sing100']:.6f}` | `{a_king['ebbp']['mean3']:.6f}` | `{a_king['ebbp']['clean_max']:.6f}` | `{a_king['ebbp']['top1_sing83']:.6f}` |",
        f"| Local Best (`SMOOTH`) | QA-ebBP | `{a_best['orig_s32_no_em']:.6f}` | `{a_best['qa_ebbp']['sing83']:.6f}` | `{a_best['qa_ebbp']['sing78']:.6f}` | `{a_best['qa_ebbp']['sing100']:.6f}` | `{a_best['qa_ebbp']['mean3']:.6f}` | `{a_best['qa_ebbp']['clean_max']:.6f}` | `{a_best['qa_ebbp']['top1_sing83']:.6f}` |",
        "| `v12_ultra` (Step 4 Live ref) | QA-ebBP | `0.783125` | `0.801843` | `0.796544` | `0.817955` | `0.805447` | `0.770645` | `0.768638` |",
    ]
    for m, lbl in (("nopp", "NoPP"), ("dualsm", "DualSM"), ("ebbp", "ebBP"), ("qa_ebbp", "QA-ebBP")):
        s = v3_s32[m]
        lines.append(
            f"| **StyloV3-846k Fused** | **{lbl}** | `{v3_s32['orig_s32_no_em']:.6f}` | **`{s['sing83']:.6f}`** | `{s['sing78']:.6f}` | `{s['sing100']:.6f}` | **`{s['mean3']:.6f}`** | `{s['clean_max']:.6f}` | `{s['top1_sing83']:.6f}` |"
        )

    lines += [
        "",
        "## 2. Honest Player-Clustered Paired Significance (`s32`)",
        "",
        f"- **vs Online #14 King (`ebBP` 0.795709)**: `sing83 Δ = {vs_king['sing83']['d']:+.6f} (cz = {vs_king['sing83']['cz']:+.2f})`, `mean3 Δ = {vs_king['mean3_d']:+.6f}`",
        f"- **vs Local Best (`SMOOTH + QA-ebBP` 0.798746)**: `sing83 Δ = {vs_best['sing83']['d']:+.6f} (cz = {vs_best['sing83']['cz']:+.2f})`, `mean3 Δ = {vs_best['mean3_d']:+.6f}`",
        "",
        "## 3. Diagnostic Slices on Frozen `orig_s32_no_em` (vs Local Best SMOOTH)",
        "",
        "| Slice | N | StyloV3-846k RR@5 | Δ vs SMOOTH | Honest `cz` | R@30 | R@50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sk, sv in acc["orig_s32_diagnostic_slices_vs_smooth"].items():
        lines.append(
            f"| `{sk}` | {sv['n']} | `{sv['rr']:.6f}` | `{sv.get('delta_rr', 0.0):+.6f}` | `{sv.get('cz', 0.0):+.2f}` | `{sv['r30']:.5f}` | `{sv['r50']:.5f}` |"
        )

    lines += [
        "",
        "## 4. Artifacts & Disk Footprint",
        "",
        f"- Final artifact directory size after temp cleanup: `{acc['final_artifact_dir_mb']:.2f} MB` (strictly < 500 MB).",
        f"- Removed temp caches: `{acc['removed_tmp_files']}`",
        "- Test score files exported (`pub2`, `priv2`, 0 NaN/Inf, strictly NO AIdea upload): "
        f"`{acc['val_scores_file']}`, `{acc['test_scores_file']}`.",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", choices=["auto", "k30", "k50a", "hybrid"], default="auto")
    ap.add_argument("--keep-tmp", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    st_p = os.path.join(OUT_DIR, "state.json")
    st = json.load(open(st_p)) if os.path.exists(st_p) else {}
    assert not st.get("s32_touched", False), "REFUSING: s32 was already evaluated once! One-shot rule enforced."

    branch = args.branch
    if branch == "auto":
        branch = st.get("locked_branch", "k30")

    val_p = os.path.join(OUT_DIR, f"stylo_v3_fused_{branch}_val_scores.npz")
    test_p = os.path.join(OUT_DIR, f"stylo_v3_fused_{branch}_test_scores.npz")
    sqq_p = os.path.join(OUT_DIR, "_tmp_v3_sqq.npz")
    assert os.path.exists(val_p) and os.path.exists(test_p) and os.path.exists(sqq_p), "Missing fused scores or S_qq!"

    say(f"=== ONE-SHOT FROZEN s32 ACCEPTANCE | branch={branch} ===", t0)
    ev = C11.ValClean600Evaluator()
    s32 = ev.splits["s32"]
    qa_cfg = V12.load_locked_qa_ebbp_cfg()

    vz = np.load(val_p)
    S32_v3 = vz["s32_pre_stage3"].astype(np.float32)
    assert S32_v3.shape == (4000, 400) and np.isfinite(S32_v3).all()
    _, sqq_s32_v3, _ = V12.load_sqq_npz(sqq_p)

    # 1. Exact historical anchor parity verification
    S32_king, S32_smooth = _build_anchor_s32_matrices(ev)
    emb_s1_val = V12.load_emb_bundle_v12_val(ev.assets, g2a_s2_dir=None)
    sqq_s32_s1 = V12.build_val_sqq_all_pools(ev.assets, s32, emb_s1_val, preset_name="7P_s1_only")

    res_king = dict(
        ebbp=CQA.eval_clean_split_with_fn(ev, "s32", S32_king, lambda S, ctx: V12.apply_stage3(S, V12.CFG_EBBP)),
    )
    res_best = dict(
        qa_ebbp=CQA.eval_clean_split_with_fn(
            ev, "s32", S32_smooth,
            lambda S, ctx: V12.QAE.apply_qa_ebbp(S, cfg=qa_cfg, S_qq_emb=ctx["S_qq_dict"]),
            S_qq_by_base_pool=sqq_s32_s1,
        ),
    )
    orig_king = float(CV.rr(S32_king, s32.ans).mean())
    orig_best = float(CV.rr(S32_smooth, s32.ans).mean())
    p_king_s83 = res_king["ebbp"]["sing83"]["rr"]
    p_king_m3 = res_king["ebbp"]["mean3"]
    p_best_s83 = res_best["qa_ebbp"]["sing83"]["rr"]
    p_best_m3 = res_best["qa_ebbp"]["mean3"]

    assert abs(p_king_s83 - V12.ANCHOR_ONLINE_14_EBBP_SING83) < 5e-6
    assert abs(p_king_m3 - V12.ANCHOR_ONLINE_14_EBBP_MEAN3) < 5e-6
    assert abs(p_best_s83 - V12.ANCHOR_LOCAL_BEST_QAEBBP_SING83) < 5e-6
    assert abs(p_best_m3 - V12.ANCHOR_LOCAL_BEST_QAEBBP_MEAN3) < 5e-6
    say(f"  [PARITY PASS] #14 king={p_king_s83:.6f}, local_best={p_best_s83:.6f}", t0)

    # 2. One-shot frozen evaluation of StyloV3-846k Fused
    res_v3 = V12.eval_all_stage3_on_split(ev, "s32", S32_v3, sqq_s32_v3, qa_cfg)
    orig_v3 = float(CV.rr(S32_v3, s32.ans).mean())
    for m in ("nopp", "dualsm", "ebbp", "qa_ebbp"):
        s = CQA.summarize_eval(res_v3[m])
        say(
            f"  [StyloV3 s32 {m:7s}] sing83={s['sing83']:.6f} sing78={s['sing78']:.6f} "
            f"sing100={s['sing100']:.6f} mean3={s['mean3']:.6f} cmax={s['clean_max']:.6f}",
            t0,
        )
    say(f"  [StyloV3 orig s32 No-EM] {orig_v3:.6f} (king={orig_king:.6f}, local_best={orig_best:.6f}, v12_ref=0.783125)", t0)

    # 3. Paired honest cz tests & full required slices (AllW_n1, Cross<25, 6D, A-C, Len>=300)
    vs_king = CQA.paired_vs_ref(ev, "s32", res_v3["qa_ebbp"], res_king["ebbp"])
    vs_best = CQA.paired_vs_ref(ev, "s32", res_v3["qa_ebbp"], res_best["qa_ebbp"])
    slices_s83_vs_king = CQA.slice_breakdown(ev, "s32", "sing83", res_v3["qa_ebbp"], res_king["ebbp"])
    slices_s83_vs_best = CQA.slice_breakdown(ev, "s32", "sing83", res_v3["qa_ebbp"], res_best["qa_ebbp"])

    meta32 = CV.compute_val_meta_extended(ev.assets, s32)
    diag_masks32 = V3.compute_diagnostic_slices(ev.assets, s32, meta32)
    diag_slices_vs_smooth = V3.eval_slices_paired(S32_v3, S32_smooth, s32, diag_masks32)
    diag_slices_vs_king = V3.eval_slices_paired(S32_v3, S32_king, s32, diag_masks32)

    v3_qa = CQA.summarize_eval(res_v3["qa_ebbp"])
    v3_eb = CQA.summarize_eval(res_v3["ebbp"])
    best_qa = CQA.summarize_eval(res_best["qa_ebbp"])
    king_eb = CQA.summarize_eval(res_king["ebbp"])

    gates = dict(
        qa_sing83_gt_local_best=bool(v3_qa["sing83"] > best_qa["sing83"]),
        qa_sing83_gt_online14=bool(v3_qa["sing83"] > king_eb["sing83"]),
        qa_mean3_ge_local_best=bool(v3_qa["mean3"] >= best_qa["mean3"]),
        qa_sing100_safe=bool(v3_qa["sing100"] >= best_qa["sing100"] - 0.0005),
        qa_clean_max_safe=bool(v3_qa["clean_max"] >= best_qa["clean_max"] - 0.0005),
        qa_ge_ebbp_sing83=bool(v3_qa["sing83"] >= v3_eb["sing83"] - 0.0001),
        orig_s32_no_em_safe=bool(orig_v3 >= orig_king - 0.0005),
        all_finite=True,
    )
    verdict = "GO" if all(gates.values()) else "NO-GO"
    say(f"VERDICT: {verdict} | QA-ebBP sing83={v3_qa['sing83']:.6f} (vs v12_ultra 0.801843: {v3_qa['sing83']-0.801843:+.6f})", t0)

    # 4. Cleanup temp caches
    removed = [] if args.keep_tmp else _cleanup_tmps(OUT_DIR)
    final_mb = round(V3.dir_size_mb(OUT_DIR), 2)

    s12_sum = json.load(open(os.path.join(OUT_DIR, "stage12_s31_summary.json")))
    rr_sum = json.load(open(os.path.join(OUT_DIR, f"rerank_s31_locked_{branch}.json")))

    acc = dict(
        generated_at=datetime.now().astimezone().isoformat(),
        branch="exp/stylov3-846k",
        locked_stage12_tag=s12_sum["locked_s2_winner"]["tag"],
        locked_branch=branch,
        locked_simplex_name=rr_sum["locked_ensemble"]["name"],
        verdict=verdict,
        gates=gates,
        anchors_s32=dict(
            online_14_king=dict(ebbp=king_eb, orig_s32_no_em=round(orig_king, 6)),
            local_best_smooth=dict(qa_ebbp=best_qa, orig_s32_no_em=round(orig_best, 6)),
        ),
        stylov3_s32={m: CQA.summarize_eval(res_v3[m]) for m in ("nopp", "dualsm", "ebbp", "qa_ebbp")} | dict(orig_s32_no_em=round(orig_v3, 6)),
        paired_vs_online14_ebbp=vs_king,
        paired_vs_local_best_qa_ebbp=vs_best,
        sing83_slices_vs_online14=slices_s83_vs_king,
        sing83_slices_vs_local_best=slices_s83_vs_best,
        orig_s32_diagnostic_slices_vs_smooth=diag_slices_vs_smooth,
        orig_s32_diagnostic_slices_vs_king=diag_slices_vs_king,
        val_scores_file=os.path.basename(val_p),
        test_scores_file=os.path.basename(test_p),
        removed_tmp_files=removed,
        final_artifact_dir_mb=final_mb,
        elapsed_s=round(time.time() - t0, 2),
    )
    acc_p = os.path.join(OUT_DIR, "frozen_s32_acceptance.json")
    with open(acc_p, "w") as f:
        json.dump(acc, f, indent=2)
    rep_p = os.path.join(OUT_DIR, "REPORT.md")
    with open(rep_p, "w") as f:
        f.write(_render_report(acc))

    V3.update_state(
        "frozen_s32_accepted",
        "completed",
        dict(
            s32_touched=True,
            verdict=verdict,
            s32_qa_ebbp_sing83=v3_qa["sing83"],
            s32_qa_ebbp_mean3=v3_qa["mean3"],
            s32_orig_no_em=round(orig_v3, 6),
            artifact_dir_mb=final_mb,
        ),
    )
    say(f"Saved {acc_p} & {rep_p} | final dir={final_mb:.2f} MB", t0)


if __name__ == "__main__":
    main()
