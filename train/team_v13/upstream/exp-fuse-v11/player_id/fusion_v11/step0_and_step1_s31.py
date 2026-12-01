#!/usr/bin/env python3
"""Step 0 (Exact Parity Gate) + Step 1 (5-Pillar Stage-1 Pre-Hubness CL Ablation).

Saves per-spec OOF matrices to .bot/artifacts/exp-v11-fusion/oof_cache/<name>.npy
and updates step1_s31_results.json after EVERY spec, so execution is 100% resumable
and every invocation with `--max-new 5` completes safely in ~70 seconds.

Strict anti-overfitting discipline:
  - Step 0 checks exact parity of v8_stylo, v9_stylo_g3, v10_mega, and v10_clean_fixed
    against published baselines (diff < 1e-4).
  - Step 1 fits and evaluates ALL Stage-1 candidates STRICTLY on s31 (5-fold player-disjoint
    OOF) and clean_sub_s31 (sing83, sing78, sing100, clean_max). NEVER touches s32!
"""
from __future__ import annotations

import argparse
import json
import os
import time
import numpy as np

from common_v11 import (
    DEFAULT_S2_CFG,
    DEFAULT_S3_CFG,
    PATHS,
    ValClean600Evaluator,
    build_base_v8_val,
    build_feature_matrix_val_v11,
    compute_observable_meta,
    fit_stage1_s31_oof_and_full,
    load_val_pillar_scores,
    paired_stats_honest,
    recall_at_k,
    rr,
    summarize_l1,
    update_state,
)

TS_H = [
    "conv_tf_d192_s0_pool_plda_bal",
    "ecapa_tf_d192_s1_pool_plda_bal",
    "conv_tf_inv_d192_s2_pool_plda_bal",
    "pool_plda_bal",
]
G2A_4BB = ["full5_bal_blend", "mp3_bal_blend", "inv3_bal_blend", "lda3_bal_blend"]
G2A_4MIX = ["full5_mix_cb", "mp3_mix_cb", "inv3_mix_cb", "lda3_mix_cb"]
G2A_4BB_MLP3 = G2A_4BB + ["ens_mlp3_bal_blend"]
SEQ3_PM = ["ecapa_conf_mix_cb", "colorinv_grl_mix_cb", "bigru_attn_mix_cb"]
SEQ3_4SC = ["cent", "bal_l2", "both", "pool_plda_bal"]


def run_step0_parity(ev: ValClean600Evaluator, res: dict, say) -> dict:
    say("=== [STEP 0] EXACT PARITY & UPSTREAM DATA INTEGRITY GATE ===")
    p_orig = ev.verify_exact_parity()
    for sk in ("s31", "s32"):
        say(
            f"  [orig {sk}] v6={p_orig[sk]['rr_v6']:.6f} v8={p_orig[sk]['rr_v8']:.6f} "
            f"v9={p_orig[sk]['rr_v9']:.6f} v10_mega={p_orig[sk]['rr_v10_mega']:.6f} "
            f"(max_diff_v10={p_orig[sk]['max_abs_diff_v10_saved']:.1e})"
        )

    expected_s32_clean = dict(sing83=0.76392, sing78=0.75921, sing100=0.76753, clean_max=0.73960)
    clean_parity = {}
    for sk in ("s31", "s32"):
        S_s2 = ev.build_stage2_val(sk, DEFAULT_S2_CFG)
        r_no = ev.eval_layer1_all_slices(sk, S_s2, stage3_cfg=dict(method="none"))
        r_ds = ev.eval_layer1_all_slices(sk, S_s2, stage3_cfg=DEFAULT_S3_CFG)
        clean_parity[sk] = dict(
            v10_residz_noem=summarize_l1(r_no),
            v10_clean_fixed=summarize_l1(r_ds),
        )
        say(
            f"  [clean_sub_{sk}] v10_residz_noem: s83={r_no['sing83']['rr']:.5f} s78={r_no['sing78']['rr']:.5f} "
            f"s100={r_no['sing100']['rr']:.5f} cmax={r_no['clean_max']['rr']:.5f}"
        )
        say(
            f"  [clean_sub_{sk}] v10_clean_fixed: s83={r_ds['sing83']['rr']:.5f} s78={r_ds['sing78']['rr']:.5f} "
            f"s100={r_ds['sing100']['rr']:.5f} cmax={r_ds['clean_max']['rr']:.5f}"
        )

    for sl_name, exp_v in expected_s32_clean.items():
        got = clean_parity["s32"]["v10_clean_fixed"][sl_name]
        diff = abs(got - exp_v)
        assert diff < 1e-4, f"v10_clean_fixed s32/{sl_name} parity mismatch: got={got}, exp={exp_v}, diff={diff}"

    g4_ts = np.load(os.path.join(PATHS["g4_art"], "g4_test_scores.npz"))
    g2a_ts = np.load(os.path.join(PATHS["g2a_art"], "g2a_s1_test_scores.npz"))
    seq3_ts = np.load(os.path.join(PATHS["seq3_art"], "seqnet3_test_scores.npz"))
    for pname in ("pub2", "priv2"):
        assert np.array_equal(g4_ts[f"{pname}_qids"], g2a_ts[f"{pname}_qids"])
        assert np.array_equal(g4_ts[f"{pname}_cand_ids"], g2a_ts[f"{pname}_cand_ids"])
        assert np.array_equal(g4_ts[f"{pname}_qids"], seq3_ts[f"{pname}_qids"])
        assert np.array_equal(g4_ts[f"{pname}_cand_ids"], seq3_ts[f"{pname}_cand_ids"])
    for k in ("s31_full5_bal_blend", "s31_mp3_bal_blend", "s31_inv3_bal_blend", "s31_lda3_bal_blend"):
        assert np.isfinite(res["g2a_vs"][k]).all(), f"Non-finite in g2a {k}"
    for k in ("s31_mix_cb", "s31_ecapa_conf_mix_cb", "s31_colorinv_grl_mix_cb", "s31_bigru_attn_mix_cb"):
        assert np.isfinite(res["seq3_vs"][k]).all(), f"Non-finite in seq3 {k}"

    say("  [STEP 0 EXACT PARITY & INTEGRITY GATE: 100% PASS]")
    return dict(orig=p_orig, clean=clean_parity)


def eval_stage1_candidate_on_s31(
    ev: ValClean600Evaluator,
    s31,
    no_hd31: np.ndarray,
    S31_oof: np.ndarray,
    ref_s1_vec: np.ndarray | None,
    ref_full_vec: np.ndarray | None,
) -> dict:
    rr_raw = rr(S31_oof, s31.ans)
    r20 = recall_at_k(S31_oof, s31.ans, 20)
    r30 = recall_at_k(S31_oof, s31.ans, 30)

    l1_s1 = ev.eval_layer1_all_slices("s31", S31_oof, stage3_cfg=dict(method="none"))
    l1_s1_ds = ev.eval_layer1_all_slices("s31", S31_oof, stage3_cfg=DEFAULT_S3_CFG)
    S31_s2 = ev.build_stage2_val("s31", DEFAULT_S2_CFG, S_s1_override=S31_oof)
    l1_s2 = ev.eval_layer1_all_slices("s31", S31_s2, stage3_cfg=dict(method="none"))
    l1_full = ev.eval_layer1_all_slices("s31", S31_s2, stage3_cfg=DEFAULT_S3_CFG)

    paired_s1_vs_v10 = dict(d=0.0, cse=0.0, cz=0.0)
    paired_full_vs_v10 = dict(d=0.0, cse=0.0, cz=0.0)
    if ref_s1_vec is not None:
        sl83 = ev.l1["s31"]["sing83"]
        gidx = sl83["global_q_idx"]
        ans_pl = s31.ans_player[gidx]
        bpool = np.repeat(sl83["base_pool"], np.diff(sl83["offsets"]))
        paired_s1_vs_v10 = paired_stats_honest(l1_s1["sing83"]["rr_vec"], ref_s1_vec, ans_pl, bpool)
        paired_full_vs_v10 = paired_stats_honest(l1_full["sing83"]["rr_vec"], ref_full_vec, ans_pl, bpool)

    return dict(
        s31_raw=dict(
            all=round(float(rr_raw.mean()), 6),
            nohd=round(float(rr_raw[no_hd31].mean()), 6),
            r20=round(r20, 6),
            r30=round(r30, 6),
        ),
        l1_s1=summarize_l1(l1_s1),
        l1_s1_ds=summarize_l1(l1_s1_ds),
        l1_s2=summarize_l1(l1_s2),
        l1_full=summarize_l1(l1_full),
        paired_s1_vs_v10=paired_s1_vs_v10,
        paired_full_vs_v10=paired_full_vs_v10,
        _s1_vec83=l1_s1["sing83"]["rr_vec"],
        _full_vec83=l1_full["sing83"]["rr_vec"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["ab", "c"], default="ab")
    ap.add_argument("--max-new", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    os.makedirs(PATHS["v11_art"], exist_ok=True)
    oof_dir = os.path.join(PATHS["v11_art"], "oof_cache")
    os.makedirs(oof_dir, exist_ok=True)
    out_json = os.path.join(PATHS["v11_art"], "step1_s31_results.json")
    data = json.load(open(out_json)) if os.path.exists(out_json) else dict(parity_gate=None, stage1={})

    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=say)
    res = load_val_pillar_scores()

    if data.get("parity_gate") is None:
        update_state("init", "in_progress")
        data["parity_gate"] = run_step0_parity(ev, res, say)
        with open(out_json, "w") as f:
            json.dump(data, f, indent=2)
        update_state("step0_parity_passed", "in_progress", {"parity_gate": data["parity_gate"]})

    s31 = ev.splits["s31"]
    meta31 = compute_observable_meta(ev.assets, s31)
    no_hd31 = ~meta31["q_has_hd"]
    X31_v8 = build_base_v8_val("s31", ev.splits, res)
    results = data["stage1"]

    def oof_path(name):
        return os.path.join(oof_dir, f"{name}.npy")

    ref_s1_vec = None
    ref_full_vec = None
    if os.path.exists(oof_path("A0_v10_hub")):
        S_a0 = np.load(oof_path("A0_v10_hub"))
        ref_s1_vec = ev.eval_layer1_slice("s31", "sing83", S_a0, dict(method="none"), compute_paired=False)["rr_vec"]
        S_a0_s2 = ev.build_stage2_val("s31", DEFAULT_S2_CFG, S_s1_override=S_a0)
        ref_full_vec = ev.eval_layer1_slice("s31", "sing83", S_a0_s2, DEFAULT_S3_CFG, compute_paired=False)["rr_vec"]

    ran_new = 0

    def run_spec(name, g4_k, ts_k, g2a_k, seq3_k, lam):
        nonlocal ref_s1_vec, ref_full_vec, ran_new
        if name in results and os.path.exists(oof_path(name)):
            return False
        if ran_new >= args.max_new:
            return None
        X31, col_names = build_feature_matrix_val_v11("s31", X31_v8, res, g4_k, ts_k, g2a_k, seq3_k)
        fit = fit_stage1_s31_oof_and_full(X31, s31, lam=lam, max_iter=50)
        ev_d = eval_stage1_candidate_on_s31(ev, s31, no_hd31, fit["S31_oof"], ref_s1_vec, ref_full_vec)
        if name == "A0_v10_hub":
            ref_s1_vec = ev_d["_s1_vec83"]
            ref_full_vec = ev_d["_full_vec83"]
        rec = dict(
            name=name,
            g4_keys=g4_k,
            ts_keys=ts_k,
            g2a_keys=g2a_k,
            seq3_keys=seq3_k,
            lam=lam,
            dim=int(X31.shape[-1]),
            col_names=col_names,
            w_all=[round(float(x), 6) for x in fit["w_all"]],
            scale_all=round(float(fit["scale_all"]), 6),
            hub_all=fit["hub_all"],
            s31_raw=ev_d["s31_raw"],
            l1_s1=ev_d["l1_s1"],
            l1_s1_ds=ev_d["l1_s1_ds"],
            l1_s2=ev_d["l1_s2"],
            l1_full=ev_d["l1_full"],
            paired_s1_vs_v10=ev_d["paired_s1_vs_v10"],
            paired_full_vs_v10=ev_d["paired_full_vs_v10"],
        )
        results[name] = rec
        np.save(oof_path(name), fit["S31_oof"].astype(np.float32))
        with open(out_json, "w") as f:
            json.dump(data, f, indent=2)
        ran_new += 1
        d_s1 = rec["paired_s1_vs_v10"]["d"]
        cz_s1 = rec["paired_s1_vs_v10"]["cz"]
        d_fu = rec["paired_full_vs_v10"]["d"]
        cz_fu = rec["paired_full_vs_v10"]["cz"]
        say(
            f"  {name:26s} D={X31.shape[-1]:2d} | raw={rec['s31_raw']['all']:.5f} R20={rec['s31_raw']['r20']:.4f} R30={rec['s31_raw']['r30']:.4f} | "
            f"L1_s1 m3={rec['l1_s1']['mean3']:.5f} s83={rec['l1_s1']['sing83']:.5f} ({d_s1:+.5f}, cz={cz_s1:+.2f}) | "
            f"L1_full m3={rec['l1_full']['mean3']:.5f} s83={rec['l1_full']['sing83']:.5f} ({d_fu:+.5f}, cz={cz_fu:+.2f})"
        )
        return True

    specs_ab = [
        ("A0_v10_hub", ["mix_cb"], [], [], [], 0.01),
        ("A1_v10_ts1", ["mix_cb"], ["pool_plda_bal"], [], [], 0.01),
        ("A2_v10_H", ["mix_cb"], TS_H, [], [], 0.01),
        ("B0_v8_g2a_4bb_l01", [], [], G2A_4BB, [], 0.01),
        ("B0b_v8_g4_g2a_4bb_l01", ["mix_cb"], [], G2A_4BB, [], 0.01),
        ("B0c_v8_ts1_g2a_4bb_l01", [], ["pool_plda_bal"], G2A_4BB, [], 0.01),
        ("B1_ts1_g2a_all4_1c_l01", ["mix_cb"], ["pool_plda_bal"], ["ens_all4_bal_blend"], [], 0.01),
        ("B2_ts1_g2a_4bb_l01", ["mix_cb"], ["pool_plda_bal"], G2A_4BB, [], 0.01),
        ("B3_ts1_g2a_4bb_l03", ["mix_cb"], ["pool_plda_bal"], G2A_4BB, [], 0.03),
        ("B4_ts1_g2a_4bb_l05", ["mix_cb"], ["pool_plda_bal"], G2A_4BB, [], 0.05),
        ("B5_ts1_g2a_4mix_l01", ["mix_cb"], ["pool_plda_bal"], G2A_4MIX, [], 0.01),
        ("B6_ts1_g2a_4mix_l03", ["mix_cb"], ["pool_plda_bal"], G2A_4MIX, [], 0.03),
        ("B7_ts1_g2a_4bb_mlp3_l01", ["mix_cb"], ["pool_plda_bal"], G2A_4BB_MLP3, [], 0.01),
        ("B8_ts1_g2a_4bb_mlp3_l03", ["mix_cb"], ["pool_plda_bal"], G2A_4BB_MLP3, [], 0.03),
        ("B9_H_g2a_4bb_l01", ["mix_cb"], TS_H, G2A_4BB, [], 0.01),
        ("B10_H_g2a_4bb_l03", ["mix_cb"], TS_H, G2A_4BB, [], 0.03),
        ("B11_g43f_ts1_g2a_4bb_l03", ["plda", "mlp3_pool", "mlp3_cbcent"], ["pool_plda_bal"], G2A_4BB, [], 0.03),
    ]

    if args.phase == "ab":
        say(f"\n=== [STEP 1 - PHASE AB (max_new={args.max_new})] ===")
        remaining = 0
        for sp in specs_ab:
            st = run_spec(*sp)
            if st is None:
                remaining += 1
        if os.path.exists(oof_path("A0_v10_hub")) and os.path.exists(oof_path("A2_v10_H")) and "A3_v10_blend50" not in results:
            S_b50 = (0.5 * np.load(oof_path("A0_v10_hub")) + 0.5 * np.load(oof_path("A2_v10_H"))).astype(np.float32)
            ev_b50 = eval_stage1_candidate_on_s31(ev, s31, no_hd31, S_b50, ref_s1_vec, ref_full_vec)
            results["A3_v10_blend50"] = dict(
                name="A3_v10_blend50",
                blend_of=["A0_v10_hub", "A2_v10_H"],
                s31_raw=ev_b50["s31_raw"],
                l1_s1=ev_b50["l1_s1"],
                l1_s1_ds=ev_b50["l1_s1_ds"],
                l1_s2=ev_b50["l1_s2"],
                l1_full=ev_b50["l1_full"],
                paired_s1_vs_v10=ev_b50["paired_s1_vs_v10"],
                paired_full_vs_v10=ev_b50["paired_full_vs_v10"],
            )
            np.save(oof_path("A3_v10_blend50"), S_b50)
            with open(out_json, "w") as f:
                json.dump(data, f, indent=2)
        say(f"Phase AB batch finished: ran_new={ran_new}, remaining={remaining}")
        if remaining == 0:
            b_keys = [k for k in results if k.startswith("B")]
            data["best_b_s1"] = max(b_keys, key=lambda k: results[k]["l1_s1"]["mean3"])
            data["best_b_full"] = max(b_keys, key=lambda k: results[k]["l1_full"]["mean3"])
            with open(out_json, "w") as f:
                json.dump(data, f, indent=2)
            say(
                f"  [ALL AB DONE] best_b_s1={data['best_b_s1']} ({results[data['best_b_s1']]['l1_s1']['mean3']:.5f}) | "
                f"best_b_full={data['best_b_full']} ({results[data['best_b_full']]['l1_full']['mean3']:.5f})"
            )
            update_state("step1_ab_done", "in_progress", {"best_b_s1": data["best_b_s1"], "best_b_full": data["best_b_full"]})

    elif args.phase == "c":
        b_keys = [k for k in results if k.startswith("B")]
        best_b_s1 = data.get("best_b_s1") or max(b_keys, key=lambda k: results[k]["l1_s1"]["mean3"])
        best_b_full = data.get("best_b_full") or max(b_keys, key=lambda k: results[k]["l1_full"]["mean3"])
        base_b = results[best_b_s1]
        say(f"\n=== [STEP 1 - PHASE C: SEQNET3 ON TOP OF {best_b_s1} (lam={base_b['lam']}) & {best_b_full}] ===")
        specs_c = [
            ("C1_seq3_ens_mix_l01", base_b["g4_keys"], base_b["ts_keys"], base_b["g2a_keys"], ["mix_cb"], 0.01),
            ("C2_seq3_pm_mix_l01", base_b["g4_keys"], base_b["ts_keys"], base_b["g2a_keys"], SEQ3_PM, 0.01),
            ("C3_seq3_4sc_l01", base_b["g4_keys"], base_b["ts_keys"], base_b["g2a_keys"], SEQ3_4SC, 0.01),
            ("C4_seq3_clcomp_l01", base_b["g4_keys"], base_b["ts_keys"], base_b["g2a_keys"], ["cl_comp"], 0.01),
        ]
        if abs(base_b["lam"] - 0.01) > 1e-9:
            lstr = f"l{int(round(base_b['lam']*100)):02d}"
            specs_c += [
                (f"C5_seq3_ens_mix_{lstr}", base_b["g4_keys"], base_b["ts_keys"], base_b["g2a_keys"], ["mix_cb"], base_b["lam"]),
                (f"C6_seq3_pm_mix_{lstr}", base_b["g4_keys"], base_b["ts_keys"], base_b["g2a_keys"], SEQ3_PM, base_b["lam"]),
                (f"C7_seq3_4sc_{lstr}", base_b["g4_keys"], base_b["ts_keys"], base_b["g2a_keys"], SEQ3_4SC, base_b["lam"]),
            ]
        if best_b_full != best_b_s1:
            bf = results[best_b_full]
            specs_c += [
                ("C8_bf_seq3_ens_mix", bf["g4_keys"], bf["ts_keys"], bf["g2a_keys"], ["mix_cb"], bf["lam"]),
                ("C9_bf_seq3_pm_mix", bf["g4_keys"], bf["ts_keys"], bf["g2a_keys"], SEQ3_PM, bf["lam"]),
            ]

        sl83 = ev.l1["s31"]["sing83"]
        gidx83 = sl83["global_q_idx"]
        ans_pl83 = s31.ans_player[gidx83]
        bpool83 = np.repeat(sl83["base_pool"], np.diff(sl83["offsets"]))

        S_bb = np.load(oof_path(best_b_s1))
        base_b_s1_vec = ev.eval_layer1_slice("s31", "sing83", S_bb, dict(method="none"), compute_paired=False)["rr_vec"]
        S_bb_s2 = ev.build_stage2_val("s31", DEFAULT_S2_CFG, S_s1_override=S_bb)
        base_b_full_vec = ev.eval_layer1_slice("s31", "sing83", S_bb_s2, DEFAULT_S3_CFG, compute_paired=False)["rr_vec"]

        remaining = 0
        for sp in specs_c:
            st = run_spec(*sp)
            if st is None:
                remaining += 1
                continue
            nm = sp[0]
            if "paired_s1_vs_bestB" not in results[nm]:
                S_c = np.load(oof_path(nm))
                c_s1_vec = ev.eval_layer1_slice("s31", "sing83", S_c, dict(method="none"), compute_paired=False)["rr_vec"]
                S_c_s2 = ev.build_stage2_val("s31", DEFAULT_S2_CFG, S_s1_override=S_c)
                c_full_vec = ev.eval_layer1_slice("s31", "sing83", S_c_s2, DEFAULT_S3_CFG, compute_paired=False)["rr_vec"]
                p_s1 = paired_stats_honest(c_s1_vec, base_b_s1_vec, ans_pl83, bpool83)
                p_fu = paired_stats_honest(c_full_vec, base_b_full_vec, ans_pl83, bpool83)
                results[nm]["paired_s1_vs_bestB"] = p_s1
                results[nm]["paired_full_vs_bestB"] = p_fu
                with open(out_json, "w") as f:
                    json.dump(data, f, indent=2)
                say(
                    f"     -> vs {best_b_s1}: L1_s1 s83 {p_s1['d']:+.5f}±{p_s1['cse']:.5f} (cz={p_s1['cz']:+.2f}) | "
                    f"L1_full s83 {p_fu['d']:+.5f}±{p_fu['cse']:.5f} (cz={p_fu['cz']:+.2f})"
                )

        say(f"Phase C batch finished: ran_new={ran_new}, remaining={remaining}")
        if remaining == 0:
            say("\n=== [STEP 1 FULL LEADERBOARD ON clean_sub_s31 (STRICT OOF)] ===")
            ranked_s1 = sorted(results.values(), key=lambda r: r["l1_s1"]["mean3"], reverse=True)
            ranked_full = sorted(results.values(), key=lambda r: r["l1_full"]["mean3"], reverse=True)
            say("-- Top 10 by Pure Stage-1 L1 mean3 --")
            for r in ranked_s1[:10]:
                say(
                    f"  {r['name']:26s} | L1_s1 m3={r['l1_s1']['mean3']:.5f} (s83={r['l1_s1']['sing83']:.5f}, s100={r['l1_s1']['sing100']:.5f}, cmax={r['l1_s1']['clean_max']:.5f}) | "
                    f"L1_full m3={r['l1_full']['mean3']:.5f} | R20={r['s31_raw']['r20']:.4f} R30={r['s31_raw']['r30']:.4f}"
                )
            say("-- Top 10 by Stage-1 + Default S2 + Default S3 L1 mean3 --")
            for r in ranked_full[:10]:
                say(
                    f"  {r['name']:26s} | L1_full m3={r['l1_full']['mean3']:.5f} (s83={r['l1_full']['sing83']:.5f}, s100={r['l1_full']['sing100']:.5f}, cmax={r['l1_full']['clean_max']:.5f}) | "
                    f"L1_s1 m3={r['l1_s1']['mean3']:.5f} | R20={r['s31_raw']['r20']:.4f}"
                )
            update_state(
                "step1_stage1_s31_done",
                "in_progress",
                {
                    "best_b_s1": best_b_s1,
                    "best_b_full": best_b_full,
                    "top_stage1_by_l1_s1": ranked_s1[0]["name"],
                    "top_stage1_by_l1_full": ranked_full[0]["name"],
                },
            )


if __name__ == "__main__":
    main()
