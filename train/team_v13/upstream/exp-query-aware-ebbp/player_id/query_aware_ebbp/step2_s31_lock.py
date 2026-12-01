"""Step 2 Round 2: Unit Tests + Surgical s31 Neighborhood Refinement + Dual (Smooth & King) Lock.

STRICT ZERO-LEAKAGE: NEVER touches clean_sub_s32!
"""
from __future__ import annotations

import json
import os
import time
import numpy as np

import common_qa as CQA
import common_v11p as CV
import qa_ebbp as QA
from stage3_algos import apply_stage3


def run_unit_tests(S_sample: np.ndarray, S_qq_emb_sample: dict[str, np.ndarray], cfg: dict) -> dict:
    ref_ebbp = apply_stage3(S_sample, CQA.CFG_EBBP)
    nq = S_sample.shape[0]
    out_z1 = QA.apply_qa_ebbp(S_sample, S_qq=np.zeros((nq, nq), dtype=np.float32), cfg=cfg)
    out_z2 = QA.apply_qa_ebbp(
        S_sample,
        S_qq_emb={k: np.zeros_like(v) for k, v in S_qq_emb_sample.items()},
        cfg=cfg,
    )
    diff_z1 = float(np.max(np.abs(out_z1.astype(np.float64) - ref_ebbp.astype(np.float64))))
    diff_z2 = float(np.max(np.abs(out_z2.astype(np.float64) - ref_ebbp.astype(np.float64))))
    assert diff_z1 < 1e-12, f"S_qq=0 degeneration failed: {diff_z1}"
    assert diff_z2 < 1e-12, f"S_qq_emb=0 degeneration failed: {diff_z2}"

    o1 = QA.apply_qa_ebbp(S_sample, S_qq_emb=S_qq_emb_sample, cfg=cfg)
    o2 = QA.apply_qa_ebbp(S_sample, S_qq_emb=S_qq_emb_sample, cfg=cfg)
    det_diff = float(np.max(np.abs(o1 - o2)))
    assert det_diff == 0.0, f"Non-deterministic: {det_diff}"

    rng = np.random.default_rng(2026)
    pq = rng.permutation(S_sample.shape[0])
    pc = rng.permutation(S_sample.shape[1])
    op = QA.apply_qa_ebbp(
        S_sample[np.ix_(pq, pc)],
        S_qq_emb={k: v[np.ix_(pq, pq)] for k, v in S_qq_emb_sample.items()},
        cfg=cfg,
    )
    perm_diff = float(np.max(np.abs(op - o1[np.ix_(pq, pc)])))
    assert perm_diff < 1e-4, f"Permutation equivariance failed: {perm_diff}"

    return dict(
        degen_sqq_zero_max_diff=diff_z1,
        degen_emb_zero_max_diff=diff_z2,
        det_diff=det_diff,
        perm_equiv_max_diff=round(perm_diff, 8),
        all_passed=True,
    )


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)
    os.makedirs(CQA.OUT_DIR, exist_ok=True)

    ev = CV.ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    val_mats = CQA.load_val_score_matrices(ev)
    cache = np.load(os.path.join(CQA.OUT_DIR, "_tmp_sqq_cache.npz"))
    keys = ["jplda_llr", "jplda_wcos", "jplda_s2s", "stylov2_llr", "stylov2_wcos"]
    sqq_s31 = [{k: cache[f"s31_p{pi}_{k}"].astype(np.float32) for k in keys} for pi in range(8)]

    fn_ebbp = lambda S, ctx: apply_stage3(S, CQA.CFG_EBBP)
    ref_sm = CQA.eval_clean_split_with_fn(ev, "s31", val_mats["s31"]["smooth"], fn_ebbp)
    ref_kg = CQA.eval_clean_split_with_fn(ev, "s31", val_mats["s31"]["king"], fn_ebbp)

    # 5 focused finalists around G1 (pure Mechanism A & Combined A+B)
    finalists = [
        ("QA1_condA_e1.50_p0.10_b1.0", dict(
            gate_type="cond_emb_r2", beta_mask=1.0, gamma_att=0.0,
            emb_w_jplda=1.0, emb_w_v2=0.0,
            mask_e_thr=1.50, mask_e_temp=0.40, mask_p_cut=0.10, mask_min_cut=0.35,
            r2_gate_thr=0.045, r2_gate_scale=0.010,
        )),
        ("QA2_condA_e1.65_p0.10_b1.0", dict(
            gate_type="cond_emb_r2", beta_mask=1.0, gamma_att=0.0,
            emb_w_jplda=1.0, emb_w_v2=0.0,
            mask_e_thr=1.65, mask_e_temp=0.40, mask_p_cut=0.10, mask_min_cut=0.35,
            r2_gate_thr=0.045, r2_gate_scale=0.010,
        )),
        ("QA3_condA_e1.50_p0.08_v2_0.15", dict(
            gate_type="cond_emb_r2", beta_mask=1.0, gamma_att=0.0,
            emb_w_jplda=1.0, emb_w_v2=0.15,
            mask_e_thr=1.50, mask_e_temp=0.40, mask_p_cut=0.08, mask_min_cut=0.35,
            r2_gate_thr=0.045, r2_gate_scale=0.010,
        )),
        ("QA4_condC_A1.50_B2.0_g0.5_bp", dict(
            gate_type="cond_emb_r2", beta_mask=1.0, gamma_att=0.50, att_mode="bp_logmix",
            att_kappa=25.0, att_conf_pow=1.0, att_asym_weak=1.5,
            emb_w_jplda=1.0, emb_w_v2=0.0,
            mask_e_thr=1.50, mask_e_temp=0.40, mask_p_cut=0.10, mask_min_cut=0.35,
            att_e_thr=2.00, att_e_temp=0.40, att_p_cut=0.08, att_min_cut=0.35, att_row_cap=1.5,
            r2_gate_thr=0.045, r2_gate_scale=0.010,
        )),
        ("QA5_condC_A1.50_B2.0_g0.6_post", dict(
            gate_type="cond_emb_r2", beta_mask=1.0, gamma_att=0.60, att_mode="post_logmix",
            att_kappa=25.0, att_conf_pow=1.0, att_asym_weak=1.5,
            emb_w_jplda=1.0, emb_w_v2=0.0,
            mask_e_thr=1.50, mask_e_temp=0.40, mask_p_cut=0.10, mask_min_cut=0.35,
            att_e_thr=2.00, att_e_temp=0.40, att_p_cut=0.08, att_min_cut=0.35, att_row_cap=1.5,
            r2_gate_thr=0.045, r2_gate_scale=0.010,
        )),
    ]

    say("=== STEP 2 ROUND 2: Evaluating 5 Finalists on s31 (LOCKED_SMOOTH_ENS) ===")
    rows = []
    for name, cfg in finalists:
        fn = lambda S, ctx, _c=cfg: QA.apply_qa_ebbp(S, S_qq_emb=ctx["S_qq_dict"], cfg=_c)
        r_sm = CQA.eval_clean_split_with_fn(ev, "s31", val_mats["s31"]["smooth"], fn, S_qq_by_base_pool=sqq_s31)
        s_sm = CQA.summarize_eval(r_sm)
        p_sm = CQA.paired_vs_ref(ev, "s31", r_sm, ref_sm)
        sl83 = CQA.slice_breakdown(ev, "s31", "sing83", r_sm, ref_sm)
        rows.append(dict(name=name, cfg=cfg, smooth=s_sm, smooth_d=p_sm, smooth_sing83_slices=sl83))
        say(
            f"  {name:30s} | s83={p_sm['sing83']['d']:+.6f}(cz={p_sm['sing83']['cz']:+5.2f}) "
            f"s78={p_sm['sing78']['d']:+.6f} s100={p_sm['sing100']['d']:+.6f} "
            f"m3={p_sm['mean3_d']:+.6f} cmax={p_sm['clean_max']['d']:+.6f}(cz={p_sm['clean_max']['cz']:+5.2f}) | "
            f"83_sing={sl83['sing_true']['d']:+.5f} 83_rep={sl83['rep_true']['d']:+.5f}"
        )

    # Dual verification on v11_plus (king) for top 3 eligible on smooth
    eligible = [
        r for r in rows
        if r["smooth_d"]["sing83"]["d"] > 0
        and r["smooth_d"]["sing78"]["d"] > 0
        and r["smooth_d"]["mean3_d"] > 0
        and r["smooth_d"]["clean_max"]["d"] > 0
        and r["smooth_d"]["sing100"]["d"] >= -0.0003
    ]
    pool_rank = eligible if eligible else rows
    pool_rank.sort(key=lambda r: (r["smooth_d"]["sing83"]["d"] + 0.5 * r["smooth_d"]["mean3_d"] + 0.5 * r["smooth_d"]["clean_max"]["d"]), reverse=True)

    say("\n=== DUAL CHECK ON v11_plus (king) strictly on s31 (Top 3) ===")
    dual_rows = []
    for r in pool_rank[:3]:
        fn = lambda S, ctx, _c=r["cfg"]: QA.apply_qa_ebbp(S, S_qq_emb=ctx["S_qq_dict"], cfg=_c)
        r_kg = CQA.eval_clean_split_with_fn(ev, "s31", val_mats["s31"]["king"], fn, S_qq_by_base_pool=sqq_s31)
        s_kg = CQA.summarize_eval(r_kg)
        p_kg = CQA.paired_vs_ref(ev, "s31", r_kg, ref_kg)
        r["king"] = s_kg
        r["king_d"] = p_kg
        r["dual_all_pos"] = bool(
            r["smooth_d"]["sing83"]["d"] > 0 and r["smooth_d"]["sing78"]["d"] > 0
            and r["smooth_d"]["mean3_d"] > 0 and r["smooth_d"]["clean_max"]["d"] > 0
            and r["smooth_d"]["sing100"]["d"] >= -0.0003
            and p_kg["sing83"]["d"] > 0 and p_kg["sing78"]["d"] > 0
            and p_kg["mean3_d"] > 0 and p_kg["clean_max"]["d"] > 0
            and p_kg["sing100"]["d"] >= -0.0003
        )
        dual_rows.append(r)
        say(
            f"  {r['name']:30s} [king] | s83={p_kg['sing83']['d']:+.6f}(cz={p_kg['sing83']['cz']:+5.2f}) "
            f"s78={p_kg['sing78']['d']:+.6f} s100={p_kg['sing100']['d']:+.6f} "
            f"m3={p_kg['mean3_d']:+.6f} cmax={p_kg['clean_max']['d']:+.6f} | dual_ok={r['dual_all_pos']}"
        )

    # Lock unique winner strictly from s31 dual-checked finalists
    dual_ok = [r for r in dual_rows if r["dual_all_pos"]]
    winner_pool = dual_ok if dual_ok else dual_rows
    winner_pool.sort(
        key=lambda r: (
            0.5 * (r["smooth_d"]["sing83"]["d"] + r["king_d"]["sing83"]["d"])
            + 0.3 * (r["smooth_d"]["mean3_d"] + r["king_d"]["mean3_d"])
            + 0.2 * (r["smooth_d"]["clean_max"]["d"] + r["king_d"]["clean_max"]["d"])
        ),
        reverse=True,
    )
    locked = winner_pool[0]

    # Run full unit tests on locked config
    sl0 = ev.l1["s31"]["sing83"]
    gi0 = sl0["global_q_idx"][int(sl0["offsets"][0]) : int(sl0["offsets"][1])]
    bp0 = int(sl0["base_pool"][0])
    lqi0 = gi0 - bp0 * 500
    ut = run_unit_tests(
        val_mats["s31"]["smooth"][gi0],
        {k: v[np.ix_(lqi0, lqi0)] for k, v in sqq_s31[bp0].items()},
        locked["cfg"],
    )
    say(f"\nLOCKED_QA_EBBP = {locked['name']} (dual_all_pos={locked['dual_all_pos']})")
    say("Unit tests on LOCKED_QA_EBBP PASSED:", ut)

    out = dict(
        locked_name=locked["name"],
        locked_cfg=locked["cfg"],
        dual_all_pos_s31=locked["dual_all_pos"],
        locked_s31_smooth=locked["smooth"],
        locked_s31_smooth_d=locked["smooth_d"],
        locked_s31_king=locked["king"],
        locked_s31_king_d=locked["king_d"],
        locked_s31_smooth_sing83_slices=locked["smooth_sing83_slices"],
        unit_tests=ut,
        s31_baselines=dict(smooth_ebbp=CQA.summarize_eval(ref_sm), king_ebbp=CQA.summarize_eval(ref_kg)),
        all_round2_finalists=rows,
        elapsed_sec=round(time.time() - t0, 2),
    )
    with open(os.path.join(CQA.OUT_DIR, "s31_locked_qa_ebbp.json"), "w") as f:
        json.dump(out, f, indent=2)
    CQA.update_state("step2_locked_s31", "in_progress", {
        "step2_locked_ok": True,
        "locked_name": locked["name"],
        "dual_all_pos_s31": locked["dual_all_pos"],
    })
    say("Step 2 Lock COMPLETE in %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
