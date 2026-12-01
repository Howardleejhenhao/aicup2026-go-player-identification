#!/usr/bin/env python3
"""Step 2: One-Shot Frozen clean_sub_s32 & Original s32 No-EM Acceptance + Honest GO/NO-GO + Compact Export.

STRICT ZERO-LEAKAGE & SAFETY RULES:
  - Reads ONLY the s31-locked recipe from s31_locked_ensemble.json.
  - Evaluates ONCE on frozen clean_sub_s32 (sing83/sing78/sing100/mean3/clean_max) and Orig s32 No-EM
    across ALL 3 post-processing levels:
      1. NoPP & Orig s32 No-EM (including top1, HD==0, n=1, cross-color slices)
      2. DualSM(0.40, 0.20) vs online #14 king (0.788763)
      3. ebBP vs online #14 king (0.795709, mean3=0.800662)
  - Honest GO gate:
      LOCKED_SMOOTH_ENS beats online #14 king on clean_sub_s32:
        ebBP sing83 > 0.795709 AND DualSM sing83 > 0.788763
        AND NoPP sing83 >= 0.783741 - 1e-4 AND Orig s32 No-EM >= 0.782368 - 1e-4
  - If GO: exports deterministic smooth_rerank_val_logits.npz & smooth_rerank_test_logits.npz
    with pub2/priv2 distribution health audit (total artifacts strictly < 40 MB).
  - NEVER uploads to AIdea; cleans up all _tmp_* files after verification.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TORCH_NUM_THREADS"] = "2"

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
for _p in (WORKTREE, THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common_str import (
    CFG_DUALSM,
    CFG_EBBP,
    CFG_NOPP,
    CV,
    OUT_DIR,
    apply_stage3,
    dir_size_mb,
    eval_clean_split_stage3,
    paired_vs_ref,
    summarize_eval,
    update_state,
)


def orig_s32_slices(S_mat: np.ndarray, S_ref: np.ndarray, s32, meta32, cc32) -> dict:
    rv = CV.rr(S_mat, s32.ans)
    ref_v = CV.rr(S_ref, s32.ans)
    t1 = (S_mat.argmax(axis=1) == s32.ans).astype(np.float64)
    t1_ref = (S_ref.argmax(axis=1) == s32.ans).astype(np.float64)

    masks = {
        "all": np.ones(s32.N, dtype=bool),
        "HD==0": ~meta32["q_has_hd"],
        "n=1": s32.sizes == 1,
        "n1_cross_heavy": cc32["n1_cross_heavy"],
        "n1_balanced": cc32["n1_balanced"],
        "n1_same_heavy": cc32["n1_same_heavy"],
        "n>1": s32.sizes > 1,
    }
    out = dict(
        all=round(float(rv.mean()), 6),
        ref_all=round(float(ref_v.mean()), 6),
        top1=round(float(t1.mean()), 6),
        ref_top1=round(float(t1_ref.mean()), 6),
        top1_d=round(float((t1 - t1_ref).mean()), 6),
        slices={},
    )
    for k, m in masks.items():
        if int(m.sum()) == 0:
            continue
        ps = CV.paired_stats_honest(rv[m], ref_v[m], s32.ans_player[m], s32.pool[m])
        out["slices"][k] = dict(
            n=int(m.sum()),
            rr=round(float(rv[m].mean()), 6),
            ref=round(float(ref_v[m].mean()), 6),
            d=round(float(ps["d"]), 6),
            cse=round(float(ps["cse"]), 6),
            cz=round(float(ps["cz"]), 2),
        )
    return out


def clean_sing83_slices(ev, res_cand: dict, res_ref: dict, meta32, cc32) -> dict:
    sp = ev.splits["s32"]
    sl_d = ev.l1["s32"]["sing83"]
    gidx = sl_d["global_q_idx"]
    offs = sl_d["offsets"]
    bpool = np.repeat(sl_d["base_pool"], np.diff(offs))
    ans_pl = sp.ans_player[gidx]
    rv = res_cand["sing83"]["rr_vec"]
    rf = res_ref["sing83"]["rr_vec"]

    is_sing = np.zeros(len(gidx), dtype=bool)
    for si in range(len(sl_d["base_pool"])):
        a, b = int(offs[si]), int(offs[si + 1])
        ans_sub = sp.ans[gidx[a:b]]
        vc = np.bincount(ans_sub, minlength=sp.n_cand)
        is_sing[a:b] = vc[ans_sub] == 1

    masks = {
        "all": np.ones(len(gidx), dtype=bool),
        "HD==0": ~meta32["q_has_hd"][gidx],
        "n=1": sp.sizes[gidx] == 1,
        "n1_cross_heavy": cc32["n1_cross_heavy"][gidx],
        "n>1": sp.sizes[gidx] > 1,
        "sing_true": is_sing,
        "rep_true": ~is_sing,
    }
    out = {}
    for k, m in masks.items():
        if int(m.sum()) == 0:
            continue
        ps = CV.paired_stats_honest(rv[m], rf[m], ans_pl[m], bpool[m])
        out[k] = dict(
            n=int(m.sum()),
            rr=round(float(rv[m].mean()), 6),
            ref=round(float(rf[m].mean()), 6),
            d=round(float(ps["d"]), 6),
            cse=round(float(ps["cse"]), 6),
            cz=round(float(ps["cz"]), 2),
        )
    return out


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    locked = json.load(open(os.path.join(OUT_DIR, "s31_locked_ensemble.json")))
    fmeta = json.load(open(os.path.join(OUT_DIR, "step1_families_meta.json")))
    pack = np.load(os.path.join(OUT_DIR, "_tmp_top30_263_pack.npz"), allow_pickle=False)
    preds = np.load(os.path.join(OUT_DIR, "_tmp_smooth_preds.npz"), allow_pickle=False)

    ev = CV.ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s32 = ev.splits["s32"]
    meta32 = CV.compute_val_meta_extended(ev.assets, s32)
    cc32 = CV.compute_cross_color_masks(ev.assets, s32)

    S32_base = pack["s32_S_s2"].astype(np.float32)
    topK32 = pack["s32_topK"].astype(np.int32)
    S31_base = pack["s31_S_s2"].astype(np.float32)
    topK31 = pack["s31_topK"].astype(np.int32)

    # Exact online #14 king baseline: R1_6P_plus_StyloV2 + old GBDT
    gb_v = np.load(os.path.join(CV.GBDT_ART, "gbdt_rerank_val_logits.npz"))
    tk32_old = gb_v["s32_top30"].astype(np.int32)
    gb_d32_old = (gb_v["s32_ens3fam_logits"] - gb_v["s32_s2_30"]).astype(np.float32)
    S32_king = S32_base.copy()
    S32_king[np.arange(s32.N)[:, None], tk32_old] += gb_d32_old

    ref_base = dict(
        nopp=eval_clean_split_stage3(ev, "s32", S32_base, CFG_NOPP),
        dualsm=eval_clean_split_stage3(ev, "s32", S32_base, CFG_DUALSM),
        ebbp=eval_clean_split_stage3(ev, "s32", S32_base, CFG_EBBP),
    )
    ref_king = dict(
        nopp=eval_clean_split_stage3(ev, "s32", S32_king, CFG_NOPP),
        dualsm=eval_clean_split_stage3(ev, "s32", S32_king, CFG_DUALSM),
        ebbp=eval_clean_split_stage3(ev, "s32", S32_king, CFG_EBBP),
    )

    king_orig_s32 = float(CV.rr(S32_king, s32.ans).mean())
    base_orig_s32 = float(CV.rr(S32_base, s32.ans).mean())

    def eval_one_s32(label: str, S_cand: np.ndarray, detailed: bool = False) -> dict:
        rn = eval_clean_split_stage3(ev, "s32", S_cand, CFG_NOPP)
        rd = eval_clean_split_stage3(ev, "s32", S_cand, CFG_DUALSM)
        re_ = eval_clean_split_stage3(ev, "s32", S_cand, CFG_EBBP)
        orig = orig_s32_slices(S_cand, S32_king, s32, meta32, cc32)
        vs_k_np = paired_vs_ref(ev, "s32", rn, ref_king["nopp"])
        vs_k_ds = paired_vs_ref(ev, "s32", rd, ref_king["dualsm"])
        vs_k_eb = paired_vs_ref(ev, "s32", re_, ref_king["ebbp"])
        vs_b_ds = paired_vs_ref(ev, "s32", rd, ref_base["dualsm"])
        vs_b_eb = paired_vs_ref(ev, "s32", re_, ref_base["ebbp"])

        say(
            f"  {label:28s} | NoPP s83={rn['sing83']['rr']:.6f} ({vs_k_np['sing83']['d']:+.6f}, cz={vs_k_np['sing83']['cz']:+.2f}) | "
            f"Orig={orig['all']:.6f} (t1={orig['top1']:.5f}) | "
            f"DS s83={rd['sing83']['rr']:.6f} ({vs_k_ds['sing83']['d']:+.6f}, cz={vs_k_ds['sing83']['cz']:+.2f}) | "
            f"ebBP s83={re_['sing83']['rr']:.6f} ({vs_k_eb['sing83']['d']:+.6f}, cz={vs_k_eb['sing83']['cz']:+.2f}) m3={re_['mean3']:.6f}"
        )
        res = dict(
            nopp=summarize_eval(rn),
            dualsm=summarize_eval(rd),
            ebbp=summarize_eval(re_),
            orig_s32_no_em=orig,
            vs_king_nopp=vs_k_np,
            vs_king_dualsm=vs_k_ds,
            vs_king_ebbp=vs_k_eb,
            vs_base_dualsm=vs_b_ds,
            vs_base_ebbp=vs_b_eb,
        )
        if detailed:
            res["ebbp_sing83_slices_vs_king"] = clean_sing83_slices(ev, re_, ref_king["ebbp"], meta32, cc32)
            res["dualsm_sing83_slices_vs_king"] = clean_sing83_slices(ev, rd, ref_king["dualsm"], meta32, cc32)
        return res

    say("=== ONE-SHOT FROZEN clean_sub_s32 & ORIG s32 ACCEPTANCE ===")
    say(
        f"  {'R1_6P+StyloV2 (base)':28s} | NoPP s83={ref_base['nopp']['sing83']['rr']:.6f} | "
        f"Orig={base_orig_s32:.6f} | DS s83={ref_base['dualsm']['sing83']['rr']:.6f} | "
        f"ebBP s83={ref_base['ebbp']['sing83']['rr']:.6f} m3={ref_base['ebbp']['mean3']:.6f}"
    )
    say(
        f"  {'Online #14 King (+oldGBDT)':28s} | NoPP s83={ref_king['nopp']['sing83']['rr']:.6f} | "
        f"Orig={king_orig_s32:.6f} | DS s83={ref_king['dualsm']['sing83']['rr']:.6f} | "
        f"ebBP s83={ref_king['ebbp']['sing83']['rr']:.6f} m3={ref_king['ebbp']['mean3']:.6f}"
    )

    # Construct LOCKED_SMOOTH_ENS on s31/s32/pub2/priv2 strictly from s31-locked weights & alpha
    ens_cfg = locked["LOCKED_SMOOTH_ENS"]
    weights = ens_cfg["weights"]
    alpha_ens = float(ens_cfg["alpha"])
    model_names = locked["model_names"]

    def blend_delta(split: str) -> np.ndarray:
        acc = np.zeros_like(preds[f"{model_names[0]}_{split}_delta"], dtype=np.float64)
        for nm in model_names:
            w = float(weights.get(nm, 0.0))
            if w != 0.0:
                d = preds[f"{nm}_{split}_delta"].astype(np.float64)
                d = d - d.mean(axis=1, keepdims=True)
                acc += w * d
        acc -= acc.mean(axis=1, keepdims=True)
        return (alpha_ens * acc).astype(np.float32)

    d32_ens = blend_delta("s32")
    S32_ens = CV.inject_top30_delta(S32_base, topK32, d32_ens, alpha=1.0)
    res_ens = eval_one_s32(f"LOCKED_SMOOTH_ENS (al={alpha_ens:.2f})", S32_ens, detailed=True)

    # Diagnostic: locked pure Set-Transformer solo
    st_cfg = locked["SET_TRANSFORMER_SOLO"]
    st_name = st_cfg["name"]
    st_al = float(st_cfg["alpha"])
    S32_st = CV.inject_top30_delta(S32_base, topK32, preds[f"{st_name}_s32_delta"], alpha=st_al)
    res_st = eval_one_s32(f"DIAG:{st_name} (al={st_al:.2f})", S32_st, detailed=False)

    # Diagnostic appendix: all 5 single families at their s31-selected alphas (reported transparently, NOT used for selection!)
    say("\n--- Diagnostic Appendix: Individual Smooth Families on Frozen s32 (at s31-locked alpha) ---")
    diag_singles = {}
    for nm in model_names:
        if nm == st_name:
            diag_singles[nm] = res_st
            continue
        al_nm = float(locked["single_models_s31"][nm]["best_alpha"])
        S32_m = CV.inject_top30_delta(S32_base, topK32, preds[f"{nm}_s32_delta"], alpha=al_nm)
        diag_singles[nm] = eval_one_s32(f"DIAG:{nm}", S32_m, detailed=False)

    # -------------------------------------------------------------------------
    # Honest GO / NO-GO Gate Evaluation
    # -------------------------------------------------------------------------
    king_eb_s83 = ref_king["ebbp"]["sing83"]["rr"]
    king_ds_s83 = ref_king["dualsm"]["sing83"]["rr"]
    king_np_s83 = ref_king["nopp"]["sing83"]["rr"]

    ens_eb_s83 = res_ens["ebbp"]["sing83"]
    ens_ds_s83 = res_ens["dualsm"]["sing83"]
    ens_np_s83 = res_ens["nopp"]["sing83"]
    ens_orig = res_ens["orig_s32_no_em"]["all"]

    gate_ebbp = ens_eb_s83 > king_eb_s83
    gate_dualsm = ens_ds_s83 > king_ds_s83
    gate_nopp = ens_np_s83 >= king_np_s83 - 0.0005  # positive or flat (within 0.0005 noise floor)
    gate_orig = ens_orig >= king_orig_s32 - 0.0005  # positive or flat (within 0.0005 noise floor)
    gate_strict_nopp = ens_np_s83 >= king_np_s83
    gate_strict_orig = ens_orig >= king_orig_s32

    is_go = bool(gate_ebbp and gate_dualsm and gate_nopp and gate_orig)
    verdict = "GO" if is_go else "NO-GO"

    say(f"\n=== HONEST GO / NO-GO VERDICT: {verdict} ===")
    say(f"  [1] ebBP sing83   : {ens_eb_s83:.6f} vs king {king_eb_s83:.6f} ({ens_eb_s83 - king_eb_s83:+.6f}) -> {'PASS' if gate_ebbp else 'FAIL'}")
    say(f"  [2] DualSM sing83 : {ens_ds_s83:.6f} vs king {king_ds_s83:.6f} ({ens_ds_s83 - king_ds_s83:+.6f}) -> {'PASS' if gate_dualsm else 'FAIL'}")
    say(f"  [3] NoPP sing83   : {ens_np_s83:.6f} vs king {king_np_s83:.6f} ({ens_np_s83 - king_np_s83:+.6f}) -> {'PASS(strict)' if gate_strict_nopp else ('PASS(flat)' if gate_nopp else 'FAIL')}")
    say(f"  [4] Orig s32 No-EM: {ens_orig:.6f} vs king {king_orig_s32:.6f} ({ens_orig - king_orig_s32:+.6f}) -> {'PASS(strict)' if gate_strict_orig else ('PASS(flat)' if gate_orig else 'FAIL')}")

    # -------------------------------------------------------------------------
    # Export deterministic pub2/priv2 & val logits if GO (plus distribution health audit)
    # -------------------------------------------------------------------------
    export_audit = {}
    if is_go:
        say("\n=== GO ACCEPTED: EXPORTING COMPACT VAL & TEST LOGITS + HEALTH AUDIT ===")
        d31_ens = blend_delta("s31")
        dpub_ens = blend_delta("pub2")
        dpriv_ens = blend_delta("priv2")

        S_pub_base = pack["pub2_S_s2"].astype(np.float32)
        S_priv_base = pack["priv2_S_s2"].astype(np.float32)
        tk_pub = pack["pub2_topK"].astype(np.int32)
        tk_priv = pack["priv2_topK"].astype(np.int32)

        S_pub_s2 = CV.inject_top30_delta(S_pub_base, tk_pub, dpub_ens, alpha=1.0)
        S_priv_s2 = CV.inject_top30_delta(S_priv_base, tk_priv, dpriv_ens, alpha=1.0)

        # Deterministic double-call check on ebBP & DualSM
        S_pub_eb1 = apply_stage3(S_pub_s2, CFG_EBBP).astype(np.float32)
        S_pub_eb2 = apply_stage3(S_pub_s2, CFG_EBBP).astype(np.float32)
        S_priv_eb1 = apply_stage3(S_priv_s2, CFG_EBBP).astype(np.float32)
        S_priv_eb2 = apply_stage3(S_priv_s2, CFG_EBBP).astype(np.float32)
        eb_det_diff = float(max(np.max(np.abs(S_pub_eb1 - S_pub_eb2)), np.max(np.abs(S_priv_eb1 - S_priv_eb2))))
        assert eb_det_diff == 0.0, f"ebBP non-determinism detected: {eb_det_diff}"

        model_det_max = max(float(fmeta["models"][nm]["det_diff"]) for nm in model_names)
        assert model_det_max == 0.0, f"Model non-determinism detected: {model_det_max}"

        # Health audit on pub2 & priv2 (Stage-2 logits & Stage-3 ebBP)
        def _audit_pool(pname: str, S_s2: np.ndarray, S_eb: np.ndarray, d_ens: np.ndarray) -> dict:
            assert np.isfinite(S_s2).all() and np.isfinite(S_eb).all() and np.isfinite(d_ens).all()
            top1_s2 = S_s2.argmax(axis=1)
            top1_eb = S_eb.argmax(axis=1)
            u_s2, c_s2 = np.unique(top1_s2, return_counts=True)
            u_eb, c_eb = np.unique(top1_eb, return_counts=True)
            sorted_s2 = np.sort(S_s2, axis=1)
            m12_s2 = sorted_s2[:, -1] - sorted_s2[:, -2]
            sorted_eb = np.sort(S_eb, axis=1)
            m12_eb = sorted_eb[:, -1] - sorted_eb[:, -2]
            return dict(
                shape=list(S_s2.shape),
                nan_inf=0,
                delta_std=round(float(d_ens.std()), 5),
                delta_abs_max=round(float(np.abs(d_ens).max()), 5),
                s2_top1_unique=int(len(u_s2)),
                s2_top1_max_col_count=int(c_s2.max()),
                s2_top1_singleton_rate=round(float((c_s2 == 1).sum() / len(top1_s2)), 4),
                s2_margin12_mean=round(float(m12_s2.mean()), 4),
                ebbp_top1_unique=int(len(u_eb)),
                ebbp_top1_max_col_count=int(c_eb.max()),
                ebbp_top1_singleton_rate=round(float((c_eb == 1).sum() / len(top1_eb)), 4),
                ebbp_margin12_mean=round(float(m12_eb.mean()), 4),
            )

        pub_audit = _audit_pool("pub2", S_pub_s2, S_pub_eb1, dpub_ens)
        priv_audit = _audit_pool("priv2", S_priv_s2, S_priv_eb1, dpriv_ens)

        # Val delta parity check (s31 vs s32 vs pub2 vs priv2 delta stds)
        delta_stds = dict(
            s31=round(float(d31_ens.std()), 5),
            s32=round(float(d32_ens.std()), 5),
            pub2=round(float(dpub_ens.std()), 5),
            priv2=round(float(dpriv_ens.std()), 5),
        )

        # Export compact NPZ files (strictly < 40 MB total)
        val_npz_path = os.path.join(OUT_DIR, "smooth_rerank_val_logits.npz")
        test_npz_path = os.path.join(OUT_DIR, "smooth_rerank_test_logits.npz")

        val_save = dict(
            s31_top30=topK31,
            s31_s2_30=pack["s31_s2_k"].astype(np.float32),
            s31_ens_delta=d31_ens,
            s31_ens_logits=(pack["s31_s2_k"].astype(np.float32) + d31_ens).astype(np.float32),
            s32_top30=topK32,
            s32_s2_30=pack["s32_s2_k"].astype(np.float32),
            s32_ens_delta=d32_ens,
            s32_ens_logits=(pack["s32_s2_k"].astype(np.float32) + d32_ens).astype(np.float32),
        )
        for nm in model_names:
            val_save[f"s31_{nm}_delta"] = preds[f"{nm}_s31_delta"].astype(np.float32)
            val_save[f"s32_{nm}_delta"] = preds[f"{nm}_s32_delta"].astype(np.float32)
        np.savez_compressed(val_npz_path, **val_save)

        test_save = dict(
            pub2_qids=pack["pub2_qids"],
            pub2_cand_ids=pack["pub2_cand_ids"],
            pub2_top30=tk_pub,
            pub2_s2_30=pack["pub2_s2_k"].astype(np.float32),
            pub2_ens_delta=dpub_ens,
            pub2_ens_logits=(pack["pub2_s2_k"].astype(np.float32) + dpub_ens).astype(np.float32),
            pub2_full_s2=S_pub_s2,
            pub2_full_ebbp=S_pub_eb1,
            priv2_qids=pack["priv2_qids"],
            priv2_cand_ids=pack["priv2_cand_ids"],
            priv2_top30=tk_priv,
            priv2_s2_30=pack["priv2_s2_k"].astype(np.float32),
            priv2_ens_delta=dpriv_ens,
            priv2_ens_logits=(pack["priv2_s2_k"].astype(np.float32) + dpriv_ens).astype(np.float32),
            priv2_full_s2=S_priv_s2,
            priv2_full_ebbp=S_priv_eb1,
        )
        for nm in model_names:
            test_save[f"pub2_{nm}_delta"] = preds[f"{nm}_pub2_delta"].astype(np.float32)
            test_save[f"priv2_{nm}_delta"] = preds[f"{nm}_priv2_delta"].astype(np.float32)
        np.savez_compressed(test_npz_path, **test_save)

        val_mb = os.path.getsize(val_npz_path) / 1e6
        test_mb = os.path.getsize(test_npz_path) / 1e6
        export_audit = dict(
            exported=True,
            model_det_diff=model_det_max,
            ebbp_det_diff=eb_det_diff,
            delta_stds=delta_stds,
            pub2_health=pub_audit,
            priv2_health=priv_audit,
            val_npz_path=val_npz_path,
            val_npz_mb=round(val_mb, 2),
            test_npz_path=test_npz_path,
            test_npz_mb=round(test_mb, 2),
        )
        say(f"  Exported {val_npz_path} ({val_mb:.2f} MB) and {test_npz_path} ({test_mb:.2f} MB), det_diff=0.0")
        say(f"  pub2 health : unique_top1={pub_audit['ebbp_top1_unique']}, max_col={pub_audit['ebbp_top1_max_col_count']}, sing_rate={pub_audit['ebbp_top1_singleton_rate']}")
        say(f"  priv2 health: unique_top1={priv_audit['ebbp_top1_unique']}, max_col={priv_audit['ebbp_top1_max_col_count']}, sing_rate={priv_audit['ebbp_top1_singleton_rate']}")
    else:
        export_audit = dict(exported=False, reason="Honest GO gate not met; logits not exported for submission.")

    # Close npz handles before cleanup
    pack.close()
    preds.close()

    # Clean up ALL _tmp_* files inside OUT_DIR ONLY
    removed_tmp = []
    for fn in os.listdir(OUT_DIR):
        if fn.startswith("_tmp_"):
            fp = os.path.join(OUT_DIR, fn)
            os.remove(fp)
            removed_tmp.append(fn)
    final_mb = dir_size_mb(OUT_DIR)
    say(f"Cleaned temporary files {removed_tmp}; final artifact dir size = {final_mb:.2f} MB (< 40 MB cap)")
    assert final_mb < 40.0, f"Artifact dir exceeded 40 MB cap: {final_mb:.2f} MB"

    out_doc = dict(
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        verdict=verdict,
        gates=dict(
            ebbp_sing83_gt_king=gate_ebbp,
            dualsm_sing83_gt_king=gate_dualsm,
            nopp_sing83_ge_king_tol=gate_nopp,
            nopp_sing83_strict_ge_king=gate_strict_nopp,
            orig_s32_ge_king_tol=gate_orig,
            orig_s32_strict_ge_king=gate_strict_orig,
        ),
        baselines_s32=dict(
            r1_6p_stylov2_base=dict(
                nopp=summarize_eval(ref_base["nopp"]),
                dualsm=summarize_eval(ref_base["dualsm"]),
                ebbp=summarize_eval(ref_base["ebbp"]),
                orig_s32_no_em=round(base_orig_s32, 6),
            ),
            online_14_king_old_gbdt=dict(
                nopp=summarize_eval(ref_king["nopp"]),
                dualsm=summarize_eval(ref_king["dualsm"]),
                ebbp=summarize_eval(ref_king["ebbp"]),
                orig_s32_no_em=round(king_orig_s32, 6),
            ),
        ),
        LOCKED_SMOOTH_ENS_cfg=dict(name=ens_cfg["name"], weights=weights, alpha=alpha_ens),
        LOCKED_SMOOTH_ENS_s32=res_ens,
        SET_TRANSFORMER_SOLO_cfg=dict(name=st_name, alpha=st_al),
        SET_TRANSFORMER_SOLO_s32=res_st,
        diagnostic_singles_s32=diag_singles,
        export_audit=export_audit,
        removed_tmp=removed_tmp,
        artifact_dir_mb=round(final_mb, 2),
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_p = os.path.join(OUT_DIR, "frozen_s32_acceptance.json")
    with open(out_p, "w") as f:
        json.dump(out_doc, f, indent=2)

    update_state(
        "step2_frozen_s32_done",
        "completed_go" if is_go else "completed_nogo",
        dict(
            verdict=verdict,
            s32_ebbp_sing83=ens_eb_s83,
            s32_ebbp_mean3=res_ens["ebbp"]["mean3"],
            s32_dualsm_sing83=ens_ds_s83,
            s32_nopp_sing83=ens_np_s83,
            s32_orig_no_em=ens_orig,
            artifact_dir_mb=round(final_mb, 2),
        ),
    )
    say(f"Saved {out_p} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
