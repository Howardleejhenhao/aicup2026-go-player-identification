#!/usr/bin/env python3
"""Step 1B: Pure s31 / clean_sub_s31 Evaluation, Residual Diversity Audit, and Regularized Simplex Locking.

STRICT ZERO-LEAKAGE:
  - ZERO s32 / clean_sub_s32 contact anywhere in this script!
  - Supports --phase singles (baselines + 5x5 corr + 5 single models) and --phase ensembles
    (Simplex blends + locking LOCKED_SMOOTH_ENS & SET_TRANSFORMER_SOLO) so each phase stays < 90s.
"""
from __future__ import annotations

import argparse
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
    eval_clean_split_stage3,
    paired_vs_ref,
    summarize_eval,
    update_state,
)
from player_id.set_transformer_rerank.simplex_blend import (
    compute_residual_corr_matrix,
    fit_simplex_nll_weights,
    project_to_simplex,
)


def _composite_s31(res_np: dict, res_ds: dict, res_eb: dict) -> float:
    return 0.50 * res_eb["mean3"] + 0.35 * res_ds["mean3"] + 0.15 * res_np["sing83"]["rr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "singles", "ensembles"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    pack = np.load(os.path.join(OUT_DIR, "_tmp_top30_263_pack.npz"), allow_pickle=False)
    preds = np.load(os.path.join(OUT_DIR, "_tmp_smooth_preds.npz"), allow_pickle=False)
    meta = json.load(open(os.path.join(OUT_DIR, "step1_families_meta.json")))

    topK31 = pack["s31_topK"].astype(np.int32)
    s2_31_k = pack["s31_s2_k"].astype(np.float32)
    y31 = pack["s31_y_pos"].astype(np.int32)
    S31_base = pack["s31_S_s2"].astype(np.float32)

    ev = CV.ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s31 = ev.splits["s31"]

    gb_v = np.load(os.path.join(CV.GBDT_ART, "gbdt_rerank_val_logits.npz"))
    tk31_old = gb_v["s31_top30"].astype(np.int32)
    gb_d31_old = (gb_v["s31_ens3fam_logits"] - gb_v["s31_s2_30"]).astype(np.float32)
    S31_king = S31_base.copy()
    S31_king[np.arange(s31.N)[:, None], tk31_old] += gb_d31_old

    model_names = list(meta["models"].keys())
    deltas_31 = {}
    for nm in model_names:
        d = preds[f"{nm}_s31_delta"].astype(np.float32)
        deltas_31[nm] = d - d.mean(axis=1, keepdims=True)

    singles_cache_p = os.path.join(OUT_DIR, "_tmp_step1b_singles.json")
    corr_mat = compute_residual_corr_matrix(deltas_31, model_names)

    if args.phase in ("all", "singles"):
        ref_base_np = eval_clean_split_stage3(ev, "s31", S31_base, CFG_NOPP)
        ref_base_ds = eval_clean_split_stage3(ev, "s31", S31_base, CFG_DUALSM)
        ref_base_eb = eval_clean_split_stage3(ev, "s31", S31_base, CFG_EBBP)

        ref_king_np = eval_clean_split_stage3(ev, "s31", S31_king, CFG_NOPP)
        ref_king_ds = eval_clean_split_stage3(ev, "s31", S31_king, CFG_DUALSM)
        ref_king_eb = eval_clean_split_stage3(ev, "s31", S31_king, CFG_EBBP)

        say("=== s31 BASELINES (ZERO s32 CONTACT) ===")
        for nm, rn, rd, re_ in [
            ("R1_6P_plus_StyloV2 (base)", ref_base_np, ref_base_ds, ref_base_eb),
            ("R1_6P_plus_StyloV2 + oldGBDT", ref_king_np, ref_king_ds, ref_king_eb),
        ]:
            say(
                f"  {nm:30s} | NoPP s83={rn['sing83']['rr']:.6f} | "
                f"DualSM s83={rd['sing83']['rr']:.6f} m3={rd['mean3']:.6f} | "
                f"ebBP s83={re_['sing83']['rr']:.6f} m3={re_['mean3']:.6f}"
            )

        say("\n=== RESIDUAL CORRELATION MATRIX (s31 OOF Top-30 deltas) ===")
        hdr = "                          " + " ".join(f"{nm[:10]:>10s}" for nm in model_names)
        say(hdr)
        for a in model_names:
            say(f"  {a:24s} " + " ".join(f"{corr_mat[a][b]:10.4f}" for b in model_names))

        say("\n=== SINGLE SMOOTH FAMILIES ON clean_sub_s31 ===")
        single_out = {}
        for nm in model_names:
            D = deltas_31[nm]
            best_al, best_fast = 1.0, -1e9
            best_rn, best_rd = None, None
            for al in (0.75, 0.90, 1.00, 1.15, 1.30):
                Sc = CV.inject_top30_delta(S31_base, topK31, D, alpha=al)
                rd = eval_clean_split_stage3(ev, "s31", Sc, CFG_DUALSM)
                rn = eval_clean_split_stage3(ev, "s31", Sc, CFG_NOPP)
                fval = 0.70 * rd["mean3"] + 0.30 * rn["sing83"]["rr"]
                if fval > best_fast:
                    best_fast, best_al, best_rn, best_rd = fval, al, rn, rd

            Scb = CV.inject_top30_delta(S31_base, topK31, D, alpha=best_al)
            re_ = eval_clean_split_stage3(ev, "s31", Scb, CFG_EBBP)
            comp = _composite_s31(best_rn, best_rd, re_)
            say(
                f"  {nm:26s} | al={best_al:.2f} | NoPP s83={best_rn['sing83']['rr']:.5f} | "
                f"DS s83={best_rd['sing83']['rr']:.5f} m3={best_rd['mean3']:.5f} | "
                f"ebBP s83={re_['sing83']['rr']:.5f} m3={re_['mean3']:.5f} | comp={comp:.6f}"
            )
            single_out[nm] = dict(
                best_alpha=best_al,
                best=dict(
                    nopp=summarize_eval(best_rn),
                    dualsm=summarize_eval(best_rd),
                    ebbp=summarize_eval(re_),
                    vs_base_dualsm=paired_vs_ref(ev, "s31", best_rd, ref_base_ds),
                    vs_base_ebbp=paired_vs_ref(ev, "s31", re_, ref_base_eb),
                    vs_king_ebbp=paired_vs_ref(ev, "s31", re_, ref_king_eb),
                    composite=round(comp, 6),
                ),
            )

        st_names = [nm for nm in model_names if nm.startswith("set_transformer")]
        best_st_solo = max(st_names, key=lambda nm: single_out[nm]["best"]["composite"])
        say(f"\n[DIAGNOSTIC SOLO LOCKED ON s31] SET_TRANSFORMER_SOLO = {best_st_solo} (alpha={single_out[best_st_solo]['best_alpha']:.2f})")

        with open(singles_cache_p, "w") as f:
            json.dump(
                dict(
                    s31_baselines=dict(
                        r1v2_base=dict(nopp=summarize_eval(ref_base_np), dualsm=summarize_eval(ref_base_ds), ebbp=summarize_eval(ref_base_eb)),
                        r1v2_oldgbdt_king=dict(nopp=summarize_eval(ref_king_np), dualsm=summarize_eval(ref_king_ds), ebbp=summarize_eval(ref_king_eb)),
                    ),
                    residual_corr_matrix=corr_mat,
                    single_models_s31=single_out,
                    best_st_solo=best_st_solo,
                ),
                f,
                indent=2,
            )
        say(f"Saved singles cache {singles_cache_p} in {time.time()-t0:.1f}s")
        if args.phase == "singles":
            return

    sc = json.load(open(singles_cache_p))
    single_out = sc["single_models_s31"]
    best_st_solo = sc["best_st_solo"]
    st_names = [nm for nm in model_names if nm.startswith("set_transformer")]

    # Need reference ebBP/DualSM vectors for paired cz on ensembles
    ref_base_ds = eval_clean_split_stage3(ev, "s31", S31_base, CFG_DUALSM)
    ref_base_eb = eval_clean_split_stage3(ev, "s31", S31_base, CFG_EBBP)
    ref_king_ds = eval_clean_split_stage3(ev, "s31", S31_king, CFG_DUALSM)
    ref_king_eb = eval_clean_split_stage3(ev, "s31", S31_king, CFG_EBBP)

    say("\n=== REGULARIZED NON-NEGATIVE SIMPLEX ENSEMBLES ON clean_sub_s31 ===")
    d_list_all = [deltas_31[nm] for nm in model_names]

    candidates_w = {}
    for label, rl2, rent, minw in [
        ("Simplex_NLL_L2_0.01", 0.01, 0.0, 0.0),
        ("Simplex_NLL_Ent_0.02", 0.01, 0.02, 0.05),
        ("Simplex_NLL_Ent_0.05", 0.02, 0.05, 0.05),
    ]:
        w, al_nll, tau_nll, nll = fit_simplex_nll_weights(
            s2_31_k, y31, d_list_all, reg_l2_uniform=rl2, reg_entropy=rent, min_weight=minw
        )
        candidates_w[label] = dict(weights=w, nll_alpha=al_nll, nll_tau=tau_nll, s31_nll=nll)

    # Equal 4-Family Simplex (split SetTransformer weight evenly across its 2 variants)
    w_4fam = np.zeros(len(model_names), dtype=np.float64)
    n_st = len(st_names)
    n_other = len(model_names) - n_st
    for i, nm in enumerate(model_names):
        w_4fam[i] = ((1.0 / (1 + n_other)) / n_st) if nm.startswith("set_transformer") else (1.0 / (1 + n_other))
    candidates_w["Simplex_4Fam_Uniform"] = dict(weights=w_4fam, nll_alpha=1.0, nll_tau=1.0, s31_nll=None)

    # Core-3 Smooth Families (SetTransformer + Bilinear + LinearListNet, excluding CtxMLP)
    core3_idx = [i for i, nm in enumerate(model_names) if nm != "torch_resid_ctxmlp_sm"]
    w_c3_sub, al_c3, tau_c3, nll_c3 = fit_simplex_nll_weights(
        s2_31_k, y31, [d_list_all[i] for i in core3_idx], reg_l2_uniform=0.02, reg_entropy=0.02, min_weight=0.05
    )
    w_c3 = np.zeros(len(model_names), dtype=np.float64)
    for j, i in enumerate(core3_idx):
        w_c3[i] = w_c3_sub[j]
    candidates_w["Simplex_Core3_NoMLP_Ent0.02"] = dict(weights=w_c3, nll_alpha=al_c3, nll_tau=tau_c3, s31_nll=nll_c3)

    # SetTransformer-only 2-variant average (diagnostic)
    w_st_only = np.array([1.0 / n_st if nm.startswith("set_transformer") else 0.0 for nm in model_names], dtype=np.float64)
    candidates_w["Simplex_SetTransformer_2Var"] = dict(weights=w_st_only, nll_alpha=1.0, nll_tau=1.0, s31_nll=None)

    ens_results = {}
    alpha_grid_ens = (0.85, 0.95, 1.05, 1.15, 1.25)
    for ename, cinfo in candidates_w.items():
        w = np.clip(cinfo["weights"], 0.0, 1.0)
        w = w / w.sum()
        d_blend = sum(float(w[i]) * d_list_all[i] for i in range(len(model_names)))

        best_al, best_fast, rn_b, rd_b = 1.05, -1e9, None, None
        for al in alpha_grid_ens:
            Sc = CV.inject_top30_delta(S31_base, topK31, d_blend, alpha=al)
            rd = eval_clean_split_stage3(ev, "s31", Sc, CFG_DUALSM)
            rn = eval_clean_split_stage3(ev, "s31", Sc, CFG_NOPP)
            fval = 0.70 * rd["mean3"] + 0.30 * rn["sing83"]["rr"]
            if fval > best_fast:
                best_fast, best_al, rn_b, rd_b = fval, al, rn, rd

        Scb = CV.inject_top30_delta(S31_base, topK31, d_blend, alpha=best_al)
        re_b = eval_clean_split_stage3(ev, "s31", Scb, CFG_EBBP)
        comp = _composite_s31(rn_b, rd_b, re_b)

        w_dict = {nm: round(float(w[i]), 4) for i, nm in enumerate(model_names)}
        say(
            f"  {ename:28s} | al={best_al:.2f} | NoPP s83={rn_b['sing83']['rr']:.5f} | "
            f"DS s83={rd_b['sing83']['rr']:.5f} m3={rd_b['mean3']:.5f} | "
            f"ebBP s83={re_b['sing83']['rr']:.5f} m3={re_b['mean3']:.5f} | comp={comp:.6f} | w={w_dict}"
        )
        ens_results[ename] = dict(
            weights=w_dict,
            best_alpha=best_al,
            nll_alpha=round(float(cinfo["nll_alpha"]), 4) if cinfo["nll_alpha"] is not None else None,
            s31_nll=round(float(cinfo["s31_nll"]), 5) if cinfo["s31_nll"] is not None else None,
            composite=round(comp, 6),
            nopp=summarize_eval(rn_b),
            dualsm=summarize_eval(rd_b),
            ebbp=summarize_eval(re_b),
            vs_base_dualsm=paired_vs_ref(ev, "s31", rd_b, ref_base_ds),
            vs_base_ebbp=paired_vs_ref(ev, "s31", re_b, ref_base_eb),
            vs_king_dualsm=paired_vs_ref(ev, "s31", rd_b, ref_king_ds),
            vs_king_ebbp=paired_vs_ref(ev, "s31", re_b, ref_king_eb),
            orig_s31_nopp=round(float(CV.rr(Scb, s31.ans).mean()), 6),
        )

    multi_ens = [k for k in ens_results.keys() if k != "Simplex_SetTransformer_2Var"]
    winner_name = max(multi_ens, key=lambda k: ens_results[k]["composite"])
    winner = ens_results[winner_name]

    say(f"\n>>> LOCKED_SMOOTH_ENS (STRICTLY ON s31): {winner_name} (alpha={winner['best_alpha']:.2f})")
    say(f"    weights: {winner['weights']}")
    say(f"    s31 NoPP s83={winner['nopp']['sing83']:.6f} | DualSM s83={winner['dualsm']['sing83']:.6f} m3={winner['dualsm']['mean3']:.6f} | ebBP s83={winner['ebbp']['sing83']:.6f} m3={winner['ebbp']['mean3']:.6f}")

    out_doc = dict(
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        model_names=model_names,
        s31_baselines=sc["s31_baselines"],
        residual_corr_matrix=sc["residual_corr_matrix"],
        single_models_s31=single_out,
        simplex_candidates_s31=ens_results,
        LOCKED_SMOOTH_ENS=dict(
            name=winner_name,
            weights=winner["weights"],
            alpha=winner["best_alpha"],
            s31_summary=winner,
        ),
        SET_TRANSFORMER_SOLO=dict(
            name=best_st_solo,
            alpha=single_out[best_st_solo]["best_alpha"],
            s31_summary=single_out[best_st_solo]["best"],
        ),
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_p = os.path.join(OUT_DIR, "s31_locked_ensemble.json")
    with open(out_p, "w") as f:
        json.dump(out_doc, f, indent=2)

    update_state(
        "step1b_s31_locked",
        "in_progress",
        dict(
            locked_ens_name=winner_name,
            locked_ens_weights=winner["weights"],
            locked_ens_alpha=winner["best_alpha"],
            set_transformer_solo=best_st_solo,
        ),
    )
    say(f"Saved {out_p} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
