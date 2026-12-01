#!/usr/bin/env python3
"""Evaluate saved s31 OOF predictions strictly on clean_sub_s31 (ZERO lightgbm import, ZERO s32 contact!).

Modes:
  --mode ablation : evaluate lgbm_ablation_oof.npz on clean_sub_s31 and select feature set.
  --mode select   : evaluate all LGBM + PyTorch models and heterogeneous ensembles on clean_sub_s31,
                    lock final recipe to s31_selected_recipe.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import numpy as np

from common_rerank import (
    OUT_DIR,
    V11_S3_CFG,
    ValClean600Evaluator,
    paired_stats_honest,
    rr,
    summarize_l1,
    update_state,
    zK,
)


def inject_top30_delta(S_base: np.ndarray, topK: np.ndarray, delta: np.ndarray, alpha: float, center: bool = True) -> np.ndarray:
    S_out = S_base.astype(np.float32).copy()
    if alpha == 0.0:
        return S_out
    d = delta.astype(np.float32)
    if center:
        d = d - d.mean(axis=1, keepdims=True)
    rows = np.arange(S_base.shape[0])[:, None]
    S_out[rows, topK] = S_out[rows, topK] + np.float32(alpha) * d
    return S_out


def inject_top30_standalone(S_base: np.ndarray, topK: np.ndarray, L_meta: np.ndarray) -> np.ndarray:
    S_out = S_base.astype(np.float32).copy()
    rows = np.arange(S_base.shape[0])[:, None]
    b_k = S_base[rows, topK].astype(np.float32)
    mu = b_k.mean(axis=1, keepdims=True)
    sd = b_k.std(axis=1, keepdims=True) + 1e-6
    S_out[rows, topK] = (mu + sd * zK(L_meta)).astype(np.float32)
    return S_out


def eval_clean_s31(ev, S_s2_new, ref_nopp, ref_ds, s31):
    l1_np = ev.eval_layer1_all_slices("s31", S_s2_new, stage3_cfg=dict(method="none"))
    l1_ds = ev.eval_layer1_all_slices("s31", S_s2_new, stage3_cfg=V11_S3_CFG)

    def pack(lo, ro):
        sm = summarize_l1(lo)
        vs = {}
        for sn in ("sing83", "sing78", "sing100", "clean_max"):
            sl_d = ev.l1["s31"][sn]
            ans_pl = s31.ans_player[sl_d["global_q_idx"]]
            bpool = np.repeat(sl_d["base_pool"], np.diff(sl_d["offsets"]))
            vs[sn] = paired_stats_honest(lo[sn]["rr_vec"], ro[sn]["rr_vec"], ans_pl, bpool)
        sm["vs_v11"] = vs
        return sm

    return dict(nopp=pack(l1_np, ref_nopp), dualsm=pack(l1_ds, ref_ds), orig_s31_nopp=float(rr(S_s2_new, s31.ans).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ablation", "select"], required=True)
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    pack = np.load(os.path.join(OUT_DIR, "top30_feature_pack.npz"), allow_pickle=False)
    topK31 = pack["s31_topK"].astype(np.int32)
    s2_k31 = pack["s31_s2_k"].astype(np.float32)
    S31_base = pack["s31_S_s2"].astype(np.float32)

    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s31 = ev.splits["s31"]
    ref_np = ev.eval_layer1_all_slices("s31", S31_base, stage3_cfg=dict(method="none"))
    ref_ds = ev.eval_layer1_all_slices("s31", S31_base, stage3_cfg=V11_S3_CFG)
    b_np = summarize_l1(ref_np)
    b_ds = summarize_l1(ref_ds)
    say(f"[BASELINE v11_s1 clean_sub_s31] nopp s83={b_np['sing83']:.5f} m3={b_np['mean3']:.5f} | dualsm s83={b_ds['sing83']:.5f} s100={b_ds['sing100']:.5f} m3={b_ds['mean3']:.5f}")

    if args.mode == "ablation":
        z = np.load(os.path.join(OUT_DIR, "lgbm_ablation_oof.npz"))
        meta = json.load(open(os.path.join(OUT_DIR, "lgbm_ablation_meta.json")))
        out = dict(baseline=dict(nopp=b_np, dualsm=b_ds), sets={})
        for fs in ("F0_local", "F1_bgcol", "F2_tailcol", "F0_seq3", "F1_seq3"):
            delta = z[f"{fs}_delta"]
            S_c = inject_top30_delta(S31_base, topK31, delta, alpha=1.0)
            ev_r = eval_clean_s31(ev, S_c, ref_np, ref_ds, s31)
            d83 = ev_r["dualsm"]["vs_v11"]["sing83"]
            d100 = ev_r["dualsm"]["vs_v11"]["sing100"]
            d83_np = ev_r["nopp"]["vs_v11"]["sing83"]
            say(
                f"  {fs:11s} ({meta[fs]['n_feats']:3d}f) | nopp_d83={d83_np['d']:+.5f} (cz={d83_np['cz']:+.2f}) | "
                f"ds m3={ev_r['dualsm']['mean3']:.5f} s83={ev_r['dualsm']['sing83']:.5f} ({d83['d']:+.5f}, cz={d83['cz']:+.2f}) "
                f"s100={ev_r['dualsm']['sing100']:.5f} ({d100['d']:+.5f}, cz={d100['cz']:+.2f}) cmax={ev_r['dualsm']['clean_max']:.5f}"
            )
            out["sets"][fs] = dict(meta=meta[fs], eval=ev_r)

        best_no_seq = max(("F0_local", "F1_bgcol", "F2_tailcol"), key=lambda k: out["sets"][k]["eval"]["dualsm"]["mean3"])
        seq_p = "F0_seq3" if best_no_seq == "F0_local" else "F1_seq3"
        r0 = out["sets"][best_no_seq]["eval"]["dualsm"]
        r1 = out["sets"][seq_p]["eval"]["dualsm"]
        seq_helps = (r1["sing83"] > r0["sing83"] + 0.0003) and (r1["sing100"] > r0["sing100"] + 0.0003)
        sel = seq_p if seq_helps else best_no_seq
        out["selected"] = dict(fset=sel, best_no_seq=best_no_seq, seq3_included=bool(seq_helps))
        say(f"\n[ABLATION WINNER] {sel} (best_no_seq={best_no_seq}, seq3_included={seq_helps})")
        with open(os.path.join(OUT_DIR, "step2a_ablation_clean_s31.json"), "w") as f:
            json.dump(out, f, indent=2)
        update_state("step2a_ablation_done", "in_progress", {"selected_fset": sel, "seq3_included": bool(seq_helps)})

    elif args.mode == "select":
        lgb_z = np.load(os.path.join(OUT_DIR, "lgbm_models_preds.npz"))
        lgb_m = json.load(open(os.path.join(OUT_DIR, "lgbm_models_meta.json")))
        trc_z = np.load(os.path.join(OUT_DIR, "torch_models_preds.npz"))
        trc_m = json.load(open(os.path.join(OUT_DIR, "torch_models_meta.json")))

        models_delta = {}
        models_logits = {}
        out = dict(baseline=dict(nopp=b_np, dualsm=b_ds), fset=lgb_m["fset"], single_models={}, ensembles={})

        say("\n=== SINGLE MODELS ON clean_sub_s31 ===")
        all_specs = (
            [(k, "lgbm", lgb_m["models"][k]["kind"], lgb_z) for k in lgb_m["models"].keys()]
            + [(k, "torch", trc_m["models"][k]["arch"], trc_z) for k in trc_m["models"].keys()]
        )
        for mname, fam, kind, zsrc in all_specs:
            L = zsrc[f"{mname}_s31_logits"].astype(np.float32)
            D = zsrc[f"{mname}_s31_delta"].astype(np.float32)
            if kind == "lr_stand":
                S_raw = inject_top30_standalone(S31_base, topK31, L)
                d_use = (zK(L) - 0.85 * zK(s2_k31)).astype(np.float32)
                al_grid = (0.04, 0.08, 0.12, 0.18, 0.25)
            else:
                S_raw = inject_top30_delta(S31_base, topK31, D, alpha=1.0)
                d_use = D
                al_grid = (0.25, 0.50, 0.75, 1.00, 1.25)

            models_delta[mname] = d_use
            models_logits[mname] = L

            ev_raw = eval_clean_s31(ev, S_raw, ref_np, ref_ds, s31)
            best_al, best_ev = 1.0, ev_raw
            if kind == "lr_stand":
                best_ev = None
            for al in al_grid:
                Sa = inject_top30_delta(S31_base, topK31, d_use, alpha=al)
                eva = eval_clean_s31(ev, Sa, ref_np, ref_ds, s31)
                if best_ev is None or eva["dualsm"]["mean3"] > best_ev["dualsm"]["mean3"]:
                    best_al, best_ev = al, eva

            d83_r = ev_raw["dualsm"]["vs_v11"]["sing83"]
            d83_b = best_ev["dualsm"]["vs_v11"]["sing83"]
            d100_b = best_ev["dualsm"]["vs_v11"]["sing100"]
            d83_np = best_ev["nopp"]["vs_v11"]["sing83"]
            say(
                f"  {mname:26s} | raw_s83={ev_raw['dualsm']['sing83']:.5f} ({d83_r['d']:+.5f}) | "
                f"best(al={best_al:.2f}) nopp_d83={d83_np['d']:+.5f} (cz={d83_np['cz']:+.2f}) | "
                f"ds m3={best_ev['dualsm']['mean3']:.5f} s83={best_ev['dualsm']['sing83']:.5f} ({d83_b['d']:+.5f}, cz={d83_b['cz']:+.2f}) "
                f"s100={best_ev['dualsm']['sing100']:.5f} ({d100_b['d']:+.5f}, cz={d100_b['cz']:+.2f}) cmax={best_ev['dualsm']['clean_max']:.5f}"
            )
            out["single_models"][mname] = dict(
                family=fam, kind=kind, raw_eval=ev_raw, best_alpha=best_al, best_eval=best_ev,
                delta_std=round(float(d_use.std()), 5),
            )

        # Correlation check
        mnames = list(models_delta.keys())
        corr = {}
        for a in mnames:
            corr[a] = {b: round(float(np.corrcoef(models_delta[a].reshape(-1), models_delta[b].reshape(-1))[0, 1]), 3) for b in mnames}
        out["delta_correlations"] = corr
        say("\nDelta corr vs lgbm_listce_d3:", corr["lgbm_listce_d3"])

        # Heterogeneous ensembles (clean low-DOF weights)
        say("\n=== HETEROGENEOUS ENSEMBLES ON clean_sub_s31 ===")
        ens_defs = {
            "ens_lgbm_2": [("lgbm_listce_d3", 0.50), ("lgbm_listce_d4_et", 0.50)],
            "ens_lgbm_3": [("lgbm_listce_d3", 0.40), ("lgbm_listce_d4_et", 0.40), ("lgbm_listce_d2_ultra", 0.20)],
            "ens_lgbm_lr": [("lgbm_listce_d3", 0.40), ("lgbm_listce_d4_et", 0.40), ("lgbm_lambdarank_resid", 0.20)],
            "ens_torch_3": [("torch_gated_bilinear", 0.40), ("torch_resid_ctxmlp_sm", 0.35), ("torch_resid_ctxmlp", 0.25)],
            "ens_torch_gb_sm": [("torch_gated_bilinear", 0.50), ("torch_resid_ctxmlp_sm", 0.50)],
            "ens_gbdt_mlp_50_50": [("lgbm_listce_d3", 0.25), ("lgbm_listce_d4_et", 0.25), ("torch_resid_ctxmlp_sm", 0.30), ("torch_resid_ctxmlp", 0.20)],
            "ens_gbdt_gated_50_50": [("lgbm_listce_d3", 0.25), ("lgbm_listce_d4_et", 0.25), ("torch_gated_bilinear", 0.50)],
            "ens_gbdt_torch_all": [("lgbm_listce_d3", 0.20), ("lgbm_listce_d4_et", 0.20), ("lgbm_lambdarank_resid", 0.10), ("torch_gated_bilinear", 0.25), ("torch_resid_ctxmlp_sm", 0.15), ("torch_resid_ctxmlp", 0.10)],
            "ens_3fam_equal": [("lgbm_listce_d4_et", 0.34), ("torch_gated_bilinear", 0.33), ("torch_resid_ctxmlp_sm", 0.33)],
        }
        best_choice = None
        for ename, comps in ens_defs.items():
            d_ens = sum(w * models_delta[cn] for cn, w in comps).astype(np.float32)
            best_al, best_ev = 0.0, None
            for al in (0.30, 0.50, 0.70, 0.85, 1.00, 1.20):
                Sa = inject_top30_delta(S31_base, topK31, d_ens, alpha=al)
                eva = eval_clean_s31(ev, Sa, ref_np, ref_ds, s31)
                if best_ev is None or eva["dualsm"]["mean3"] > best_ev["dualsm"]["mean3"]:
                    best_al, best_ev = al, eva
            d83 = best_ev["dualsm"]["vs_v11"]["sing83"]
            d100 = best_ev["dualsm"]["vs_v11"]["sing100"]
            d83_np = best_ev["nopp"]["vs_v11"]["sing83"]
            say(
                f"  {ename:22s} (al={best_al:.2f}) | nopp_d83={d83_np['d']:+.5f} (cz={d83_np['cz']:+.2f}) | "
                f"ds m3={best_ev['dualsm']['mean3']:.5f} s83={best_ev['dualsm']['sing83']:.5f} ({d83['d']:+.5f}, cz={d83['cz']:+.2f}) "
                f"s100={best_ev['dualsm']['sing100']:.5f} ({d100['d']:+.5f}, cz={d100['cz']:+.2f}) cmax={best_ev['dualsm']['clean_max']:.5f}"
            )
            out["ensembles"][ename] = dict(comps=comps, best_alpha=best_al, best_eval=best_ev)
            if best_choice is None or best_ev["dualsm"]["mean3"] > best_choice["m3"]:
                best_choice = dict(name=ename, comps=comps, alpha=best_al, m3=best_ev["dualsm"]["mean3"], eval=best_ev)

        # Also check best single model
        bs_name = max(out["single_models"].keys(), key=lambda k: out["single_models"][k]["best_eval"]["dualsm"]["mean3"])
        bs_ev = out["single_models"][bs_name]["best_eval"]
        bs_al = out["single_models"][bs_name]["best_alpha"]
        if bs_ev["dualsm"]["mean3"] > best_choice["m3"]:
            best_choice = dict(name=bs_name, comps=[(bs_name, 1.0)], alpha=bs_al, m3=bs_ev["dualsm"]["mean3"], eval=bs_ev)

        out["selected_recipe"] = dict(
            fset=lgb_m["fset"],
            winner_name=best_choice["name"],
            comps=best_choice["comps"],
            alpha=best_choice["alpha"],
            s31_clean_m3=best_choice["m3"],
            s31_clean_s83=best_choice["eval"]["dualsm"]["sing83"],
            s31_clean_s100=best_choice["eval"]["dualsm"]["sing100"],
            s31_vs_v11_s83=best_choice["eval"]["dualsm"]["vs_v11"]["sing83"],
            s31_vs_v11_s100=best_choice["eval"]["dualsm"]["vs_v11"]["sing100"],
        )
        say(
            f"\n[LOCKED s31 WINNER] {best_choice['name']} (al={best_choice['alpha']:.2f}) | "
            f"clean_s31 m3={best_choice['m3']:.5f} (base={b_ds['mean3']:.5f}, d={best_choice['m3']-b_ds['mean3']:+.5f}) | "
            f"s83={best_choice['eval']['dualsm']['sing83']:.5f} ({best_choice['eval']['dualsm']['vs_v11']['sing83']['d']:+.5f}, cz={best_choice['eval']['dualsm']['vs_v11']['sing83']['cz']:+.2f}) | "
            f"s100={best_choice['eval']['dualsm']['sing100']:.5f} ({best_choice['eval']['dualsm']['vs_v11']['sing100']['d']:+.5f}, cz={best_choice['eval']['dualsm']['vs_v11']['sing100']['cz']:+.2f})"
        )

        with open(os.path.join(OUT_DIR, "step2_s31_selection.json"), "w") as f:
            json.dump(out, f, indent=2)
        update_state("step2_s31_selection_done", "in_progress", {"selected_recipe": out["selected_recipe"]})


if __name__ == "__main__":
    main()
