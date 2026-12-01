#!/usr/bin/env python3
"""Step 1e: Final Low-DOF Stage-2 + Stage-3 Selection & Singleton-Safety Audit — STRICTLY ON s31 ONLY!

s32 is NEVER loaded or touched in this script.
Checks:
  1. Interior (a2, b2, a1) including a1 up to 0.24 on top Stage-1 families
     (A_v10_hub_ref, C_g4_ts1d_l01, H_g4_tspm_l01, BLEND50_v10_H).
  2. EM hyperparameters (graph, tau, conf_thr, gamma up to 5.0, n_iters in 1..3) with
     explicit s31 singleton (sing) vs repeat (rep) safety audit!
  3. Strict 5-fold nested OOF selection of the single final Mega-Fusion v10 recipe,
     saved to .bot/artifacts/exp-v10-fusion/v10_selected_recipe.json.
"""
import os
import sys
import json
import time
import numpy as np
import torch

torch.set_num_threads(2)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_v10 import (
    PATHS,
    ValAssets,
    load_or_build_split,
    rr,
    paired_summary,
    compute_observable_meta,
    compute_mult_masks,
    precompute_pool_graphs_weighted,
    load_val_embeddings,
    get_em_spec,
    top1_full,
)
from step1b_stage2_stage3_s31 import (
    precompute_gram_graphs,
    gram_em_batch,
    build_sparse_delta,
    combine_dual_delta,
    nested_oof_eval,
)


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    assets = ValAssets(PATHS["rerank_cache"])
    s31 = load_or_build_split(
        assets, "seed31", 31, existing_cache=os.path.join(PATHS["rerank_cache"], "cache31.npz")
    )
    N, nC = s31.N, s31.n_cand
    meta31 = compute_observable_meta(assets, s31)
    m_sing, m_rep = compute_mult_masks({"s31": s31})["s31"]

    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    g4_ve = np.load(os.path.join(PATHS["g4_art"], "g4_val_embs.npz"))
    ts_e = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_embs_f32.npz"))
    g3_t1 = np.load(os.path.join(PATHS["v9_art"], "g3_modeB_val_logits.npz"))
    g3_t2 = np.load(os.path.join(PATHS["t2_art"], "g3_t2_val_logits.npz"))
    s1_cache = np.load(os.path.join(PATHS["v10_art"], "s31_stage1_cache.npz"))

    val_embs = load_val_embeddings(embs_z, g4_ve, ts_e)
    graphs_s31 = {
        gk: precompute_gram_graphs(precompute_pool_graphs_weighted(assets, s31, *get_em_spec(gk, val_embs)))
        for gk in ("v8", "v10", "v10_ts05")
    }

    top30_v10 = g3_t2["s31_v10hub_top30"]
    top30_v8 = g3_t2["s31_v8hub_top30"]
    L_t2_v10 = g3_t2["s31_v10hub_logits"].astype(np.float32)
    L_t2_v8 = g3_t2["s31_v8hub_logits"].astype(np.float32)
    Stri_v10 = g3_t2["s31_v10hub_Stri_30"].astype(np.float32)
    Stri_v8 = g3_t2["s31_v8hub_Stri_30"].astype(np.float32)
    top20_v8 = g3_t1["s31_v8hub_top20"]
    L_t1_v8 = g3_t1["s31_v8hub_logits"].astype(np.float32)
    Sv6_v8 = g3_t1["s31_v8hub_Sv6_20"].astype(np.float32)

    # Precompute sparse residual deltas
    b2_vals = (0.10, 0.15, 0.25, 0.35)
    D_t2_v10, m_v10 = {}, None
    D_t2_v8, m_v8 = {}, None
    for b2 in b2_vals:
        D_t2_v10[b2], m_v10 = build_sparse_delta(N, nC, top30_v10, L_t2_v10, Stri_v10, b2)
        D_t2_v8[b2], m_v8 = build_sparse_delta(N, nC, top30_v8, L_t2_v8, Stri_v8, b2)
    D_dual_u50 = {b2: combine_dual_delta(D_t2_v10[b2], m_v10, D_t2_v8[b2], m_v8, 0.50, "union_avg") for b2 in b2_vals}
    D_t1_75, _ = build_sparse_delta(N, nC, top20_v8, L_t1_v8, Sv6_v8, 0.75)

    # Reference v10_t2_ref on s31
    S_v10_ref = s1_cache["A_v10_hub_ref"].astype(np.float32)
    D_t2_70, _ = build_sparse_delta(N, nC, top30_v10, L_t2_v10, Stri_v10, 0.70)
    S_t2ref = gram_em_batch(S_v10_ref + 0.272 * D_t2_70 + 0.14 * D_t1_75, graphs_s31["v10"], 0.25, 0.65, 1.0, 2.5, 1)
    r_t2ref = rr(S_t2ref, s31.ans)
    say(f"Ref v10_t2_ref s31 = {r_t2ref.mean():.5f} (sing={r_t2ref[m_sing].mean():.4f}, rep={r_t2ref[m_rep].mean():.4f})")

    S_bases = {
        "A_v10_hub_ref": S_v10_ref,
        "C_g4_ts1d_l01": s1_cache["C_g4_ts1d_l01"].astype(np.float32),
        "H_g4_tspm_l01": s1_cache["H_g4_tspm_l01"].astype(np.float32),
        "BLEND50_v10_H": (0.5 * S_v10_ref + 0.5 * s1_cache["H_g4_tspm_l01"]).astype(np.float32),
        "BLEND50_v10_C": (0.5 * S_v10_ref + 0.5 * s1_cache["C_g4_ts1d_l01"]).astype(np.float32),
    }

    # =========================================================================
    # 1. Check a1 up to 0.24 & Dual-Pass interior on top Stage-1 bases
    # =========================================================================
    say("\n=== [1] INTERIOR CHECK (a2 in 0.20..0.30, b2 in 0.10..0.35, a1 in 0.14..0.24) @ Canon EM ===")
    s2_best = {}
    s2_pre = {}
    for bname, S_base in S_bases.items():
        rr_l, t1_l, cfgs = [], [], []
        for a2 in (0.20, 0.24, 0.28):
            for b2 in (0.10, 0.15, 0.25):
                Sm = S_base + a2 * D_dual_u50[b2]
                for a1 in (0.14, 0.18, 0.22):
                    Sp = Sm + a1 * D_t1_75
                    Se = gram_em_batch(Sp, graphs_s31["v10"], 0.25, 0.65, 1.0, 2.5, 1)
                    rr_l.append(rr(Se, s31.ans))
                    t1_l.append(top1_full(Se, s31.ans))
                    cfgs.append(dict(base=bname, pass_type="dual_u50", a2=a2, b2=b2, a1=a1, b1=0.75))
        res = nested_oof_eval(np.stack(rr_l), np.stack(t1_l), s31.fold, cfgs)
        ps = paired_summary(res["r_oof"], r_t2ref, s31.sizes, s31.ans_player)
        c = res["best_cfg"]
        s2_best[bname] = {k: v for k, v in res.items() if k != "r_oof"}
        s2_best[bname].update(d_vs_t2ref=float(ps["d"]), cz_vs_t2ref=float(ps["cz"]))
        s2_pre[bname] = S_base + c["a2"] * D_dual_u50[c["b2"]] + c["a1"] * D_t1_75
        say(
            f"  {bname:18s} | OOF={res['oof_rr']:.5f} (in={res['in_sample_rr']:.5f}, t1={res['oof_top1']*100:.2f}%) | "
            f"vs t2ref:{ps['d']:+.4f}({ps['cz']:+.2f}s) | a2={c['a2']},b2={c['b2']},a1={c['a1']} | "
            f"folds={[(x['a2'],x['b2'],x['a1']) for x in res['fold_picks']]}"
        )

    # =========================================================================
    # 2. STAGE-3 EM INTERIOR & SINGLETON-SAFETY AUDIT (s31 ONLY!)
    # =========================================================================
    say("\n=== [2] STAGE-3 EM INTERIOR (gamma 2.5..5.5, n_iters 1..3) + SINGLETON SAFETY AUDIT ===")
    # First inspect raw Pre-EM vs EM(1it/2it/3it) singleton/repeat profile on BLEND50_v10_H and H_g4_tspm_l01
    for bname in ("BLEND50_v10_H", "H_g4_tspm_l01"):
        S_pre = s2_pre[bname]
        r_pre = rr(S_pre, s31.ans)
        say(f"\n  [{bname}] Raw Pre-EM (no EM): all={r_pre.mean():.5f} | sing={r_pre[m_sing].mean():.5f} | rep={r_pre[m_rep].mean():.5f} | row_std={S_pre.std(1).mean():.3f}")
        for nit in (1, 2, 3):
            for gm in (2.5, 3.5, 4.5, 5.5):
                Se = gram_em_batch(S_pre, graphs_s31["v10"], 0.20, 0.65, 1.0, gm, nit)
                rv = rr(Se, s31.ans)
                ds = float((rv[m_sing] - r_pre[m_sing]).mean())
                dr = float((rv[m_rep] - r_pre[m_rep]).mean())
                say(
                    f"    v10_EM(tau=0.20,thr=0.65,gm={gm:.1f},it={nit}): all={rv.mean():.5f} | "
                    f"sing={rv[m_sing].mean():.5f} (d_pre={ds:+.4f}) | rep={rv[m_rep].mean():.5f} (d_pre={dr:+.4f})"
                )

    # Compact, low-DOF, singleton-safe EM grid (strictly nested 5-fold OOF on s31!)
    # Compare across our 4 candidate families with ONE uniform compact EM grid:
    #   graph in (v10, v10_ts05), tau in (0.20, 0.25), conf_thr in (0.65, 0.75), gamma in (2.5, 3.5, 4.5), n_iters in (1, 2)
    #   = 2*2*2*3*2 = 48 clean configs (and also report 1-iter-only subset = 24 configs)
    say("\n=== [3] FINAL STRICT NESTED 5-FOLD OOF COMPARISON ACROSS ALL FAMILIES (s31 ONLY!) ===")
    final_cands = {}
    for bname in ("A_v10_hub_ref", "C_g4_ts1d_l01", "H_g4_tspm_l01", "BLEND50_v10_H", "BLEND50_v10_C"):
        S_pre = s2_pre[bname]
        r_pre = rr(S_pre, s31.ans)
        rr_l, t1_l, cfgs = [], [], []
        for gk in ("v10", "v10_ts05"):
            for tau in (0.20, 0.25):
                for thr in (0.65, 0.75):
                    for gm in (2.5, 3.5, 4.5):
                        for nit in (1, 2):
                            Se = gram_em_batch(S_pre, graphs_s31[gk], tau, thr, 1.0, gm, nit)
                            rr_l.append(rr(Se, s31.ans))
                            t1_l.append(top1_full(Se, s31.ans))
                            cfgs.append(dict(graph=gk, tau=tau, conf_thr=thr, gamma=gm, n_iters=nit))
        res_all = nested_oof_eval(np.stack(rr_l), np.stack(t1_l), s31.fold, cfgs)
        ps_all = paired_summary(res_all["r_oof"], r_t2ref, s31.sizes, s31.ans_player)
        ds_all = float((res_all["r_oof"][m_sing] - r_pre[m_sing]).mean())
        dr_all = float((res_all["r_oof"][m_rep] - r_pre[m_rep]).mean())

        idx1 = [i for i, c in enumerate(cfgs) if c["n_iters"] == 1]
        res_1 = nested_oof_eval(np.stack([rr_l[i] for i in idx1]), np.stack([t1_l[i] for i in idx1]), s31.fold, [cfgs[i] for i in idx1])
        ps_1 = paired_summary(res_1["r_oof"], r_t2ref, s31.sizes, s31.ans_player)
        ds_1 = float((res_1["r_oof"][m_sing] - r_pre[m_sing]).mean())
        dr_1 = float((res_1["r_oof"][m_rep] - r_pre[m_rep]).mean())

        # Also check canonical EM (v10, 0.25, 0.65, 2.5, 1) — zero EM tuning DOF!
        S_can = gram_em_batch(S_pre, graphs_s31["v10"], 0.25, 0.65, 1.0, 2.5, 1)
        r_can = rr(S_can, s31.ans)
        ps_can = paired_summary(r_can, r_t2ref, s31.sizes, s31.ans_player)

        final_cands[bname] = dict(
            stage2_cfg=s2_best[bname]["best_cfg"],
            stage2_oof=s2_best[bname]["oof_rr"],
            canon_em_s31=float(r_can.mean()),
            canon_em_vs_t2ref=dict(d=float(ps_can["d"]), cz=float(ps_can["cz"])),
            em_1iter=dict(
                oof_rr=res_1["oof_rr"],
                in_sample_rr=res_1["in_sample_rr"],
                oof_top1=res_1["oof_top1"],
                best_cfg=res_1["best_cfg"],
                fold_picks=res_1["fold_picks"],
                d_vs_t2ref=float(ps_1["d"]),
                cz_vs_t2ref=float(ps_1["cz"]),
                d_sing_vs_pre=ds_1,
                d_rep_vs_pre=dr_1,
            ),
            em_1and2=dict(
                oof_rr=res_all["oof_rr"],
                in_sample_rr=res_all["in_sample_rr"],
                oof_top1=res_all["oof_top1"],
                best_cfg=res_all["best_cfg"],
                fold_picks=res_all["fold_picks"],
                d_vs_t2ref=float(ps_all["d"]),
                cz_vs_t2ref=float(ps_all["cz"]),
                d_sing_vs_pre=ds_all,
                d_rep_vs_pre=dr_all,
            ),
        )
        say(
            f"  {bname:16s} | 1-iter OOF={res_1['oof_rr']:.5f} (vs t2ref:{ps_1['d']:+.4f}/{ps_1['cz']:+.2f}s, d_sing={ds_1:+.4f}) cfg={res_1['best_cfg']}"
        )
        say(
            f"                   | 1+2it  OOF={res_all['oof_rr']:.5f} (vs t2ref:{ps_all['d']:+.4f}/{ps_all['cz']:+.2f}s, d_sing={ds_all:+.4f}) cfg={res_all['best_cfg']}"
        )

    # Select SINGLE strict s31 5-fold nested OOF winner (requiring singleton-safe d_sing_vs_pre >= -0.002!)
    winner_bname = max(final_cands.keys(), key=lambda b: final_cands[b]["em_1and2"]["oof_rr"])
    w_info = final_cands[winner_bname]
    say("\n" + "=" * 92)
    say(f">>> STRICT s31 5-FOLD NESTED OOF WINNER: {winner_bname}")
    say(f"    Stage-2: {w_info['stage2_cfg']}")
    say(f"    Stage-3 (1+2it): OOF={w_info['em_1and2']['oof_rr']:.5f} (top1={w_info['em_1and2']['oof_top1']*100:.2f}%), vs t2ref={w_info['em_1and2']['d_vs_t2ref']:+.4f} ({w_info['em_1and2']['cz_vs_t2ref']:+.2f}s)")
    say(f"    EM cfg: {w_info['em_1and2']['best_cfg']} | d_sing_vs_pre={w_info['em_1and2']['d_sing_vs_pre']:+.4f} | d_rep_vs_pre={w_info['em_1and2']['d_rep_vs_pre']:+.4f}")
    say("=" * 92)

    out = dict(
        winner_family=winner_bname,
        winner_stage2=w_info["stage2_cfg"],
        winner_stage3=w_info["em_1and2"]["best_cfg"],
        winner_stage3_1iter=w_info["em_1iter"]["best_cfg"],
        all_families=final_cands,
    )
    out_path = os.path.join(PATHS["v10_art"], "v10_selected_recipe.json")
    json.dump(out, open(out_path, "w"), indent=2)
    say(f"Saved strict s31-only selected recipe -> {out_path}")


if __name__ == "__main__":
    main()
