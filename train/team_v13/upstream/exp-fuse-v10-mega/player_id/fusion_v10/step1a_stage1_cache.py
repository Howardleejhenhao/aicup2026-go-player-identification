#!/usr/bin/env python3
"""Step 1a: Exact Baseline Parity Gate + Stage-1 Pre-Hubness CL (strict s31 5-fold OOF only).

Saves s31 Stage-1 OOF matrices to .bot/artifacts/exp-v10-fusion/s31_stage1_cache.npz
so Step 1b (Stage-2 Cross-Encoder + Stage-3 EM) runs fast with zero redundant CL fits.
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
    fit_cl_torch,
    sweep_hub_fast,
    apply_hub_fast,
    load_all_stylo_scores,
    build_stylo_composites,
    add_topK_delta,
    precompute_pool_graphs_weighted,
    apply_loo_soft_em_safe_batch,
    load_val_embeddings,
    get_em_spec,
    build_feature_matrix_val,
)


def topk_overlap(S_new, topK_ref, K=30):
    t_new = np.argpartition(-S_new, K, axis=1)[:, :K]
    hits = sum(len(set(t_new[i].tolist()) & set(topK_ref[i].tolist())) for i in range(S_new.shape[0]))
    return hits / (S_new.shape[0] * K)


def topk_union_coverage(S_new, topK_a, topK_b, K=30):
    t_new = np.argpartition(-S_new, K, axis=1)[:, :K]
    hits = sum(
        len(set(t_new[i].tolist()) & (set(topK_a[i].tolist()) | set(topK_b[i].tolist())))
        for i in range(S_new.shape[0])
    )
    return hits / (S_new.shape[0] * K)


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    os.makedirs(PATHS["v10_art"], exist_ok=True)

    assets = ValAssets(PATHS["rerank_cache"])
    s31 = load_or_build_split(
        assets, "seed31", 31, existing_cache=os.path.join(PATHS["rerank_cache"], "cache31.npz")
    )
    s32 = load_or_build_split(
        assets, "seed32", 32, existing_cache=os.path.join(PATHS["rerank_cache"], "cache32.npz")
    )
    splits = {"s31": s31, "s32": s32}

    t2 = np.load(os.path.join(PATHS["rerank_cache"], "track2_feats.npz"))
    S_raw = load_all_stylo_scores(PATHS["stylo_work"])
    for sn in ("s31", "s32"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))

    wp_v8 = json.load(open(os.path.join(PATHS["v8_art"], "v8_stylo_results.json")))["winner_params"]
    skeys_v8 = list(wp_v8["stylo_keys"])

    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    g4_vs = np.load(os.path.join(PATHS["g4_art"], "g4_val_scores.npz"))
    g4_ve = np.load(os.path.join(PATHS["g4_art"], "g4_val_embs.npz"))
    ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    ts_e = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_embs_f32.npz"))

    s1_v9 = np.load(os.path.join(PATHS["v9_cache"], "val_stage1_cache.npz"))
    g3_t1 = np.load(os.path.join(PATHS["v9_art"], "g3_modeB_val_logits.npz"))
    g3_t2 = np.load(os.path.join(PATHS["t2_art"], "g3_t2_val_logits.npz"))
    sl_z = np.load(os.path.join(PATHS["t2_art"], "shortlists_v8_v10.npz"))

    val_embs = load_val_embeddings(embs_z, g4_ve, ts_e)
    graphs_s31_v8 = precompute_pool_graphs_weighted(assets, s31, *get_em_spec("v8", val_embs))
    graphs_s31_v10 = precompute_pool_graphs_weighted(assets, s31, *get_em_spec("v10", val_embs))
    graphs_s32_v8 = precompute_pool_graphs_weighted(assets, s32, *get_em_spec("v8", val_embs))
    graphs_s32_v10 = precompute_pool_graphs_weighted(assets, s32, *get_em_spec("v10", val_embs))

    # =========================================================================
    # 1. EXACT PARITY GATE (< 1e-4 vs published references)
    # =========================================================================
    say("=== [1] EXACT BASELINE PARITY GATE ===")
    S31_v8_hub = sl_z["s31_v8_hub"].astype(np.float32)
    S32_v8_hub = sl_z["s32_v8_hub"].astype(np.float32)
    S31_v10_hub = sl_z["s31_v10_hub"].astype(np.float32)
    S32_v10_hub = sl_z["s32_v10_hub"].astype(np.float32)

    S31_v8_em = s1_v9["s31_S_v8em"].astype(np.float32)
    S32_v8_em = s1_v9["s32_S_v8em"].astype(np.float32)
    rr31_v8 = float(rr(S31_v8_em, s31.ans).mean())
    rr32_v8 = float(rr(S32_v8_em, s32.ans).mean())

    S31_v9 = apply_loo_soft_em_safe_batch(
        add_topK_delta(S31_v8_hub, g3_t1["s31_v8hub_top20"], g3_t1["s31_v8hub_logits"], g3_t1["s31_v8hub_Sv6_20"], "resid_z", 0.16, 1.05),
        graphs_s31_v8, 0.25, 0.65, 1.0, 2.5, 1,
    )
    S32_v9 = apply_loo_soft_em_safe_batch(
        add_topK_delta(S32_v8_hub, g3_t1["s32_v8hub_top20"], g3_t1["s32_v8hub_logits"], g3_t1["s32_v8hub_Sv6_20"], "resid_z", 0.16, 1.05),
        graphs_s32_v8, 0.25, 0.65, 1.0, 2.5, 1,
    )
    rr31_v9 = float(rr(S31_v9, s31.ans).mean())
    rr32_v9 = float(rr(S32_v9, s32.ans).mean())

    S31_t2ref = apply_loo_soft_em_safe_batch(
        add_topK_delta(
            add_topK_delta(S31_v10_hub, g3_t2["s31_v10hub_top30"], g3_t2["s31_v10hub_logits"], g3_t2["s31_v10hub_Stri_30"], "resid_z", 0.272, 0.70),
            g3_t1["s31_v8hub_top20"], g3_t1["s31_v8hub_logits"], g3_t1["s31_v8hub_Sv6_20"], "resid_z", 0.14, 0.75,
        ),
        graphs_s31_v10, 0.25, 0.65, 1.0, 2.5, 1,
    )
    S32_t2ref = apply_loo_soft_em_safe_batch(
        add_topK_delta(
            add_topK_delta(S32_v10_hub, g3_t2["s32_v10hub_top30"], g3_t2["s32_v10hub_logits"], g3_t2["s32_v10hub_Stri_30"], "resid_z", 0.272, 0.70),
            g3_t1["s32_v8hub_top20"], g3_t1["s32_v8hub_logits"], g3_t1["s32_v8hub_Sv6_20"], "resid_z", 0.14, 0.75,
        ),
        graphs_s32_v10, 0.25, 0.65, 1.0, 2.5, 1,
    )
    rr31_t2ref = float(rr(S31_t2ref, s31.ans).mean())
    rr32_t2ref = float(rr(S32_t2ref, s32.ans).mean())

    t2_ref_json = json.load(open(os.path.join(PATHS["t2_art"], "tier2_eval_results.json")))
    exp_v8 = t2_ref_json["baselines"]["v8_stylo"]["s32"]["all"]
    exp_v9 = t2_ref_json["baselines"]["v9_stylo_g3"]["s32"]["all"]
    exp_t2 = t2_ref_json["overall_winner_by_s31_oof"]["s32_frz"]
    assert abs(rr32_v8 - exp_v8) < 1e-4
    assert abs(rr32_v9 - exp_v9) < 1e-4
    assert abs(rr32_t2ref - exp_t2) < 1e-4
    say(f"  v8_stylo   : s31={rr31_v8:.6f} | s32={rr32_v8:.6f} (diff={abs(rr32_v8-exp_v8):.2e})")
    say(f"  v9_stylo_g3: s31={rr31_v9:.6f} | s32={rr32_v9:.6f} (diff={abs(rr32_v9-exp_v9):.2e})")
    say(f"  v10_t2_ref : s31={rr31_t2ref:.6f} | s32={rr32_t2ref:.6f} (diff={abs(rr32_t2ref-exp_t2):.2e})")
    say("  [EXACT PARITY GATE PASS]")

    r31_t2ref = rr(S31_t2ref, s31.ans)
    top30_v10 = g3_t2["s31_v10hub_top30"]
    top30_v8 = g3_t2["s31_v8hub_top30"]
    L31_t2_v10 = g3_t2["s31_v10hub_logits"]
    Stri31_v10 = g3_t2["s31_v10hub_Stri_30"]
    top20_v8 = g3_t1["s31_v8hub_top20"]
    L31_t1_v8 = g3_t1["s31_v8hub_logits"]
    Sv6_31_v8 = g3_t1["s31_v8hub_Sv6_20"]

    # =========================================================================
    # 2. STAGE-1 PRE-HUBNESS JOINT CL (STRICT s31 5-FOLD OOF ONLY!)
    # =========================================================================
    say("\n=== [2] STAGE-1 PRE-HUBNESS JOINT CL (strict s31 5-fold OOF ONLY) ===")
    stage1_specs = [
        ("A_v10_hub_ref", ["mix_cb"], [], 0.01),
        ("B_g4_3f_l01", ["plda", "mlp3_pool", "mlp3_cbcent"], [], 0.01),
        ("B_g4_3f_l03", ["plda", "mlp3_pool", "mlp3_cbcent"], [], 0.03),
        ("C_g4_ts1d_l01", ["mix_cb"], ["pool_plda_bal"], 0.01),
        ("C_g4_ts1d_l005", ["mix_cb"], ["pool_plda_bal"], 0.005),
        ("D_g4_ts4d_l01", ["mix_cb"], ["bal_l2", "both", "g2g", "pool_plda_bal"], 0.01),
        ("E_g4_3f_ts1d_l01", ["plda", "mlp3_pool", "mlp3_cbcent"], ["pool_plda_bal"], 0.01),
        ("F_g4_3f_ts4d_l01", ["plda", "mlp3_pool", "mlp3_cbcent"], ["bal_l2", "both", "g2g", "pool_plda_bal"], 0.01),
        ("G_g4_all5_ts1d_l01", ["mix_all5"], ["pool_plda_bal"], 0.01),
        (
            "H_g4_tspm_l01",
            ["mix_cb"],
            ["conv_tf_d192_s0_pool_plda_bal", "ecapa_tf_d192_s1_pool_plda_bal", "conv_tf_inv_d192_s2_pool_plda_bal", "pool_plda_bal"],
            0.01,
        ),
        (
            "J_g4_3f_tspm_l01",
            ["plda", "mlp3_pool", "mlp3_cbcent"],
            ["conv_tf_d192_s0_pool_plda_bal", "ecapa_tf_d192_s1_pool_plda_bal", "conv_tf_inv_d192_s2_pool_plda_bal", "pool_plda_bal"],
            0.01,
        ),
        ("K_g4_ts_eq1d_l01", ["mix_cb"], ["COMP_eq"], 0.01),
    ]

    s1_results = {}
    cache_arrays = {}

    for name, g4_keys, ts_keys, lam in stage1_specs:
        X31 = build_feature_matrix_val("s31", splits, t2, S_raw, skeys_v8, g4_vs, ts_s, g4_keys, ts_keys)
        S31_hub_oof = np.zeros((s31.N, s31.n_cand), np.float32)
        for fk in range(5):
            tr = np.flatnonzero(s31.fold != fk)
            te = np.flatnonzero(s31.fold == fk)
            wf = fit_cl_torch(X31[tr], s31.ans[tr], lam=lam, max_iter=50)
            Sr = np.einsum("ijk,k->ij", X31, wf).astype(np.float32)
            scf = float(Sr[tr].std(1).mean())
            alf, kff = sweep_hub_fast(Sr, len(s31.pools), tr, s31.ans[tr], scf)
            S31_hub_oof[te] = apply_hub_fast(Sr, len(s31.pools), alf, kff, scf)[te]

        # Fit once on all s31 (save params for downstream frozen s32 / test deploy ONLY AFTER selection!)
        w_all = fit_cl_torch(X31, s31.ans, lam=lam, max_iter=50)
        Sr_all = np.einsum("ijk,k->ij", X31, w_all).astype(np.float32)
        sc_all = float(Sr_all.std(1).mean())
        al_all, kf_all = sweep_hub_fast(Sr_all, len(s31.pools), np.arange(s31.N), s31.ans, sc_all)

        S31_em = apply_loo_soft_em_safe_batch(S31_hub_oof, graphs_s31_v10, 0.25, 0.65, 1.0, 2.5, 1)
        S31_ce = apply_loo_soft_em_safe_batch(
            add_topK_delta(
                add_topK_delta(S31_hub_oof, top30_v10, L31_t2_v10, Stri31_v10, "resid_z", 0.272, 0.70),
                top20_v8, L31_t1_v8, Sv6_31_v8, "resid_z", 0.14, 0.75,
            ),
            graphs_s31_v10, 0.25, 0.65, 1.0, 2.5, 1,
        )

        r_hub = float(rr(S31_hub_oof, s31.ans).mean())
        r_em = float(rr(S31_em, s31.ans).mean())
        r_ce_v = rr(S31_ce, s31.ans)
        r_ce = float(r_ce_v.mean())
        ps = paired_summary(r_ce_v, r31_t2ref, s31.sizes, s31.ans_player)
        r20 = float((np.argpartition(-S31_hub_oof, 20, axis=1)[:, :20] == s31.ans[:, None]).any(1).mean())
        r30 = float((np.argpartition(-S31_hub_oof, 30, axis=1)[:, :30] == s31.ans[:, None]).any(1).mean())
        ov_v10 = topk_overlap(S31_hub_oof, top30_v10, 30)
        ov_uni = topk_union_coverage(S31_hub_oof, top30_v10, top30_v8, 30)

        s1_results[name] = dict(
            g4_keys=g4_keys,
            ts_keys=ts_keys,
            lam=lam,
            dim=int(X31.shape[-1]),
            w_all=w_all.tolist(),
            scale_all=sc_all,
            hub_all=[float(al_all), float(kf_all)],
            s31_hub_oof=r_hub,
            s31_em_oof=r_em,
            s31_ce_ref_oof=r_ce,
            d_vs_t2ref=float(ps["d"]),
            cz_vs_t2ref=float(ps["cz"]),
            s31_r20=r20,
            s31_r30=r30,
            ov_top30_v10=ov_v10,
            ov_top30_union=ov_uni,
        )
        cache_arrays[name] = S31_hub_oof.astype(np.float32)
        say(
            f"  {name:18s} (D={X31.shape[-1]:2d}) | hub={r_hub:.4f} em={r_em:.4f} R@30={r30:.4f} | "
            f"ov(v10)={ov_v10*100:.1f}% ov(U)={ov_uni*100:.1f}% | +T2+T1_ref={r_ce:.4f} ({ps['d']:+.4f}, {ps['cz']:+.2f}s)"
        )

    cache_npz = os.path.join(PATHS["v10_art"], "s31_stage1_cache.npz")
    np.savez(cache_npz, **cache_arrays)
    summary_json = os.path.join(PATHS["v10_art"], "s31_stage1_summary.json")
    json.dump(
        dict(
            parity_gate=dict(
                v8_stylo=dict(s31=rr31_v8, s32=rr32_v8, ref=exp_v8),
                v9_stylo_g3=dict(s31=rr31_v9, s32=rr32_v9, ref=exp_v9),
                v10_t2_ref=dict(s31=rr31_t2ref, s32=rr32_t2ref, ref=exp_t2),
            ),
            stage1=s1_results,
        ),
        open(summary_json, "w"),
        indent=2,
    )
    say(f"Saved {cache_npz} ({os.path.getsize(cache_npz)/1e6:.1f} MB) and {summary_json}")


if __name__ == "__main__":
    main()
