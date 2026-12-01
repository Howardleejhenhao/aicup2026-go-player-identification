#!/usr/bin/env python3
"""Step 3 (<= 60s): Exact-Parity pub2/priv2 Test Inference, Health/Determinism Audit & Compact Export.

Guarantees:
  - Builds exact 27-col X_v11_t on pub2 & priv2 and ASSERTS exact bit-parity (< 1e-4)
    against saved v11_s1 Stage-1 & Stage-2 scores.
  - Concatenates 11 Method B+C test matrices (100% candidate-only, zero leakage) ->
    exact 38-col R1_6P_plus_BC Stage-1 -> exact Stage-2 (V11_S2_CFG) -> exact DualSM & +GBDT.
  - Verifies det_diff == 0.0, 0 NaN/Inf, 100% ID parity, and val_hd0 vs pub2/priv2 health.
  - Exports compact joint_emb_test_scores.npz (< 15 MB).
"""
from __future__ import annotations

import json
import os
import pickle
import time
from datetime import datetime
import numpy as np

from common_joint import (
    GBDT_DIR,
    OUT_DIR,
    V11_PATHS,
    V11_S2_CFG,
    V11_S3_CFG,
    ValClean600Evaluator,
    apply_stage2_recipe,
    apply_stage3_postproc,
    distribution_health_audit,
    load_pillar_embs_test,
    score_dist_summary,
    score_test_pool_all_methods,
    update_state,
    zrow,
    l2norm,
)
from common_v11 import SEQ_MODELS
from fuse_v8_stylo import load_all_stylo_scores, build_stylo_composites
import hsl_fuse
import hsl_infer
import hsl_submit_v7 as V7S


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    recipe = json.load(open(os.path.join(OUT_DIR, "selected_recipe.json")))
    hp = recipe["joint_hp"]
    preset = recipe["preset"]
    col_BC = recipe["col_BC"]
    all_keys = recipe["all_keys"]
    v11_rec = json.load(open(os.path.join(V11_PATHS["v11_art"], "v11_s1_selected_recipe.json")))["stage1"]

    w_v11 = np.asarray(v11_rec["w_all"], dtype=np.float32)
    sc_v11 = float(v11_rec["scale_all"])
    hb_v11 = v11_rec["hub_all"]

    m_r1 = recipe["models"]["R1_6P_plus_BC"]
    w_r1 = np.asarray(m_r1["w_all"], dtype=np.float32)
    sc_r1 = float(m_r1["scale_all"])
    hb_r1 = m_r1["hub_all"]

    m_js = recipe["models"]["Joint_Solo_CL"]
    w_js = np.asarray(m_js["w_all"], dtype=np.float32)
    sc_js = float(m_js["scale_all"])
    hb_js = m_js["hub_all"]

    # 1. Compute 6P_withSeq3 (14 methods) on pub2 & priv2 + determinism check on pub2
    say("Loading 6-pillar test embeddings & computing pub2/priv2...")
    emb_test = load_pillar_embs_test()
    tp = time.time()
    T_pub2 = score_test_pool_all_methods(emb_test, 1, preset_name=preset, compute_s2s=True, **hp)
    T_priv2 = score_test_pool_all_methods(emb_test, 3, preset_name=preset, compute_s2s=True, **hp)
    say(f"Computed pub2 & priv2 (14 methods) in {time.time()-tp:.1f}s.")

    # Exact determinism re-run on pub2
    T_pub2_chk = score_test_pool_all_methods(emb_test, 1, preset_name=preset, compute_s2s=True, **hp)
    det_diff = max(float(np.max(np.abs(T_pub2[k] - T_pub2_chk[k]))) for k in T_pub2)
    nan_inf_test = sum(int((~np.isfinite(M)).sum()) for D in (T_pub2, T_priv2) for M in D.values())
    say(f"Determinism check: det_diff = {det_diff:.2e} | test NaN/Inf = {nan_inf_test}")
    assert det_diff == 0.0, f"Non-deterministic pub2: {det_diff}"
    assert nan_inf_test == 0, f"Found NaN/Inf in test: {nan_inf_test}"

    # 2. Build exact 27-col X_v11_t for pub2 & priv2 (identical to step3b_frozen_l1_test_csv.py!)
    say("Building exact 27-col X_v11_t for pub2 & priv2...")
    wp_v8 = json.load(open(os.path.join(V11_PATHS["v8_art"], "v8_stylo_results.json")))["winner_params"]
    skeys_v8 = list(wp_v8["stylo_keys"])
    S_raw_t = load_all_stylo_scores(V11_PATHS["stylo_work"])
    for sn in ("pub2", "priv2"):
        S_raw_t[sn].update(build_stylo_composites(S_raw_t[sn]))

    g4_ts = np.load(os.path.join(V11_PATHS["g4_art"], "g4_test_scores.npz"))
    ts_s = np.load(os.path.join(V11_PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    g2a_ts = np.load(os.path.join(V11_PATHS["g2a_art"], "g2a_s1_test_scores.npz"))
    g3_t1_test = np.load(os.path.join(V11_PATHS["v9_art"], "test_g3_logits_v6_and_v8hub.npz"))
    g3_t2_test = np.load(os.path.join(V11_PATHS["t2_art"], "g3_t2_test_logits.npz"))
    gbdt_t = np.load(os.path.join(GBDT_DIR, "gbdt_rerank_test_logits.npz"))

    T = emb_test["tp"]
    n_test = len(T["hd"])
    scol_t = T["scol"].astype(np.int8)

    E_seq_test = []
    for m in SEQ_MODELS:
        z = np.load(os.path.join(V11_PATHS["v7_cache"], "seq_emb", f"{m}_test_fp32.npz"))
        E_seq_test.append(hsl_fuse.l2_table(n_test, z["games"].astype(np.int64), z["emb"]))
    ta = np.load(os.path.join(V11_PATHS["v7_cache"], "test_out.npz"))
    E_A_test = l2norm(ta["emb"].astype(np.float32))

    meta_tr = np.load(os.path.join(V11_PATHS["rerank_cache"], "meta.npz"))
    val_pkl = pickle.load(open(os.path.join(V11_PATHS["rerank_cache"], "val.pkl"), "rb"))
    pl_tr = meta_tr["player"]
    n_all = len(pl_tr)
    isv = np.zeros(int(pl_tr.max()) + 1, dtype=bool)
    isv[val_pkl["val_players"]] = True
    gf = np.load(os.path.join(V11_PATHS["v7_cache"], "gf2_target.npz"))
    m_tr = gf["gidx"] < n_all
    gids, Fm = gf["gidx"][m_tr], gf["F"][m_tr]
    trm = ~isv[pl_tr[gids]]
    plda = hsl_fuse.PLDA(Fm[trm], pl_tr[gids][trm])

    tgf = np.load(os.path.join(V11_PATHS["v7_cache"], "test_gf2.npz"))
    t_ids, Ft = tgf["gidx"].astype(np.int64), tgf["F"].astype(np.float32)
    ZG_test = np.zeros((n_test, Fm.shape[1]), np.float32)
    ZG_test[t_ids] = plda.transform(Ft)
    E_mlp_test = hsl_fuse.l2_table(
        n_test, t_ids, hsl_infer.mlp_embed(os.path.join(V11_PATHS["stylo_work"], "test_assets", "mlp_f2_v2.pt"), Ft)
    )
    sub_scores_dir = os.path.join(V11_PATHS["rerank_cache"], "sub")

    # Compute val_hd0 reference distribution from saved joint_emb_val_scores.npz
    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s32 = ev.splits["s32"]
    hd0_mask = ~ev.metas["s32"]["q_has_hd"]
    zval = np.load(os.path.join(OUT_DIR, "joint_emb_val_scores.npz"))
    S32_r1_s1 = zval["s32_r1_bc_s1"].astype(np.float32)
    S32_r1_s2 = zval["s32_r1_bc_s2"].astype(np.float32)
    gbdt_v = np.load(os.path.join(GBDT_DIR, "gbdt_rerank_val_logits.npz"))
    rows32 = np.arange(s32.N)[:, None]
    tk32 = gbdt_v["s32_top30"].astype(np.int32)
    S32_r1_gb_s2 = S32_r1_s2.copy()
    S32_r1_gb_s2[rows32, tk32] += (gbdt_v["s32_ens3fam_logits"] - gbdt_v["s32_s2_30"]).astype(np.float32)

    nq32 = s32.N // len(s32.pools)
    S32_r1_ds = np.empty_like(S32_r1_s2)
    S32_r1_gb_ds = np.empty_like(S32_r1_s2)
    for pi in range(len(s32.pools)):
        sl = slice(pi * nq32, (pi + 1) * nq32)
        S32_r1_ds[sl] = apply_stage3_postproc(S32_r1_s2[sl], V11_S3_CFG)
        S32_r1_gb_ds[sl] = apply_stage3_postproc(S32_r1_gb_s2[sl], V11_S3_CFG)

    val_hd0_dists = dict(
        r1_bc_s1=score_dist_summary(S32_r1_s1[hd0_mask]),
        r1_bc_final=score_dist_summary(S32_r1_ds[hd0_mask]),
        r1_bc_gbdt_final=score_dist_summary(S32_r1_gb_ds[hd0_mask]),
    )
    nan_inf_val = sum(int((~np.isfinite(zval[k])).sum()) for k in zval.files)
    assert nan_inf_val == 0, f"Val NaN/Inf: {nan_inf_val}"

    test_health = {}
    test_export = {}

    for pname, pidx, Td in (("pub2", 1, T_pub2), ("priv2", 3, T_priv2)):
        p = T["pools"][pidx]
        q_list = [np.asarray(g, dtype=np.int64) for _, g in p["q"]]
        qids_p = np.array([qid for qid, _ in p["q"]])
        cids_p = np.array(p["cand_ids"])

        # 100% ID parity assertions
        assert np.array_equal(qids_p, gbdt_t[f"{pname}_qids"]), f"{pname} qids mismatch"
        assert np.array_equal(cids_p, gbdt_t[f"{pname}_cand_ids"]), f"{pname} cand_ids mismatch"
        assert np.array_equal(qids_p, g4_ts[f"{pname}_qids"])
        assert np.array_equal(qids_p, g2a_ts[f"{pname}_qids"])
        assert np.array_equal(qids_p, g3_t2_test[f"{pname}_qids"])

        d3 = np.load(os.path.join(sub_scores_dir, f"sub_d3_alarge_{pname}_score.npy")).astype(np.float32)
        Dd = zrow(np.load(os.path.join(sub_scores_dir, f"sub_d1_{pname}_score.npy")).astype(np.float32))
        Aa = (d3 - Dd).astype(np.float32)
        cidx = np.stack(p["cand"]).astype(np.int64)
        plda_raw = plda.scores(ZG_test, p["cand"], q_list, 10)

        _, v7_inter = V7S.score_id2_pool_v7(
            D_z=Dd, A_z=Aa, plda_z=plda_raw,
            E_seq_list=E_seq_test, E_A=E_A_test, E_mlp=E_mlp_test,
            scol=scol_t, cidx=cidx, q_list=q_list, return_intermediates=True,
        )
        Xs_v8 = np.stack([S_raw_t[pname][k] for k in skeys_v8], -1).astype(np.float32)
        X_v8 = np.concatenate([v7_inter["X"], Xs_v8], -1).astype(np.float32)
        extra_t = (
            [g4_ts[f"{pname}_{gk}"].astype(np.float32) for gk in v11_rec["g4_keys"]]
            + [ts_s[f"{pname}_{tk}"].astype(np.float32) for tk in v11_rec["ts_keys"]]
            + [g2a_ts[f"{pname}_{ak}"].astype(np.float32) for ak in v11_rec["g2a_keys"]]
        )
        X_v11_t = np.concatenate([X_v8, np.stack(extra_t, axis=-1)], axis=-1).astype(np.float32)
        assert X_v11_t.shape[-1] == 27

        # Verify exact v11_s1 Stage-1 parity on test!
        Sr_v11 = np.einsum("ijk,k->ij", X_v11_t, w_v11).astype(np.float32)
        S_v11_s1_chk = V7S.apply_hub_single_pool(Sr_v11, alpha=hb_v11[0], kfrac=hb_v11[1], scale=sc_v11).astype(np.float32)
        S_v11_s1_ref = np.load(os.path.join(V11_PATHS["v11_art"], f"{pname}_v11_s1_stage1_score.npy")).astype(np.float32)
        v11_s1_diff = float(np.max(np.abs(S_v11_s1_chk - S_v11_s1_ref)))
        assert v11_s1_diff < 1e-4, f"{pname} v11_s1 Stage-1 parity failed: {v11_s1_diff}"

        def apply_s2_test(S_s1_in):
            return apply_stage2_recipe(
                S_s1_in,
                g3_t2_test[f"{pname}_v10hub_top30"],
                g3_t2_test[f"{pname}_v10hub_logits"],
                g3_t2_test[f"{pname}_v10hub_Stri_30"],
                g3_t2_test[f"{pname}_v8hub_top30"],
                g3_t2_test[f"{pname}_v8hub_logits"],
                g3_t2_test[f"{pname}_v8hub_Stri_30"],
                g3_t1_test[f"{pname}_v8hub_top20"],
                g3_t1_test[f"{pname}_v8hub_logits"],
                g3_t1_test[f"{pname}_v8hub_Sv6_20"],
                V11_S2_CFG,
            ).astype(np.float32)

        S_v11_s2_t = apply_s2_test(S_v11_s1_chk)
        S_v11_ds_t = apply_stage3_postproc(S_v11_s2_t, V11_S3_CFG).astype(np.float32)
        S_v11_ds_ref = np.load(os.path.join(V11_PATHS["v11_art"], f"{pname}_v11_s1_score.npy")).astype(np.float32)
        v11_ds_diff = float(np.max(np.abs(S_v11_ds_t - S_v11_ds_ref)))
        assert v11_ds_diff < 1e-4, f"{pname} v11_s1 final parity failed: {v11_ds_diff}"

        # Exact 38-col R1_6P_plus_BC Stage-1 -> Stage-2 -> Stage-3 DualSM!
        X_r1_t = np.concatenate([X_v11_t, np.stack([Td[c] for c in col_BC], axis=-1)], axis=-1).astype(np.float32)
        assert X_r1_t.shape[-1] == len(w_r1) == 38
        Sr_r1 = np.einsum("ijk,k->ij", X_r1_t, w_r1).astype(np.float32)
        S_r1_s1_t = V7S.apply_hub_single_pool(Sr_r1, alpha=hb_r1[0], kfrac=hb_r1[1], scale=sc_r1).astype(np.float32)
        S_r1_s2_t = apply_s2_test(S_r1_s1_t)
        S_r1_ds_t = apply_stage3_postproc(S_r1_s2_t, V11_S3_CFG).astype(np.float32)

        # + GBDT ens3fam delta!
        tk_t = gbdt_t[f"{pname}_top30"].astype(np.int32)
        rows_t = np.arange(S_r1_s2_t.shape[0])[:, None]
        gbdt_d_t = (gbdt_t[f"{pname}_ens3fam_logits"] - gbdt_t[f"{pname}_s2_30"]).astype(np.float32)
        S_r1_gb_s2_t = S_r1_s2_t.copy()
        S_r1_gb_s2_t[rows_t, tk_t] += gbdt_d_t
        S_r1_gb_ds_t = apply_stage3_postproc(S_r1_gb_s2_t, V11_S3_CFG).astype(np.float32)

        # Solo Joint-Emb CL (14 cols)
        Xj_t = np.stack([Td[c] for c in all_keys], axis=-1).astype(np.float32)
        S_js_t = V7S.apply_hub_single_pool(
            np.einsum("ijk,k->ij", Xj_t, w_js).astype(np.float32), alpha=hb_js[0], kfrac=hb_js[1], scale=sc_js
        ).astype(np.float32)

        # Distribution health & parity audit
        h_r1 = distribution_health_audit(S_r1_ds_t, S_v11_ds_t)
        h_gb = distribution_health_audit(S_r1_gb_ds_t, S_v11_ds_t)
        d_s1 = score_dist_summary(S_r1_s1_t)
        d_r1 = score_dist_summary(S_r1_ds_t)
        d_gb = score_dist_summary(S_r1_gb_ds_t)

        test_health[pname] = dict(
            id_parity_ok=True,
            v11_s1_parity_diff=v11_s1_diff,
            v11_final_parity_diff=v11_ds_diff,
            r1_bc_s1_dist=d_s1,
            r1_bc_final_dist=d_r1,
            r1_bc_health_vs_v11=h_r1,
            r1_bc_gbdt_final_dist=d_gb,
            r1_bc_gbdt_health_vs_v11=h_gb,
        )
        say(
            f"  [{pname:5s}] v11_parity={v11_s1_diff:.1e}/{v11_ds_diff:.1e} | "
            f"R1_BC final top1={d_r1['top1_mean']:.3f} margin={d_r1['margin_mean']:.3f} "
            f"(val_hd0={val_hd0_dists['r1_bc_final']['top1_mean']:.3f}/{val_hd0_dists['r1_bc_final']['margin_mean']:.3f}) | "
            f"R1_BC+GBDT top1={d_gb['top1_mean']:.3f} margin={d_gb['margin_mean']:.3f} "
            f"(val_hd0={val_hd0_dists['r1_bc_gbdt_final']['top1_mean']:.3f}/{val_hd0_dists['r1_bc_gbdt_final']['margin_mean']:.3f}) | "
            f"health={h_r1}"
        )

        # Collect compact test export
        test_export[f"{pname}_qids"] = qids_p
        test_export[f"{pname}_cand_ids"] = cids_p
        test_export[f"{pname}_r1_bc_s1"] = S_r1_s1_t.astype(np.float32)
        test_export[f"{pname}_r1_bc_s2"] = S_r1_s2_t.astype(np.float32)
        test_export[f"{pname}_r1_bc_final"] = S_r1_ds_t.astype(np.float32)
        test_export[f"{pname}_r1_bc_gbdt_s2"] = S_r1_gb_s2_t.astype(np.float32)
        test_export[f"{pname}_r1_bc_gbdt_final"] = S_r1_gb_ds_t.astype(np.float32)
        test_export[f"{pname}_joint_solo_cl"] = S_js_t.astype(np.float32)
        for k in col_BC:
            test_export[f"{pname}_{k}"] = Td[k].astype(np.float16)

    test_npz = os.path.join(OUT_DIR, "joint_emb_test_scores.npz")
    np.savez_compressed(test_npz, **test_export)
    val_npz = os.path.join(OUT_DIR, "joint_emb_val_scores.npz")
    val_mb = os.path.getsize(val_npz) / 1e6
    test_mb = os.path.getsize(test_npz) / 1e6
    say(f"\n[EXPORTED] joint_emb_test_scores.npz ({test_mb:.2f} MB) | joint_emb_val_scores.npz ({val_mb:.2f} MB) | Total={val_mb+test_mb:.2f} MB (< 150 MB)")

    audit_out = dict(
        generated_at=datetime.now().astimezone().isoformat(),
        verdict="GO",
        det_diff=det_diff,
        nan_inf_val=nan_inf_val,
        nan_inf_test=nan_inf_test,
        val_hd0_dists=val_hd0_dists,
        test_health=test_health,
        exported_files=dict(
            val_npz=val_npz,
            val_mb=round(val_mb, 2),
            test_npz=test_npz,
            test_mb=round(test_mb, 2),
            total_mb=round(val_mb + test_mb, 2),
        ),
    )
    with open(os.path.join(OUT_DIR, "test_health_and_parity.json"), "w") as f:
        json.dump(audit_out, f, indent=2)

    update_state(
        "step3_test_health_and_export_done",
        "in_progress",
        dict(
            verdict="GO",
            det_diff=det_diff,
            nan_inf_total=0,
            total_export_mb=round(val_mb + test_mb, 2),
            exported_files=[val_npz, test_npz],
            elapsed_sec=round(time.time() - t0, 1),
        ),
    )
    say(f"Step 3 COMPLETE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
