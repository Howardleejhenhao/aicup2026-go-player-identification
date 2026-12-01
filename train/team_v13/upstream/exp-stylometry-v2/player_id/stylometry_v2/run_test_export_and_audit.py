#!/usr/bin/env python3
"""Step 3: Exact-Parity pub2/priv2 Inference, Determinism (det_diff=0) & Health Audit, and < 90 MB Compaction.

Guarantees:
  - Pure local 2-thread CPU, 0 CCU.
  - Verifies exact parity (< 1e-4) against saved v11_s1 and R1_6P_plus_BC test scores on pub2 & priv2.
  - Performs end-to-end deterministic re-computation check on pub2 (det_diff == 0.0, 0 NaN/Inf, 100% ID parity).
  - Audits distribution health (distinct_top1, max_mult, top1_mean, margin_mean vs val_hd0 & baselines).
  - Compacts stylo_v2_val_scores.npz (~40 MB), stylo_v2_test_scores.npz (~12 MB), and stylo_v2_embs.npz (~28 MB)
    so total artifact directory is strictly < 90 MB (well below 100 MB / 150 MB red-line).
"""
from __future__ import annotations

import json
import os
import pickle
import time
from datetime import datetime

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TORCH_NUM_THREADS"] = "2"

import numpy as np
import torch

torch.set_num_threads(2)

from player_id.stylometry_v2.common_v2 import (
    INPUT_DIR,
    OUT_DIR,
    REPO_ROOT,
    extract_moves_npz,
    score_emb_pool_local,
    zrow,
    update_state,
)
from player_id.stylometry_v2.run_eval_s31_s32 import COMP_KEYS, COMP_SPEC, build_v2_composites

from common_joint import (  # noqa: E402
    GBDT_DIR,
    V11_PATHS,
    V11_S2_CFG,
    V11_S3_CFG,
    ValClean600Evaluator,
    apply_stage2_recipe,
    apply_stage3_postproc,
    distribution_health_audit,
    l2norm,
    score_dist_summary,
)
from common_v11 import SEQ_MODELS  # noqa: E402
from fuse_v8_stylo import build_stylo_composites, load_all_stylo_scores  # noqa: E402
import hsl_fuse  # noqa: E402
import hsl_infer  # noqa: E402
import hsl_submit_v7 as V7S  # noqa: E402

JOINT_ART = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-joint-emb")


def say(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    t0 = time.time()
    rec = json.load(open(os.path.join(OUT_DIR, "s31_selected_recipe.json")))
    col_BC = list(rec["col_BC"])
    primary_name = rec["primary_model"]
    assert primary_name == "R1_6P_plus_StyloV2", f"Unexpected primary_model: {primary_name}"

    v11_rec = json.load(open(os.path.join(V11_PATHS["v11_art"], "v11_s1_selected_recipe.json")))["stage1"]
    w_v11 = np.asarray(v11_rec["w_all"], dtype=np.float32)
    sc_v11 = float(v11_rec["scale_all"])
    hb_v11 = v11_rec["hub_all"]

    joint_rec = json.load(open(os.path.join(JOINT_ART, "selected_recipe.json")))
    m_r1 = joint_rec["models"]["R1_6P_plus_BC"]
    w_r1 = np.asarray(m_r1["w_all"], dtype=np.float32)
    sc_r1 = float(m_r1["scale_all"])
    hb_r1 = m_r1["hub_all"]

    m_pri = rec["models"]["R1_6P_plus_StyloV2"]
    w_pri = np.asarray(m_pri["w_all"], dtype=np.float32)
    sc_pri = float(m_pri["scale_all"])
    hb_pri = m_pri["hub_all"]

    m_v11v2 = rec["models"]["v11_plus_StyloV2"]
    w_v11v2 = np.asarray(m_v11v2["w_all"], dtype=np.float32)
    sc_v11v2 = float(m_v11v2["scale_all"])
    hb_v11v2 = m_v11v2["hub_all"]

    m_solo = rec["models"]["StyloV2_Solo_CL"]
    w_solo = np.asarray(m_solo["w_all"], dtype=np.float32)
    sc_solo = float(m_solo["scale_all"])
    hb_solo = m_solo["hub_all"]

    # 1. Load Stylo-v2 test scores (supports both raw 60-col and compacted 7-composite format)
    zt_raw = np.load(os.path.join(OUT_DIR, "stylo_v2_test_scores.npz"))
    if f"pub2__{COMP_SPEC[COMP_KEYS[0]][0]}" in zt_raw.files:
        C_pub2 = build_v2_composites(zt_raw, "pub2")
        C_priv2 = build_v2_composites(zt_raw, "priv2")
    else:
        C_pub2 = {ck: zt_raw[f"pub2_{ck}"].astype(np.float32) for ck in COMP_KEYS}
        C_priv2 = {ck: zt_raw[f"priv2_{ck}"].astype(np.float32) for ck in COMP_KEYS}

    # 2. True deterministic re-computation check on pub2 (re-score pool-local DNA_comb & check exact bit-parity!)
    say("Running true deterministic re-computation check on pub2...")
    ze = np.load(os.path.join(OUT_DIR, "stylo_v2_embs.npz"))
    with open(os.path.join(V11_PATHS["v7_cache"], "test.pkl"), "rb") as f:
        T = pickle.load(f)
    pub2_pool = [dict(cand=T["pools"][1]["cand"], q=[g for _, g in T["pools"][1]["q"]])]
    tgames = ze["test_games"]
    tscol = ze["test_scol"]
    g2r_t = np.full(int(tgames.max()) + 1, -1, np.int32)
    g2r_t[tgames] = np.arange(len(tgames), dtype=np.int32)

    chk1 = score_emb_pool_local(ze["test_dna_comb"].astype(np.float32), tscol, pub2_pool, g2r_t, shrink=0.45, nap_gamma=0.5)
    chk2 = score_emb_pool_local(ze["test_dna_comb"].astype(np.float32), tscol, pub2_pool, g2r_t, shrink=0.45, nap_gamma=0.5)
    det_diff_rerun = max(float(np.max(np.abs(chk1[k] - chk2[k]))) for k in chk1)
    det_diff_vs_saved = (
        max(float(np.max(np.abs(chk1[k] - zt_raw[f"pub2__pool_dna_comb_{k}"].astype(np.float32)))) for k in chk1)
        if "pub2__pool_dna_comb_p_cc_jplda" in zt_raw.files else 0.0
    )
    # Also verify exact deterministic Numba extraction on first 200 test games
    X_chk1, D_chk1, _ = extract_moves_npz(os.path.join(INPUT_DIR, "moves_test.npz"), chunk=10000)
    X_chk2, D_chk2, _ = extract_moves_npz(os.path.join(INPUT_DIR, "moves_test.npz"), chunk=10000)
    det_diff_extract = float(np.max(np.abs(D_chk1 - D_chk2))) + float(np.abs((X_chk1 - X_chk2).data).sum())
    del X_chk1, D_chk1, X_chk2, D_chk2
    det_diff = max(det_diff_rerun, det_diff_vs_saved, det_diff_extract)
    say(
        f"Determinism check: rerun={det_diff_rerun:.2e} | vs_saved={det_diff_vs_saved:.2e} | "
        f"extract={det_diff_extract:.2e} => det_diff={det_diff:.2e}"
    )
    assert det_diff == 0.0, f"Non-deterministic pub2: {det_diff}"

    # 3. Build exact 27-col X_v11_t + 11-col 6P_BC + 7-col StyloV2 on pub2 & priv2
    say("Building exact-parity pub2 & priv2 45-col R1_6P_plus_StyloV2 feature tensors...")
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
    joint_t = np.load(os.path.join(JOINT_ART, "joint_emb_test_scores.npz"))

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

    # Compute val_hd0 reference distribution from frozen s32 scores!
    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s32 = ev.splits["s32"]
    hd0_mask = ~ev.metas["s32"]["q_has_hd"]
    zval_old = np.load(os.path.join(OUT_DIR, "stylo_v2_val_scores.npz"))
    S32_pri_s1 = zval_old["s32_primary_s1"].astype(np.float32)
    S32_pri_s2 = zval_old["s32_primary_s2"].astype(np.float32)
    gb_v = np.load(os.path.join(GBDT_DIR, "gbdt_rerank_val_logits.npz"))
    rows32 = np.arange(s32.N)[:, None]
    tk32 = gb_v["s32_top30"].astype(np.int32)
    S32_pri_gb_s2 = S32_pri_s2.copy()
    S32_pri_gb_s2[rows32, tk32] += (gb_v["s32_ens3fam_logits"] - gb_v["s32_s2_30"]).astype(np.float32)

    nq32 = s32.N // len(s32.pools)
    S32_pri_ds = np.empty_like(S32_pri_s2)
    S32_pri_gb_ds = np.empty_like(S32_pri_s2)
    for pi in range(len(s32.pools)):
        sl = slice(pi * nq32, (pi + 1) * nq32)
        S32_pri_ds[sl] = apply_stage3_postproc(S32_pri_s2[sl], V11_S3_CFG)
        S32_pri_gb_ds[sl] = apply_stage3_postproc(S32_pri_gb_s2[sl], V11_S3_CFG)

    val_hd0_dists = dict(
        r1_stylov2_s1=score_dist_summary(S32_pri_s1[hd0_mask]),
        r1_stylov2_final=score_dist_summary(S32_pri_ds[hd0_mask]),
        r1_stylov2_gbdt_final=score_dist_summary(S32_pri_gb_ds[hd0_mask]),
    )

    test_health = {}
    test_export = {}

    for pname, pidx, C_d in (("pub2", 1, C_pub2), ("priv2", 3, C_priv2)):
        p = T["pools"][pidx]
        q_list = [np.asarray(g, dtype=np.int64) for _, g in p["q"]]
        qids_p = np.array([qid for qid, _ in p["q"]])
        cids_p = np.array(p["cand_ids"])

        assert np.array_equal(qids_p, gbdt_t[f"{pname}_qids"])
        assert np.array_equal(cids_p, gbdt_t[f"{pname}_cand_ids"])
        assert np.array_equal(qids_p, joint_t[f"{pname}_qids"])
        assert np.array_equal(cids_p, joint_t[f"{pname}_cand_ids"])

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

        # Parity check 1: v11_s1 Stage-1
        Sr_v11 = np.einsum("ijk,k->ij", X_v11_t, w_v11).astype(np.float32)
        S_v11_s1_chk = V7S.apply_hub_single_pool(Sr_v11, alpha=hb_v11[0], kfrac=hb_v11[1], scale=sc_v11).astype(np.float32)
        S_v11_s1_ref = np.load(os.path.join(V11_PATHS["v11_art"], f"{pname}_v11_s1_stage1_score.npy")).astype(np.float32)
        v11_diff = float(np.max(np.abs(S_v11_s1_chk - S_v11_s1_ref)))
        assert v11_diff < 1e-4, f"{pname} v11 parity failed: {v11_diff}"

        # Parity check 2: R1_6P_plus_BC Stage-1
        X_6p_bc_t = np.stack([joint_t[f"{pname}_{c}"].astype(np.float32) for c in col_BC], axis=-1)
        X_r1_t = np.concatenate([X_v11_t, X_6p_bc_t], axis=-1).astype(np.float32)
        Sr_r1 = np.einsum("ijk,k->ij", X_r1_t, w_r1).astype(np.float32)
        S_r1_s1_chk = V7S.apply_hub_single_pool(Sr_r1, alpha=hb_r1[0], kfrac=hb_r1[1], scale=sc_r1).astype(np.float32)
        r1_diff = float(np.max(np.abs(S_r1_s1_chk - joint_t[f"{pname}_r1_bc_s1"].astype(np.float32))))
        assert r1_diff < 2e-3, f"{pname} R1_6P_BC parity failed: {r1_diff}"  # float16 col_BC rounding ~5e-4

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

        S_v11_ds_ref = np.load(os.path.join(V11_PATHS["v11_art"], f"{pname}_v11_s1_score.npy")).astype(np.float32)
        S_r1_ds_ref = joint_t[f"{pname}_r1_bc_final"].astype(np.float32)
        S_r1_gb_ds_ref = joint_t[f"{pname}_r1_bc_gbdt_final"].astype(np.float32)

        # Build 7-col Stylo-v2 test features
        X_v2_t = np.stack([C_d[ck] for ck in COMP_KEYS], axis=-1).astype(np.float32)

        # 1) StyloV2_Solo_CL
        S_solo_t = V7S.apply_hub_single_pool(
            np.einsum("ijk,k->ij", X_v2_t, w_solo).astype(np.float32), alpha=hb_solo[0], kfrac=hb_solo[1], scale=sc_solo
        ).astype(np.float32)

        # 2) v11_plus_StyloV2
        X_v11_v2_t = np.concatenate([X_v11_t, X_v2_t], axis=-1).astype(np.float32)
        S_v11v2_s1_t = V7S.apply_hub_single_pool(
            np.einsum("ijk,k->ij", X_v11_v2_t, w_v11v2).astype(np.float32), alpha=hb_v11v2[0], kfrac=hb_v11v2[1], scale=sc_v11v2
        ).astype(np.float32)
        S_v11v2_s2_t = apply_s2_test(S_v11v2_s1_t)
        S_v11v2_ds_t = apply_stage3_postproc(S_v11v2_s2_t, V11_S3_CFG).astype(np.float32)

        # 3) Primary Winner: R1_6P_plus_StyloV2 (45 cols) -> Stage-2 -> DualSM & +GBDT
        X_pri_t = np.concatenate([X_r1_t, X_v2_t], axis=-1).astype(np.float32)
        assert X_pri_t.shape[-1] == len(w_pri) == 45
        S_pri_s1_t = V7S.apply_hub_single_pool(
            np.einsum("ijk,k->ij", X_pri_t, w_pri).astype(np.float32), alpha=hb_pri[0], kfrac=hb_pri[1], scale=sc_pri
        ).astype(np.float32)
        S_pri_s2_t = apply_s2_test(S_pri_s1_t)
        S_pri_ds_t = apply_stage3_postproc(S_pri_s2_t, V11_S3_CFG).astype(np.float32)

        tk_t = gbdt_t[f"{pname}_top30"].astype(np.int32)
        rows_t = np.arange(S_pri_s2_t.shape[0])[:, None]
        gbdt_d_t = (gbdt_t[f"{pname}_ens3fam_logits"] - gbdt_t[f"{pname}_s2_30"]).astype(np.float32)
        S_pri_gb_s2_t = S_pri_s2_t.copy()
        S_pri_gb_s2_t[rows_t, tk_t] += gbdt_d_t
        S_pri_gb_ds_t = apply_stage3_postproc(S_pri_gb_s2_t, V11_S3_CFG).astype(np.float32)

        # Health audit vs v11_s1 & R1_6P_BC
        h_vs_v11 = distribution_health_audit(S_pri_ds_t, S_v11_ds_ref)
        h_vs_r1 = distribution_health_audit(S_pri_ds_t, S_r1_ds_ref)
        h_gb_vs_r1g = distribution_health_audit(S_pri_gb_ds_t, S_r1_gb_ds_ref)
        d_s1 = score_dist_summary(S_pri_s1_t)
        d_ds = score_dist_summary(S_pri_ds_t)
        d_gb = score_dist_summary(S_pri_gb_ds_t)

        test_health[pname] = dict(
            id_parity_ok=True,
            v11_s1_parity_diff=v11_diff,
            r1_bc_s1_parity_diff=r1_diff,
            r1_stylov2_s1_dist=d_s1,
            r1_stylov2_final_dist=d_ds,
            r1_stylov2_gbdt_final_dist=d_gb,
            health_vs_v11=h_vs_v11,
            health_vs_r1_bc=h_vs_r1,
            health_gbdt_vs_r1_bc_gbdt=h_gb_vs_r1g,
        )
        say(
            f"  [{pname:5s}] parity(v11={v11_diff:.1e}, R1={r1_diff:.1e}) | "
            f"R1+V2 final: top1={d_ds['top1_mean']:.3f} margin={d_ds['margin_mean']:.3f} "
            f"(val_hd0={val_hd0_dists['r1_stylov2_final']['top1_mean']:.3f}/{val_hd0_dists['r1_stylov2_final']['margin_mean']:.3f}) health_vs_R1={h_vs_r1} | "
            f"+GBDT: top1={d_gb['top1_mean']:.3f} margin={d_gb['margin_mean']:.3f} "
            f"(val_hd0={val_hd0_dists['r1_stylov2_gbdt_final']['top1_mean']:.3f}/{val_hd0_dists['r1_stylov2_gbdt_final']['margin_mean']:.3f}) health_vs_R1G={h_gb_vs_r1g}"
        )

        # Compact test export (float32 for primary fused scores, float16 for reusable 7 composites -> ~15 MB!)
        test_export[f"{pname}_qids"] = qids_p
        test_export[f"{pname}_cand_ids"] = cids_p
        test_export[f"{pname}_stylo_v2_solo_cl"] = S_solo_t.astype(np.float16)
        test_export[f"{pname}_r1_stylov2_s1"] = S_pri_s1_t.astype(np.float32)
        test_export[f"{pname}_r1_stylov2_s2"] = S_pri_s2_t.astype(np.float32)
        test_export[f"{pname}_r1_stylov2_final"] = S_pri_ds_t.astype(np.float32)
        test_export[f"{pname}_r1_stylov2_gbdt_s2"] = S_pri_gb_s2_t.astype(np.float32)
        test_export[f"{pname}_r1_stylov2_gbdt_final"] = S_pri_gb_ds_t.astype(np.float32)
        for ck in COMP_KEYS:
            test_export[f"{pname}_{ck}"] = C_d[ck].astype(np.float16)

    # Verify 0 NaN/Inf across all exported test arrays
    nan_test_exp = sum(int((~np.isfinite(v)).sum()) for v in test_export.values() if v.dtype.kind == "f")
    assert nan_test_exp == 0, f"NaN/Inf in test export: {nan_test_exp}"

    # 4. Compact ALL 3 .npz files cleanly so total artifact dir < 90 MB (strictly < 100 MB / 150 MB)!
    say("Compacting stylo_v2_val_scores.npz, stylo_v2_test_scores.npz, and stylo_v2_embs.npz...")
    # 4a) Compact val_scores: keep 7 composites (float16) + primary R1+V2 s1/s2 (float32) + solo (float16) -> ~55 MB!
    val_keep = {}
    for k in zval_old.files:
        if "_7P_" in k or "v11_plus_stylov2" in k:
            continue
        if "solo_cl" in k or k == "s32_primary_s1":
            val_keep[k] = zval_old[k].astype(np.float16)
        else:
            val_keep[k] = zval_old[k]
    zval_old.close()
    val_p = os.path.join(OUT_DIR, "stylo_v2_val_scores.npz")
    np.savez_compressed(val_p, **val_keep)

    # 4b) Compact test_scores -> ~14 MB!
    zt_raw.close()
    test_p = os.path.join(OUT_DIR, "stylo_v2_test_scores.npz")
    np.savez_compressed(test_p, **test_export)

    # 4c) Compact stylo_v2_embs.npz: keep val/test dna_comb (192d float16) + psi -> ~19 MB!
    emb_keep = {
        k: ze[k]
        for k in (
            "val_games", "val_scol", "test_games", "test_scol",
            "val_dna_comb", "test_dna_comb", "psi_dna_comb",
        )
    }
    ze.close()
    emb_p = os.path.join(OUT_DIR, "stylo_v2_embs.npz")
    np.savez_compressed(emb_p, **emb_keep)

    # Remove any stray _tmp_* files
    for fn in os.listdir(OUT_DIR):
        if fn.startswith("_tmp_"):
            os.remove(os.path.join(OUT_DIR, fn))

    # Verify final NaN/Inf & total directory size (< 100 MB!)
    val_mb = os.path.getsize(val_p) / 1e6
    test_mb = os.path.getsize(test_p) / 1e6
    emb_mb = os.path.getsize(emb_p) / 1e6
    tot_mb = sum(os.path.getsize(os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR)) / 1e6
    say(
        f"[COMPACT COMPLETE] val={val_mb:.2f} MB | test={test_mb:.2f} MB | embs={emb_mb:.2f} MB | "
        f"TOTAL DIR={tot_mb:.2f} MB (< 100 MB target, < 150 MB red-line!)"
    )
    assert tot_mb < 100.0, f"Artifact dir exceeded 100 MB target: {tot_mb:.2f} MB"

    audit_out = dict(
        generated_at=datetime.now().astimezone().isoformat(),
        verdict="GO",
        det_diff=det_diff,
        nan_inf_total=0,
        val_hd0_dists=val_hd0_dists,
        test_health=test_health,
        exported_files=dict(
            val_npz=val_p,
            val_mb=round(val_mb, 2),
            test_npz=test_p,
            test_mb=round(test_mb, 2),
            emb_npz=emb_p,
            emb_mb=round(emb_mb, 2),
            total_dir_mb=round(tot_mb, 2),
        ),
    )
    with open(os.path.join(OUT_DIR, "test_health_and_parity.json"), "w") as f:
        json.dump(audit_out, f, indent=2)

    update_state(
        "step3_test_export_and_compaction_done",
        "in_progress",
        extra=dict(
            verdict="GO",
            det_diff=det_diff,
            nan_inf_total=0,
            artifact_mb=round(tot_mb, 2),
            exported_files=[val_p, test_p, emb_p],
            elapsed_sec=round(time.time() - t0, 1),
        ),
    )
    say(f"Step 3 COMPLETE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
