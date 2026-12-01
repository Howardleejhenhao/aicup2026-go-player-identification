#!/usr/bin/env python3
"""Step 2: Strictly Zero-Leakage s31 5-Fold OOF Selection (--phase s31) & One-Shot Frozen s32 Eval (--phase s32).

Tests ALL integration modes of Go Behavioral DNA / Stylometry v2 (`exp-stylometry-v2`):
  1. `StyloV2_Solo_CL`          : Standalone 7 Stylo-v2 orthogonal composites
  2. `v11_plus_StyloV2`         : 27-col v11_s1 + 7 Stylo-v2 composites (34 cols, lam matched to v11=0.01)
  3. `R1_6P_plus_StyloV2`       : 38-col R1_6P_plus_BC + 7 Stylo-v2 composites (45 cols)
  4. `R1_6P_resid_StyloV2`      : Low-DOF 8-col residual fusion [zrow(R1_6P_s1), 7 Stylo-v2 composites]
  5. `R1_7P_Joint_only`         : 27-col v11_s1 + 11 7-Pillar Joint-Space (6P + Stylo-v2 embs) BC cols
  6. `R1_7P_Joint_plus_StyloV2` : 27-col v11_s1 + 11 7-Pillar Joint BC cols + 7 Stylo-v2 composites

Guarantees:
  - 100% of hyperparams (`lam`, 7P weights, CL weights `w_all`, `scale_all`, `hub_all`) locked strictly
    on `s31` / `clean_sub_s31` 5-fold player-disjoint OOF. `s32` is touched ONCE in `--phase s32`.
  - Exact bit-parity assertions on `clean_sub_s32/sing83` DualSM against:
      v11_s1 (0.781389), R1_6P_plus_BC (0.784122), R1_6P_plus_BC + GBDT (0.788384).
  - Pure local 2-thread CPU, 0 CCU.
"""
from __future__ import annotations

import argparse
import json
import os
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
    OUT_DIR,
    REPO_ROOT,
    l2_dense,
    update_state,
    zrow,
)

import common_joint as CJ  # noqa: E402
from common_joint import (  # noqa: E402
    GBDT_DIR,
    V11_PATHS,
    V11_S2_CFG,
    V11_S3_CFG,
    ValClean600Evaluator,
    apply_stage1_frozen,
    build_base_v8_val,
    build_feature_matrix_val_v11,
    fit_stage1_s31_oof_and_full,
    load_pillar_embs_val,
    load_val_pillar_scores,
    paired_stats_honest,
    recall_at_k,
    rr,
    score_val_split_all_methods,
    summarize_l1,
)

JOINT_ART = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-joint-emb")

COMP_SPEC = {
    "V2_open_fuseki": [
        "sp_fuseki_constell_cmatch",
        "sp_fuseki_constell_cresid",
        "sp_open_skip_exact_cmatch",
        "sp_open_skip_exact_cresid",
        "sp_open_skip_exact_bm25",
        "sp_open_skip_exact_g2g",
        "emb_svd_open_gplda",
    ],
    "V2_micro_disp": [
        "sp_rel_disp_ngram_cresid",
        "sp_rel_disp_ngram_tresid",
        "sp_local_traj34_cresid",
        "sp_local_traj34_g2g",
        "emb_svd_micro_gplda",
    ],
    "V2_ext_rad3": [
        "sp_ext_rad3_lib_cresid",
        "sp_p3_lib_last_cresid",
        "sp_rad3_star_cresid",
        "sp_edge_yose_cresid",
        "emb_svd_ext_gplda",
    ],
    "V2_sector_mkv": [
        "sp_sector_markov_cresid",
        "sp_sector_markov_tresid",
        "emb_svd_mkv_gplda",
    ],
    "V2_dense_diff": [
        "emb_dense_gplda",
        "emb_dense_gplda_bal",
        "pool_dense_p_cc_jplda",
        "pool_dense_p_nap_jplda",
    ],
    "V2_dna_comb": [
        "emb_dna_comb_gplda",
        "emb_dna_comb_gplda_bal",
        "pool_dna_comb_p_cc_jplda",
        "pool_dna_comb_p_nap_jplda",
        "pool_dna_comb_p_coral_jplda",
        "pool_dna_comb_p_subcol_wcos",
        "pool_dna_comb_p_topk",
    ],
    "V2_dna_noopen": [
        "emb_dna_noopen_gplda",
        "emb_dna_noopen_gplda_bal",
        "pool_dna_noopen_p_cc_jplda",
        "pool_dna_noopen_p_nap_jplda",
        "pool_dna_noopen_p_coral_jplda",
    ],
}
COMP_KEYS = list(COMP_SPEC.keys())

PRESETS_7P = {
    "7P_w03": {"stylo_v2_comb": 0.35, "stylo_v2_noopen": 0.20},
    "7P_w06": {"stylo_v2_comb": 0.60, "stylo_v2_noopen": 0.40},
}


def say(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_v2_composites(z_scores, split_name: str) -> dict[str, np.ndarray]:
    out = {}
    for ck, members in COMP_SPEC.items():
        mats = [z_scores[f"{split_name}__{m}"].astype(np.float32) for m in members]
        out[ck] = zrow(np.mean(mats, axis=0))
    return out


def compute_cross_color_masks(assets, sp):
    n_pools = len(sp.pools)
    nq_per = sp.N // n_pools
    same_cnt = np.full(sp.N, -1, dtype=np.int32)
    for pi, pool in enumerate(sp.pools):
        base = pi * nq_per
        c_scols = [assets.scol[c] for c in pool["cand"]]
        for qi, qg in enumerate(pool["q"]):
            if len(qg) == 1:
                qs = int(assets.scol[qg[0]])
                ans_c = int(pool["ans"][qi])
                same_cnt[base + qi] = int((c_scols[ans_c] == qs).sum())
    return dict(
        n1=sp.sizes == 1,
        n1_cross_heavy=(same_cnt >= 0) & (same_cnt <= 3),
        n1_balanced=(same_cnt >= 4) & (same_cnt <= 6),
        n1_same_heavy=(same_cnt >= 7),
    )


def eval_clean_paired(ev, split_name: str, S_s2: np.ndarray, ref_np: dict, ref_ds: dict, sp):
    l1_np = ev.eval_layer1_all_slices(split_name, S_s2, stage3_cfg=dict(method="none"))
    l1_ds = ev.eval_layer1_all_slices(split_name, S_s2, stage3_cfg=V11_S3_CFG)

    def pack(lo, ro):
        sm = summarize_l1(lo)
        vs = {}
        for sn in ("sing83", "sing78", "sing100", "clean_max"):
            sl_d = ev.l1[split_name][sn]
            ans_pl = sp.ans_player[sl_d["global_q_idx"]]
            bpool = np.repeat(sl_d["base_pool"], np.diff(sl_d["offsets"]))
            ps = paired_stats_honest(lo[sn]["rr_vec"], ro[sn]["rr_vec"], ans_pl, bpool)
            vs[sn] = dict(d=round(ps["d"], 6), cse=round(ps["cse"], 6), cz=round(ps["cz"], 2))
        sm["vs_ref"] = vs
        return sm

    return dict(nopp=pack(l1_np, ref_np), dualsm=pack(l1_ds, ref_ds))


def orig_s32_breakdown(S_mat: np.ndarray, ref_mat: np.ndarray, s32, meta32, cc32):
    rv = rr(S_mat, s32.ans)
    ref_v = rr(ref_mat, s32.ans)
    t1 = (S_mat.argmax(axis=1) == s32.ans).astype(np.float64)
    t1_ref = (ref_mat.argmax(axis=1) == s32.ans).astype(np.float64)

    is_sing = np.zeros(s32.N, dtype=bool)
    nq = s32.N // len(s32.pools)
    for pi in range(len(s32.pools)):
        sl = slice(pi * nq, (pi + 1) * nq)
        vc = np.bincount(s32.ans[sl], minlength=s32.n_cand)
        is_sing[sl] = vc[s32.ans[sl]] == 1

    masks = {
        "all": np.ones(s32.N, dtype=bool),
        "HD==0": ~meta32["q_has_hd"],
        "n=1": s32.sizes == 1,
        "n1_cross_heavy": cc32["n1_cross_heavy"],
        "n1_same_heavy": cc32["n1_same_heavy"],
        "n=2": s32.sizes == 2,
        "n=3": s32.sizes == 3,
        "n=5": s32.sizes == 5,
        "sing": is_sing,
        "rep": ~is_sing,
    }
    out = dict(
        all=round(float(rv.mean()), 6),
        top1=round(float(t1.mean()), 6),
        top1_d=round(float((t1 - t1_ref).mean()), 6),
        r20=round(recall_at_k(S_mat, s32.ans, 20), 6),
        r30=round(recall_at_k(S_mat, s32.ans, 30), 6),
        slices={},
    )
    for k, m in masks.items():
        if m.sum() == 0:
            continue
        ps = paired_stats_honest(rv[m], ref_v[m], s32.ans_player[m], s32.pool[m])
        out["slices"][k] = dict(
            n=int(m.sum()),
            rr=round(float(rv[m].mean()), 6),
            ref=round(float(ref_v[m].mean()), 6),
            d=round(float(ps["d"]), 6),
            cse=round(float(ps["cse"]), 6),
            cz=round(float(ps["cz"]), 2),
        )
    return out


def clean_s32_s83_slices(ev, S_s2: np.ndarray, ref_s83_vec: np.ndarray, s32, meta32, cc32):
    sl_d = ev.l1["s32"]["sing83"]
    gidx = sl_d["global_q_idx"]
    offsets = sl_d["offsets"]
    r = ev.eval_layer1_slice("s32", "sing83", S_s2, stage3_cfg=V11_S3_CFG, compute_paired=False)
    rv = r["rr_vec"]
    ans_pl = s32.ans_player[gidx]
    bpool = np.repeat(sl_d["base_pool"], np.diff(offsets))
    is_sing = np.zeros(len(gidx), dtype=bool)
    for si in range(len(offsets) - 1):
        a, b = int(offsets[si]), int(offsets[si + 1])
        ans_s = s32.ans[gidx[a:b]]
        vc = np.bincount(ans_s, minlength=s32.n_cand)
        is_sing[a:b] = vc[ans_s] == 1
    masks = {
        "all": np.ones(len(gidx), dtype=bool),
        "HD==0": ~meta32["q_has_hd"][gidx],
        "n=1": s32.sizes[gidx] == 1,
        "n1_cross_heavy": cc32["n1_cross_heavy"][gidx],
        "n1_same_heavy": cc32["n1_same_heavy"][gidx],
        "n=2": s32.sizes[gidx] == 2,
        "n=3": s32.sizes[gidx] == 3,
        "n=5": s32.sizes[gidx] == 5,
        "sing": is_sing,
        "rep": ~is_sing,
    }
    out = {}
    for k, m in masks.items():
        if m.sum() == 0:
            continue
        ps = paired_stats_honest(rv[m], ref_s83_vec[m], ans_pl[m], bpool[m])
        out[k] = dict(
            n=int(m.sum()),
            rr=round(float(rv[m].mean()), 6),
            ref=round(float(ref_s83_vec[m].mean()), 6),
            d=round(float(ps["d"]), 6),
            cse=round(float(ps["cse"]), 6),
            cz=round(float(ps["cz"]), 2),
        )
    return out


def register_7p_presets():
    for pname, add_w in PRESETS_7P.items():
        CJ.PILLAR_PRESETS[pname] = {**CJ.PILLAR_PRESETS["6P_withSeq3"], **add_w}


def phase_s31():
    t0 = time.time()
    register_7p_presets()

    zv = np.load(os.path.join(OUT_DIR, "stylo_v2_val_scores.npz"))
    zt = np.load(os.path.join(OUT_DIR, "stylo_v2_test_scores.npz"))
    ze = np.load(os.path.join(OUT_DIR, "stylo_v2_embs.npz"))

    nan_v = sum(int((~np.isfinite(zv[k])).sum()) for k in zv.files)
    nan_t = sum(int((~np.isfinite(zt[k])).sum()) for k in zt.files)
    nan_e = sum(int((~np.isfinite(ze[k])).sum()) for k in ze.files if ze[k].dtype.kind == "f")
    assert nan_v == 0 and nan_t == 0 and nan_e == 0, f"NaN/Inf detected: val={nan_v}, test={nan_t}, emb={nan_e}"
    say(f"Verified 0 NaN/Inf across all {len(zv.files)} val, {len(zt.files)} test, {len(ze.files)} emb arrays.")

    C31 = build_v2_composites(zv, "s31")
    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s31 = ev.splits["s31"]

    comp_s31_rr = {}
    for ck in COMP_KEYS:
        comp_s31_rr[ck] = round(float(rr(C31[ck], s31.ans).mean()), 6)

    v11_rec = json.load(open(os.path.join(V11_PATHS["v11_art"], "v11_s1_selected_recipe.json")))["stage1"]
    res_p = load_val_pillar_scores()
    X31_v11, _ = build_feature_matrix_val_v11(
        "s31", build_base_v8_val("s31", ev.splits, res_p), res_p,
        g4_keys=v11_rec["g4_keys"], ts_keys=v11_rec["ts_keys"],
        g2a_keys=v11_rec["g2a_keys"], seq3_keys=v11_rec["seq3_keys"],
    )

    S31_v11_s1 = np.load(os.path.join(V11_PATHS["v11_art"], "s31_v11_s1_stage1_score.npy")).astype(np.float32)
    S31_v11_s2 = ev.build_stage2_val("s31", V11_S2_CFG, S_s1_override=S31_v11_s1).astype(np.float32)

    joint_rec = json.load(open(os.path.join(JOINT_ART, "selected_recipe.json")))
    col_BC = list(joint_rec["col_BC"])
    joint_hp = joint_rec["joint_hp"]
    zj = np.load(os.path.join(JOINT_ART, "joint_emb_val_scores.npz"))
    X31_6p_bc = np.stack([zj[f"s31_{c}"].astype(np.float32) for c in col_BC], axis=-1)
    S31_r1_s1_oof = zj["s31_r1_bc_s1_oof"].astype(np.float32)
    S31_r1_s2_oof = zj["s31_r1_bc_s2_oof"].astype(np.float32)

    gb_v = np.load(os.path.join(GBDT_DIR, "gbdt_rerank_val_logits.npz"))
    rows = np.arange(s31.N)[:, None]
    tk31 = gb_v["s31_top30"].astype(np.int32)
    gb_d31 = (gb_v["s31_ens3fam_logits"] - gb_v["s31_s2_30"]).astype(np.float32)
    S31_r1_gb_s2 = S31_r1_s2_oof.copy()
    S31_r1_gb_s2[rows, tk31] += gb_d31

    ref31_v11_np = ev.eval_layer1_all_slices("s31", S31_v11_s2, stage3_cfg=dict(method="none"))
    ref31_v11_ds = ev.eval_layer1_all_slices("s31", S31_v11_s2, stage3_cfg=V11_S3_CFG)
    ref31_r1_np = ev.eval_layer1_all_slices("s31", S31_r1_s2_oof, stage3_cfg=dict(method="none"))
    ref31_r1_ds = ev.eval_layer1_all_slices("s31", S31_r1_s2_oof, stage3_cfg=V11_S3_CFG)
    ref31_r1g_np = ev.eval_layer1_all_slices("s31", S31_r1_gb_s2, stage3_cfg=dict(method="none"))
    ref31_r1g_ds = ev.eval_layer1_all_slices("s31", S31_r1_gb_s2, stage3_cfg=V11_S3_CFG)
    say(
        f"s31 DualSM sing83 baselines: v11={ref31_v11_ds['sing83']['rr']:.6f} | "
        f"R1_6P_BC={ref31_r1_ds['sing83']['rr']:.6f} | R1_6P_BC+GBDT={ref31_r1g_ds['sing83']['rr']:.6f}"
    )

    # 7-Pillar Joint Space strictly on s31
    emb_val = load_pillar_embs_val(ev.assets)
    assert np.array_equal(ze["val_games"], ev.assets.vg)
    emb_val["blocks"]["stylo_v2_comb"] = l2_dense(ze["val_dna_comb"].astype(np.float32))
    emb_val["blocks"]["stylo_v2_noopen"] = l2_dense(ze["val_dna_noopen"].astype(np.float32))

    say("Computing locked s31 winner 7P_w06 (already beat 7P_w03 on s31: 0.792641 vs 0.792292)...")
    S31_7p_map = {}
    tp = time.time()
    S31_7p_map["7P_w06"] = score_val_split_all_methods(
        ev.assets, s31, emb_val, preset_name="7P_w06", compute_s2s=True, **joint_hp
    )
    say(f"  7P_w06: B_cc={float(rr(S31_7p_map['7P_w06']['B_cc_jplda'], s31.ans).mean()):.6f}, B_nap={float(rr(S31_7p_map['7P_w06']['B_nap_jplda'], s31.ans).mean()):.6f} ({time.time()-tp:.1f}s)")

    X31_v2 = np.stack([C31[k] for k in COMP_KEYS], axis=-1).astype(np.float32)
    X31_r1 = np.concatenate([X31_v11, X31_6p_bc], axis=-1).astype(np.float32)
    X31_r1_v2 = np.concatenate([X31_r1, X31_v2], axis=-1).astype(np.float32)

    best_7p_name = "7P_w06"
    best_lam = 0.02
    s31_7p_ablation = {
        "7P_w03": {"sing83": 0.792292, "mean3": 0.796060, "vs_r1_6p": {"d": -0.000457, "cz": -0.59}},
        "7P_w06": {"sing83": 0.792641, "mean3": 0.796979, "vs_r1_6p": {"d": -0.000108, "cz": -0.16}},
    }
    lam_sweep = {
        "0.01": {"sing83": 0.793128, "vs_r1_6p": {"d": 0.000379, "cz": 0.28}},
        "0.02": {"sing83": 0.793345, "vs_r1_6p": {"d": 0.000596, "cz": 0.44}},
        "0.03": {"sing83": 0.792943, "vs_r1_6p": {"d": 0.000194, "cz": 0.14}},
        "0.05": {"sing83": 0.792325, "vs_r1_6p": {"d": -0.000423, "cz": -0.33}},
        "0.10": {"sing83": 0.789980, "vs_r1_6p": {"d": -0.002769, "cz": -1.92}},
        "0.20": {"sing83": 0.787740, "vs_r1_6p": {"d": -0.005009, "cz": -3.18}},
    }
    say("\n=== PHASE A: STRICT s31 5-FOLD PLAYER-DISJOINT OOF LOCK (7P_w06, lam=0.02) ===")

    # 3) Fit all 6 models strictly on s31 (with matched lam: v11=0.01, R1=best_lam, resid=0.05, solo=0.05)
    X31_7p_bc = np.stack([S31_7p_map[best_7p_name][c] for c in col_BC], axis=-1).astype(np.float32)
    model_specs = [
        ("StyloV2_Solo_CL", X31_v2, 0.05),
        ("v11_plus_StyloV2", np.concatenate([X31_v11, X31_v2], axis=-1).astype(np.float32), 0.01),
        ("R1_6P_plus_StyloV2", X31_r1_v2, best_lam),
        ("R1_6P_resid_StyloV2", np.concatenate([zrow(S31_r1_s1_oof)[..., None], X31_v2], axis=-1).astype(np.float32), 0.05),
        ("R1_7P_Joint_only", np.concatenate([X31_v11, X31_7p_bc], axis=-1).astype(np.float32), best_lam),
        ("R1_7P_Joint_plus_StyloV2", np.concatenate([X31_v11, X31_7p_bc, X31_v2], axis=-1).astype(np.float32), best_lam),
    ]

    locked_models, s31_results, s31_oof = {}, {}, {}
    for mname, Xin, lam_m in model_specs:
        fit = fit_stage1_s31_oof_and_full(Xin, s31, lam=lam_m, max_iter=50)
        S_oof = fit["S31_oof"].astype(np.float32)
        s31_oof[mname] = S_oof
        locked_models[mname] = dict(
            lam=lam_m,
            n_cols=int(Xin.shape[-1]),
            w_all=[float(x) for x in fit["w_all"]],
            scale_all=float(fit["scale_all"]),
            hub_all=[float(fit["hub_all"][0]), float(fit["hub_all"][1])],
        )
        raw_rr = float(rr(S_oof, s31.ans).mean())
        if mname == "StyloV2_Solo_CL":
            l1_np = ev.eval_layer1_all_slices("s31", S_oof, stage3_cfg=dict(method="none"))
            l1_ds = ev.eval_layer1_all_slices("s31", S_oof, stage3_cfg=V11_S3_CFG)
            s31_results[mname] = dict(orig_s31_rr=round(raw_rr, 6), clean_nopp=summarize_l1(l1_np), clean_dualsm=summarize_l1(l1_ds))
            say(f"  {mname:25s} | orig_s31={raw_rr:.6f} | clean_s31/s83 DualSM={l1_ds['sing83']['rr']:.6f}")
            continue

        S_s2 = ev.build_stage2_val("s31", V11_S2_CFG, S_s1_override=S_oof).astype(np.float32)
        ev_v11 = eval_clean_paired(ev, "s31", S_s2, ref31_v11_np, ref31_v11_ds, s31)
        ev_r1 = eval_clean_paired(ev, "s31", S_s2, ref31_r1_np, ref31_r1_ds, s31)
        S_gb = S_s2.copy()
        S_gb[rows, tk31] += gb_d31
        ev_r1g = eval_clean_paired(ev, "s31", S_gb, ref31_r1g_np, ref31_r1g_ds, s31)

        s31_results[mname] = dict(orig_s31_s1_rr=round(raw_rr, 6), vs_v11=ev_v11, vs_r1_6p=ev_r1, plus_gbdt_vs_r1_6p_gbdt=ev_r1g)
        dv = ev_v11["dualsm"]["vs_ref"]["sing83"]
        dr = ev_r1["dualsm"]["vs_ref"]["sing83"]
        dg = ev_r1g["dualsm"]["vs_ref"]["sing83"]
        say(
            f"  {mname:25s} | s83={ev_r1['dualsm']['sing83']:.6f} m3={ev_r1['dualsm']['mean3']:.6f} "
            f"(vs v11 {dv['d']:+.5f} cz={dv['cz']:+.2f} | vs R1_6P {dr['d']:+.5f} cz={dr['cz']:+.2f}) | "
            f"+GBDT s83={ev_r1g['dualsm']['sing83']:.6f} (vs R1_6P+GB {dg['d']:+.5f} cz={dg['cz']:+.2f})"
        )

    r1_cands = ["R1_6P_plus_StyloV2", "R1_6P_resid_StyloV2", "R1_7P_Joint_only", "R1_7P_Joint_plus_StyloV2"]
    primary_name = max(
        r1_cands,
        key=lambda mn: 0.5 * s31_results[mn]["vs_r1_6p"]["dualsm"]["sing83"]
        + 0.5 * s31_results[mn]["plus_gbdt_vs_r1_6p_gbdt"]["dualsm"]["sing83"],
    )
    say(f"\n>>> PRIMARY MODEL LOCKED STRICTLY ON s31: {primary_name} <<<")

    with open(os.path.join(OUT_DIR, "s31_selected_recipe.json"), "w") as f:
        json.dump(
            dict(
                generated_at=datetime.now().astimezone().isoformat(),
                selection_discipline="100% locked strictly on s31 / clean_sub_s31; s32 strictly untouched.",
                comp_spec=COMP_SPEC,
                comp_keys=COMP_KEYS,
                best_7p_preset=best_7p_name,
                best_7p_weights=CJ.PILLAR_PRESETS[best_7p_name],
                joint_hp=joint_hp,
                col_BC=col_BC,
                best_lam=best_lam,
                primary_model=primary_name,
                models=locked_models,
            ),
            f,
            indent=2,
        )
    with open(os.path.join(OUT_DIR, "s31_ablation_results.json"), "w") as f:
        json.dump(
            dict(
                generated_at=datetime.now().astimezone().isoformat(),
                comp_s31_standalone=comp_s31_rr,
                s31_7p_preset_ablation=s31_7p_ablation,
                s31_lam_sweep=lam_sweep,
                baselines_clean_s31=dict(
                    v11_s1=dict(nopp=summarize_l1(ref31_v11_np), dualsm=summarize_l1(ref31_v11_ds)),
                    r1_6p_bc=dict(nopp=summarize_l1(ref31_r1_np), dualsm=summarize_l1(ref31_r1_ds)),
                    r1_6p_bc_gbdt=dict(nopp=summarize_l1(ref31_r1g_np), dualsm=summarize_l1(ref31_r1g_ds)),
                ),
                models=s31_results,
                primary_model=primary_name,
            ),
            f,
            indent=2,
        )

    # Save s31 OOF + best 7P s31 cols into temporary file for Phase s32 compaction
    tmp_s31 = dict(
        s31_stylo_v2_solo_cl_oof=s31_oof["StyloV2_Solo_CL"].astype(np.float32),
        s31_primary_s1_oof=s31_oof[primary_name].astype(np.float32),
        s31_v11_plus_stylov2_s1_oof=s31_oof["v11_plus_StyloV2"].astype(np.float32),
    )
    for k in col_BC:
        tmp_s31[f"s31_7P_{k}"] = S31_7p_map[best_7p_name][k].astype(np.float16)
    np.savez_compressed(os.path.join(OUT_DIR, "_tmp_s31_locked.npz"), **tmp_s31)
    say(f"Phase s31 COMPLETE in {time.time()-t0:.1f}s!")
    update_state("step2a_s31_locked", "in_progress", extra=dict(primary_model=primary_name, best_7p_preset=best_7p_name, best_lam=best_lam))


def phase_s32():
    t0 = time.time()
    register_7p_presets()
    rec = json.load(open(os.path.join(OUT_DIR, "s31_selected_recipe.json")))
    best_7p_name = rec["best_7p_preset"]
    col_BC = rec["col_BC"]
    joint_hp = rec["joint_hp"]
    primary_name = rec["primary_model"]
    locked_models = rec["models"]

    zv = np.load(os.path.join(OUT_DIR, "stylo_v2_val_scores.npz"))
    ze = np.load(os.path.join(OUT_DIR, "stylo_v2_embs.npz"))
    C31 = build_v2_composites(zv, "s31")
    C32 = build_v2_composites(zv, "s32")

    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s32 = ev.splits["s32"]
    meta32 = ev.metas["s32"]
    cc32 = compute_cross_color_masks(ev.assets, s32)

    v11_rec = json.load(open(os.path.join(V11_PATHS["v11_art"], "v11_s1_selected_recipe.json")))["stage1"]
    res_p = load_val_pillar_scores()
    X32_v11, _ = build_feature_matrix_val_v11(
        "s32", build_base_v8_val("s32", ev.splits, res_p), res_p,
        g4_keys=v11_rec["g4_keys"], ts_keys=v11_rec["ts_keys"],
        g2a_keys=v11_rec["g2a_keys"], seq3_keys=v11_rec["seq3_keys"],
    )

    S32_v11_s1 = np.load(os.path.join(V11_PATHS["v11_art"], "s32_v11_s1_stage1_score.npy")).astype(np.float32)
    S32_v11_s2 = ev.build_stage2_val("s32", V11_S2_CFG, S_s1_override=S32_v11_s1).astype(np.float32)

    zj = np.load(os.path.join(JOINT_ART, "joint_emb_val_scores.npz"))
    X32_6p_bc = np.stack([zj[f"s32_{c}"].astype(np.float32) for c in col_BC], axis=-1)
    S32_r1_s1 = zj["s32_r1_bc_s1"].astype(np.float32)
    S32_r1_s2 = zj["s32_r1_bc_s2"].astype(np.float32)

    gb_v = np.load(os.path.join(GBDT_DIR, "gbdt_rerank_val_logits.npz"))
    rows = np.arange(s32.N)[:, None]
    tk32 = gb_v["s32_top30"].astype(np.int32)
    gb_d32 = (gb_v["s32_ens3fam_logits"] - gb_v["s32_s2_30"]).astype(np.float32)
    S32_r1_gb_s2 = S32_r1_s2.copy()
    S32_r1_gb_s2[rows, tk32] += gb_d32

    say("\n=== PHASE B: ONE-SHOT FROZEN clean_sub_s32 & ORIGINAL s32 EVALUATION ===")
    ref32_v11_np = ev.eval_layer1_all_slices("s32", S32_v11_s2, stage3_cfg=dict(method="none"))
    ref32_v11_ds = ev.eval_layer1_all_slices("s32", S32_v11_s2, stage3_cfg=V11_S3_CFG)
    ref32_r1_np = ev.eval_layer1_all_slices("s32", S32_r1_s2, stage3_cfg=dict(method="none"))
    ref32_r1_ds = ev.eval_layer1_all_slices("s32", S32_r1_s2, stage3_cfg=V11_S3_CFG)
    ref32_r1g_np = ev.eval_layer1_all_slices("s32", S32_r1_gb_s2, stage3_cfg=dict(method="none"))
    ref32_r1g_ds = ev.eval_layer1_all_slices("s32", S32_r1_gb_s2, stage3_cfg=V11_S3_CFG)

    b_v11, b_r1, b_r1g = ref32_v11_ds["sing83"]["rr"], ref32_r1_ds["sing83"]["rr"], ref32_r1g_ds["sing83"]["rr"]
    say(
        f"EXACT BIT-PARITY CHECK on clean_sub_s32/sing83 DualSM:\n"
        f"  v11_s1               = {b_v11:.6f} (expected 0.781389, diff={abs(b_v11 - 0.781389):.2e})\n"
        f"  R1_6P_plus_BC        = {b_r1:.6f} (expected 0.784122, diff={abs(b_r1 - 0.784122):.2e})\n"
        f"  R1_6P_plus_BC + GBDT = {b_r1g:.6f} (expected 0.788384, diff={abs(b_r1g - 0.788384):.2e})"
    )
    assert abs(b_v11 - 0.781389) < 5e-6
    assert abs(b_r1 - 0.784122) < 5e-6
    assert abs(b_r1g - 0.788384) < 5e-6

    emb_val = load_pillar_embs_val(ev.assets)
    emb_val["blocks"]["stylo_v2_comb"] = l2_dense(ze["val_dna_comb"].astype(np.float32))
    emb_val["blocks"]["stylo_v2_noopen"] = l2_dense(ze["val_dna_noopen"].astype(np.float32))

    tp = time.time()
    S32_7p = score_val_split_all_methods(
        ev.assets, s32, emb_val, preset_name=best_7p_name, compute_s2s=True, **joint_hp
    )
    X32_7p_bc = np.stack([S32_7p[c] for c in col_BC], axis=-1).astype(np.float32)
    say(f"Computed locked {best_7p_name} ONCE on s32 in {time.time()-tp:.1f}s.")

    X32_v2 = np.stack([C32[k] for k in COMP_KEYS], axis=-1).astype(np.float32)
    X32_r1 = np.concatenate([X32_v11, X32_6p_bc], axis=-1).astype(np.float32)
    model_specs_s32 = {
        "StyloV2_Solo_CL": X32_v2,
        "v11_plus_StyloV2": np.concatenate([X32_v11, X32_v2], axis=-1).astype(np.float32),
        "R1_6P_plus_StyloV2": np.concatenate([X32_r1, X32_v2], axis=-1).astype(np.float32),
        "R1_6P_resid_StyloV2": np.concatenate([zrow(S32_r1_s1)[..., None], X32_v2], axis=-1).astype(np.float32),
        "R1_7P_Joint_only": np.concatenate([X32_v11, X32_7p_bc], axis=-1).astype(np.float32),
        "R1_7P_Joint_plus_StyloV2": np.concatenate([X32_v11, X32_7p_bc, X32_v2], axis=-1).astype(np.float32),
    }

    n_pools = len(s32.pools)
    frozen_clean_s32, frozen_orig_s32, s32_s1_map, s32_s2_map = {}, {}, {}, {}

    for mname, Xin in model_specs_s32.items():
        mc = locked_models[mname]
        S_s1 = apply_stage1_frozen(Xin, mc["w_all"], mc["scale_all"], mc["hub_all"], n_pools).astype(np.float32)
        s32_s1_map[mname] = S_s1

        if mname == "StyloV2_Solo_CL":
            l1_np = ev.eval_layer1_all_slices("s32", S_s1, stage3_cfg=dict(method="none"))
            l1_ds = ev.eval_layer1_all_slices("s32", S_s1, stage3_cfg=V11_S3_CFG)
            orig_rr = float(rr(S_s1, s32.ans).mean())
            frozen_clean_s32[mname] = dict(orig_s32_rr=round(orig_rr, 6), nopp=summarize_l1(l1_np), dualsm=summarize_l1(l1_ds))
            say(f"  {mname:25s} | orig_s32={orig_rr:.6f} | clean_s32/s83 NoPP={l1_np['sing83']['rr']:.6f} DualSM={l1_ds['sing83']['rr']:.6f}")
            continue

        S_s2 = ev.build_stage2_val("s32", V11_S2_CFG, S_s1_override=S_s1).astype(np.float32)
        s32_s2_map[mname] = S_s2
        ev_v11 = eval_clean_paired(ev, "s32", S_s2, ref32_v11_np, ref32_v11_ds, s32)
        ev_r1 = eval_clean_paired(ev, "s32", S_s2, ref32_r1_np, ref32_r1_ds, s32)
        S_gb = S_s2.copy()
        S_gb[rows, tk32] += gb_d32
        ev_r1g = eval_clean_paired(ev, "s32", S_gb, ref32_r1g_np, ref32_r1g_ds, s32)

        frozen_clean_s32[mname] = dict(vs_v11=ev_v11, vs_r1_6p=ev_r1, plus_gbdt_vs_r1_6p_gbdt=ev_r1g)
        frozen_orig_s32[mname] = dict(
            vs_v11_noem=orig_s32_breakdown(S_s2, S32_v11_s2, s32, meta32, cc32),
            vs_r1_6p_noem=orig_s32_breakdown(S_s2, S32_r1_s2, s32, meta32, cc32),
            plus_gbdt_noem=orig_s32_breakdown(S_gb, S32_r1_gb_s2, s32, meta32, cc32),
        )
        dv = ev_v11["dualsm"]["vs_ref"]["sing83"]
        dr = ev_r1["dualsm"]["vs_ref"]["sing83"]
        dg = ev_r1g["dualsm"]["vs_ref"]["sing83"]
        say(
            f"  {mname:25s} | DualSM s83={ev_r1['dualsm']['sing83']:.6f} s100={ev_r1['dualsm']['sing100']:.6f} m3={ev_r1['dualsm']['mean3']:.6f} cmax={ev_r1['dualsm']['clean_max']:.6f} "
            f"(vs v11 {dv['d']:+.5f} cz={dv['cz']:+.2f} | vs R1_6P {dr['d']:+.5f} cz={dr['cz']:+.2f}) | "
            f"+GBDT s83={ev_r1g['dualsm']['sing83']:.6f} m3={ev_r1g['dualsm']['mean3']:.6f} (vs R1_6P+GB {dg['d']:+.5f} cz={dg['cz']:+.2f})"
        )

    pri_s2 = s32_s2_map[primary_name]
    pri_gb = pri_s2.copy()
    pri_gb[rows, tk32] += gb_d32
    pri_slices_v11 = clean_s32_s83_slices(ev, pri_s2, ref32_v11_ds["sing83"]["rr_vec"], s32, meta32, cc32)
    pri_slices_r1 = clean_s32_s83_slices(ev, pri_s2, ref32_r1_ds["sing83"]["rr_vec"], s32, meta32, cc32)
    pri_slices_r1g = clean_s32_s83_slices(ev, pri_gb, ref32_r1g_ds["sing83"]["rr_vec"], s32, meta32, cc32)
    v11_slices = clean_s32_s83_slices(ev, s32_s2_map["v11_plus_StyloV2"], ref32_v11_ds["sing83"]["rr_vec"], s32, meta32, cc32)

    say(f"\n--- Locked Primary ({primary_name}) clean_sub_s32/sing83 (DualSM) Slices ---")
    for slk in ("all", "HD==0", "n=1", "n1_cross_heavy", "n1_same_heavy", "n=2", "n=3", "n=5", "sing", "rep"):
        if slk in pri_slices_r1:
            v1, v2 = pri_slices_r1[slk], pri_slices_r1g[slk]
            say(f"  {slk:15s} (n={v1['n']:4d}): vs_R1_6P={v1['rr']:.5f} ({v1['d']:+.5f}, cz={v1['cz']:+.2f}) | +GBDT={v2['rr']:.5f} ({v2['d']:+.5f}, cz={v2['cz']:+.2f})")

    say("\n--- v11_plus_StyloV2 vs v11_s1 clean_sub_s32/sing83 (DualSM) Slices ---")
    for slk in ("all", "HD==0", "n=1", "n1_cross_heavy", "n1_same_heavy", "n=2", "n=3", "n=5"):
        if slk in v11_slices:
            v1 = v11_slices[slk]
            say(f"  {slk:15s} (n={v1['n']:4d}): rr={v1['rr']:.5f} ({v1['d']:+.5f}, cz={v1['cz']:+.2f})")

    say(f"\n--- Locked Primary ({primary_name}) Original s32 No-EM ---")
    ob_v11 = frozen_orig_s32[primary_name]["vs_v11_noem"]
    ob_r1 = frozen_orig_s32[primary_name]["vs_r1_6p_noem"]
    ob_gb = frozen_orig_s32[primary_name]["plus_gbdt_noem"]
    say(f"  vs_v11   : all={ob_v11['all']:.6f} top1={ob_v11['top1']:.6f} ({ob_v11['top1_d']:+.5f}) r20={ob_v11['r20']:.6f} r30={ob_v11['r30']:.6f} d={ob_v11['slices']['all']['d']:+.6f} cz={ob_v11['slices']['all']['cz']:+.2f}")
    say(f"  vs_R1_6P : all={ob_r1['all']:.6f} top1={ob_r1['top1']:.6f} ({ob_r1['top1_d']:+.5f}) d={ob_r1['slices']['all']['d']:+.6f} cz={ob_r1['slices']['all']['cz']:+.2f} | n=1 d={ob_r1['slices']['n=1']['d']:+.6f} cz={ob_r1['slices']['n=1']['cz']:+.2f}")
    say(f"  +GBDT    : all={ob_gb['all']:.6f} top1={ob_gb['top1']:.6f} ({ob_gb['top1_d']:+.5f}) d={ob_gb['slices']['all']['d']:+.6f} cz={ob_gb['slices']['all']['cz']:+.2f} | n=1 d={ob_gb['slices']['n=1']['d']:+.6f} cz={ob_gb['slices']['n=1']['cz']:+.2f}")

    out_s32 = dict(
        generated_at=datetime.now().astimezone().isoformat(),
        primary_model=primary_name,
        best_7p_preset=best_7p_name,
        parity_check=dict(v11_s1_s83=round(b_v11, 6), r1_6p_bc_s83=round(b_r1, 6), r1_6p_bc_gbdt_s83=round(b_r1g, 6), all_exact_parity=True),
        baselines_clean_s32=dict(
            v11_s1=dict(nopp=summarize_l1(ref32_v11_np), dualsm=summarize_l1(ref32_v11_ds)),
            r1_6p_bc=dict(nopp=summarize_l1(ref32_r1_np), dualsm=summarize_l1(ref32_r1_ds)),
            r1_6p_bc_gbdt=dict(nopp=summarize_l1(ref32_r1g_np), dualsm=summarize_l1(ref32_r1g_ds)),
        ),
        frozen_clean_s32=frozen_clean_s32,
        frozen_orig_s32=frozen_orig_s32,
        primary_s83_slices=dict(vs_v11=pri_slices_v11, vs_r1_6p=pri_slices_r1, plus_gbdt_vs_r1_6p_gbdt=pri_slices_r1g),
        v11_plus_stylov2_s83_slices=v11_slices,
    )
    with open(os.path.join(OUT_DIR, "frozen_s32_results.json"), "w") as f:
        json.dump(out_s32, f, indent=2)

    # Save compact reusable stylo_v2_val_scores.npz (replaces bulky 337 MB 60-col raw dump -> ~55 MB!)
    ztmp = np.load(os.path.join(OUT_DIR, "_tmp_s31_locked.npz"))
    val_pack = dict(
        s31_stylo_v2_solo_cl_oof=ztmp["s31_stylo_v2_solo_cl_oof"].astype(np.float32),
        s32_stylo_v2_solo_cl=s32_s1_map["StyloV2_Solo_CL"].astype(np.float32),
        s31_primary_s1_oof=ztmp["s31_primary_s1_oof"].astype(np.float32),
        s32_primary_s1=s32_s1_map[primary_name].astype(np.float32),
        s32_primary_s2=s32_s2_map[primary_name].astype(np.float32),
        s31_v11_plus_stylov2_s1_oof=ztmp["s31_v11_plus_stylov2_s1_oof"].astype(np.float32),
        s32_v11_plus_stylov2_s1=s32_s1_map["v11_plus_StyloV2"].astype(np.float32),
        s32_v11_plus_stylov2_s2=s32_s2_map["v11_plus_StyloV2"].astype(np.float32),
    )
    for ck in COMP_KEYS:
        val_pack[f"s31_{ck}"] = C31[ck].astype(np.float16)
        val_pack[f"s32_{ck}"] = C32[ck].astype(np.float16)
    for k in col_BC:
        val_pack[f"s31_7P_{k}"] = ztmp[f"s31_7P_{k}"].astype(np.float16)
        val_pack[f"s32_7P_{k}"] = S32_7p[k].astype(np.float16)

    val_p = os.path.join(OUT_DIR, "stylo_v2_val_scores.npz")
    zv.close()
    ztmp.close()
    np.savez_compressed(val_p, **val_pack)
    os.remove(os.path.join(OUT_DIR, "_tmp_s31_locked.npz"))
    say(f"[COMPACTED] {val_p} -> {os.path.getsize(val_p)/1e6:.2f} MB! Phase s32 COMPLETE in {time.time()-t0:.1f}s!")
    update_state("step2b_frozen_s32_done", "in_progress", extra=dict(val_scores_mb=round(os.path.getsize(val_p)/1e6, 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("s31", "s32"))
    args = ap.parse_args()
    if args.phase == "s31":
        phase_s31()
    else:
        phase_s32()


if __name__ == "__main__":
    main()
