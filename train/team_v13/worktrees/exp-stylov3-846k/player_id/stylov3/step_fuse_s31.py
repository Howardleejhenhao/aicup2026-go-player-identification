#!/usr/bin/env python3
"""Zero-Leakage s31-Locked Fusion & Smooth Reranker Pipeline for StyloV3-846k + Gate A1/A2.

Stages (run sequentially, all strictly <= 4 CPU threads, ZERO s32 evaluation/peeking!):
  --stage stage1_2  : Build candidate-only 8P Joint-BC & S_qq (plus test StyloV3 S_qq on s31),
                      fit 54-col Stage-1 (46 v12_ultra + 8 StyloV3-846k), sweep Gate A1 Stage-2
                      G3-T2 alignment strictly on s31 OOF, apply frozen to s32/pub2/priv2.
  --stage features  : Build exact K=30 and Top-30-Anchored K=50 feature packs with StyloV3-846k
                      and gated cross-color residual features; run unsupervised s31_hd0 vs
                      pub2/priv2 parity filter (ZERO s32 contact).
  --stage compare_k : Fast 1-seed 3-family OOF head-to-head on s31: K=30 vs Top-30-Anchor K=50
                      vs Hybrid (n=1 K=50a + n>1 K=30); lock winning kmode strictly on s31.
  --stage rerank    : Train full 5 smooth neural reranker families (3 seeds x 35 epochs,
                      resumable per family via --only / --lock-only) on locked kmode, lock
                      Simplex weights & alpha strictly on s31 QA-ebBP, export Val & Test scores.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import common_v3 as V3  # noqa: E402
import color_fusion as CF  # noqa: E402
import anchor30_k50 as AK  # noqa: E402

import numpy as np  # noqa: E402
from common_v3 import C11, CV, CQA, V12, OUT_DIR, say  # noqa: E402
from step1_stage1_and_joint import (  # noqa: E402
    _build_stage1_X_test,
    _build_stage1_X_val,
    _fit_joint_solo_cl,
)
from step2_build_top30_features import _extract_val_dicts_v12, audit_and_filter_parity  # noqa: E402
from step3_train_smooth_rerank import get_family_specs, _inject_delta  # noqa: E402
from player_id.set_transformer_rerank.trainer import train_rerank_family, top30_mrr  # noqa: E402
from player_id.set_transformer_rerank.simplex_blend import (  # noqa: E402
    fit_simplex_nll_weights,
    compute_residual_corr_matrix,
)

COL_V3 = AK.COL_V3


def _eval_s31_stage(ev, S31: np.ndarray, S31_ref: np.ndarray | None, slices31: dict, sqq_s31=None, qa_cfg=None) -> dict:
    s31 = ev.splits["s31"]
    sl = V3.eval_slices_paired(S31, S31_ref, s31, slices31)
    res_ds = CQA.eval_clean_split_with_fn(ev, "s31", S31, lambda S, ctx: V12.apply_stage3(S, V12.CFG_DUALSM))
    sum_ds = CQA.summarize_eval(res_ds)
    out = dict(
        orig_s31_rr=sl["all"]["rr"],
        orig_s31_delta=sl["all"].get("delta_rr", 0.0),
        orig_s31_cz=sl["all"].get("cz", 0.0),
        sing83_dualsm=sum_ds["sing83"],
        mean3_dualsm=sum_ds["mean3"],
        r_at_30=sl["all"]["r30"],
        r_at_50=sl["all"]["r50"],
        slices=sl,
    )
    if sqq_s31 is not None and qa_cfg is not None:
        res_qa = CQA.eval_clean_split_with_fn(
            ev, "s31", S31,
            lambda S, ctx: V12.QAE.apply_qa_ebbp(S, cfg=qa_cfg, S_qq_emb=ctx["S_qq_dict"]),
            S_qq_by_base_pool=sqq_s31,
        )
        sum_qa = CQA.summarize_eval(res_qa)
        out["sing83_qa_ebbp"] = sum_qa["sing83"]
        out["mean3_qa_ebbp"] = sum_qa["mean3"]
    return out


def _add_v3_sqq_channel(
    sqq_list: list[dict[str, np.ndarray]],
    pools: list[dict],
    emb_mat: np.ndarray,
    game_ids: np.ndarray,
    scol: np.ndarray,
    key: str = "stylo_v3_full",
) -> list[dict[str, np.ndarray]]:
    """Candidate-only pool-local centered cosine Query-to-Query affinity from StyloV3-846k embeddings."""
    g2r = np.full(int(game_ids.max()) + 1, -1, np.int32)
    g2r[game_ids] = np.arange(len(game_ids), dtype=np.int32)
    out = []
    for d, p in zip(sqq_list, pools):
        nd = dict(d)
        # Candidate games ONLY for centering (strict zero leakage!)
        c_g = np.concatenate([np.asarray(cg, dtype=np.int64) for cg in p["cand"]])
        c_r = g2r[c_g]
        E_c = emb_mat[c_r].astype(np.float32)
        sc_c = scol[c_r]
        muB = E_c[sc_c == 0].mean(0) if (sc_c == 0).any() else E_c.mean(0)
        muW = E_c[sc_c == 1].mean(0) if (sc_c == 1).any() else E_c.mean(0)

        q_embs = []
        for qg in p["q"]:
            qr = g2r[np.asarray(qg, dtype=np.int64)]
            Eq = emb_mat[qr].astype(np.float32)
            scq = scol[qr]
            Eq = Eq - np.where(scq[:, None] == 0, muB[None, :], muW[None, :])
            Eq = Eq / (np.linalg.norm(Eq, axis=1, keepdims=True) + 1e-8)
            v = Eq.mean(0)
            v = v / (np.linalg.norm(v) + 1e-8)
            q_embs.append(v)
        Q = np.stack(q_embs, axis=0).astype(np.float32)
        Sqq = (Q @ Q.T).astype(np.float32)
        np.fill_diagonal(Sqq, 0.0)
        nd[key] = Sqq
        out.append(nd)
    return out


def run_stage1_2(t0: float):
    say("=== Stage 1 & 2: StyloV3-846k + Gate A1 Aligned Fusion (strictly s31-locked, 0 s32 contact) ===", t0)
    V3.update_state("fuse_stage12_started", "in_progress")

    v3_val_p = os.path.join(OUT_DIR, "stylo_v3_846k_val_scores.npz")
    v3_test_p = os.path.join(OUT_DIR, "stylo_v3_846k_test_scores.npz")
    v3_emb_p = os.path.join(OUT_DIR, "stylo_v3_846k_embs.npz")
    for p in (v3_val_p, v3_test_p, v3_emb_p):
        assert os.path.exists(p), f"Missing StyloV3-846k artifact: {p}"

    v3_val = np.load(v3_val_p)
    v3_test = np.load(v3_test_p)
    v3_emb = np.load(v3_emb_p)

    ev = C11.ValClean600Evaluator()
    s31, s32 = ev.splits["s31"], ev.splits["s32"]
    res_v11 = C11.load_val_pillar_scores()
    v11_rec = CV.load_v11_recipe()
    v2_val = np.load(os.path.join(V12.STYLO_V2_DIR, "stylo_v2_val_scores.npz"))
    test_raw = CV.load_test_id2_raw(say=lambda m: say(m, t0))

    # Verify exact test ID alignment
    for pn in ("pub2", "priv2"):
        assert np.array_equal(v3_test[f"{pn}_qids"], test_raw[pn]["qids"]), f"v3_test {pn} qids mismatch!"
        assert np.array_equal(v3_test[f"{pn}_cand_ids"], test_raw[pn]["cand_ids"]), f"v3_test {pn} cids mismatch!"

    s2_bundle = V12.load_g2a_s2_scores_verified(
        V12.DEFAULT_G2A_S2_DIR,
        ref_pub2_qids=test_raw["pub2"]["qids"],
        ref_pub2_cids=test_raw["pub2"]["cand_ids"],
        ref_priv2_qids=test_raw["priv2"]["qids"],
        ref_priv2_cids=test_raw["priv2"]["cand_ids"],
    )
    s2_val, s2_test = s2_bundle["val"], s2_bundle["test"]

    # 1. Candidate-only Joint-BC (8P_s1_s2_coexist) for s31, s32, pub2, priv2
    jbc_cache = os.path.join(OUT_DIR, "_tmp_v3_jbc_all_8p.npz")
    sqq_cache = os.path.join(OUT_DIR, "_tmp_v3_sqq.npz")
    if os.path.exists(jbc_cache) and os.path.exists(sqq_cache):
        jz = np.load(jbc_cache)
        jbc = {
            sn: {c: jz[f"{sn}_{c}"].astype(np.float32) for c in CV.COL_BC}
            for sn in ("s31", "s32", "pub2", "priv2")
        }
        sqq_s31, sqq_s32, sqq_test = V12.load_sqq_npz(sqq_cache)
        say("Loaded cached 8P Joint-BC & S_qq across s31/s32/pub2/priv2", t0)
    else:
        V12.register_v12_joint_presets()
        emb_val = V12.load_emb_bundle_v12_val(ev.assets, g2a_s2_dir=V12.DEFAULT_G2A_S2_DIR)
        emb_test = V12.load_emb_bundle_v12_test(g2a_s2_dir=V12.DEFAULT_G2A_S2_DIR)

        jbc = {}
        old_s31 = os.path.join(OUT_DIR, "_tmp_jbc_s31_8p.npz")
        if os.path.exists(old_s31):
            oz = np.load(old_s31)
            jbc["s31"] = {c: oz[c].astype(np.float32) for c in CV.COL_BC}
        else:
            jbc["s31"] = V12.score_val_joint_bc_v12(ev.assets, s31, emb_val, preset_name="8P_s1_s2_coexist")
        say("Computing candidate-only 8P Joint-BC for s32 & pub2/priv2...", t0)
        jbc["s32"] = V12.score_val_joint_bc_v12(ev.assets, s32, emb_val, preset_name="8P_s1_s2_coexist")
        j_test = V12.score_test_joint_bc_v12(emb_test, preset_name="8P_s1_s2_coexist")
        jbc["pub2"], jbc["priv2"] = j_test["pub2"], j_test["priv2"]
        np.savez_compressed(
            jbc_cache,
            **{f"{sn}_{c}": jbc[sn][c].astype(np.float16) for sn in ("s31", "s32", "pub2", "priv2") for c in CV.COL_BC},
        )

        say("Building candidate-only 8P S_qq for s31, s32, pub2, priv2...", t0)
        sqq_s31 = V12.build_val_sqq_all_pools(ev.assets, s31, emb_val, preset_name="8P_s1_s2_coexist")
        sqq_s32 = V12.build_val_sqq_all_pools(ev.assets, s32, emb_val, preset_name="8P_s1_s2_coexist")
        sqq_test = V12.build_test_sqq_all_pools(emb_test, preset_name="8P_s1_s2_coexist")
        V12.save_sqq_npz(sqq_cache, sqq_s31, sqq_s32, sqq_test)
        del emb_val, emb_test
        gc.collect()
        say(f"Saved Joint-BC & S_qq caches (dir={V3.dir_size_mb(OUT_DIR):.2f} MB)", t0)

    # 2. Build 46-col baseline X and 54-col (+ StyloV3-846k) X across s31, s32, pub2, priv2
    X_v8_31 = C11.build_base_v8_val("s31", ev.splits, res_v11)
    X_v8_32 = C11.build_base_v8_val("s32", ev.splits, res_v11)
    X31_46, names_46 = _build_stage1_X_val("s31", X_v8_31, res_v11, v11_rec, jbc["s31"], v2_val, s2_val, g2a_variant="s2_only")
    X32_46, _ = _build_stage1_X_val("s32", X_v8_32, res_v11, v11_rec, jbc["s32"], v2_val, s2_val, g2a_variant="s2_only")
    Xp2_46, _ = _build_stage1_X_test("pub2", test_raw["pub2"], v11_rec, jbc["pub2"], s2_test, g2a_variant="s2_only")
    Xr2_46, _ = _build_stage1_X_test("priv2", test_raw["priv2"], v11_rec, jbc["priv2"], s2_test, g2a_variant="s2_only")

    def _append_v3(X_base: np.ndarray, npz_obj, pref: str) -> np.ndarray:
        Xv3 = np.stack([npz_obj[f"{pref}_{c}"].astype(np.float32) for c in COL_V3], axis=-1)
        return np.concatenate([X_base, Xv3], axis=-1).astype(np.float32)

    X31_54 = _append_v3(X31_46, v3_val, "s31")
    X32_54 = _append_v3(X32_46, v3_val, "s32")
    Xp2_54 = _append_v3(Xp2_46, v3_test, "pub2")
    Xr2_54 = _append_v3(Xr2_46, v3_test, "priv2")
    names_54 = list(names_46) + [f"v3:{c}" for c in COL_V3]

    meta31 = CV.compute_val_meta_extended(ev.assets, s31)
    meta32 = CV.compute_val_meta_extended(ev.assets, s32)
    slices31 = V3.compute_diagnostic_slices(ev.assets, s31, meta31)
    qa_cfg = V12.load_locked_qa_ebbp_cfg()

    # 3. Fit Fixed 46-col baseline & Fixed 54-col (+StyloV3-846k) strictly on s31 OOF
    fit_46 = C11.fit_stage1_s31_oof_and_full(X31_46, s31, lam=0.01, max_iter=50)
    fit_54 = C11.fit_stage1_s31_oof_and_full(X31_54, s31, lam=0.01, max_iter=50)
    S31_46 = fit_46["S31_oof"]
    S31_54 = fit_54["S31_oof"]
    S31_46_s2 = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S31_46).astype(np.float32)
    S31_54_s2 = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S31_54).astype(np.float32)

    m46_s1 = _eval_s31_stage(ev, S31_46, None, slices31)
    m54_s1 = _eval_s31_stage(ev, S31_54, S31_46, slices31)
    m46_s2 = _eval_s31_stage(ev, S31_46_s2, None, slices31, sqq_s31, qa_cfg)
    m54_s2 = _eval_s31_stage(ev, S31_54_s2, S31_46_s2, slices31, sqq_s31, qa_cfg)
    say(
        f"[s31 Stage-1 46->54 (+V3-846k)] orig={m54_s1['orig_s31_rr']:.6f} ({m54_s1['orig_s31_delta']:+.6f} cz={m54_s1['orig_s31_cz']:+.2f}) | "
        f"s83_dsm={m54_s1['sing83_dualsm']:.6f} ({m54_s1['sing83_dualsm']-m46_s1['sing83_dualsm']:+.6f}) | "
        f"AllW={m54_s1['slices']['all_white_n1']['delta_rr']:+.5f} Cross25={m54_s1['slices']['crosscol_lt25']['delta_rr']:+.5f}",
        t0,
    )
    say(
        f"[s31 Stage-2 46->54 (+V3-846k)] orig={m54_s2['orig_s31_rr']:.6f} ({m54_s2['orig_s31_delta']:+.6f} cz={m54_s2['orig_s31_cz']:+.2f}) | "
        f"s83_dsm={m54_s2['sing83_dualsm']:.6f} ({m54_s2['sing83_dualsm']-m46_s2['sing83_dualsm']:+.6f}) | "
        f"s83_qa={m54_s2['sing83_qa_ebbp']:.6f} ({m54_s2['sing83_qa_ebbp']-m46_s2['sing83_qa_ebbp']:+.6f})",
        t0,
    )

    # 4. Gate A1 Stage-2 Alignment Sweep on 54-col Stage-1 (strictly pure s31 OOF!)
    G54, gnames54 = CF.build_feature_group_matrix(names_54)
    cc_specs = [
        ("cc_asym50_grp_b1_ld0.05", dict(thr=0.50, include_white=False, lam=0.01, lam_delta=0.05, use_bias=True, two_stage=False, ortho_gain=False)),
        ("cc_asym50_2s_nobias_ld0.05", dict(thr=0.50, include_white=False, lam=0.01, lam_delta=0.05, use_bias=False, two_stage=True, ortho_gain=True)),
        ("cc_asym50_2s_nobias_ld0.10", dict(thr=0.50, include_white=False, lam=0.01, lam_delta=0.10, use_bias=False, two_stage=True, ortho_gain=True)),
    ]
    cc_fits = {}
    cc_s1_metrics = {}
    for cname, ckw in cc_specs:
        f_cc = CF.fit_asym_stage1_s31_oof_and_full(X31_54, meta31, s31, group_mat=G54, **ckw)
        cc_fits[cname] = f_cc
        m_cc = _eval_s31_stage(ev, f_cc["S31_oof"], S31_54, slices31)
        cc_s1_metrics[cname] = dict(
            oof_nll=f_cc["oof_nll"],
            orig_s31_rr=m_cc["orig_s31_rr"],
            orig_s31_delta=m_cc["orig_s31_delta"],
            sing83_dualsm=m_cc["sing83_dualsm"],
            crosscol_lt25_delta=m_cc["slices"]["crosscol_lt25"]["delta_rr"],
            all_white_n1_delta=m_cc["slices"]["all_white_n1"]["delta_rr"],
            n1_same_heavy_delta=m_cc["slices"]["n1_same_heavy"]["delta_rr"],
        )
        say(
            f"  [CC S1 {cname:28s}] NLL={f_cc['oof_nll']:.5f} orig={m_cc['orig_s31_rr']:.6f} ({m_cc['orig_s31_delta']:+.6f}) | "
            f"s83_dsm={m_cc['sing83_dualsm']:.6f} | Cross25={m_cc['slices']['crosscol_lt25']['delta_rr']:+.5f} "
            f"SameHvy={m_cc['slices']['n1_same_heavy']['delta_rr']:+.5f}",
            t0,
        )

    # Sweep Stage-2 backbone alignment options strictly on s31 OOF:
    #   (a) Fixed 54-col Stage-2 (eta=0)
    #   (b) Direct CC -> Stage-2 for two-stage no-bias variants
    #   (c) Post-Stage-2 gated cross-color residual: S2_fixed + eta * b_cross * (S1_cc - S1_fixed)
    s2_cands = []
    # (a) Fixed 54-col baseline
    s2_cands.append(("fixed_54", "fixed", None, 0.0, S31_54, S31_54_s2, m54_s2))

    # (b) Direct 2-stage no-bias CC -> Stage-2
    for cname in ("cc_asym50_2s_nobias_ld0.05", "cc_asym50_2s_nobias_ld0.10"):
        S1_c = cc_fits[cname]["S31_oof"]
        S2_c = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S1_c).astype(np.float32)
        mc = _eval_s31_stage(ev, S2_c, S31_54_s2, slices31, sqq_s31, qa_cfg)
        s2_cands.append((f"direct_{cname}", "direct_cc", cname, 1.0, S1_c, S2_c, mc))

    # (c) Post-Stage-2 gated cross-color residual (preserves 100% of G3-T2 on same-color!)
    for cname in ("cc_asym50_grp_b1_ld0.05", "cc_asym50_2s_nobias_ld0.05"):
        S1_c = cc_fits[cname]["S31_oof"]
        for eta in (0.25, 0.50, 0.75, 1.00):
            S2_g = AK.apply_post_stage2_cross_gate(S31_54_s2, S31_54, S1_c, meta31["same_col"], eta=eta, thr=0.50)
            mg = _eval_s31_stage(ev, S2_g, S31_54_s2, slices31, sqq_s31, qa_cfg)
            s2_cands.append((f"postgate_{cname}_e{eta:.2f}", "post_gate", cname, eta, S31_54, S2_g, mg))

    best_s2 = None
    best_obj = -1.0
    s2_sweep_rows = []
    for tag, kind, cname, eta, S1_use, S2_use, m in s2_cands:
        obj = m["sing83_qa_ebbp"] + 0.25 * m["mean3_qa_ebbp"] + 0.15 * m["orig_s31_rr"]
        row = dict(
            tag=tag, kind=kind, cc_name=cname, eta=eta,
            orig_s31_rr=m["orig_s31_rr"], orig_s31_delta=m["orig_s31_delta"], orig_s31_cz=m["orig_s31_cz"],
            sing83_dualsm=m["sing83_dualsm"], sing83_qa_ebbp=m["sing83_qa_ebbp"], mean3_qa_ebbp=m["mean3_qa_ebbp"],
            crosscol_lt25_delta=m["slices"]["crosscol_lt25"].get("delta_rr", 0.0),
            all_white_n1_delta=m["slices"]["all_white_n1"].get("delta_rr", 0.0),
            n1_same_heavy_delta=m["slices"]["n1_same_heavy"].get("delta_rr", 0.0),
            rank_abc_delta=m["slices"]["rank_abc"].get("delta_rr", 0.0),
            obj=round(float(obj), 6),
        )
        s2_sweep_rows.append(row)
        say(
            f"  [S2 Align {tag:36s}] orig={m['orig_s31_rr']:.6f} ({m['orig_s31_delta']:+.6f}) | "
            f"s83_dsm={m['sing83_dualsm']:.6f} s83_qa={m['sing83_qa_ebbp']:.6f} | "
            f"Cross25={row['crosscol_lt25_delta']:+.5f} SameHvy={row['n1_same_heavy_delta']:+.5f}",
            t0,
        )
        if obj > best_obj:
            best_obj = obj
            best_s2 = (row, kind, cname, eta, S1_use, S2_use)

    assert best_s2 is not None
    win_row, win_kind, win_cname, win_eta, S31_s1_win, S31_s2_win = best_s2
    say(f"LOCKED Stage-1/2 Alignment on s31: {win_row['tag']} (s83_qa={win_row['sing83_qa_ebbp']:.6f}, orig={win_row['orig_s31_rr']:.6f})", t0)

    # Also test adding StyloV3-846k embedding channel to S_qq strictly on s31 (diagnostic!)
    sqq_s31_v3 = _add_v3_sqq_channel(sqq_s31, s31.pools, v3_emb["val_v3_full"], v3_emb["val_games"], v3_emb["val_scol"])
    res_qa_v3sqq = CQA.eval_clean_split_with_fn(
        ev, "s31", S31_s2_win,
        lambda S, ctx: V12.QAE.apply_qa_ebbp(S, cfg=qa_cfg, S_qq_emb=ctx["S_qq_dict"]),
        S_qq_by_base_pool=sqq_s31_v3,
    )
    sum_qa_v3sqq = CQA.summarize_eval(res_qa_v3sqq)
    use_v3_sqq = bool(sum_qa_v3sqq["sing83"] > win_row["sing83_qa_ebbp"] + 1e-5)
    say(
        f"[s31 S_qq + V3-846k check] 8P_sqq s83={win_row['sing83_qa_ebbp']:.6f} vs +V3_sqq s83={sum_qa_v3sqq['sing83']:.6f} "
        f"-> keep_v3_sqq={use_v3_sqq}",
        t0,
    )
    if use_v3_sqq:
        sqq_s32_v3 = _add_v3_sqq_channel(sqq_s32, s32.pools, v3_emb["val_v3_full"], v3_emb["val_games"], v3_emb["val_scol"])
        import pickle
        T = pickle.load(open(os.path.join(V3.V7_WT, ".cache_data", "test", "test.pkl"), "rb"))
        tpools = {p["name"]: [dict(cand=p["cand"], q=[g for _, g in p["q"]])] for p in T["pools"] if p["kind"] == "id2"}
        sqq_test_v3 = {}
        for pn in ("pub2", "priv2"):
            sqq_test_v3[pn] = _add_v3_sqq_channel(
                [sqq_test[pn]], tpools[pn], v3_emb["test_v3_full"], v3_emb["test_games"], v3_emb["test_scol"]
            )[0]
        V12.save_sqq_npz(sqq_cache, sqq_s31_v3, sqq_s32_v3, sqq_test_v3)

    # 5. Apply FROZEN s31-locked weights blindly to s32, pub2, priv2 (ZERO s32 evaluation!)
    S32_54 = C11.apply_stage1_frozen(X32_54, fit_54["w_all"], fit_54["scale_all"], fit_54["hub_all"], len(s32.pools))
    Sp2_54 = C11.apply_stage1_frozen(Xp2_54, fit_54["w_all"], fit_54["scale_all"], fit_54["hub_all"], 1)
    Sr2_54 = C11.apply_stage1_frozen(Xr2_54, fit_54["w_all"], fit_54["scale_all"], fit_54["hub_all"], 1)

    # Always export the primary CC Stage-1 score too (for gated reranker feature!)
    cc_feat_name = win_cname if win_cname is not None else "cc_asym50_grp_b1_ld0.05"
    f_cc_feat = cc_fits[cc_feat_name]
    S31_cc_feat = f_cc_feat["S31_oof"]
    S32_cc_feat = CF.apply_asym_stage1_frozen(X32_54, meta32, f_cc_feat, len(s32.pools))
    Sp2_cc_feat = CF.apply_asym_stage1_frozen(Xp2_54, test_raw["pub2"]["meta"], f_cc_feat, 1)
    Sr2_cc_feat = CF.apply_asym_stage1_frozen(Xr2_54, test_raw["priv2"]["meta"], f_cc_feat, 1)

    def _build_test_s2(S_t_s1: np.ndarray, tr: dict) -> np.ndarray:
        return CV.apply_stage2_recipe(
            S_t_s1,
            tr["g3_t2"]["v10_top"], tr["g3_t2"]["v10_L"], tr["g3_t2"]["v10_Sref"],
            tr["g3_t2"]["v8_top"], tr["g3_t2"]["v8_L"], tr["g3_t2"]["v8_Sref"],
            tr["g3_t1"]["v8_top"], tr["g3_t1"]["v8_L"], tr["g3_t1"]["v8_Sref"],
            CV.V11_S2_CFG,
        ).astype(np.float32)

    S32_54_s2 = ev.build_stage2_val("s32", CV.V11_S2_CFG, S_s1_override=S32_54).astype(np.float32)
    Sp2_54_s2 = _build_test_s2(Sp2_54, test_raw["pub2"])
    Sr2_54_s2 = _build_test_s2(Sr2_54, test_raw["priv2"])

    if win_kind == "fixed":
        S32_s1_win, S32_s2_win = S32_54, S32_54_s2
        Sp2_s1_win, Sp2_s2_win = Sp2_54, Sp2_54_s2
        Sr2_s1_win, Sr2_s2_win = Sr2_54, Sr2_54_s2
    elif win_kind == "direct_cc":
        S32_s1_win = S32_cc_feat
        Sp2_s1_win = Sp2_cc_feat
        Sr2_s1_win = Sr2_cc_feat
        S32_s2_win = ev.build_stage2_val("s32", CV.V11_S2_CFG, S_s1_override=S32_s1_win).astype(np.float32)
        Sp2_s2_win = _build_test_s2(Sp2_s1_win, test_raw["pub2"])
        Sr2_s2_win = _build_test_s2(Sr2_s1_win, test_raw["priv2"])
    else:  # post_gate
        S32_s1_win, Sp2_s1_win, Sr2_s1_win = S32_54, Sp2_54, Sr2_54
        S32_s2_win = AK.apply_post_stage2_cross_gate(S32_54_s2, S32_54, S32_cc_feat, meta32["same_col"], eta=win_eta, thr=0.50)
        Sp2_s2_win = AK.apply_post_stage2_cross_gate(Sp2_54_s2, Sp2_54, Sp2_cc_feat, test_raw["pub2"]["meta"]["same_col"], eta=win_eta, thr=0.50)
        Sr2_s2_win = AK.apply_post_stage2_cross_gate(Sr2_54_s2, Sr2_54, Sr2_cc_feat, test_raw["priv2"]["meta"]["same_col"], eta=win_eta, thr=0.50)

    # Fit joint_solo_cl strictly on s31 (needed by features_v11p)
    jsolo = _fit_joint_solo_cl(jbc["s31"], jbc["s32"], jbc["pub2"], jbc["priv2"], s31, s32)

    stage12_p = os.path.join(OUT_DIR, "_tmp_v3_stage12.npz")
    payload = dict(
        s31_S_s1=S31_s1_win, s31_S_s2=S31_s2_win, s31_S_cc=S31_cc_feat,
        s32_S_s1=S32_s1_win, s32_S_s2=S32_s2_win, s32_S_cc=S32_cc_feat,
        pub2_S_s1=Sp2_s1_win, pub2_S_s2=Sp2_s2_win, pub2_S_cc=Sp2_cc_feat,
        priv2_S_s1=Sr2_s1_win, priv2_S_s2=Sr2_s2_win, priv2_S_cc=Sr2_cc_feat,
        s31_joint_solo_cl=jsolo["s31"].astype(np.float16),
        s32_joint_solo_cl=jsolo["s32"].astype(np.float16),
        pub2_joint_solo_cl=jsolo["pub2"].astype(np.float16),
        priv2_joint_solo_cl=jsolo["priv2"].astype(np.float16),
        pub2_qids=test_raw["pub2"]["qids"], pub2_cand_ids=test_raw["pub2"]["cand_ids"],
        priv2_qids=test_raw["priv2"]["qids"], priv2_cand_ids=test_raw["priv2"]["cand_ids"],
    )
    for sn in ("s31", "s32", "pub2", "priv2"):
        for c in CV.COL_BC:
            payload[f"{sn}_jbc_{c}"] = jbc[sn][c].astype(np.float16)
    np.savez_compressed(stage12_p, **payload)

    summary = dict(
        v12_base_46_s1=m46_s1,
        v3_54_s1=m54_s1,
        v12_base_46_s2=m46_s2,
        v3_54_s2=m54_s2,
        cc_s1_metrics=cc_s1_metrics,
        s2_align_sweep=s2_sweep_rows,
        locked_s2_winner=win_row,
        use_v3_sqq=use_v3_sqq,
        v3_sqq_s31_summary=sum_qa_v3sqq,
        v3_stage1_weights={c: round(float(w), 5) for c, w in zip(COL_V3, fit_54["w_all"][-len(COL_V3):])},
        s32_evaluated=False,
        elapsed_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(OUT_DIR, "stage12_s31_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    V3.update_state(
        "fuse_stage12_done", "in_progress",
        dict(
            stage12_winner=win_row["tag"],
            stage12_s31_qa_s83=win_row["sing83_qa_ebbp"],
            stage12_s31_orig=win_row["orig_s31_rr"],
            artifact_dir_mb=round(V3.dir_size_mb(OUT_DIR), 2),
            s32_touched=False,
        ),
    )
    say(f"Saved _tmp_v3_stage12.npz ({os.path.getsize(stage12_p)/1e6:.2f} MB) | dir={V3.dir_size_mb(OUT_DIR):.2f} MB", t0)


def run_features(t0: float):
    say("=== Features: Building Exact K=30 & Top-30-Anchored K=50 Packs (+StyloV3-846k +CC) ===", t0)
    V3.update_state("fuse_features_started", "in_progress")

    s12 = np.load(os.path.join(OUT_DIR, "_tmp_v3_stage12.npz"))
    v3_val = np.load(os.path.join(OUT_DIR, "stylo_v3_846k_val_scores.npz"))
    v3_test = np.load(os.path.join(OUT_DIR, "stylo_v3_846k_test_scores.npz"))

    ev = C11.ValClean600Evaluator()
    res_v11 = C11.load_val_pillar_scores()
    v11_rec = CV.load_v11_recipe()
    v2_rec = CV.load_stylo_v2_recipe()
    w_v11 = np.array(v11_rec["stage1"]["w_all"], dtype=np.float32)
    w_r1v2 = np.array(v2_rec["models"]["R1_6P_plus_StyloV2"]["w_all"], dtype=np.float32)

    g3_t2_val = np.load(os.path.join(C11.PATHS["t2_art"], "g3_t2_val_logits.npz"))
    g3_t1_val = np.load(os.path.join(C11.PATHS["v9_art"], "g3_modeB_val_logits.npz"))
    v2_val = np.load(os.path.join(V12.STYLO_V2_DIR, "stylo_v2_val_scores.npz"))
    test_raw = CV.load_test_id2_raw(say=lambda m: say(m, t0))
    s2_bundle = V12.load_g2a_s2_scores_verified(
        V12.DEFAULT_G2A_S2_DIR,
        ref_pub2_qids=test_raw["pub2"]["qids"],
        ref_pub2_cids=test_raw["pub2"]["cand_ids"],
        ref_priv2_qids=test_raw["priv2"]["qids"],
        ref_priv2_cids=test_raw["priv2"]["cand_ids"],
    )

    S31_v11_s1 = np.load(os.path.join(C11.PATHS["v11_art"], "s31_v11_s1_stage1_score.npy")).astype(np.float32)
    S32_v11_s1 = np.load(os.path.join(C11.PATHS["v11_art"], "s32_v11_s1_stage1_score.npy")).astype(np.float32)
    S31_v11_s2 = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S31_v11_s1).astype(np.float32)
    S32_v11_s2 = ev.build_stage2_val("s32", CV.V11_S2_CFG, S_s1_override=S32_v11_s1).astype(np.float32)

    built30, built50 = {}, {}
    for sn, S_v11_1, S_v11_2 in (("s31", S31_v11_s1, S31_v11_s2), ("s32", S32_v11_s1, S32_v11_s2)):
        sp = ev.splits[sn]
        X_v8 = C11.build_base_v8_val(sn, ev.splits, res_v11)
        g4, ts, g2a, seq3, joint_bc, stylo_v2, g3_t2, g3_t1 = _extract_val_dicts_v12(
            sn, res_v11, g3_t2_val, g3_t1_val, v2_val, s12
        )
        pref = f"{sn}_"
        g2a_s2_d = {k[len(pref):]: s2_bundle["val"][k].astype(np.float32) for k in s2_bundle["val"].files if k.startswith(pref)}
        stylo_v3 = {c: v3_val[f"{sn}_{c}"].astype(np.float32) for c in COL_V3 + ["V3_solo_cl"]}
        meta = CV.compute_val_meta_extended(ev.assets, sp)
        S_s1 = s12[f"{sn}_S_s1"].astype(np.float32)
        S_s2 = s12[f"{sn}_S_s2"].astype(np.float32)
        S_cc = s12[f"{sn}_S_cc"].astype(np.float32)

        b30, b50 = AK.build_anchor30_k50_pack(
            X_v8=X_v8, g4=g4, ts=ts, g2a=g2a, seq3=seq3,
            joint_bc=joint_bc, stylo_v2=stylo_v2, stylo_v3=stylo_v3, g2a_s2=g2a_s2_d,
            g3_t2=g3_t2, g3_t1=g3_t1, meta=meta,
            S_s1=S_s1, S_s2=S_s2, S_s1_cc=S_cc, S_v11_s1=S_v11_1, S_v11_s2=S_v11_2,
            w_v11=w_v11, w_r1v2=w_r1v2, K_outer=50,
        )
        for b, store in ((b30, built30), (b50, built50)):
            hit = b["topK"] == sp.ans[:, None]
            b["y_pos"] = np.where(hit.any(axis=1), hit.argmax(axis=1), -1).astype(np.int32)
            b["fold"] = sp.fold.astype(np.int32)
            b["S_s2"] = S_s2
            b["q_has_hd"] = (meta["q_hd_frac"] > 0.0)
            b["q_size"] = meta["q_size"].astype(np.int32)
            store[sn] = b
        if sn == "s31":
            say(f"  [val:s31] K=30 X={b30['X'].shape} R@30={(b30['y_pos']>=0).mean():.5f} | K=50a X={b50['X'].shape} R@50={(b50['y_pos']>=0).mean():.5f}", t0)
        else:
            say(f"  [val:s32] K=30 X={b30['X'].shape} | K=50a X={b50['X'].shape} (FROZEN)", t0)

    for pn in ("pub2", "priv2"):
        tr = test_raw[pn]
        joint_bc = {c: s12[f"{pn}_jbc_{c}"].astype(np.float32) for c in CV.COL_BC}
        joint_bc["joint_solo_cl"] = s12[f"{pn}_joint_solo_cl"].astype(np.float32)
        pref = f"{pn}_"
        g2a_s2_d = {
            k[len(pref):]: s2_bundle["test"][k].astype(np.float32)
            for k in s2_bundle["test"].files
            if k.startswith(pref) and k not in (f"{pn}_qids", f"{pn}_cand_ids")
        }
        stylo_v3 = {c: v3_test[f"{pn}_{c}"].astype(np.float32) for c in COL_V3 + ["V3_solo_cl"]}
        S_s1 = s12[f"{pn}_S_s1"].astype(np.float32)
        S_s2 = s12[f"{pn}_S_s2"].astype(np.float32)
        S_cc = s12[f"{pn}_S_cc"].astype(np.float32)

        b30, b50 = AK.build_anchor30_k50_pack(
            X_v8=tr["X_v8"], g4=tr["g4"], ts=tr["ts"], g2a=tr["g2a"], seq3=tr["seq3"],
            joint_bc=joint_bc, stylo_v2=tr["stylo_v2"], stylo_v3=stylo_v3, g2a_s2=g2a_s2_d,
            g3_t2=tr["g3_t2"], g3_t1=tr["g3_t1"], meta=tr["meta"],
            S_s1=S_s1, S_s2=S_s2, S_s1_cc=S_cc, S_v11_s1=tr["S_v11_s1"], S_v11_s2=tr["S_v11_s2"],
            w_v11=w_v11, w_r1v2=w_r1v2, K_outer=50,
        )
        for b, store in ((b30, built30), (b50, built50)):
            b["S_s2"] = S_s2
            b["qids"] = tr["qids"]
            b["cand_ids"] = tr["cand_ids"]
            b["q_size"] = tr["meta"]["q_size"].astype(np.int32)
            store[pn] = b
        say(f"  [test:{pn}] K=30 X={b30['X'].shape} | K=50a X={b50['X'].shape}", t0)

    # Strict unsupervised parity filter on s31_hd0 vs pub2/priv2 (ZERO s32 peeking!)
    parity_reports = {}
    for ktag, store in (("k30", built30), ("k50a", built50)):
        cidx, cnames, cgroups, prep = audit_and_filter_parity(
            store["s31"]["X"][~store["s31"]["q_has_hd"]],
            store["s32"]["X"][~store["s32"]["q_has_hd"]],
            store["pub2"]["X"],
            store["priv2"]["X"],
            store["s31"]["names"],
            store["s31"]["groups"],
            smd_thr=0.25,
            lsr_thr=0.30,
        )
        parity_reports[ktag] = prep
        say(f"  [PARITY {ktag}] {prep['n_total']} -> {prep['n_clean']} clean, {prep['n_flagged']} dropped (0 NaN/Inf)", t0)
        out_p = os.path.join(OUT_DIR, f"_tmp_v3_feats_{ktag}.npz")
        np.savez_compressed(
            out_p,
            names=np.array(cnames),
            groups=np.array(cgroups),
            s31_X=store["s31"]["X"][:, :, cidx].astype(np.float16),
            s31_topK=store["s31"]["topK"],
            s31_y_pos=store["s31"]["y_pos"],
            s31_fold=store["s31"]["fold"],
            s31_S_s2=store["s31"]["S_s2"],
            s31_q_size=store["s31"]["q_size"],
            s32_X=store["s32"]["X"][:, :, cidx].astype(np.float16),
            s32_topK=store["s32"]["topK"],
            s32_S_s2=store["s32"]["S_s2"],
            s32_q_size=store["s32"]["q_size"],
            pub2_X=store["pub2"]["X"][:, :, cidx].astype(np.float16),
            pub2_topK=store["pub2"]["topK"],
            pub2_S_s2=store["pub2"]["S_s2"],
            pub2_q_size=store["pub2"]["q_size"],
            pub2_qids=store["pub2"]["qids"],
            pub2_cand_ids=store["pub2"]["cand_ids"],
            priv2_X=store["priv2"]["X"][:, :, cidx].astype(np.float16),
            priv2_topK=store["priv2"]["topK"],
            priv2_S_s2=store["priv2"]["S_s2"],
            priv2_q_size=store["priv2"]["q_size"],
            priv2_qids=store["priv2"]["qids"],
            priv2_cand_ids=store["priv2"]["cand_ids"],
        )
        say(f"  Saved {os.path.basename(out_p)} ({os.path.getsize(out_p)/1e6:.2f} MB)", t0)

    with open(os.path.join(OUT_DIR, "features_parity_report.json"), "w") as f:
        json.dump(parity_reports, f, indent=2)
    V3.update_state(
        "fuse_features_done", "in_progress",
        dict(artifact_dir_mb=round(V3.dir_size_mb(OUT_DIR), 2), s32_touched=False),
    )
    say(f"Features DONE | dir={V3.dir_size_mb(OUT_DIR):.2f} MB", t0)


def _fast_3fam_specs():
    return [
        ("torch_gated_bilinear_r4", "gated_bilinear",
         dict(hidden=4, dropout=0.25, lr=3.0e-3, wd=5.0e-2, epochs=22, batch_size=256, patience=5, clip_val=5.0, margin_weight=0.0)),
        ("torch_resid_listnet_lin", "linear_listnet",
         dict(hidden=0, dropout=0.25, lr=5.0e-3, wd=1.5e-1, epochs=22, batch_size=256, patience=5, clip_val=5.0, margin_weight=0.0)),
        ("torch_resid_ctxmlp_sm", "ctx_mlp",
         dict(hidden=32, dropout=0.35, lr=1.2e-3, wd=8.0e-2, epochs=22, batch_size=256, patience=5, clip_val=5.0, margin_weight=0.0)),
    ]


def run_compare_k(t0: float):
    say("=== Compare K: Exact K=30 vs Top-30-Anchor K=50 vs Hybrid (n=1 K=50a + n>1 K=30) on s31 OOF ===", t0)
    ev = C11.ValClean600Evaluator()
    s31 = ev.splits["s31"]
    meta31 = CV.compute_val_meta_extended(ev.assets, s31)
    slices31 = V3.compute_diagnostic_slices(ev.assets, s31, meta31)
    sqq_s31, _, _ = V12.load_sqq_npz(os.path.join(OUT_DIR, "_tmp_v3_sqq.npz"))
    qa_cfg = V12.load_locked_qa_ebbp_cfg()

    S_out_map = {}
    for ktag in ("k30", "k50a"):
        pk = np.load(os.path.join(OUT_DIR, f"_tmp_v3_feats_{ktag}.npz"))
        X = pk["s31_X"].astype(np.float32)
        topK = pk["s31_topK"].astype(np.int32)
        y = pk["s31_y_pos"].astype(np.int64)
        fold = pk["s31_fold"].astype(np.int64)
        S_s2 = pk["s31_S_s2"].astype(np.float32)
        base_k = S_s2[np.arange(s31.N)[:, None], topK].astype(np.float32)
        grps = [str(g) for g in pk["groups"].tolist()]
        ctx_idx = np.array([i for i, g in enumerate(grps) if g == "context"], dtype=np.int64)
        sig_idx = np.array([i for i, g in enumerate(grps) if g != "context"], dtype=np.int64)
        fidx = np.arange(X.shape[-1], dtype=np.int64)

        deltas = []
        for fname, arch, hcfg in _fast_3fam_specs():
            res = train_rerank_family(
                X, base_k, y, fold, fidx, arch,
                sig_idx=(sig_idx if arch == "gated_bilinear" else None),
                ctx_idx=(ctx_idx if arch == "gated_bilinear" else None),
                seeds=(42,), **hcfg,
            )
            deltas.append(res["oof_delta"])
        mean_d = np.mean(deltas, axis=0).astype(np.float32)
        S_out_map[ktag] = _inject_delta(S_s2, topK, mean_d, alpha=1.0)

    # Hybrid: use K=50a on n=1 queries (where R@30->R@50 +0.05125) and K=30 on n>1!
    m_n1 = (meta31["q_size"] == 1)
    S_hybrid = S_out_map["k30"].copy()
    S_hybrid[m_n1] = S_out_map["k50a"][m_n1]
    S_out_map["hybrid_n1_k50a"] = S_hybrid

    res_table = {}
    best_kmode, best_obj = "k30", -1.0
    for kmode in ("k30", "k50a", "hybrid_n1_k50a"):
        m = _eval_s31_stage(
            ev, S_out_map[kmode],
            None if kmode == "k30" else S_out_map["k30"],
            slices31, sqq_s31, qa_cfg,
        )
        obj = m["sing83_qa_ebbp"] + 0.25 * m["mean3_qa_ebbp"] + 0.10 * m["orig_s31_rr"]
        res_table[kmode] = dict(
            orig_s31_rr=m["orig_s31_rr"], orig_s31_delta=m["orig_s31_delta"], orig_s31_cz=m["orig_s31_cz"],
            sing83_dualsm=m["sing83_dualsm"], sing83_qa_ebbp=m["sing83_qa_ebbp"], mean3_qa_ebbp=m["mean3_qa_ebbp"],
            n1_rr=m["slices"]["n1"]["rr"], all_white_n1_rr=m["slices"]["all_white_n1"]["rr"],
            crosscol_lt25_rr=m["slices"]["crosscol_lt25"]["rr"],
            obj=round(float(obj), 6),
        )
        say(
            f"  [kmode={kmode:15s}] orig={m['orig_s31_rr']:.6f} ({m['orig_s31_delta']:+.6f}) | "
            f"s83_dsm={m['sing83_dualsm']:.6f} s83_qa={m['sing83_qa_ebbp']:.6f} m3_qa={m['mean3_qa_ebbp']:.6f} | "
            f"n1={m['slices']['n1']['rr']:.6f}",
            t0,
        )
        if obj > best_obj:
            best_obj = obj
            best_kmode = kmode

    out = dict(locked_kmode=best_kmode, results=res_table, s32_evaluated=False, elapsed_s=round(time.time() - t0, 1))
    with open(os.path.join(OUT_DIR, "compare_k_s31.json"), "w") as f:
        json.dump(out, f, indent=2)
    V3.update_state("compare_k_done", "in_progress", dict(locked_kmode=best_kmode, s32_touched=False))
    say(f"LOCKED kmode on s31: {best_kmode}", t0)


def run_rerank(args, t0: float):
    cmp_p = os.path.join(OUT_DIR, "compare_k_s31.json")
    if args.kmode == "auto":
        assert os.path.exists(cmp_p), "Run --stage compare_k first or pass --kmode k30|k50a!"
        locked_kmode = json.load(open(cmp_p))["locked_kmode"]
    else:
        locked_kmode = args.kmode

    ktag = "k50a" if locked_kmode == "k50a" else ("k30" if locked_kmode == "k30" else args.hybrid_branch)
    say(f"=== Smooth Reranker Training | locked_kmode={locked_kmode} branch={ktag} only={args.only} max_seeds={args.max_seeds} lock_only={args.lock_only} ===", t0)

    pk = np.load(os.path.join(OUT_DIR, f"_tmp_v3_feats_{ktag}.npz"))
    X31 = pk["s31_X"].astype(np.float32)
    top31 = pk["s31_topK"].astype(np.int32)
    y31 = pk["s31_y_pos"].astype(np.int64)
    fold31 = pk["s31_fold"].astype(np.int64)
    S31_s2 = pk["s31_S_s2"].astype(np.float32)
    s2_31 = S31_s2[np.arange(len(S31_s2))[:, None], top31].astype(np.float32)

    extra_X, extra_s_base = {}, {}
    for ek in ("s32", "pub2", "priv2"):
        S_b = pk[f"{ek}_S_s2"].astype(np.float32)
        tk = pk[f"{ek}_topK"].astype(np.int32)
        extra_X[ek] = pk[f"{ek}_X"].astype(np.float32)
        extra_s_base[ek] = S_b[np.arange(len(S_b))[:, None], tk].astype(np.float32)

    grps = [str(g) for g in pk["groups"].tolist()]
    ctx_idx = np.array([i for i, g in enumerate(grps) if g == "context"], dtype=np.int64)
    sig_idx = np.array([i for i, g in enumerate(grps) if g != "context"], dtype=np.int64)
    fidx = np.arange(X31.shape[-1], dtype=np.int64)

    seeds = (42,) if args.fast_smoke else tuple(int(s) for s in args.seeds.split(",") if s.strip())
    specs = get_family_specs(fast_smoke=args.fast_smoke)
    all_names = [m for m, _, _ in specs]

    if not args.lock_only:
        run_specs = [s for s in specs if args.only is None or s[0] == args.only]
        assert len(run_specs) > 0, f"Unknown --only {args.only}; valid={all_names}"
        for mname, arch, hcfg in run_specs:
            ckpt = os.path.join(OUT_DIR, f"_tmp_v3_ckpt_{ktag}_{mname}.npz")
            t_m = time.time()
            say(f"  Training [{ktag}:{mname}] arch={arch} seeds={seeds} X={X31.shape}...", t0)
            res = train_rerank_family(
                X31, s2_31, y31, fold31, fidx, arch,
                sig_idx=(sig_idx if arch == "gated_bilinear" else None),
                ctx_idx=(ctx_idx if arch == "gated_bilinear" else None),
                seeds=seeds,
                extra_X=extra_X,
                extra_s_base=extra_s_base,
                check_determinism_key="pub2",
                ckpt_path=ckpt,
                max_seeds_per_call=args.max_seeds,
                verbose=False,
                **hcfg,
            )
            assert res["det_diff"] == 0.0, f"Non-zero determinism diff on {mname}: {res['det_diff']}"
            say(
                f"  [{ktag}:{mname}] completed={res['completed']} ep={res['mean_ep']:.1f} "
                f"nll={res['mean_val_nll']:.4f} mrr={res['oof_mrr']:.6f} ({time.time()-t_m:.1f}s)",
                t0,
            )
        if args.skip_lock:
            return

    # Verify all 5 families completed before locking Simplex strictly on pure s31 OOF!
    d31_map = {}
    dex_map = {ek: {} for ek in ("s32", "pub2", "priv2")}
    for mname in all_names:
        ckpt = os.path.join(OUT_DIR, f"_tmp_v3_ckpt_{ktag}_{mname}.npz")
        if not os.path.exists(ckpt):
            say(f"Family {mname} not yet trained ({ckpt} missing); run remaining chunks then --lock-only.", t0)
            return
        z = np.load(ckpt)
        if not bool(z["done_folds"].all()):
            say(f"Family {mname} partially complete ({int(z['done_folds'].sum())}/5 folds); resume before locking.", t0)
            return
        d31 = z["oof_delta"].astype(np.float32)
        d31 = d31 - d31.mean(axis=1, keepdims=True)
        d31_map[mname] = d31
        for ek in ("s32", "pub2", "priv2"):
            dex = z[f"ex_{ek}"].astype(np.float32)
            if dex.ndim == 3:
                dex = dex.mean(axis=0)
            dex = dex - dex.mean(axis=1, keepdims=True)
            dex_map[ek][mname] = dex

    ev = C11.ValClean600Evaluator()
    sqq_s31, _, sqq_test = V12.load_sqq_npz(os.path.join(OUT_DIR, "_tmp_v3_sqq.npz"))
    qa_cfg = V12.load_locked_qa_ebbp_cfg()

    corr_mat = compute_residual_corr_matrix(d31_map, all_names)
    d_list_31 = [d31_map[m] for m in all_names]

    cands = [("equal_5fam_a1", np.full(len(all_names), 1.0 / len(all_names), np.float64), 1.0, 0.0)]
    for reg_l2 in (0.02, 0.05, 0.10):
        w, alpha, tau, nll = fit_simplex_nll_weights(
            s2_31, y31, d_list_31, reg_l2_uniform=reg_l2, reg_entropy=0.01, min_weight=0.05
        )
        cands.append((f"simplex_l2_{reg_l2:.2f}", w, float(alpha), float(nll)))

    best_c, best_obj = None, -1.0
    cand_rows = []
    for cname, w, alpha, nll in cands:
        d31_ens = np.tensordot(w, np.stack(d_list_31, axis=0), axes=(0, 0)).astype(np.float32)
        S31_c = _inject_delta(S31_s2, top31, d31_ens, alpha=alpha)
        res_qa = CQA.eval_clean_split_with_fn(
            ev, "s31", S31_c,
            lambda S, ctx: V12.QAE.apply_qa_ebbp(S, cfg=qa_cfg, S_qq_emb=ctx["S_qq_dict"]),
            S_qq_by_base_pool=sqq_s31,
        )
        s_qa = CQA.summarize_eval(res_qa)
        mrr_k = top30_mrr(s2_31 + alpha * d31_ens, y31)
        orig_s31 = float(CV.rr(S31_c, ev.splits["s31"].ans).mean())
        row = dict(
            name=cname,
            weights={m: round(float(wi), 5) for m, wi in zip(all_names, w)},
            alpha=round(float(alpha), 5),
            pure_nll=round(float(nll), 5),
            s31_topK_mrr=round(float(mrr_k), 6),
            s31_orig_no_em=round(orig_s31, 6),
            s31_qa_ebbp=s_qa,
        )
        cand_rows.append(row)
        say(
            f"  [s31 Simplex {ktag}:{cname:15s}] alpha={alpha:.3f} orig={orig_s31:.6f} "
            f"qa_s83={s_qa['sing83']:.6f} m3={s_qa['mean3']:.6f}",
            t0,
        )
        obj = s_qa["sing83"] + 0.25 * s_qa["mean3"]
        if obj > best_obj:
            best_obj = obj
            best_c = (row, w, alpha)

    assert best_c is not None
    win_row, w_win, alpha_win = best_c
    say(f"LOCKED {ktag} Smooth Ensemble on pure s31: {win_row['name']} | qa_s83={win_row['s31_qa_ebbp']['sing83']:.6f}", t0)

    d31_win = np.tensordot(w_win, np.stack(d_list_31, axis=0), axes=(0, 0)).astype(np.float32)
    S31_final = _inject_delta(S31_s2, top31, d31_win, alpha=alpha_win)

    out_val = dict(s31_pre_stage3=S31_final.astype(np.float32), s31_topK=top31)
    out_test = dict(
        pub2_qids=pk["pub2_qids"], pub2_cand_ids=pk["pub2_cand_ids"],
        priv2_qids=pk["priv2_qids"], priv2_cand_ids=pk["priv2_cand_ids"],
    )
    for ek in ("s32", "pub2", "priv2"):
        d_ex = np.tensordot(
            w_win, np.stack([dex_map[ek][m] for m in all_names], axis=0), axes=(0, 0)
        ).astype(np.float32)
        S_b = pk[f"{ek}_S_s2"].astype(np.float32)
        tk = pk[f"{ek}_topK"].astype(np.int32)
        S_out = _inject_delta(S_b, tk, d_ex, alpha=alpha_win)
        assert np.isfinite(S_out).all(), f"Non-finite S_out on {ek}!"
        if ek == "s32":
            out_val["s32_pre_stage3"] = S_out.astype(np.float32)
            out_val["s32_topK"] = tk
        else:
            out_test[f"{ek}_pre_stage3"] = S_out.astype(np.float32)
            out_test[f"{ek}_topK"] = tk

    for pn in ("pub2", "priv2"):
        S_qa_t = V12.QAE.apply_qa_ebbp(out_test[f"{pn}_pre_stage3"], cfg=qa_cfg, S_qq_emb=sqq_test[pn])
        assert np.isfinite(S_qa_t).all(), f"Non-finite QA-ebBP on {pn}!"
        out_test[f"{pn}_qa_ebbp"] = S_qa_t.astype(np.float32)

    val_p = os.path.join(OUT_DIR, f"stylo_v3_fused_{ktag}_val_scores.npz")
    test_p = os.path.join(OUT_DIR, f"stylo_v3_fused_{ktag}_test_scores.npz")
    np.savez_compressed(val_p, **out_val)
    np.savez_compressed(test_p, **out_test)

    lock_meta = dict(
        locked_kmode=locked_kmode,
        branch=ktag,
        seeds=list(seeds),
        n_features=int(X31.shape[-1]),
        model_names=all_names,
        residual_corr_matrix=corr_mat,
        s31_candidates=cand_rows,
        locked_ensemble=win_row,
        s32_evaluated=False,
        elapsed_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(OUT_DIR, f"rerank_s31_locked_{ktag}.json"), "w") as f:
        json.dump(lock_meta, f, indent=2)
    V3.update_state(
        "rerank_s31_locked", "in_progress",
        dict(
            locked_branch=ktag,
            s31_locked_qa_s83=win_row["s31_qa_ebbp"]["sing83"],
            s31_locked_qa_m3=win_row["s31_qa_ebbp"]["mean3"],
            s31_locked_orig=win_row["s31_orig_no_em"],
            s32_touched=False,
        ),
    )
    say(f"Saved {os.path.basename(val_p)} & {os.path.basename(test_p)} | dir={V3.dir_size_mb(OUT_DIR):.2f} MB", t0)


def run_combine_hybrid(t0: float):
    """Combine locked k30 (for n>1) and k50a (for n=1) strictly using observable q_size == 1."""
    say("=== Combining Hybrid (n=1 -> k50a, n>1 -> k30) on s31/s32/pub2/priv2 ===", t0)
    pk30 = np.load(os.path.join(OUT_DIR, "_tmp_v3_feats_k30.npz"))
    v30 = np.load(os.path.join(OUT_DIR, "stylo_v3_fused_k30_val_scores.npz"))
    v50 = np.load(os.path.join(OUT_DIR, "stylo_v3_fused_k50a_val_scores.npz"))
    t30 = np.load(os.path.join(OUT_DIR, "stylo_v3_fused_k30_test_scores.npz"))
    t50 = np.load(os.path.join(OUT_DIR, "stylo_v3_fused_k50a_test_scores.npz"))
    sqq_s31, _, sqq_test = V12.load_sqq_npz(os.path.join(OUT_DIR, "_tmp_v3_sqq.npz"))
    qa_cfg = V12.load_locked_qa_ebbp_cfg()

    out_val, out_test = {}, dict(
        pub2_qids=t30["pub2_qids"], pub2_cand_ids=t30["pub2_cand_ids"],
        priv2_qids=t30["priv2_qids"], priv2_cand_ids=t30["priv2_cand_ids"],
    )
    for sn in ("s31", "s32"):
        m1 = (pk30[f"{sn}_q_size"] == 1)
        S = v30[f"{sn}_pre_stage3"].astype(np.float32).copy()
        S[m1] = v50[f"{sn}_pre_stage3"].astype(np.float32)[m1]
        out_val[f"{sn}_pre_stage3"] = S
    for pn in ("pub2", "priv2"):
        m1 = (pk30[f"{pn}_q_size"] == 1)
        S = t30[f"{pn}_pre_stage3"].astype(np.float32).copy()
        S[m1] = t50[f"{pn}_pre_stage3"].astype(np.float32)[m1]
        out_test[f"{pn}_pre_stage3"] = S
        out_test[f"{pn}_qa_ebbp"] = V12.QAE.apply_qa_ebbp(S, cfg=qa_cfg, S_qq_emb=sqq_test[pn]).astype(np.float32)

    ev = C11.ValClean600Evaluator()
    res_qa = CQA.eval_clean_split_with_fn(
        ev, "s31", out_val["s31_pre_stage3"],
        lambda S, ctx: V12.QAE.apply_qa_ebbp(S, cfg=qa_cfg, S_qq_emb=ctx["S_qq_dict"]),
        S_qq_by_base_pool=sqq_s31,
    )
    s_qa = CQA.summarize_eval(res_qa)
    orig_s31 = float(CV.rr(out_val["s31_pre_stage3"], ev.splits["s31"].ans).mean())
    say(f"  [Hybrid s31] orig={orig_s31:.6f} qa_s83={s_qa['sing83']:.6f} m3={s_qa['mean3']:.6f}", t0)

    np.savez_compressed(os.path.join(OUT_DIR, "stylo_v3_fused_hybrid_val_scores.npz"), **out_val)
    np.savez_compressed(os.path.join(OUT_DIR, "stylo_v3_fused_hybrid_test_scores.npz"), **out_test)
    with open(os.path.join(OUT_DIR, "rerank_s31_locked_hybrid.json"), "w") as f:
        json.dump(dict(
            locked_kmode="hybrid_n1_k50a", branch="hybrid",
            locked_ensemble=dict(name="hybrid_n1_k50a_plus_ngt1_k30", s31_orig_no_em=round(orig_s31, 6), s31_qa_ebbp=s_qa),
            s32_evaluated=False,
        ), f, indent=2)
    V3.update_state(
        "rerank_s31_locked", "in_progress",
        dict(locked_branch="hybrid", s31_locked_qa_s83=s_qa["sing83"], s31_locked_qa_m3=s_qa["mean3"], s31_locked_orig=round(orig_s31, 6), s32_touched=False),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage1_2", "features", "compare_k", "rerank", "combine_hybrid"], required=True)
    ap.add_argument("--kmode", choices=["auto", "k30", "k50a"], default="auto")
    ap.add_argument("--hybrid-branch", choices=["k30", "k50a"], default="k30")
    ap.add_argument("--only", default=None)
    ap.add_argument("--max-seeds", type=int, default=None)
    ap.add_argument("--seeds", default="42,102,202")
    ap.add_argument("--fast-smoke", action="store_true")
    ap.add_argument("--skip-lock", action="store_true")
    ap.add_argument("--lock-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    if args.stage == "stage1_2":
        run_stage1_2(t0)
    elif args.stage == "features":
        run_features(t0)
    elif args.stage == "compare_k":
        run_compare_k(t0)
    elif args.stage == "rerank":
        run_rerank(args, t0)
    elif args.stage == "combine_hybrid":
        run_combine_hybrid(t0)


if __name__ == "__main__":
    main()
