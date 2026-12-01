#!/usr/bin/env python3
"""Exact-Parity s31 OOF + Frozen s32 Evaluation using ValClean600Evaluator.build_stage2_val.

Guarantees:
  - Asserts exact bit-parity with v11_s1 (0.781389) and v11_s1 + GBDT ens3fam (0.785900)
    on clean_sub_s32/sing83 (DualSM).
  - Reuses 100% s31-locked Stage-1 CL weights from selected_recipe.json (never re-tuned on s32!).
  - Completes in <= 55s on 2-thread CPU.
"""
from __future__ import annotations

import json
import os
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
    apply_stage1_frozen,
    build_base_v8_val,
    build_feature_matrix_val_v11,
    load_pillar_embs_val,
    load_val_pillar_scores,
    paired_stats_honest,
    recall_at_k,
    rr,
    score_val_split_all_methods,
    summarize_l1,
    update_state,
    zrow,
)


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
            n=int(m.sum()), rr=round(float(rv[m].mean()), 6), ref=round(float(ref_v[m].mean()), 6),
            d=round(float(ps["d"]), 6), cse=round(float(ps["cse"]), 6), cz=round(float(ps["cz"]), 2),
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
            n=int(m.sum()), rr=round(float(rv[m].mean()), 6), ref=round(float(ref_s83_vec[m].mean()), 6),
            d=round(float(ps["d"]), 6), cse=round(float(ps["cse"]), 6), cz=round(float(ps["cz"]), 2),
        )
    return out


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    recipe = json.load(open(os.path.join(OUT_DIR, "selected_recipe.json")))
    hp = recipe["joint_hp"]
    preset = recipe["preset"]
    col_BC = recipe["col_BC"]
    all_keys = recipe["all_keys"]

    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s31, s32 = ev.splits["s31"], ev.splits["s32"]
    meta32 = ev.metas["s32"]
    cc32 = compute_cross_color_masks(ev.assets, s32)

    # EXACT Stage-1 and Stage-2 baselines (PRE-DualSM!)
    S31_v11_s1 = np.load(os.path.join(V11_PATHS["v11_art"], "s31_v11_s1_stage1_score.npy")).astype(np.float32)
    S32_v11_s1 = np.load(os.path.join(V11_PATHS["v11_art"], "s32_v11_s1_stage1_score.npy")).astype(np.float32)
    S31_v11_s2 = ev.build_stage2_val("s31", V11_S2_CFG, S_s1_override=S31_v11_s1).astype(np.float32)
    S32_v11_s2 = ev.build_stage2_val("s32", V11_S2_CFG, S_s1_override=S32_v11_s1).astype(np.float32)

    gbdt_v = np.load(os.path.join(GBDT_DIR, "gbdt_rerank_val_logits.npz"))
    rows = np.arange(s32.N)[:, None]
    tk31 = gbdt_v["s31_top30"].astype(np.int32)
    tk32 = gbdt_v["s32_top30"].astype(np.int32)
    # Verify exact s2_30 parity with GBDT!
    s2_30_diff = float(np.max(np.abs(S32_v11_s2[rows, tk32] - gbdt_v["s32_s2_30"])))
    say(f"EXACT Stage-2 bit-parity vs gbdt_rerank_val_logits s32_s2_30: max_diff = {s2_30_diff:.2e}")
    assert s2_30_diff < 1e-4, f"Stage-2 parity mismatch: {s2_30_diff}"

    gbdt_delta_s31 = (gbdt_v["s31_ens3fam_logits"] - gbdt_v["s31_s2_30"]).astype(np.float32)
    gbdt_delta_s32 = (gbdt_v["s32_ens3fam_logits"] - gbdt_v["s32_s2_30"]).astype(np.float32)
    S31_gbdt_s2 = S31_v11_s2.copy()
    S31_gbdt_s2[rows, tk31] += gbdt_delta_s31
    S32_gbdt_s2 = S32_v11_s2.copy()
    S32_gbdt_s2[rows, tk32] += gbdt_delta_s32

    ref31_v11_np = ev.eval_layer1_all_slices("s31", S31_v11_s2, stage3_cfg=dict(method="none"))
    ref31_v11_ds = ev.eval_layer1_all_slices("s31", S31_v11_s2, stage3_cfg=V11_S3_CFG)
    ref31_gb_np = ev.eval_layer1_all_slices("s31", S31_gbdt_s2, stage3_cfg=dict(method="none"))
    ref31_gb_ds = ev.eval_layer1_all_slices("s31", S31_gbdt_s2, stage3_cfg=V11_S3_CFG)

    ref32_v11_np = ev.eval_layer1_all_slices("s32", S32_v11_s2, stage3_cfg=dict(method="none"))
    ref32_v11_ds = ev.eval_layer1_all_slices("s32", S32_v11_s2, stage3_cfg=V11_S3_CFG)
    ref32_gb_np = ev.eval_layer1_all_slices("s32", S32_gbdt_s2, stage3_cfg=dict(method="none"))
    ref32_gb_ds = ev.eval_layer1_all_slices("s32", S32_gbdt_s2, stage3_cfg=V11_S3_CFG)

    v11_s83 = ref32_v11_ds["sing83"]["rr"]
    gb_s83 = ref32_gb_ds["sing83"]["rr"]
    say(
        f"EXACT BASELINE PARITY on clean_sub_s32 (DualSM):\n"
        f"  v11_s1        : sing83={v11_s83:.6f} (expected 0.781389, diff={abs(v11_s83-0.781389):.2e}) | mean3={summarize_l1(ref32_v11_ds)['mean3']:.6f}\n"
        f"  v11_s1 + GBDT : sing83={gb_s83:.6f} (expected 0.785900, diff={abs(gb_s83-0.785900):.2e}) | mean3={summarize_l1(ref32_gb_ds)['mean3']:.6f}"
    )
    assert abs(v11_s83 - 0.781389) < 2e-6, f"v11_s1 parity fail: {v11_s83}"
    assert abs(gb_s83 - 0.785900) < 2e-6, f"gbdt parity fail: {gb_s83}"

    # 1. Exact-parity s31 OOF table (reusing cached _tmp_s31_scores.npz!)
    say("\n=== EXACT-PARITY s31 5-FOLD OOF (clean_sub_s31 DualSM) ===")
    z31 = np.load(os.path.join(OUT_DIR, "_tmp_s31_scores.npz"))
    s31_exact = {}
    for mname in list(recipe["models"].keys()) + ["R2_postS1_b20"]:
        if mname == "R2_postS1_b20":
            S_s1 = (0.80 * S31_v11_s1 + 0.20 * z31["s31_Joint_Solo_CL_s1_oof"]).astype(np.float32)
        else:
            S_s1 = z31[f"s31_{mname}_s1_oof"].astype(np.float32)
        S_s2 = ev.build_stage2_val("s31", V11_S2_CFG, S_s1_override=S_s1).astype(np.float32)
        ev1 = eval_clean_paired(ev, "s31", S_s2, ref31_v11_np, ref31_v11_ds, s31)
        S_gb = S_s2.copy()
        S_gb[rows, tk31] += gbdt_delta_s31
        ev2 = eval_clean_paired(ev, "s31", S_gb, ref31_gb_np, ref31_gb_ds, s31)
        s31_exact[mname] = dict(vs_v11=ev1, plus_gbdt_vs_gbdt=ev2)
        d1 = ev1["dualsm"]["vs_ref"]["sing83"]
        d2 = ev2["dualsm"]["vs_ref"]["sing83"]
        say(
            f"  {mname:22s} | vs v11: s83={ev1['dualsm']['sing83']:.6f} ({d1['d']:+.5f}, cz={d1['cz']:+.2f}) m3={ev1['dualsm']['mean3']:.6f} | "
            f"+GBDT: s83={ev2['dualsm']['sing83']:.6f} ({d2['d']:+.5f}, cz={d2['cz']:+.2f})"
        )

    # 2. Compute exact float32 S32_6p (14 methods) and evaluate ONE-SHOT FROZEN on s32
    emb_val = load_pillar_embs_val(ev.assets)
    tp = time.time()
    S32_6p = score_val_split_all_methods(ev.assets, s32, emb_val, preset_name=preset, compute_s2s=True, **hp)
    say(f"\nComputed exact {preset} (14 methods) on s32 in {time.time()-tp:.1f}s.")

    v11_recipe = json.load(open(os.path.join(V11_PATHS["v11_art"], "v11_s1_selected_recipe.json")))["stage1"]
    res_pillars = load_val_pillar_scores()
    X32_v11, _ = build_feature_matrix_val_v11(
        "s32", build_base_v8_val("s32", ev.splits, res_pillars), res_pillars,
        g4_keys=v11_recipe["g4_keys"], ts_keys=v11_recipe["ts_keys"],
        g2a_keys=v11_recipe["g2a_keys"], seq3_keys=v11_recipe["seq3_keys"],
    )

    n_pools = len(s32.pools)
    S32_s1_map = {}
    for mname, mcfg in recipe["models"].items():
        cols = mcfg["cols"]
        kind = mcfg["kind"]
        if kind == "full_stage1":
            X_in = np.concatenate([X32_v11, np.stack([S32_6p[c] for c in cols], axis=-1)], axis=-1).astype(np.float32)
        elif kind == "resid_stage1":
            X_in = np.concatenate([zrow(S32_v11_s1)[..., None], np.stack([S32_6p[c] for c in cols], axis=-1)], axis=-1).astype(np.float32)
        else:
            X_in = np.stack([S32_6p[c] for c in cols], axis=-1).astype(np.float32)
        S32_s1_map[mname] = apply_stage1_frozen(X_in, mcfg["w_all"], mcfg["scale_all"], mcfg["hub_all"], n_pools)
    S32_s1_map["R2_postS1_b20"] = (0.80 * S32_v11_s1 + 0.20 * S32_s1_map["Joint_Solo_CL"]).astype(np.float32)

    say("\n=== EXACT-PARITY ONE-SHOT FROZEN clean_sub_s32 (DualSM & NoPP) ===")
    frozen_clean_s32 = {}
    frozen_orig_s32 = {}
    for name, S_s1 in S32_s1_map.items():
        S_s2 = ev.build_stage2_val("s32", V11_S2_CFG, S_s1_override=S_s1).astype(np.float32)
        ev1 = eval_clean_paired(ev, "s32", S_s2, ref32_v11_np, ref32_v11_ds, s32)

        S_s2_gb = S_s2.copy()
        S_s2_gb[rows, tk32] += gbdt_delta_s32
        ev2 = eval_clean_paired(ev, "s32", S_s2_gb, ref32_gb_np, ref32_gb_ds, s32)

        frozen_clean_s32[name] = dict(vs_v11=ev1, plus_gbdt_vs_gbdt=ev2)
        frozen_orig_s32[name] = dict(
            vs_v11_noem=orig_s32_breakdown(S_s2, S32_v11_s2, s32, meta32, cc32),
            plus_gbdt_noem=orig_s32_breakdown(S_s2_gb, S32_gbdt_s2, s32, meta32, cc32),
        )
        d1 = ev1["dualsm"]["vs_ref"]["sing83"]
        d2 = ev2["dualsm"]["vs_ref"]["sing83"]
        d1n = ev1["nopp"]["vs_ref"]["sing83"]
        say(
            f"  {name:22s} | NoPP s83={ev1['nopp']['sing83']:.6f} ({d1n['d']:+.5f}, cz={d1n['cz']:+.2f}) | "
            f"DualSM s83={ev1['dualsm']['sing83']:.6f} ({d1['d']:+.5f}, cz={d1['cz']:+.2f}) m3={ev1['dualsm']['mean3']:.6f} cmax={ev1['dualsm']['clean_max']:.6f} | "
            f"+GBDT s83={ev2['dualsm']['sing83']:.6f} ({d2['d']:+.5f}, cz={d2['cz']:+.2f}) m3={ev2['dualsm']['mean3']:.6f}"
        )

    # Detailed slices on clean_sub_s32/sing83 and original s32 No-EM for primary winner R1_6P_plus_BC
    S32_pri_s2 = ev.build_stage2_val("s32", V11_S2_CFG, S_s1_override=S32_s1_map["R1_6P_plus_BC"]).astype(np.float32)
    S32_pri_gb = S32_pri_s2.copy()
    S32_pri_gb[rows, tk32] += gbdt_delta_s32
    s83_slices_v11 = clean_s32_s83_slices(ev, S32_pri_s2, ref32_v11_ds["sing83"]["rr_vec"], s32, meta32, cc32)
    s83_slices_gb = clean_s32_s83_slices(ev, S32_pri_gb, ref32_gb_ds["sing83"]["rr_vec"], s32, meta32, cc32)

    say("\n--- Primary Winner R1_6P_plus_BC on clean_sub_s32/sing83 (DualSM) Slices ---")
    for slk in ("all", "HD==0", "n=1", "n1_cross_heavy", "n1_same_heavy", "n=2", "n=3", "n=5", "sing", "rep"):
        if slk in s83_slices_v11:
            v1, v2 = s83_slices_v11[slk], s83_slices_gb[slk]
            say(
                f"  {slk:15s} (n={v1['n']:4d}): vs_v11={v1['rr']:.5f} ({v1['d']:+.5f}, cz={v1['cz']:+.2f}) | "
                f"+GBDT={v2['rr']:.5f} ({v2['d']:+.5f}, cz={v2['cz']:+.2f})"
            )

    say("\n--- Primary Winner R1_6P_plus_BC on Original s32 No-EM (vs v11_s1 Stage-2 & +GBDT) ---")
    ob1 = frozen_orig_s32["R1_6P_plus_BC"]["vs_v11_noem"]
    ob2 = frozen_orig_s32["R1_6P_plus_BC"]["plus_gbdt_noem"]
    say(f"  vs_v11: all={ob1['all']:.6f} top1={ob1['top1']:.6f} ({ob1['top1_d']:+.5f}) r20={ob1['r20']:.6f} r30={ob1['r30']:.6f}")
    say(f"  +GBDT : all={ob2['all']:.6f} top1={ob2['top1']:.6f} ({ob2['top1_d']:+.5f}) r20={ob2['r20']:.6f} r30={ob2['r30']:.6f}")
    for slk in ("all", "HD==0", "n=1", "n1_cross_heavy", "n1_same_heavy", "n=2", "n=3", "n=5", "sing", "rep"):
        if slk in ob1["slices"]:
            v1, v2 = ob1["slices"][slk], ob2["slices"][slk]
            say(f"    {slk:15s} (n={v1['n']:4d}): vs_v11={v1['rr']:.5f} ({v1['d']:+.5f}, cz={v1['cz']:+.2f}) | +GBDT={v2['rr']:.5f} ({v2['d']:+.5f}, cz={v2['cz']:+.2f})")

    # Save exact results JSONs
    old_s31 = json.load(open(os.path.join(OUT_DIR, "s31_ablation_results.json")))
    old_s31["baselines_clean_s31"] = dict(
        v11_s1=dict(nopp=summarize_l1(ref31_v11_np), dualsm=summarize_l1(ref31_v11_ds)),
        v11_s1_plus_gbdt=dict(nopp=summarize_l1(ref31_gb_np), dualsm=summarize_l1(ref31_gb_ds)),
    )
    old_s31["s31_models_exact_parity"] = s31_exact
    with open(os.path.join(OUT_DIR, "s31_ablation_results.json"), "w") as f:
        json.dump(old_s31, f, indent=2)

    out_s32 = dict(
        generated_at=datetime.now().astimezone().isoformat(),
        s2_30_parity_diff=s2_30_diff,
        baselines_clean_s32=dict(
            v11_s1=dict(nopp=summarize_l1(ref32_v11_np), dualsm=summarize_l1(ref32_v11_ds)),
            v11_s1_plus_gbdt=dict(nopp=summarize_l1(ref32_gb_np), dualsm=summarize_l1(ref32_gb_ds)),
        ),
        frozen_clean_s32=frozen_clean_s32,
        frozen_orig_s32=frozen_orig_s32,
        primary_s83_slices=dict(vs_v11=s83_slices_v11, plus_gbdt_vs_gbdt=s83_slices_gb),
    )
    with open(os.path.join(OUT_DIR, "frozen_s32_results.json"), "w") as f:
        json.dump(out_s32, f, indent=2)

    # Save final compact joint_emb_val_scores.npz directly (~52 MB!) and remove both _tmp files!
    val_npz = os.path.join(OUT_DIR, "joint_emb_val_scores.npz")
    val_pack = dict(
        s31_r1_bc_s1_oof=z31["s31_R1_6P_plus_BC_s1_oof"].astype(np.float32),
        s31_r1_bc_s2_oof=ev.build_stage2_val("s31", V11_S2_CFG, S_s1_override=z31["s31_R1_6P_plus_BC_s1_oof"].astype(np.float32)).astype(np.float32),
        s31_joint_solo_cl_oof=z31["s31_Joint_Solo_CL_s1_oof"].astype(np.float32),
        s32_r1_bc_s1=S32_s1_map["R1_6P_plus_BC"].astype(np.float32),
        s32_r1_bc_s2=S32_pri_s2.astype(np.float32),
        s32_joint_solo_cl=S32_s1_map["Joint_Solo_CL"].astype(np.float32),
    )
    # Also store the 11 col_BC raw component matrices for s31 & s32 in float16 (reusable by future Stage-1 / GBDT!)
    for k in col_BC:
        val_pack[f"s31_{k}"] = z31[f"s31_{k}"].astype(np.float16)
        val_pack[f"s32_{k}"] = S32_6p[k].astype(np.float16)
    np.savez_compressed(val_npz, **val_pack)
    say(f"\n[SAVED] {val_npz} ({os.path.getsize(val_npz)/1e6:.2f} MB)")

    # Clean up temporary files immediately to preserve disk space!
    for fn in ("_tmp_s31_scores.npz", "_tmp_s32_scores.npz"):
        fp = os.path.join(OUT_DIR, fn)
        if os.path.exists(fp):
            os.remove(fp)
            say(f"Cleaned temp file: {fn}")

    update_state(
        "step2_exact_parity_s32_done",
        "in_progress",
        dict(
            s2_30_parity_diff=s2_30_diff,
            v11_s1_s32_s83=round(float(v11_s83), 6),
            gbdt_s32_s83=round(float(gb_s83), 6),
            r1_bc_s32_s83=frozen_clean_s32["R1_6P_plus_BC"]["vs_v11"]["dualsm"]["sing83"],
            r1_bc_s32_s83_d=frozen_clean_s32["R1_6P_plus_BC"]["vs_v11"]["dualsm"]["vs_ref"]["sing83"]["d"],
            r1_bc_s32_s83_cz=frozen_clean_s32["R1_6P_plus_BC"]["vs_v11"]["dualsm"]["vs_ref"]["sing83"]["cz"],
            r1_bc_gbdt_s32_s83=frozen_clean_s32["R1_6P_plus_BC"]["plus_gbdt_vs_gbdt"]["dualsm"]["sing83"],
            r1_bc_gbdt_s32_s83_d=frozen_clean_s32["R1_6P_plus_BC"]["plus_gbdt_vs_gbdt"]["dualsm"]["vs_ref"]["sing83"]["d"],
            r1_bc_gbdt_s32_s83_cz=frozen_clean_s32["R1_6P_plus_BC"]["plus_gbdt_vs_gbdt"]["dualsm"]["vs_ref"]["sing83"]["cz"],
            elapsed_sec=round(time.time() - t0, 1),
        ),
    )
    say(f"Step 2 EXACT-PARITY COMPLETE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
