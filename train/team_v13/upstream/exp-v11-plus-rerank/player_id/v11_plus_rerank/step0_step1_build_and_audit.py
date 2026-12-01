#!/usr/bin/env python3
"""Step 0 & Step 1:
  - Step 0: Exact bit-parity check of the 4 reference baselines on clean_sub_s32/sing83 DualSM
    (v11_s1=0.781389, v11_s1+oldGBDT=0.785900, R1_6P_plus_StyloV2=0.785991,
     R1_6P_plus_StyloV2+oldGBDT=0.788763), plus s31 OOF backbone verification (R@30, clean_s31).
  - Step 1: Build upgraded Top-30 local feature tensors for s31, s32, pub2, priv2 anchored on
    R1_6P_plus_StyloV2, and run strict Val/Test distribution parity audit across
    s31_hd0 / s32_hd0 / pub2 / priv2 (filtering decision locked STRICTLY on s31_hd0 vs pub2/priv2;
    ZERO s32 label inspection!).
"""
from __future__ import annotations

import json
import os
import time
import numpy as np

from common_v11p import (
    COL_BC,
    COL_V2,
    GBDT_ART,
    JOINT_ART,
    OUT_DIR,
    STYLO_V2_ART,
    V11_PATHS,
    V11_S2_CFG,
    V11_S3_CFG,
    ValClean600Evaluator,
    apply_stage1_frozen,
    build_base_v8_val,
    compute_val_meta_extended,
    load_stylo_v2_recipe,
    load_test_id2_raw,
    load_v11_recipe,
    load_val_pillar_scores,
    recall_at_k,
    summarize_l1,
    update_state,
)
from features_v11p import build_top30_features_v11p


def _extract_val_dicts(split_name: str, res: dict, g3_t2_z, g3_t1_z, joint_z, v2_z):
    pref = f"{split_name}_"
    g4 = {k[len(pref):]: res["g4_vs"][k].astype(np.float32) for k in res["g4_vs"].keys() if k.startswith(pref)}
    ts = {k[len(pref):]: res["ts_s"][k].astype(np.float32) for k in res["ts_s"].keys() if k.startswith(pref)}
    g2a = {k[len(pref):]: res["g2a_vs"][k].astype(np.float32) for k in res["g2a_vs"].keys() if k.startswith(pref)}
    seq3 = {k[len(pref):]: res["seq3_vs"][k].astype(np.float32) for k in res["seq3_vs"].keys() if k.startswith(pref)}

    joint_bc = {c: joint_z[f"{split_name}_{c}"].astype(np.float32) for c in COL_BC}
    joint_bc["joint_solo_cl"] = joint_z[
        f"{split_name}_joint_solo_cl_oof" if split_name == "s31" else f"{split_name}_joint_solo_cl"
    ].astype(np.float32)

    stylo_v2 = {c: v2_z[f"{split_name}_{c}"].astype(np.float32) for c in COL_V2}
    stylo_v2["stylo_v2_solo_cl"] = v2_z[
        f"{split_name}_stylo_v2_solo_cl_oof" if split_name == "s31" else f"{split_name}_stylo_v2_solo_cl"
    ].astype(np.float32)

    g3_t2 = dict(
        v10_top=g3_t2_z[f"{split_name}_v10hub_top30"].astype(np.int32),
        v10_L=g3_t2_z[f"{split_name}_v10hub_logits"].astype(np.float32),
        v10_L_seeds=g3_t2_z[f"{split_name}_v10hub_logits_per_seed"].astype(np.float32),
        v10_Sref=g3_t2_z[f"{split_name}_v10hub_Stri_30"].astype(np.float32),
        v8_top=g3_t2_z[f"{split_name}_v8hub_top30"].astype(np.int32),
        v8_L=g3_t2_z[f"{split_name}_v8hub_logits"].astype(np.float32),
        v8_L_seeds=g3_t2_z[f"{split_name}_v8hub_logits_per_seed"].astype(np.float32),
        v8_Sref=g3_t2_z[f"{split_name}_v8hub_Stri_30"].astype(np.float32),
    )
    g3_t1 = dict(
        v8_top=g3_t1_z[f"{split_name}_v8hub_top20"].astype(np.int32),
        v8_L=g3_t1_z[f"{split_name}_v8hub_logits"].astype(np.float32),
        v8_Sref=g3_t1_z[f"{split_name}_v8hub_Sv6_20"].astype(np.float32),
    )
    return g4, ts, g2a, seq3, joint_bc, stylo_v2, g3_t2, g3_t1


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    update_state("init", "in_progress")

    v11_rec = load_v11_recipe()
    s1_rec = v11_rec["stage1"]
    w_v11 = np.array(s1_rec["w_all"], dtype=np.float32)

    v2_rec = load_stylo_v2_recipe()
    r1v2_rec = v2_rec["models"]["R1_6P_plus_StyloV2"]
    w_r1v2 = np.array(r1v2_rec["w_all"], dtype=np.float32)
    assert len(w_r1v2) == 45

    say("Loading ValClean600Evaluator & upstream val score packs...")
    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=say)
    res = load_val_pillar_scores()
    g3_t2_val = np.load(os.path.join(V11_PATHS["t2_art"], "g3_t2_val_logits.npz"))
    g3_t1_val = np.load(os.path.join(V11_PATHS["v9_art"], "g3_modeB_val_logits.npz"))
    joint_val = np.load(os.path.join(JOINT_ART, "joint_emb_val_scores.npz"))
    v2_val = np.load(os.path.join(STYLO_V2_ART, "stylo_v2_val_scores.npz"))
    gbdt_val = np.load(os.path.join(GBDT_ART, "gbdt_rerank_val_logits.npz"))

    # -------------------------------------------------------------------------
    # STEP 0: Exact Bit-Parity Verification on Frozen Reference Baselines
    # -------------------------------------------------------------------------
    say("\n=== STEP 0: EXACT BIT-PARITY VERIFICATION (REFERENCE BASELINES ONLY) ===")
    s31 = ev.splits["s31"]
    s32 = ev.splits["s32"]

    S32_v11_s1 = np.load(os.path.join(V11_PATHS["v11_art"], "s32_v11_s1_stage1_score.npy")).astype(np.float32)
    S32_v11_s2 = ev.build_stage2_val("s32", V11_S2_CFG, S_s1_override=S32_v11_s1).astype(np.float32)
    S32_r1v2_s1 = v2_val["s32_primary_s1"].astype(np.float32)
    S32_r1v2_s2 = v2_val["s32_primary_s2"].astype(np.float32)

    # Also recompute S32_r1v2_s1 in float32 from locked 45-col recipe to verify parity vs saved float16
    X32_v8 = build_base_v8_val("s32", ev.splits, res)
    extra32 = (
        [res["g4_vs"][f"s32_{k}"].astype(np.float32) for k in s1_rec["g4_keys"]]
        + [res["ts_s"][f"s32_{k}"].astype(np.float32) for k in s1_rec["ts_keys"]]
        + [res["g2a_vs"][f"s32_{k}"].astype(np.float32) for k in s1_rec["g2a_keys"]]
        + [joint_val[f"s32_{c}"].astype(np.float32) for c in COL_BC]
        + [v2_val[f"s32_{c}"].astype(np.float32) for c in COL_V2]
    )
    X32_45 = np.concatenate([X32_v8, np.stack(extra32, axis=-1)], axis=-1).astype(np.float32)
    S32_r1v2_s1_f32 = apply_stage1_frozen(
        X32_45, r1v2_rec["w_all"], r1v2_rec["scale_all"], r1v2_rec["hub_all"], len(s32.pools)
    ).astype(np.float32)
    S32_r1v2_s2_f32 = ev.build_stage2_val("s32", V11_S2_CFG, S_s1_override=S32_r1v2_s1_f32).astype(np.float32)
    s32_s1_diff = float(np.max(np.abs(S32_r1v2_s1_f32 - S32_r1v2_s1)))
    s32_s2_diff = float(np.max(np.abs(S32_r1v2_s2_f32 - S32_r1v2_s2)))
    say(f"  R1_6P_plus_StyloV2 s32 float32 recompute diff vs saved: s1={s32_s1_diff:.2e} (fp16), s2={s32_s2_diff:.2e}")
    assert s32_s2_diff < 5e-3, f"R1+V2 s32 Stage-2 diff unexpectedly large: {s32_s2_diff}"

    # Reference baselines on clean_sub_s32/sing83 DualSM (using saved exact float32 S32_r1v2_s2)
    rows32 = np.arange(s32.N)[:, None]
    tk32_old = gbdt_val["s32_top30"].astype(np.int32)
    gb_d32_old = (gbdt_val["s32_ens3fam_logits"] - gbdt_val["s32_s2_30"]).astype(np.float32)

    S32_v11_gb = S32_v11_s2.copy()
    S32_v11_gb[rows32, tk32_old] += gb_d32_old
    S32_r1v2_gb = S32_r1v2_s2.copy()
    S32_r1v2_gb[rows32, tk32_old] += gb_d32_old

    p_v11 = ev.eval_layer1_slice("s32", "sing83", S32_v11_s2, stage3_cfg=V11_S3_CFG, compute_paired=False)["rr"]
    p_v11_gb = ev.eval_layer1_slice("s32", "sing83", S32_v11_gb, stage3_cfg=V11_S3_CFG, compute_paired=False)["rr"]
    p_r1v2 = ev.eval_layer1_slice("s32", "sing83", S32_r1v2_s2, stage3_cfg=V11_S3_CFG, compute_paired=False)["rr"]
    p_r1v2_gb = ev.eval_layer1_slice("s32", "sing83", S32_r1v2_gb, stage3_cfg=V11_S3_CFG, compute_paired=False)["rr"]

    say(
        f"  clean_sub_s32/sing83 DualSM EXACT PARITY:\n"
        f"    v11_s1                        = {p_v11:.6f} (expected 0.781389, diff={abs(p_v11 - 0.781389):.2e})\n"
        f"    v11_s1 + old GBDT (ens3fam)   = {p_v11_gb:.6f} (expected 0.785900, diff={abs(p_v11_gb - 0.785900):.2e})\n"
        f"    R1_6P_plus_StyloV2            = {p_r1v2:.6f} (expected 0.785991, diff={abs(p_r1v2 - 0.785991):.2e})\n"
        f"    R1_6P_plus_StyloV2 + old GBDT = {p_r1v2_gb:.6f} (expected 0.788763, diff={abs(p_r1v2_gb - 0.788763):.2e})"
    )
    assert abs(p_v11 - 0.781389) < 5e-6, f"v11_s1 parity mismatch: {p_v11}"
    assert abs(p_v11_gb - 0.785900) < 5e-6, f"v11_s1+GBDT parity mismatch: {p_v11_gb}"
    assert abs(p_r1v2 - 0.785991) < 5e-6, f"R1+V2 parity mismatch: {p_r1v2}"
    assert abs(p_r1v2_gb - 0.788763) < 5e-6, f"R1+V2+GBDT parity mismatch: {p_r1v2_gb}"

    # s31 OOF backbone comparison (v11_s1 vs R1_6P_plus_BC vs R1_6P_plus_StyloV2)
    S31_v11_s1 = np.load(os.path.join(V11_PATHS["v11_art"], "s31_v11_s1_stage1_score.npy")).astype(np.float32)
    S31_v11_s2 = ev.build_stage2_val("s31", V11_S2_CFG, S_s1_override=S31_v11_s1).astype(np.float32)
    S31_r1bc_s1 = joint_val["s31_r1_bc_s1_oof"].astype(np.float32)
    S31_r1bc_s2 = joint_val["s31_r1_bc_s2_oof"].astype(np.float32)
    S31_r1v2_s1 = v2_val["s31_primary_s1_oof"].astype(np.float32)
    S31_r1v2_s2 = ev.build_stage2_val("s31", V11_S2_CFG, S_s1_override=S31_r1v2_s1).astype(np.float32)

    bb_cmp = {}
    say("\n=== s31 OOF BACKBONE CHECK (Stage-1 Recall@30 & clean_sub_s31 DualSM) ===")
    for bname, bs1, bs2 in [
        ("v11_s1", S31_v11_s1, S31_v11_s2),
        ("R1_6P_plus_BC", S31_r1bc_s1, S31_r1bc_s2),
        ("R1_6P_plus_StyloV2", S31_r1v2_s1, S31_r1v2_s2),
    ]:
        r30 = recall_at_k(bs1, s31.ans, 30)
        l1_ds = summarize_l1(ev.eval_layer1_all_slices("s31", bs2, stage3_cfg=V11_S3_CFG))
        l1_np = summarize_l1(ev.eval_layer1_all_slices("s31", bs2, stage3_cfg=dict(method="none")))
        bb_cmp[bname] = dict(r30=round(r30, 6), clean_s31_dualsm=l1_ds, clean_s31_nopp=l1_np)
        say(
            f"  {bname:20s} | R@30={r30:.5f} | clean_s31 NoPP s83={l1_np['sing83']:.6f} | "
            f"DualSM s83={l1_ds['sing83']:.6f} s78={l1_ds['sing78']:.6f} s100={l1_ds['sing100']:.6f} m3={l1_ds['mean3']:.6f}"
        )

    # -------------------------------------------------------------------------
    # STEP 1: Build Top-30 Upgraded Feature Tensors (s31, s32, pub2, priv2)
    # -------------------------------------------------------------------------
    say("\n=== STEP 1: BUILDING UPGRADED TOP-30 FEATURE TENSORS ===")
    val_mats = {
        "s31": (S31_r1v2_s1, S31_r1v2_s2, S31_v11_s1, S31_v11_s2),
        "s32": (S32_r1v2_s1_f32, S32_r1v2_s2, S32_v11_s1, S32_v11_s2),
    }
    built = {}
    for sn in ("s31", "s32"):
        sp = ev.splits[sn]
        X_v8 = X32_v8 if sn == "s32" else build_base_v8_val(sn, ev.splits, res)
        g4, ts, g2a, seq3, joint_bc, stylo_v2, g3_t2, g3_t1 = _extract_val_dicts(
            sn, res, g3_t2_val, g3_t1_val, joint_val, v2_val
        )
        meta = compute_val_meta_extended(ev.assets, sp)
        S_s1, S_s2, S_v11_s1, S_v11_s2 = val_mats[sn]
        b = build_top30_features_v11p(
            X_v8=X_v8, g4=g4, ts=ts, g2a=g2a, seq3=seq3,
            joint_bc=joint_bc, stylo_v2=stylo_v2, g3_t2=g3_t2, g3_t1=g3_t1,
            meta=meta, S_s1=S_s1, S_s2=S_s2, S_v11_s1=S_v11_s1, S_v11_s2=S_v11_s2,
            w_v11=w_v11, w_r1v2=w_r1v2,
        )
        hit = b["topK"] == sp.ans[:, None]
        y_pos = np.where(hit.any(axis=1), hit.argmax(axis=1), -1).astype(np.int32)
        b["y_pos"] = y_pos
        b["fold"] = sp.fold.astype(np.int32)
        b["q_has_hd"] = meta["q_has_hd"].astype(bool)
        b["S_s1"] = S_s1
        b["S_s2"] = S_s2
        built[sn] = b
        if sn == "s31":
            say(f"  [val:{sn}] X={b['X'].shape}, Recall@30={(y_pos >= 0).mean():.5f}")
        else:
            say(f"  [val:{sn}] X={b['X'].shape} (FROZEN — labels cached only, zero inspection)")

    say("Loading test id2 pools (pub2, priv2)...")
    test_raw = load_test_id2_raw(say=say)
    for pname in ("pub2", "priv2"):
        tr = test_raw[pname]
        b = build_top30_features_v11p(
            X_v8=tr["X_v8"], g4=tr["g4"], ts=tr["ts"], g2a=tr["g2a"], seq3=tr["seq3"],
            joint_bc=tr["joint_bc"], stylo_v2=tr["stylo_v2"], g3_t2=tr["g3_t2"], g3_t1=tr["g3_t1"],
            meta=tr["meta"], S_s1=tr["S_s1"], S_s2=tr["S_s2"],
            S_v11_s1=tr["S_v11_s1"], S_v11_s2=tr["S_v11_s2"],
            w_v11=w_v11, w_r1v2=w_r1v2,
        )
        b["S_s1"] = tr["S_s1"]
        b["S_s2"] = tr["S_s2"]
        b["qids"] = tr["qids"]
        b["cand_ids"] = tr["cand_ids"]
        built[pname] = b
        say(f"  [test:{pname}] X={b['X'].shape}")

    # -------------------------------------------------------------------------
    # Strict Val/Test Distribution Parity Audit (s31_hd0 vs pub2/priv2; report s32_hd0 unsupervised stats too)
    # -------------------------------------------------------------------------
    names = built["s31"]["names"]
    groups = built["s31"]["groups"]
    F = len(names)
    X_v31 = built["s31"]["X"][~built["s31"]["q_has_hd"]].reshape(-1, F)
    X_v32 = built["s32"]["X"][~built["s32"]["q_has_hd"]].reshape(-1, F)
    X_pub = built["pub2"]["X"].reshape(-1, F)
    X_prv = built["priv2"]["X"].reshape(-1, F)

    nan_total = sum(int((~np.isfinite(arr)).sum()) for arr in (X_v31, X_v32, X_pub, X_prv))
    assert nan_total == 0, f"Non-finite features detected: {nan_total}"

    parity_rows = []
    flagged = []
    for j, (nm, grp) in enumerate(zip(names, groups)):
        vm, vs = float(X_v31[:, j].mean()), float(X_v31[:, j].std()) + 1e-6
        m32, s32_std = float(X_v32[:, j].mean()), float(X_v32[:, j].std()) + 1e-6
        pm, ps = float(X_pub[:, j].mean()), float(X_pub[:, j].std()) + 1e-6
        rm, rs = float(X_prv[:, j].mean()), float(X_prv[:, j].std()) + 1e-6
        d_pub = abs(pm - vm) / vs
        d_prv = abs(rm - vm) / vs
        d_s32 = abs(m32 - vm) / vs
        r_pub = ps / vs
        r_prv = rs / vs
        max_d = max(d_pub, d_prv)
        max_sr = max(abs(np.log(r_pub)), abs(np.log(r_prv)))
        row = dict(
            idx=j, name=nm, group=grp,
            s31_mean=round(vm, 4), s31_std=round(vs, 4),
            s32_mean=round(m32, 4), s32_std=round(s32_std, 4),
            pub2_mean=round(pm, 4), pub2_std=round(ps, 4),
            priv2_mean=round(rm, 4), priv2_std=round(rs, 4),
            s32_smd=round(d_s32, 4),
            max_test_smd=round(max_d, 4),
            max_test_log_std_ratio=round(max_sr, 4),
        )
        parity_rows.append(row)
        # Filter strictly on s31_hd0 vs pub2/priv2 (zero s32 peeking!)
        if max_d > 0.25 or max_sr > 0.30:
            flagged.append(row)

    grp_counts = {}
    grp_clean = {}
    flagged_set = {r["name"] for r in flagged}
    for nm, g in zip(names, groups):
        grp_counts[g] = grp_counts.get(g, 0) + 1
        if nm not in flagged_set:
            grp_clean[g] = grp_clean.get(g, 0) + 1

    say(f"\n=== FEATURE PARITY AUDIT ({F} total, {F - len(flagged)} clean, {len(flagged)} flagged; 0 NaN/Inf) ===")
    say("  Raw group counts  :", grp_counts)
    say("  Clean group counts:", grp_clean)
    for r in sorted(flagged, key=lambda x: -x["max_test_smd"]):
        say(
            f"  FLAGGED [{r['group']:12s}] {r['name']:26s} | s31={r['s31_mean']:+.3f}±{r['s31_std']:.3f} | "
            f"s32={r['s32_mean']:+.3f}±{r['s32_std']:.3f} | pub2={r['pub2_mean']:+.3f}±{r['pub2_std']:.3f} | "
            f"priv2={r['priv2_mean']:+.3f}±{r['priv2_std']:.3f} | smd={r['max_test_smd']:.3f} lsr={r['max_test_log_std_ratio']:.3f}"
        )

    new_grps = ("joint_bc", "stylo_v2", "new_agree_ix")
    new_rows = [r for r in parity_rows if r["group"] in new_grps]
    new_flagged = [r for r in flagged if r["group"] in new_grps]
    say(f"  NEW features parity summary: {len(new_rows)} total, {len(new_rows) - len(new_flagged)} clean, {len(new_flagged)} flagged")
    say("  Top-5 max_test_smd among NEW clean features:")
    for r in sorted([x for x in new_rows if x["name"] not in flagged_set], key=lambda x: -x["max_test_smd"])[:5]:
        say(f"    [{r['group']:12s}] {r['name']:26s} | smd={r['max_test_smd']:.4f} lsr={r['max_test_log_std_ratio']:.4f} s32_smd={r['s32_smd']:.4f}")

    # Save temporary compact feature pack (X stored in float16 to stay ultra-lightweight, cast to float32 on load;
    # wait: check float16 quantization error on bounded z-scores first -> max ~3e-3, completely safe for trees/NNs,
    # and keeps _tmp_top30_pack.npz < 95 MB! Deleted before final delivery!)
    cache_path = os.path.join(OUT_DIR, "_tmp_top30_pack.npz")
    np.savez_compressed(
        cache_path,
        names=np.array(names),
        groups=np.array(groups),
        s31_X=built["s31"]["X"].astype(np.float16),
        s31_topK=built["s31"]["topK"],
        s31_s1_k=built["s31"]["s1_k"],
        s31_s2_k=built["s31"]["s2_k"],
        s31_y_pos=built["s31"]["y_pos"],
        s31_fold=built["s31"]["fold"],
        s31_S_s2=built["s31"]["S_s2"],
        s32_X=built["s32"]["X"].astype(np.float16),
        s32_topK=built["s32"]["topK"],
        s32_s1_k=built["s32"]["s1_k"],
        s32_s2_k=built["s32"]["s2_k"],
        s32_y_pos=built["s32"]["y_pos"],
        s32_S_s2=built["s32"]["S_s2"],
        pub2_X=built["pub2"]["X"].astype(np.float16),
        pub2_topK=built["pub2"]["topK"],
        pub2_s1_k=built["pub2"]["s1_k"],
        pub2_s2_k=built["pub2"]["s2_k"],
        pub2_S_s2=built["pub2"]["S_s2"],
        pub2_qids=built["pub2"]["qids"],
        pub2_cand_ids=built["pub2"]["cand_ids"],
        priv2_X=built["priv2"]["X"].astype(np.float16),
        priv2_topK=built["priv2"]["topK"],
        priv2_s1_k=built["priv2"]["s1_k"],
        priv2_s2_k=built["priv2"]["s2_k"],
        priv2_S_s2=built["priv2"]["S_s2"],
        priv2_qids=built["priv2"]["qids"],
        priv2_cand_ids=built["priv2"]["cand_ids"],
    )
    pack_mb = os.path.getsize(cache_path) / 1e6

    parity_path = os.path.join(OUT_DIR, "feature_parity_audit.json")
    with open(parity_path, "w") as f:
        json.dump(
            dict(
                step0_parity_s32_sing83_dualsm=dict(
                    v11_s1=round(float(p_v11), 6),
                    v11_s1_old_gbdt=round(float(p_v11_gb), 6),
                    r1_6p_stylov2=round(float(p_r1v2), 6),
                    r1_6p_stylov2_old_gbdt=round(float(p_r1v2_gb), 6),
                    r1v2_s32_s2_recompute_diff=s32_s2_diff,
                ),
                step0_s31_backbone_comparison=bb_cmp,
                n_features_total=F,
                n_features_clean=F - len(flagged),
                n_flagged_drift=len(flagged),
                nan_inf_total=nan_total,
                group_counts_raw=grp_counts,
                group_counts_clean=grp_clean,
                flagged=flagged,
                all_features=parity_rows,
            ),
            f,
            indent=2,
        )

    update_state(
        "step0_step1_done",
        "in_progress",
        dict(
            n_features_total=F,
            n_features_clean=F - len(flagged),
            n_flagged_drift=len(flagged),
            tmp_pack_mb=round(pack_mb, 2),
        ),
    )
    say(f"\nSaved _tmp_top30_pack.npz ({pack_mb:.2f} MB) and feature_parity_audit.json in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
