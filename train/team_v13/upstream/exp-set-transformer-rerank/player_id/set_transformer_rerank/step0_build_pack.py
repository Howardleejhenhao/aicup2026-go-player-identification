#!/usr/bin/env python3
"""Step 0: Exact Parity Verification on Online #14 King (v11_plus_ebbp) + Build Top-30 263-Feature Pack.

Read-only reuse of exp-v11-plus-rerank's parity-audited 263 clean features and
exp-stage3-uot-bp's locked ebBP (F4_ebBP_t0.25_g1.0_rmin0.02_i12).
ZERO s32 label peeking (Step 0 touches ONLY the frozen reference baseline parity numbers).
"""
from __future__ import annotations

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
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_str import (
    CFG_DUALSM,
    CFG_EBBP,
    CFG_NOPP,
    CV,
    OUT_DIR,
    V11P_ART,
    build_top30_features_v11p,
    eval_clean_split_stage3,
    summarize_eval,
    update_state,
)


def _extract_val_dicts(split_name: str, res: dict, g3_t2_z, g3_t1_z, joint_z, v2_z):
    pref = f"{split_name}_"
    g4 = {k[len(pref) :]: res["g4_vs"][k].astype(np.float32) for k in res["g4_vs"].keys() if k.startswith(pref)}
    ts = {k[len(pref) :]: res["ts_s"][k].astype(np.float32) for k in res["ts_s"].keys() if k.startswith(pref)}
    g2a = {k[len(pref) :]: res["g2a_vs"][k].astype(np.float32) for k in res["g2a_vs"].keys() if k.startswith(pref)}
    seq3 = {k[len(pref) :]: res["seq3_vs"][k].astype(np.float32) for k in res["seq3_vs"].keys() if k.startswith(pref)}

    joint_bc = {c: joint_z[f"{split_name}_{c}"].astype(np.float32) for c in CV.COL_BC}
    joint_bc["joint_solo_cl"] = joint_z[
        f"{split_name}_joint_solo_cl_oof" if split_name == "s31" else f"{split_name}_joint_solo_cl"
    ].astype(np.float32)

    stylo_v2 = {c: v2_z[f"{split_name}_{c}"].astype(np.float32) for c in CV.COL_V2}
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

    v11_rec = CV.load_v11_recipe()
    s1_rec = v11_rec["stage1"]
    w_v11 = np.array(s1_rec["w_all"], dtype=np.float32)

    v2_rec = CV.load_stylo_v2_recipe()
    r1v2_rec = v2_rec["models"]["R1_6P_plus_StyloV2"]
    w_r1v2 = np.array(r1v2_rec["w_all"], dtype=np.float32)
    assert len(w_r1v2) == 45

    parity_ref = json.load(open(os.path.join(V11P_ART, "feature_parity_audit.json")))
    flagged_set = {r["name"] for r in parity_ref["flagged"]}
    say(f"Loaded read-only parity audit from exp-v11-plus-rerank: {parity_ref['n_features_clean']}/{parity_ref['n_features_total']} clean, {len(flagged_set)} flagged")

    say("Loading ValClean600Evaluator & upstream val score packs...")
    ev = CV.ValClean600Evaluator(load_layer2=False, load_test=False, say=say)
    res = CV.load_val_pillar_scores()
    g3_t2_val = np.load(os.path.join(CV.V11_PATHS["t2_art"], "g3_t2_val_logits.npz"))
    g3_t1_val = np.load(os.path.join(CV.V11_PATHS["v9_art"], "g3_modeB_val_logits.npz"))
    joint_val = np.load(os.path.join(CV.JOINT_ART, "joint_emb_val_scores.npz"))
    v2_val = np.load(os.path.join(CV.STYLO_V2_ART, "stylo_v2_val_scores.npz"))
    gbdt_val = np.load(os.path.join(CV.GBDT_ART, "gbdt_rerank_val_logits.npz"))

    # -------------------------------------------------------------------------
    # STEP 0: Exact Parity Verification on Online #14 King (R1_6P_plus_StyloV2 + old GBDT)
    # -------------------------------------------------------------------------
    say("\n=== STEP 0: EXACT PARITY VERIFICATION (ONLINE #14 KING v11_plus_ebbp) ===")
    s31 = ev.splits["s31"]
    s32 = ev.splits["s32"]

    S32_v11_s1 = np.load(os.path.join(CV.V11_PATHS["v11_art"], "s32_v11_s1_stage1_score.npy")).astype(np.float32)
    S32_v11_s2 = ev.build_stage2_val("s32", CV.V11_S2_CFG, S_s1_override=S32_v11_s1).astype(np.float32)
    S32_r1v2_s1 = v2_val["s32_primary_s1"].astype(np.float32)
    S32_r1v2_s2 = v2_val["s32_primary_s2"].astype(np.float32)

    X32_v8 = CV.build_base_v8_val("s32", ev.splits, res)
    extra32 = (
        [res["g4_vs"][f"s32_{k}"].astype(np.float32) for k in s1_rec["g4_keys"]]
        + [res["ts_s"][f"s32_{k}"].astype(np.float32) for k in s1_rec["ts_keys"]]
        + [res["g2a_vs"][f"s32_{k}"].astype(np.float32) for k in s1_rec["g2a_keys"]]
        + [joint_val[f"s32_{c}"].astype(np.float32) for c in CV.COL_BC]
        + [v2_val[f"s32_{c}"].astype(np.float32) for c in CV.COL_V2]
    )
    X32_45 = np.concatenate([X32_v8, np.stack(extra32, axis=-1)], axis=-1).astype(np.float32)
    S32_r1v2_s1_f32 = CV.apply_stage1_frozen(
        X32_45, r1v2_rec["w_all"], r1v2_rec["scale_all"], r1v2_rec["hub_all"], len(s32.pools)
    ).astype(np.float32)

    rows32 = np.arange(s32.N)[:, None]
    tk32_old = gbdt_val["s32_top30"].astype(np.int32)
    gb_d32_old = (gbdt_val["s32_ens3fam_logits"] - gbdt_val["s32_s2_30"]).astype(np.float32)
    S32_king = S32_r1v2_s2.copy()
    S32_king[rows32, tk32_old] += gb_d32_old

    res_king_nopp = eval_clean_split_stage3(ev, "s32", S32_king, CFG_NOPP)
    res_king_ds = eval_clean_split_stage3(ev, "s32", S32_king, CFG_DUALSM)
    res_king_eb = eval_clean_split_stage3(ev, "s32", S32_king, CFG_EBBP)
    orig_s32_king = float(CV.rr(S32_king, s32.ans).mean())

    p_ds = res_king_ds["sing83"]["rr"]
    p_eb = res_king_eb["sing83"]["rr"]
    p_eb_m3 = res_king_eb["mean3"]
    p_np = res_king_nopp["sing83"]["rr"]

    say(f"  King DualSM(0.40,0.20) sing83 = {p_ds:.6f} (expected 0.788763, diff={abs(p_ds - 0.788763):.2e})")
    say(f"  King ebBP sing83              = {p_eb:.6f} (expected 0.795709, diff={abs(p_eb - 0.795709):.2e})")
    say(f"  King ebBP mean3               = {p_eb_m3:.6f} (expected 0.800662, diff={abs(p_eb_m3 - 0.800662):.2e})")
    say(f"  King NoPP sing83              = {p_np:.6f} (expected 0.783741, diff={abs(p_np - 0.783741):.2e})")
    say(f"  King Orig s32 No-EM           = {orig_s32_king:.6f} (expected 0.782368, diff={abs(orig_s32_king - 0.782368):.2e})")

    assert abs(p_ds - 0.788763) < 5e-6, f"DualSM parity mismatch: {p_ds}"
    assert abs(p_eb - 0.795709) < 5e-6, f"ebBP sing83 parity mismatch: {p_eb}"
    assert abs(p_eb_m3 - 0.800662) < 5e-6, f"ebBP mean3 parity mismatch: {p_eb_m3}"
    assert abs(p_np - 0.783741) < 5e-6, f"NoPP parity mismatch: {p_np}"
    assert abs(orig_s32_king - 0.782368) < 5e-6, f"Orig s32 No-EM parity mismatch: {orig_s32_king}"
    say("  [PASS] ALL 5 EXACT BASELINE PARITY ASSERTIONS PASSED (diff < 5e-6)!")

    # -------------------------------------------------------------------------
    # Build 263 parity-clean Top-30 feature tensors for s31, s32, pub2, priv2
    # -------------------------------------------------------------------------
    say("\n=== BUILDING 263-DIM PARITY-CLEAN TOP-30 FEATURE PACK ===")
    S31_v11_s1 = np.load(os.path.join(CV.V11_PATHS["v11_art"], "s31_v11_s1_stage1_score.npy")).astype(np.float32)
    S31_v11_s2 = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S31_v11_s1).astype(np.float32)
    S31_r1v2_s1 = v2_val["s31_primary_s1_oof"].astype(np.float32)
    S31_r1v2_s2 = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S31_r1v2_s1).astype(np.float32)

    val_mats = {
        "s31": (S31_r1v2_s1, S31_r1v2_s2, S31_v11_s1, S31_v11_s2),
        "s32": (S32_r1v2_s1_f32, S32_r1v2_s2, S32_v11_s1, S32_v11_s2),
    }
    built = {}
    for sn in ("s31", "s32"):
        sp = ev.splits[sn]
        X_v8 = X32_v8 if sn == "s32" else CV.build_base_v8_val(sn, ev.splits, res)
        g4, ts, g2a, seq3, joint_bc, stylo_v2, g3_t2, g3_t1 = _extract_val_dicts(
            sn, res, g3_t2_val, g3_t1_val, joint_val, v2_val
        )
        meta = CV.compute_val_meta_extended(ev.assets, sp)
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
        b["S_s2"] = S_s2
        built[sn] = b
        say(f"  [val:{sn}] raw X={b['X'].shape}" + (f", R@30={(y_pos>=0).mean():.5f}" if sn == "s31" else " (FROZEN)"))

    say("Loading test id2 pools (pub2, priv2)...")
    test_raw = CV.load_test_id2_raw(say=say)
    for pname in ("pub2", "priv2"):
        tr = test_raw[pname]
        b = build_top30_features_v11p(
            X_v8=tr["X_v8"], g4=tr["g4"], ts=tr["ts"], g2a=tr["g2a"], seq3=tr["seq3"],
            joint_bc=tr["joint_bc"], stylo_v2=tr["stylo_v2"], g3_t2=tr["g3_t2"], g3_t1=tr["g3_t1"],
            meta=tr["meta"], S_s1=tr["S_s1"], S_s2=tr["S_s2"],
            S_v11_s1=tr["S_v11_s1"], S_v11_s2=tr["S_v11_s2"],
            w_v11=w_v11, w_r1v2=w_r1v2,
        )
        b["S_s2"] = tr["S_s2"]
        b["qids"] = tr["qids"]
        b["cand_ids"] = tr["cand_ids"]
        built[pname] = b
        say(f"  [test:{pname}] raw X={b['X'].shape}")

    names_all = built["s31"]["names"]
    groups_all = built["s31"]["groups"]
    clean_idx = np.array([i for i, nm in enumerate(names_all) if nm not in flagged_set], dtype=np.int32)
    clean_names = [names_all[i] for i in clean_idx]
    clean_groups = [groups_all[i] for i in clean_idx]
    assert len(clean_idx) == 263, f"Expected 263 clean features, got {len(clean_idx)}"

    for k in ("s31", "s32", "pub2", "priv2"):
        Xc = built[k]["X"][:, :, clean_idx]
        assert np.isfinite(Xc).all(), f"Non-finite clean features in {k}"
        built[k]["X_clean"] = Xc.astype(np.float16)

    cache_path = os.path.join(OUT_DIR, "_tmp_top30_263_pack.npz")
    np.savez_compressed(
        cache_path,
        names=np.array(clean_names),
        groups=np.array(clean_groups),
        s31_X=built["s31"]["X_clean"],
        s31_topK=built["s31"]["topK"],
        s31_s2_k=built["s31"]["s2_k"],
        s31_y_pos=built["s31"]["y_pos"],
        s31_fold=built["s31"]["fold"],
        s31_S_s2=built["s31"]["S_s2"],
        s32_X=built["s32"]["X_clean"],
        s32_topK=built["s32"]["topK"],
        s32_s2_k=built["s32"]["s2_k"],
        s32_y_pos=built["s32"]["y_pos"],
        s32_S_s2=built["s32"]["S_s2"],
        pub2_X=built["pub2"]["X_clean"],
        pub2_topK=built["pub2"]["topK"],
        pub2_s2_k=built["pub2"]["s2_k"],
        pub2_S_s2=built["pub2"]["S_s2"],
        pub2_qids=built["pub2"]["qids"],
        pub2_cand_ids=built["pub2"]["cand_ids"],
        priv2_X=built["priv2"]["X_clean"],
        priv2_topK=built["priv2"]["topK"],
        priv2_s2_k=built["priv2"]["s2_k"],
        priv2_S_s2=built["priv2"]["S_s2"],
        priv2_qids=built["priv2"]["qids"],
        priv2_cand_ids=built["priv2"]["cand_ids"],
    )
    pack_mb = os.path.getsize(cache_path) / 1e6

    parity_out = dict(
        king_s32_parity=dict(
            dualsm=summarize_eval(res_king_ds),
            ebbp=summarize_eval(res_king_eb),
            nopp=summarize_eval(res_king_nopp),
            orig_s32_no_em=round(orig_s32_king, 6),
        ),
        n_features_total=len(names_all),
        n_features_clean=len(clean_idx),
        flagged_dropped=sorted(flagged_set),
        tmp_pack_mb=round(pack_mb, 2),
        elapsed_sec=round(time.time() - t0, 1),
    )
    with open(os.path.join(OUT_DIR, "step0_parity_and_pack.json"), "w") as f:
        json.dump(parity_out, f, indent=2)

    update_state("step0_done", "in_progress", dict(n_features_clean=263, tmp_pack_mb=round(pack_mb, 2)))
    say(f"Saved _tmp_top30_263_pack.npz ({pack_mb:.2f} MB) in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
