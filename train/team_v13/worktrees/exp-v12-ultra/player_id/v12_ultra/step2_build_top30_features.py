#!/usr/bin/env python3
"""Step 2: Upgraded Top-30 Local Scale-Invariant Feature Builder & Strict Unsupervised Parity Filter.

Reuses `features_v11p.build_top30_features_v11p` anchored on the upgraded v12_ultra
Stage-1/Stage-2 backbone, dynamically appends:
  - G2-A Stage 2 5-family scores (`full5`, `mp5`, `inv5`, `pglu3`, `lda3`, `ens_nn4`, `ens_all5`)
    + 5-family cross-family consensus/disagreement & architecture contrasts (`pglu3 vs mlp3`,
    `inv5 vs full5`, `lda3 vs nn4`, `S2 vs S1` scaling shift)
  - Upgraded Joint-BC consensus/contrast features
  - Optional G3 Tier-3 Top-30 logits / pure_delta / resid_z features (when `--g3-t3-npz` provided)

Enforces strict unsupervised distribution parity filtering (`s31_hd0` vs `pub2`/`priv2`,
NEVER touching `s32` for filtering decisions; drops features with `max_test_smd > 0.25`
or `max_test_log_std_ratio > 0.30`, asserts 0 NaN/Inf).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import common_v12 as V12  # noqa: E402
from common_v12 import C11, CV, say  # noqa: E402
from features_v11p import (  # noqa: E402
    K_TOP,
    _map_shortlist_values,
    _rank30,
    _z30,
    build_top30_features_v11p,
)


def _extract_val_dicts_v12(split_name: str, res_v11: dict, g3_t2_z, g3_t1_z, v2_z, step1_z):
    pref = f"{split_name}_"
    g4 = {k[len(pref):]: res_v11["g4_vs"][k].astype(np.float32) for k in res_v11["g4_vs"].files if k.startswith(pref)}
    ts = {k[len(pref):]: res_v11["ts_s"][k].astype(np.float32) for k in res_v11["ts_s"].files if k.startswith(pref)}
    g2a = {k[len(pref):]: res_v11["g2a_vs"][k].astype(np.float32) for k in res_v11["g2a_vs"].files if k.startswith(pref)}
    seq3 = {k[len(pref):]: res_v11["seq3_vs"][k].astype(np.float32) for k in res_v11["seq3_vs"].files if k.startswith(pref)}

    joint_bc = {c: step1_z[f"{split_name}_jbc_{c}"].astype(np.float32) for c in CV.COL_BC}
    joint_bc["joint_solo_cl"] = step1_z[f"{split_name}_joint_solo_cl"].astype(np.float32)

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


def append_v12_extra_features(
    base_built: dict,
    S_s1: np.ndarray,
    g2a_s1: dict[str, np.ndarray],
    joint_bc: dict[str, np.ndarray],
    g2a_s2: dict[str, np.ndarray] | None = None,
    g3_t3_split: dict[str, np.ndarray] | None = None,
) -> dict:
    """Append v12_ultra Top-30 local, scale-invariant G2-A S2 5-family, upgraded Joint-BC,
    and optional G3 Tier-3 features onto `base_built`."""
    topK = base_built["topK"]
    N, K = topK.shape
    rows = np.arange(N)[:, None]
    s1_z = _z30(S_s1[rows, topK].astype(np.float32))

    ex_feats: list[np.ndarray] = []
    ex_names: list[str] = []
    ex_groups: list[str] = []

    def add(name: str, arr: np.ndarray, grp: str):
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            a = np.broadcast_to(a[:, None], (N, K)).copy()
        assert a.shape == (N, K), f"Extra feature {name} bad shape {a.shape}"
        assert np.isfinite(a).all(), f"Extra feature {name} non-finite!"
        ex_feats.append(a)
        ex_names.append(name)
        ex_groups.append(grp)

    def gK(M: np.ndarray) -> np.ndarray:
        return M[rows, topK].astype(np.float32)

    # 1. Upgraded Joint-BC consensus & backbone contrasts (always present, upgraded when S2 active)
    j_nap_z = _z30(gK(joint_bc["B_nap_jplda"]))
    j_proc_z = _z30(gK(joint_bc["B_proc_nap_jplda"]))
    j_wb_z = _z30(gK(joint_bc["C_s_het_wb"]))
    j_sub_z = _z30(gK(joint_bc["B_subcol_wcos"]))
    j_stk = np.stack([j_nap_z, j_proc_z, j_wb_z, j_sub_z], axis=-1)
    add("v12_jbc_core_mean_z30", j_stk.mean(axis=-1), "joint_bc")
    add("v12_jbc_core_std_z30", j_stk.std(axis=-1), "joint_bc")
    add("v12_jbc_nap_minus_s1_z30", j_nap_z - s1_z, "joint_bc")
    add("v12_jbc_wb_minus_s1_z30", j_wb_z - s1_z, "joint_bc")

    # 2. G2-A Stage 2 5-family features & cross-family consensus/disagreement (live_s2)
    if g2a_s2 is not None:
        fam_bb_z = {}
        for fn in V12.G2A_S2_FAMILIES:
            bb = gK(g2a_s2[f"{fn}_bal_blend"])
            mc = gK(g2a_s2[f"{fn}_mix_cb"])
            z_bb = _z30(bb)
            z_mc = _z30(mc)
            fam_bb_z[fn] = z_bb
            add(f"s2_{fn}_bb_z30", z_bb, "g2a_s2")
            add(f"s2_{fn}_bb_rank30", _rank30(bb), "g2a_s2")
            add(f"s2_{fn}_mc_z30", z_mc, "g2a_s2")
            add(f"s2_{fn}_bb_gap_top1", bb - bb.max(axis=1, keepdims=True), "g2a_s2")

        # Cross-family ensembles
        for ek in ("ens_mlp3_bal_blend", "ens_nn4_bal_blend", "ens_all5_bal_blend", "ens_all5_mix_cb"):
            em = gK(g2a_s2[ek])
            ez = _z30(em)
            add(f"s2_{ek}_z30", ez, "g2a_s2")
            add(f"s2_{ek}_gap_top1", em - em.max(axis=1, keepdims=True), "g2a_s2")

        # 5-family consensus, disagreement, and architectural orthogonality contrasts
        stk5 = np.stack([fam_bb_z[fn] for fn in V12.G2A_S2_FAMILIES], axis=-1)
        s2_5mean = stk5.mean(axis=-1)
        s2_5std = stk5.std(axis=-1)
        s2_5min = stk5.min(axis=-1)
        s2_5max = stk5.max(axis=-1)
        add("s2_5fam_mean_z30", s2_5mean, "g2a_s2")
        add("s2_5fam_std_z30", s2_5std, "g2a_s2")
        add("s2_5fam_min_z30", s2_5min, "g2a_s2")
        add("s2_5fam_max_z30", s2_5max, "g2a_s2")
        add("s2_5fam_spread_z30", s2_5max - s2_5min, "g2a_s2")

        mlp3_z = (fam_bb_z["full5"] + fam_bb_z["mp5"] + fam_bb_z["inv5"]) / 3.0
        nn4_z = (fam_bb_z["full5"] + fam_bb_z["mp5"] + fam_bb_z["inv5"] + fam_bb_z["pglu3"]) / 4.0
        add("s2_pglu_minus_mlp3_z30", fam_bb_z["pglu3"] - mlp3_z, "g2a_s2")
        add("s2_inv5_minus_full5_z30", fam_bb_z["inv5"] - fam_bb_z["full5"], "g2a_s2")
        add("s2_lda3_minus_nn4_z30", fam_bb_z["lda3"] - nn4_z, "g2a_s2")
        add("s2_5fam_minus_s1base_z30", s2_5mean - s1_z, "g2a_s2")

        if "ens_all4_bal_blend" in g2a_s1:
            s1_ens_z = _z30(gK(g2a_s1["ens_all4_bal_blend"]))
            add("s2_minus_s1_g2a_z30", s2_5mean - s1_ens_z, "g2a_s2")

    # 3. Optional G3 Tier-3 features (strictly skipped when None)
    if g3_t3_split is not None:
        rz40 = CV.zK(g3_t3_split["logits"]) - 0.40 * CV.zK(g3_t3_split["spenta"])
        pres, mapped = _map_shortlist_values(
            topK,
            g3_t3_split["top"],
            dict(
                logits=CV.zK(g3_t3_split["logits"]),
                pure_delta=CV.zK(g3_t3_split["pure_delta"]),
                residz=CV.zK(rz40),
            ),
            dict(logits=-2.0, pure_delta=0.0, residz=0.0),
        )
        add("g3_t3_present", pres, "g3_t3")
        add("g3_t3_logits_z30", _z30(mapped["logits"]), "g3_t3")
        add("g3_t3_pure_delta_z30", _z30(mapped["pure_delta"]), "g3_t3")
        add("g3_t3_residz_z30", _z30(mapped["residz"]), "g3_t3")
        add("g3_t3_minus_s1_z30", _z30(mapped["logits"]) - s1_z, "g3_t3")

    X_all = np.concatenate([base_built["X"], np.stack(ex_feats, axis=-1)], axis=-1).astype(np.float32)
    out = dict(base_built)
    out["X"] = X_all
    out["names"] = list(base_built["names"]) + ex_names
    out["groups"] = list(base_built["groups"]) + ex_groups
    return out


def audit_and_filter_parity(
    X_s31_hd0: np.ndarray,
    X_s32_hd0: np.ndarray,
    X_pub2: np.ndarray,
    X_priv2: np.ndarray,
    names: list[str],
    groups: list[str],
    smd_thr: float = 0.25,
    lsr_thr: float = 0.30,
) -> tuple[np.ndarray, list[str], list[str], dict]:
    """Strict unsupervised parity filter using ONLY s31_hd0 vs pub2/priv2 (zero s32 peeking)."""
    F = len(names)
    A31 = X_s31_hd0.reshape(-1, F)
    A32 = X_s32_hd0.reshape(-1, F)
    Ap = X_pub2.reshape(-1, F)
    Ar = X_priv2.reshape(-1, F)

    for tag, arr in (("s31_hd0", A31), ("s32_hd0", A32), ("pub2", Ap), ("priv2", Ar)):
        assert np.isfinite(arr).all(), f"Non-finite features detected in {tag}!"

    flagged = []
    clean_idx = []
    grp_total: dict[str, int] = {}
    grp_clean: dict[str, int] = {}

    for j, (nm, grp) in enumerate(zip(names, groups)):
        grp_total[grp] = grp_total.get(grp, 0) + 1
        vm, vs = float(A31[:, j].mean()), float(A31[:, j].std()) + 1e-6
        m32 = float(A32[:, j].mean())
        pm, ps = float(Ap[:, j].mean()), float(Ap[:, j].std()) + 1e-6
        rm, rs = float(Ar[:, j].mean()), float(Ar[:, j].std()) + 1e-6

        max_d = max(abs(pm - vm) / vs, abs(rm - vm) / vs)
        max_sr = max(abs(np.log(ps / vs)), abs(np.log(rs / vs)))
        d_s32 = abs(m32 - vm) / vs

        if max_d > smd_thr or max_sr > lsr_thr:
            flagged.append(dict(
                name=nm, group=grp,
                max_test_smd=round(max_d, 4),
                max_test_log_std_ratio=round(max_sr, 4),
                s32_smd=round(d_s32, 4),
            ))
        else:
            clean_idx.append(j)
            grp_clean[grp] = grp_clean.get(grp, 0) + 1

    cidx = np.array(clean_idx, dtype=np.int32)
    cnames = [names[i] for i in clean_idx]
    cgroups = [groups[i] for i in clean_idx]
    report = dict(
        n_total=F,
        n_clean=len(clean_idx),
        n_flagged=len(flagged),
        smd_thr=smd_thr,
        lsr_thr=lsr_thr,
        group_counts_total=grp_total,
        group_counts_clean=grp_clean,
        flagged=sorted(flagged, key=lambda x: -x["max_test_smd"]),
    )
    return cidx, cnames, cgroups, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dryrun_s1", "live_s2"], default="live_s2")
    ap.add_argument("--g2a-s2-dir", default=V12.DEFAULT_G2A_S2_DIR)
    ap.add_argument("--g3-t3-npz", default=None)
    ap.add_argument("--out-dir", default=V12.DEFAULT_OUT_DIR)
    ap.add_argument("--smd-thr", type=float, default=0.25)
    ap.add_argument("--lsr-thr", type=float, default=0.30)
    args = ap.parse_args()

    t0 = time.time()
    say(f"Step 2 starting | mode={args.mode} out_dir={args.out_dir}", t0)
    V12.update_state(args.out_dir, "step2_started", "in_progress")

    step1_z = np.load(os.path.join(args.out_dir, "_tmp_step1_stage1.npz"))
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

    s2_bundle = None
    if args.mode == "live_s2":
        s2_bundle = V12.load_g2a_s2_scores_verified(
            args.g2a_s2_dir,
            ref_pub2_qids=test_raw["pub2"]["qids"],
            ref_pub2_cids=test_raw["pub2"]["cand_ids"],
            ref_priv2_qids=test_raw["priv2"]["qids"],
            ref_priv2_cids=test_raw["priv2"]["cand_ids"],
        )

    g3_t3 = V12.load_g3_t3_optional(
        args.g3_t3_npz,
        ref_pub2_qids=test_raw["pub2"]["qids"],
        ref_pub2_cids=test_raw["pub2"]["cand_ids"],
        ref_priv2_qids=test_raw["priv2"]["qids"],
        ref_priv2_cids=test_raw["priv2"]["cand_ids"],
    )

    S31_v11_s1 = np.load(os.path.join(C11.PATHS["v11_art"], "s31_v11_s1_stage1_score.npy")).astype(np.float32)
    S32_v11_s1 = np.load(os.path.join(C11.PATHS["v11_art"], "s32_v11_s1_stage1_score.npy")).astype(np.float32)
    S31_v11_s2 = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S31_v11_s1).astype(np.float32)
    S32_v11_s2 = ev.build_stage2_val("s32", CV.V11_S2_CFG, S_s1_override=S32_v11_s1).astype(np.float32)

    built = {}
    for sn, S_v11_1, S_v11_2 in (("s31", S31_v11_s1, S31_v11_s2), ("s32", S32_v11_s1, S32_v11_s2)):
        sp = ev.splits[sn]
        X_v8 = C11.build_base_v8_val(sn, ev.splits, res_v11)
        g4, ts, g2a, seq3, joint_bc, stylo_v2, g3_t2, g3_t1 = _extract_val_dicts_v12(
            sn, res_v11, g3_t2_val, g3_t1_val, v2_val, step1_z
        )
        meta = CV.compute_val_meta_extended(ev.assets, sp)
        S_s1 = step1_z[f"{sn}_S_s1"].astype(np.float32)
        S_s2 = step1_z[f"{sn}_S_s2"].astype(np.float32)

        b = build_top30_features_v11p(
            X_v8=X_v8, g4=g4, ts=ts, g2a=g2a, seq3=seq3,
            joint_bc=joint_bc, stylo_v2=stylo_v2, g3_t2=g3_t2, g3_t1=g3_t1,
            meta=meta, S_s1=S_s1, S_s2=S_s2, S_v11_s1=S_v11_1, S_v11_s2=S_v11_2,
            w_v11=w_v11, w_r1v2=w_r1v2, K=K_TOP,
        )
        g2a_s2_d = None
        if s2_bundle is not None:
            pref = f"{sn}_"
            g2a_s2_d = {k[len(pref):]: s2_bundle["val"][k].astype(np.float32) for k in s2_bundle["val"].files if k.startswith(pref)}
        b = append_v12_extra_features(
            b, S_s1=S_s1, g2a_s1=g2a, joint_bc=joint_bc,
            g2a_s2=g2a_s2_d, g3_t3_split=g3_t3[sn] if g3_t3 else None,
        )
        hit = b["topK"] == sp.ans[:, None]
        b["y_pos"] = np.where(hit.any(axis=1), hit.argmax(axis=1), -1).astype(np.int32)
        b["fold"] = sp.fold.astype(np.int32)
        b["S_s2"] = S_s2
        b["q_has_hd"] = (meta["q_hd_frac"] > 0.0)
        built[sn] = b
        say(f"  [val:{sn}] raw X={b['X'].shape}" + (f" R@30={(b['y_pos']>=0).mean():.5f}" if sn == "s31" else " (FROZEN)"), t0)

    for pn in ("pub2", "priv2"):
        tr = test_raw[pn]
        joint_bc = {c: step1_z[f"{pn}_jbc_{c}"].astype(np.float32) for c in CV.COL_BC}
        joint_bc["joint_solo_cl"] = step1_z[f"{pn}_joint_solo_cl"].astype(np.float32)
        S_s1 = step1_z[f"{pn}_S_s1"].astype(np.float32)
        S_s2 = step1_z[f"{pn}_S_s2"].astype(np.float32)

        b = build_top30_features_v11p(
            X_v8=tr["X_v8"], g4=tr["g4"], ts=tr["ts"], g2a=tr["g2a"], seq3=tr["seq3"],
            joint_bc=joint_bc, stylo_v2=tr["stylo_v2"], g3_t2=tr["g3_t2"], g3_t1=tr["g3_t1"],
            meta=tr["meta"], S_s1=S_s1, S_s2=S_s2, S_v11_s1=tr["S_v11_s1"], S_v11_s2=tr["S_v11_s2"],
            w_v11=w_v11, w_r1v2=w_r1v2, K=K_TOP,
        )
        g2a_s2_d = None
        if s2_bundle is not None:
            pref = f"{pn}_"
            g2a_s2_d = {
                k[len(pref):]: s2_bundle["test"][k].astype(np.float32)
                for k in s2_bundle["test"].files
                if k.startswith(pref) and k not in (f"{pn}_qids", f"{pn}_cand_ids")
            }
        b = append_v12_extra_features(
            b, S_s1=S_s1, g2a_s1=tr["g2a"], joint_bc=joint_bc,
            g2a_s2=g2a_s2_d, g3_t3_split=g3_t3[pn] if g3_t3 else None,
        )
        b["S_s2"] = S_s2
        b["qids"] = tr["qids"]
        b["cand_ids"] = tr["cand_ids"]
        built[pn] = b
        say(f"  [test:{pn}] raw X={b['X'].shape}", t0)

    cidx, cnames, cgroups, parity_rep = audit_and_filter_parity(
        built["s31"]["X"][~built["s31"]["q_has_hd"]],
        built["s32"]["X"][~built["s32"]["q_has_hd"]],
        built["pub2"]["X"],
        built["priv2"]["X"],
        built["s31"]["names"],
        built["s31"]["groups"],
        smd_thr=args.smd_thr,
        lsr_thr=args.lsr_thr,
    )
    say(
        f"PARITY FILTER (s31_hd0 vs pub2/priv2): {parity_rep['n_total']} total -> "
        f"{parity_rep['n_clean']} clean, {parity_rep['n_flagged']} drifted dropped (0 NaN/Inf)",
        t0,
    )

    pack_path = os.path.join(args.out_dir, "_tmp_step2_top30_pack.npz")
    np.savez_compressed(
        pack_path,
        names=np.array(cnames),
        groups=np.array(cgroups),
        s31_X=built["s31"]["X"][:, :, cidx].astype(np.float16),
        s31_topK=built["s31"]["topK"],
        s31_s2_k=built["s31"]["s2_k"],
        s31_y_pos=built["s31"]["y_pos"],
        s31_fold=built["s31"]["fold"],
        s31_S_s2=built["s31"]["S_s2"],
        s32_X=built["s32"]["X"][:, :, cidx].astype(np.float16),
        s32_topK=built["s32"]["topK"],
        s32_s2_k=built["s32"]["s2_k"],
        s32_y_pos=built["s32"]["y_pos"],
        s32_S_s2=built["s32"]["S_s2"],
        pub2_X=built["pub2"]["X"][:, :, cidx].astype(np.float16),
        pub2_topK=built["pub2"]["topK"],
        pub2_s2_k=built["pub2"]["s2_k"],
        pub2_S_s2=built["pub2"]["S_s2"],
        pub2_qids=built["pub2"]["qids"],
        pub2_cand_ids=built["pub2"]["cand_ids"],
        priv2_X=built["priv2"]["X"][:, :, cidx].astype(np.float16),
        priv2_topK=built["priv2"]["topK"],
        priv2_s2_k=built["priv2"]["s2_k"],
        priv2_S_s2=built["priv2"]["S_s2"],
        priv2_qids=built["priv2"]["qids"],
        priv2_cand_ids=built["priv2"]["cand_ids"],
    )

    parity_rep["mode"] = args.mode
    parity_rep["pack_mb"] = round(os.path.getsize(pack_path) / 1e6, 2)
    parity_rep["elapsed_sec"] = round(time.time() - t0, 2)
    with open(os.path.join(args.out_dir, "step2_parity_report.json"), "w") as f:
        json.dump(parity_rep, f, indent=2)

    V12.update_state(
        args.out_dir,
        "step2_done",
        "in_progress",
        dict(n_features_total=parity_rep["n_total"], n_features_clean=parity_rep["n_clean"]),
    )
    say(f"Saved _tmp_step2_top30_pack.npz ({parity_rep['pack_mb']} MB) in {time.time()-t0:.1f}s!", t0)


if __name__ == "__main__":
    main()
