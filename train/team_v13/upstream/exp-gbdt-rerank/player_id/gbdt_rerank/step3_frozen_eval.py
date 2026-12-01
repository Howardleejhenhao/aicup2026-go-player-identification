#!/usr/bin/env python3
"""Step 3: ONE-SHOT FROZEN Evaluation on clean_sub_s32, Original s32, and pub2/priv2 Health & Parity.

STRICT ANTI-LEAKAGE DISCIPLINE:
  - All feature selection (F0_local, 146 parity-clean features, SeqNet3 excluded),
    hyperparameters, and candidate recipes were locked strictly on s31 / clean_sub_s31.
  - This script touches s32 ONCE, evaluates pre-committed candidates side-by-side
    against v11_s1 (clean_sub_s32/sing83 = 0.78139), runs full pub2/priv2 parity &
    health checks, enforces an honest GO/NO-GO gate, and exports reusable
    gbdt_rerank_{val,test}_logits.npz if GO.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
import numpy as np

from common_rerank import (
    OUT_DIR,
    V11_PATHS,
    V11_S3_CFG,
    ValClean600Evaluator,
    apply_s3_pools,
    apply_stage3_postproc,
    compute_val_meta_extended,
    distribution_health_audit,
    paired_stats_honest,
    recall_at_k,
    rr,
    score_dist_summary,
    summarize_l1,
    update_state,
    zK,
)
from eval_s31 import inject_top30_delta, inject_top30_standalone


def clean_sub_slice_breakdown(ev, split_name, slice_name, S_s2, s3_cfg, ref_vec, meta):
    sp = ev.splits[split_name]
    sl_data = ev.l1[split_name][slice_name]
    gidx = sl_data["global_q_idx"]
    offsets = sl_data["offsets"]
    r = ev.eval_layer1_slice(split_name, slice_name, S_s2, stage3_cfg=s3_cfg, compute_paired=False)
    rv = r["rr_vec"]
    ans_pl = sp.ans_player[gidx]
    bpool = np.repeat(sl_data["base_pool"], np.diff(offsets))

    is_sing = np.zeros(len(gidx), dtype=bool)
    for si in range(len(offsets) - 1):
        a, b = int(offsets[si]), int(offsets[si + 1])
        ans_s = sp.ans[gidx[a:b]]
        vc = np.bincount(ans_s, minlength=sp.n_cand)
        is_sing[a:b] = vc[ans_s] == 1

    sizes = sp.sizes[gidx]
    no_hd = ~meta["q_has_hd"][gidx]
    slices = {
        "all": np.ones(len(gidx), dtype=bool),
        "HD==0": no_hd,
        "n=1": sizes == 1,
        "n=2": sizes == 2,
        "n=3": sizes == 3,
        "n=5": sizes == 5,
        "sing": is_sing,
        "rep": ~is_sing,
    }
    out = {}
    for sname, m in slices.items():
        if m.sum() == 0:
            continue
        ps = paired_stats_honest(rv[m], ref_vec[m], ans_pl[m], bpool[m])
        out[sname] = dict(
            n=int(m.sum()),
            rr=round(float(rv[m].mean()), 6),
            ref_rr=round(float(ref_vec[m].mean()), 6),
            d=round(float(ps["d"]), 6),
            cse=round(float(ps["cse"]), 6),
            cz=round(float(ps["cz"]), 2),
        )
    return out


def orig_s32_breakdown(S_mat, ref_mat, s32, meta32):
    rv = rr(S_mat, s32.ans)
    ref_v = rr(ref_mat, s32.ans)
    t1 = (S_mat.argmax(axis=1) == s32.ans).astype(np.float64)
    t1_ref = (ref_mat.argmax(axis=1) == s32.ans).astype(np.float64)

    # Singleton vs repeated in original s32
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


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    pack = np.load(os.path.join(OUT_DIR, "top30_feature_pack.npz"), allow_pickle=False)
    lgb_z = np.load(os.path.join(OUT_DIR, "lgbm_models_preds.npz"), allow_pickle=False)
    trc_z = np.load(os.path.join(OUT_DIR, "torch_models_preds.npz"), allow_pickle=False)

    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    s32 = ev.splits["s32"]
    meta32 = compute_val_meta_extended(ev.assets, s32)

    S32_s2_base = pack["s32_S_s2"].astype(np.float32)
    S32_fin_saved = np.load(os.path.join(V11_PATHS["v11_art"], "s32_v11_s1_score.npy")).astype(np.float32)
    S32_fin_chk = apply_s3_pools(S32_s2_base, len(s32.pools), V11_S3_CFG)
    v11_s32_diff = float(np.max(np.abs(S32_fin_chk - S32_fin_saved)))
    assert v11_s32_diff < 1e-4, f"v11_s1 s32 parity failed: {v11_s32_diff}"

    # Verify exact v11_s1 clean_sub_s32/sing83 = 0.78139 parity
    ref_l1_nopp = ev.eval_layer1_all_slices("s32", S32_s2_base, stage3_cfg=dict(method="none"))
    ref_l1_ds = ev.eval_layer1_all_slices("s32", S32_s2_base, stage3_cfg=V11_S3_CFG)
    sm_ref_np = summarize_l1(ref_l1_nopp)
    sm_ref_ds = summarize_l1(ref_l1_ds)
    say(
        f"[PARITY CHECK v11_s1 FROZEN s32] matrix_diff={v11_s32_diff:.1e} | "
        f"clean_sub_s32 nopp: s83={sm_ref_np['sing83']:.5f} s100={sm_ref_np['sing100']:.5f} m3={sm_ref_np['mean3']:.5f} | "
        f"dualsm: s83={sm_ref_ds['sing83']:.5f} s78={sm_ref_ds['sing78']:.5f} s100={sm_ref_ds['sing100']:.5f} cmax={sm_ref_ds['clean_max']:.5f} m3={sm_ref_ds['mean3']:.5f}"
    )

    def get_model_delta(mname: str, split: str) -> np.ndarray:
        z = lgb_z if mname.startswith("lgbm_") else trc_z
        return z[f"{mname}_{split}_delta"].astype(np.float32)

    def get_model_logits(mname: str, split: str) -> np.ndarray:
        z = lgb_z if mname.startswith("lgbm_") else trc_z
        return z[f"{mname}_{split}_logits"].astype(np.float32)

    # Pre-committed candidates locked strictly from s31/clean_sub_s31:
    candidates = [
        ("standalone_lgbm_lr", "standalone", [("lgbm_lambdarank_standalone", 1.0)], 1.0),
        ("gbdt_listce_d3", "residual", [("lgbm_listce_d3", 1.0)], 1.0),
        ("gbdt_listce_d4_et", "residual", [("lgbm_listce_d4_et", 1.0)], 1.0),
        ("torch_gated_bilinear", "residual", [("torch_gated_bilinear", 1.0)], 1.0),
        ("torch_resid_ctxmlp_sm", "residual", [("torch_resid_ctxmlp_sm", 1.0)], 0.75),
        ("PRIMARY_ens_torch_gb_sm", "residual", [("torch_gated_bilinear", 0.50), ("torch_resid_ctxmlp_sm", 0.50)], 1.00),
        ("SECONDARY_ens_3fam_top1", "residual", [("lgbm_listce_d3", 1.0 / 3.0), ("torch_gated_bilinear", 1.0 / 3.0), ("torch_resid_ctxmlp_sm", 1.0 / 3.0)], 0.75),
        ("DIAG_ens_3fam_al100", "residual", [("lgbm_listce_d3", 1.0 / 3.0), ("torch_gated_bilinear", 1.0 / 3.0), ("torch_resid_ctxmlp_sm", 1.0 / 3.0)], 1.00),
        ("DIAG_ens_gbdt_torch_all", "residual", [("lgbm_listce_d3", 0.20), ("lgbm_listce_d4_et", 0.20), ("lgbm_lambdarank_resid", 0.10), ("torch_gated_bilinear", 0.25), ("torch_resid_ctxmlp_sm", 0.15), ("torch_resid_ctxmlp", 0.10)], 1.00),
    ]

    def build_split_matrix(mode: str, comps: list, alpha: float, split: str):
        S_base = pack[f"{split}_S_s2"].astype(np.float32)
        topK = pack[f"{split}_topK"].astype(np.int32)
        if mode == "standalone":
            L = get_model_logits(comps[0][0], split)
            S_s2_new = inject_top30_standalone(S_base, topK, L)
            d_comb = zK(L)
        else:
            d_comb = sum(w * get_model_delta(cn, split) for cn, w in comps).astype(np.float32)
            d_comb = d_comb - d_comb.mean(axis=1, keepdims=True)
            S_s2_new = inject_top30_delta(S_base, topK, d_comb, alpha=alpha, center=True)
        return S_s2_new, (alpha * d_comb).astype(np.float32)

    say("\n=== ONE-SHOT FROZEN clean_sub_s32 (4 ZERO-OVERLAP SLICES) vs v11_s1 ===")
    frozen_clean = dict(v11_s1_ref=dict(nopp=sm_ref_np, dualsm=sm_ref_ds))
    frozen_orig = {}
    frozen_slices = {}
    built_s32 = {}

    for cname, mode, comps, al in candidates:
        S32_new, _ = build_split_matrix(mode, comps, al, "s32")
        built_s32[cname] = S32_new
        l1_np = ev.eval_layer1_all_slices("s32", S32_new, stage3_cfg=dict(method="none"))
        l1_ds = ev.eval_layer1_all_slices("s32", S32_new, stage3_cfg=V11_S3_CFG)

        def pack_l1(lo, ro):
            sm = summarize_l1(lo)
            vs = {}
            for sn in ("sing83", "sing78", "sing100", "clean_max"):
                sl_d = ev.l1["s32"][sn]
                ans_pl = s32.ans_player[sl_d["global_q_idx"]]
                bpool = np.repeat(sl_d["base_pool"], np.diff(sl_d["offsets"]))
                vs[sn] = paired_stats_honest(lo[sn]["rr_vec"], ro[sn]["rr_vec"], ans_pl, bpool)
            sm["vs_v11"] = vs
            return sm

        p_np = pack_l1(l1_np, ref_l1_nopp)
        p_ds = pack_l1(l1_ds, ref_l1_ds)
        frozen_clean[cname] = dict(mode=mode, comps=comps, alpha=al, nopp=p_np, dualsm=p_ds)

        d83 = p_ds["vs_v11"]["sing83"]
        d78 = p_ds["vs_v11"]["sing78"]
        d100 = p_ds["vs_v11"]["sing100"]
        dcmax = p_ds["vs_v11"]["clean_max"]
        np83 = p_np["vs_v11"]["sing83"]
        say(
            f"  {cname:25s} | nopp_s83={p_np['sing83']:.5f} ({np83['d']:+.5f}, cz={np83['cz']:+.2f}) | "
            f"DS m3={p_ds['mean3']:.5f} s83={p_ds['sing83']:.5f} ({d83['d']:+.5f}±{d83['cse']:.5f}, cz={d83['cz']:+.2f}) "
            f"s78={p_ds['sing78']:.5f} ({d78['d']:+.5f}) "
            f"s100={p_ds['sing100']:.5f} ({d100['d']:+.5f}, cz={d100['cz']:+.2f}) "
            f"cmax={p_ds['clean_max']:.5f} ({dcmax['d']:+.5f})"
        )

        # Detailed slice & original s32 breakdown for key candidates
        if cname in ("standalone_lgbm_lr", "gbdt_listce_d3", "PRIMARY_ens_torch_gb_sm", "SECONDARY_ens_3fam_top1"):
            frozen_slices[cname] = clean_sub_slice_breakdown(
                ev, "s32", "sing83", S32_new, V11_S3_CFG, ref_l1_ds["sing83"]["rr_vec"], meta32
            )
            S32_new_ds = apply_s3_pools(S32_new, len(s32.pools), V11_S3_CFG)
            frozen_orig[cname] = dict(
                noem=orig_s32_breakdown(S32_new, S32_s2_base, s32, meta32),
                dualsm=orig_s32_breakdown(S32_new_ds, S32_fin_saved, s32, meta32),
            )

    say("\n=== FROZEN ORIGINAL s32 (4,000 QUERIES, No-EM & Dual-Softmax) ===")
    for cname in ("standalone_lgbm_lr", "gbdt_listce_d3", "PRIMARY_ens_torch_gb_sm", "SECONDARY_ens_3fam_top1"):
        o_np = frozen_orig[cname]["noem"]
        o_ds = frozen_orig[cname]["dualsm"]
        sa_np = o_np["slices"]["all"]
        sa_ds = o_ds["slices"]["all"]
        sh_ds = o_ds["slices"]["HD==0"]
        say(
            f"  {cname:25s} | NoEM={o_np['all']:.5f} ({sa_np['d']:+.5f}, cz={sa_np['cz']:+.2f}) | "
            f"DS={o_ds['all']:.5f} ({sa_ds['d']:+.5f}±{sa_ds['cse']:.5f}, cz={sa_ds['cz']:+.2f}) "
            f"HD0={sh_ds['rr']:.5f} ({sh_ds['d']:+.5f}, cz={sh_ds['cz']:+.2f}) top1={o_ds['top1']:.4f} ({o_ds['top1_d']:+.4f})"
        )

    say("\n=== clean_sub_s32/sing83 SLICE BREAKDOWN (PRIMARY & SECONDARY vs v11_s1) ===")
    for cname in ("PRIMARY_ens_torch_gb_sm", "SECONDARY_ens_3fam_top1"):
        say(f"  [{cname}]")
        for sk, sv in frozen_slices[cname].items():
            say(f"    {sk:6s} (n={sv['n']:4d}): rr={sv['rr']:.5f} vs v11={sv['ref_rr']:.5f} | d={sv['d']:+.5f}±{sv['cse']:.5f} (cz={sv['cz']:+.2f})")

    # -------------------------------------------------------------------------
    # pub2 / priv2 Distribution Parity & Health Audit for PRIMARY & SECONDARY
    # -------------------------------------------------------------------------
    say("\n=== pub2 / priv2 HEALTH & SCORE DISTRIBUTION PARITY ===")
    test_health = {}
    for cname, mode, comps, al in [c for c in candidates if c[0] in ("PRIMARY_ens_torch_gb_sm", "SECONDARY_ens_3fam_top1", "gbdt_listce_d3")]:
        S32_new = built_s32[cname]
        S32_new_ds = apply_s3_pools(S32_new, len(s32.pools), V11_S3_CFG)
        h_entry = dict(
            s32_hd0_s2=score_dist_summary(S32_new[~meta32["q_has_hd"]]),
            s32_hd0_final=score_dist_summary(S32_new_ds[~meta32["q_has_hd"]]),
        )
        for pname in ("pub2", "priv2"):
            S_t_s2, d_t = build_split_matrix(mode, comps, al, pname)
            S_t_fin = apply_stage3_postproc(S_t_s2, V11_S3_CFG)
            S_t_v11 = np.load(os.path.join(V11_PATHS["v11_art"], f"{pname}_v11_s1_score.npy")).astype(np.float32)

            assert np.isfinite(S_t_s2).all() and np.isfinite(S_t_fin).all(), f"Non-finite on {pname}!"
            # Determinism check
            S_t_s2_b, _ = build_split_matrix(mode, comps, al, pname)
            assert float(np.max(np.abs(S_t_s2 - S_t_s2_b))) == 0.0

            h_fin = distribution_health_audit(S_t_fin)
            h_v11 = distribution_health_audit(S_t_v11)
            t1_new = S_t_fin.argmax(axis=1)
            t1_v11 = S_t_v11.argmax(axis=1)
            flips = int((t1_new != t1_v11).sum())

            h_entry[pname] = dict(
                dist_s2=score_dist_summary(S_t_s2),
                dist_final=score_dist_summary(S_t_fin),
                delta_std=round(float(d_t.std()), 5),
                delta_abs_p95=round(float(np.quantile(np.abs(d_t), 0.95)), 5),
                health_final=h_fin,
                health_v11=h_v11,
                top1_flips_vs_v11=flips,
                top1_flips_pct=round(flips / float(len(t1_new)) * 100.0, 2),
                finite=True,
                det_diff=0.0,
            )
            say(
                f"  [{cname:23s} | {pname:5s}] std8={h_fin['col_top8_std']:.4f} (v11={h_v11['col_top8_std']:.4f}) | "
                f"dist={h_fin['distinct_top1']}/400 (v11={h_v11['distinct_top1']}) | "
                f"mult>=3={h_fin['mult_ge3_cands']} (v11={h_v11['mult_ge3_cands']}) | "
                f"flips={flips}/400 ({flips/4:.1f}%) | margin_mean={h_entry[pname]['dist_final']['margin_mean']:.4f} "
                f"(s32_hd0={h_entry['s32_hd0_final']['margin_mean']:.4f})"
            )
        test_health[cname] = h_entry

    # -------------------------------------------------------------------------
    # Honest GO / NO-GO Decision Gate (strictly on pre-committed PRIMARY & SECONDARY)
    # -------------------------------------------------------------------------
    def check_go(cname: str) -> dict:
        c = frozen_clean[cname]["dualsm"]["vs_v11"]
        th = test_health[cname]
        s83_ok = c["sing83"]["d"] > 0.0
        s100_ok = c["sing100"]["d"] > 0.0
        m3_ok = frozen_clean[cname]["dualsm"]["mean3"] > sm_ref_ds["mean3"]
        hub_ok = all(
            th[p]["health_final"]["col_top8_std"] <= th[p]["health_v11"]["col_top8_std"] + 0.025
            and th[p]["health_final"]["mult_ge3_cands"] <= th[p]["health_v11"]["mult_ge3_cands"] + 4
            for p in ("pub2", "priv2")
        )
        verdict = "GO" if (s83_ok and s100_ok and m3_ok and hub_ok) else "NO-GO"
        return dict(
            verdict=verdict,
            sing83_d=round(float(c["sing83"]["d"]), 6),
            sing83_cz=round(float(c["sing83"]["cz"]), 2),
            sing100_d=round(float(c["sing100"]["d"]), 6),
            sing100_cz=round(float(c["sing100"]["cz"]), 2),
            mean3_d=round(float(frozen_clean[cname]["dualsm"]["mean3"] - sm_ref_ds["mean3"]), 6),
            hub_ok=hub_ok,
        )

    gate_primary = check_go("PRIMARY_ens_torch_gb_sm")
    gate_secondary = check_go("SECONDARY_ens_3fam_top1")
    gate_gbdt = check_go("gbdt_listce_d3")
    say(f"\n=== HONEST GO/NO-GO GATE ===")
    say("  PRIMARY_ens_torch_gb_sm:", gate_primary)
    say("  SECONDARY_ens_3fam_top1:", gate_secondary)
    say("  gbdt_listce_d3         :", gate_gbdt)

    # Export reusable gbdt_rerank_{val,test}_logits.npz if PRIMARY or SECONDARY is GO
    # Lock export recipe strictly to PRIMARY_ens_torch_gb_sm if GO (else SECONDARY if GO),
    # and ALSO include SECONDARY_3fam and gbdt_listce_d3 deltas in the npz for downstream fusion!
    exported = []
    if gate_primary["verdict"] == "GO" or gate_secondary["verdict"] == "GO":
        export_primary = "PRIMARY_ens_torch_gb_sm" if gate_primary["verdict"] == "GO" else "SECONDARY_ens_3fam_top1"
        cand_map = {c[0]: c for c in candidates}

        def build_export_bundle(splits_list: tuple[str, ...]) -> dict:
            d = {}
            for spn in splits_list:
                d[f"{spn}_top30"] = pack[f"{spn}_topK"].astype(np.int32)
                d[f"{spn}_s1_30"] = pack[f"{spn}_s1_k"].astype(np.float32)
                d[f"{spn}_s2_30"] = pack[f"{spn}_s2_k"].astype(np.float32)
                if spn in ("pub2", "priv2"):
                    d[f"{spn}_qids"] = pack[f"{spn}_qids"]
                    d[f"{spn}_cand_ids"] = pack[f"{spn}_cand_ids"]
                for tag, key in [
                    ("primary", export_primary),
                    ("ens3fam", "SECONDARY_ens_3fam_top1"),
                    ("lgbm_d3", "gbdt_listce_d3"),
                    ("torch_gb", "torch_gated_bilinear"),
                    ("torch_mlp", "torch_resid_ctxmlp_sm"),
                ]:
                    _, md, cps, al = cand_map[key]
                    S_new, delta_eff = build_split_matrix(md, cps, al, spn)
                    rows = np.arange(S_new.shape[0])[:, None]
                    tk = pack[f"{spn}_topK"].astype(np.int32)
                    d[f"{spn}_{tag}_delta"] = delta_eff.astype(np.float32)
                    d[f"{spn}_{tag}_logits"] = S_new[rows, tk].astype(np.float32)
            return d

        val_npz = os.path.join(OUT_DIR, "gbdt_rerank_val_logits.npz")
        test_npz = os.path.join(OUT_DIR, "gbdt_rerank_test_logits.npz")
        np.savez_compressed(val_npz, **build_export_bundle(("s31", "s32")))
        np.savez_compressed(test_npz, **build_export_bundle(("pub2", "priv2")))
        exported = [val_npz, test_npz]
        say(f"\n[EXPORTED] {val_npz} ({os.path.getsize(val_npz)/1e6:.2f} MB)")
        say(f"[EXPORTED] {test_npz} ({os.path.getsize(test_npz)/1e6:.2f} MB)")

    eval_out = dict(
        version="exp-gbdt-meta-reranker-v1",
        generated_at=datetime.now().astimezone().isoformat(),
        v11_s1_s32_parity_diff=v11_s32_diff,
        frozen_clean_sub_s32=frozen_clean,
        frozen_clean_sub_s32_s83_slices=frozen_slices,
        frozen_orig_s32=frozen_orig,
        test_health_and_parity=test_health,
        gates=dict(
            primary=gate_primary,
            secondary_3fam=gate_secondary,
            gbdt_listce_d3=gate_gbdt,
        ),
        exported_files=exported,
    )
    eval_path = os.path.join(OUT_DIR, "step3_frozen_eval.json")
    with open(eval_path, "w") as f:
        json.dump(eval_out, f, indent=2)

    update_state(
        "step3_frozen_eval_done",
        "in_progress",
        dict(
            step3_eval_path=eval_path,
            s32_frozen_untouched=False,
            frozen_gate_primary=gate_primary,
            frozen_gate_secondary_3fam=gate_secondary,
            frozen_gate_gbdt_d3=gate_gbdt,
            exported_files=exported,
        ),
    )
    say(f"Saved frozen evaluation -> {eval_path}")


if __name__ == "__main__":
    main()
