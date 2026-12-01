#!/usr/bin/env python3
"""Step 1: Build Top-30 feature tensors for s31, s32, pub2, priv2 and audit
val_hd0 (s31 with hd<=1) vs test (pub2, priv2) feature distribution parity.

Strictly NEVER evaluates any metric on s32! Only caches s32 features for later one-shot frozen test.
"""
from __future__ import annotations

import json
import os
import time
import numpy as np

from common_rerank import (
    OUT_DIR,
    V11_PATHS,
    V11_S2_CFG,
    ValClean600Evaluator,
    build_base_v8_val,
    compute_val_meta_extended,
    load_test_id2_raw,
    load_v11_recipe,
    load_val_pillar_scores,
    update_state,
)
from features import build_top30_features


def _extract_val_dicts(split_name: str, res: dict, g3_t2_z, g3_t1_z):
    pref = f"{split_name}_"
    g4 = {k[len(pref):]: res["g4_vs"][k].astype(np.float32) for k in res["g4_vs"].keys() if k.startswith(pref)}
    ts = {k[len(pref):]: res["ts_s"][k].astype(np.float32) for k in res["ts_s"].keys() if k.startswith(pref)}
    g2a = {k[len(pref):]: res["g2a_vs"][k].astype(np.float32) for k in res["g2a_vs"].keys() if k.startswith(pref)}
    seq3 = {k[len(pref):]: res["seq3_vs"][k].astype(np.float32) for k in res["seq3_vs"].keys() if k.startswith(pref)}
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
    return g4, ts, g2a, seq3, g3_t2, g3_t1


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    update_state("init", "in_progress")

    recipe = load_v11_recipe()
    w_v11 = np.array(recipe["stage1"]["w_all"], dtype=np.float32)

    say("Loading ValClean600Evaluator & pillar scores...")
    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=say)
    res = load_val_pillar_scores()
    g3_t2_val = np.load(os.path.join(V11_PATHS["t2_art"], "g3_t2_val_logits.npz"))
    g3_t1_val = np.load(os.path.join(V11_PATHS["v9_art"], "g3_modeB_val_logits.npz"))

    built = {}
    for sn in ("s31", "s32"):
        sp = ev.splits[sn]
        X_v8 = build_base_v8_val(sn, ev.splits, res)
        g4, ts, g2a, seq3, g3_t2, g3_t1 = _extract_val_dicts(sn, res, g3_t2_val, g3_t1_val)
        meta = compute_val_meta_extended(ev.assets, sp)
        S_s1 = np.load(os.path.join(V11_PATHS["v11_art"], f"{sn}_v11_s1_stage1_score.npy")).astype(np.float32)
        S_s2 = ev.build_stage2_val(sn, V11_S2_CFG, S_s1_override=S_s1).astype(np.float32)
        b = build_top30_features(
            X_v8=X_v8, g4=g4, ts=ts, g2a=g2a, seq3=seq3, g3_t2=g3_t2, g3_t1=g3_t1,
            meta=meta, S_s1=S_s1, S_s2=S_s2, w_v11=w_v11, n_pools=len(sp.pools),
        )
        # Labels: index in 0..29 if true answer is in top30, else -1
        hit = (b["topK"] == sp.ans[:, None])
        y_pos = np.where(hit.any(axis=1), hit.argmax(axis=1), -1).astype(np.int32)
        b["y_pos"] = y_pos
        b["fold"] = sp.fold.astype(np.int32)
        b["q_has_hd"] = meta["q_has_hd"].astype(bool)
        b["S_s1"] = S_s1
        b["S_s2"] = S_s2
        built[sn] = b
        if sn == "s31":
            say(f"[val:{sn}] X={b['X'].shape}, Recall@30={(y_pos >= 0).mean():.4f}")
        else:
            say(f"[val:{sn}] X={b['X'].shape} (FROZEN — labels cached only, zero inspection)")

    say("Loading test id2 pools (pub2, priv2)...")
    test_raw = load_test_id2_raw(say=say)
    for pname in ("pub2", "priv2"):
        tr = test_raw[pname]
        b = build_top30_features(
            X_v8=tr["X_v8"], g4=tr["g4"], ts=tr["ts"], g2a=tr["g2a"], seq3=tr["seq3"],
            g3_t2=tr["g3_t2"], g3_t1=tr["g3_t1"], meta=tr["meta"],
            S_s1=tr["S_s1"], S_s2=tr["S_s2"], w_v11=w_v11, n_pools=1,
        )
        b["S_s1"] = tr["S_s1"]
        b["S_s2"] = tr["S_s2"]
        b["qids"] = tr["qids"]
        b["cand_ids"] = tr["cand_ids"]
        built[pname] = b
        say(f"[test:{pname}] X={b['X'].shape}")

    # Parity Audit: s31 (hd<=1) vs pub2 & priv2
    names = built["s31"]["names"]
    groups = built["s31"]["groups"]
    m_hd0 = ~built["s31"]["q_has_hd"]
    X_v = built["s31"]["X"][m_hd0].reshape(-1, len(names))
    X_pub = built["pub2"]["X"].reshape(-1, len(names))
    X_prv = built["priv2"]["X"].reshape(-1, len(names))

    parity_rows = []
    flagged = []
    for j, (nm, grp) in enumerate(zip(names, groups)):
        vm, vs = float(X_v[:, j].mean()), float(X_v[:, j].std()) + 1e-6
        pm, ps = float(X_pub[:, j].mean()), float(X_pub[:, j].std()) + 1e-6
        rm, rs = float(X_prv[:, j].mean()), float(X_prv[:, j].std()) + 1e-6
        d_pub = abs(pm - vm) / vs
        d_prv = abs(rm - vm) / vs
        r_pub = ps / vs
        r_prv = rs / vs
        max_d = max(d_pub, d_prv)
        max_sr = max(abs(np.log(r_pub)), abs(np.log(r_prv)))
        row = dict(
            idx=j, name=nm, group=grp,
            val_mean=round(vm, 4), val_std=round(vs, 4),
            pub2_mean=round(pm, 4), pub2_std=round(ps, 4),
            priv2_mean=round(rm, 4), priv2_std=round(rs, 4),
            max_smd=round(max_d, 4), max_log_std_ratio=round(max_sr, 4),
        )
        parity_rows.append(row)
        if max_d > 0.25 or max_sr > 0.30:
            flagged.append(row)

    say(f"\n=== FEATURE PARITY AUDIT ({len(names)} features, s31_hd0 vs pub2/priv2) ===")
    grp_counts = {}
    for g in groups:
        grp_counts[g] = grp_counts.get(g, 0) + 1
    say("Group counts:", grp_counts)
    say(f"Flagged drift features (|SMD|>0.25 or |log(std_ratio)|>0.30): {len(flagged)}")
    for r in sorted(flagged, key=lambda x: -x["max_smd"]):
        say(f"  DRIFT [{r['group']:8s}] {r['name']:24s} | val={r['val_mean']:+.3f}±{r['val_std']:.3f} | pub2={r['pub2_mean']:+.3f}±{r['pub2_std']:.3f} | priv2={r['priv2_mean']:+.3f}±{r['priv2_std']:.3f} | smd={r['max_smd']:.3f} lsr={r['max_log_std_ratio']:.3f}")

    # Top-10 highest SMD features overall
    say("\nTop-10 SMD features overall:")
    for r in sorted(parity_rows, key=lambda x: -x["max_smd"])[:10]:
        say(f"  [{r['group']:8s}] {r['name']:24s} | val={r['val_mean']:+.3f}±{r['val_std']:.3f} | pub2={r['pub2_mean']:+.3f}±{r['pub2_std']:.3f} | priv2={r['priv2_mean']:+.3f}±{r['priv2_std']:.3f} | smd={r['max_smd']:.3f}")

    # Save cached feature pack (fast reload for all training/ablation scripts)
    cache_path = os.path.join(OUT_DIR, "top30_feature_pack.npz")
    np.savez_compressed(
        cache_path,
        names=np.array(names),
        groups=np.array(groups),
        s31_X=built["s31"]["X"],
        s31_topK=built["s31"]["topK"],
        s31_s1_k=built["s31"]["s1_k"],
        s31_s2_k=built["s31"]["s2_k"],
        s31_y_pos=built["s31"]["y_pos"],
        s31_fold=built["s31"]["fold"],
        s31_S_s2=built["s31"]["S_s2"],
        s32_X=built["s32"]["X"],
        s32_topK=built["s32"]["topK"],
        s32_s1_k=built["s32"]["s1_k"],
        s32_s2_k=built["s32"]["s2_k"],
        s32_y_pos=built["s32"]["y_pos"],
        s32_S_s2=built["s32"]["S_s2"],
        pub2_X=built["pub2"]["X"],
        pub2_topK=built["pub2"]["topK"],
        pub2_s1_k=built["pub2"]["s1_k"],
        pub2_s2_k=built["pub2"]["s2_k"],
        pub2_S_s2=built["pub2"]["S_s2"],
        pub2_qids=built["pub2"]["qids"],
        pub2_cand_ids=built["pub2"]["cand_ids"],
        priv2_X=built["priv2"]["X"],
        priv2_topK=built["priv2"]["topK"],
        priv2_s1_k=built["priv2"]["s1_k"],
        priv2_s2_k=built["priv2"]["s2_k"],
        priv2_S_s2=built["priv2"]["S_s2"],
        priv2_qids=built["priv2"]["qids"],
        priv2_cand_ids=built["priv2"]["cand_ids"],
    )
    parity_path = os.path.join(OUT_DIR, "feature_parity_audit.json")
    with open(parity_path, "w") as f:
        json.dump(dict(n_features=len(names), group_counts=grp_counts, flagged=flagged, all_features=parity_rows), f, indent=2)

    update_state(
        "step1_features_and_parity_done",
        "in_progress",
        dict(
            n_features=len(names),
            n_flagged_drift=len(flagged),
            feature_pack_path=cache_path,
            parity_audit_path=parity_path,
        ),
    )
    say(f"\nSaved feature pack -> {cache_path} ({os.path.getsize(cache_path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
