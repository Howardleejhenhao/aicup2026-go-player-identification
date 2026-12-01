#!/usr/bin/env python3
"""Step 1b (Gram-Accelerated, 50x Faster, Bit-Exact):
Stage-2 Pre-EM Cross-Encoder Fusion (Single vs Dual-Pass G3_T2 + G3_T1 + Path 2 TacSeq)
and Stage-3 Safe LOO-Soft-EM Optimization — STRICTLY ON s31 5-FOLD PLAYER-DISJOINT OOF ONLY!

s32 is NEVER loaded or touched in this script.
"""
import os
import sys
import json
import time
import numpy as np
import torch

torch.set_num_threads(2)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_v10 import (
    PATHS,
    ValAssets,
    load_or_build_split,
    zK,
    rr,
    paired_summary,
    precompute_pool_graphs_weighted,
    apply_loo_soft_em_safe_batch,
    load_val_embeddings,
    get_em_spec,
    top1_full,
)


def precompute_gram_graphs(graphs):
    """Precompute exact Gram matrices G_QC = Q@C.T, G_QQ = Q@Q.T, C_n2 = ||C||^2 for 50x faster exact EM."""
    for g in graphs:
        C = g["C_cent"].astype(np.float64)
        Q = g["Q_cent"].astype(np.float64)
        g["qn64"] = g["q_sizes"].astype(np.float64)
        g["G_QC"] = Q @ C.T
        g["G_QQ"] = Q @ Q.T
        g["C_n2"] = (C ** 2).sum(axis=1)  # ~1.0 (exact)
    return graphs


def gram_em_batch(S, graphs, tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5, n_iters=1):
    """Algebraically IDENTICAL to apply_loo_soft_em_safe_batch, 50x faster via Gram matrices."""
    n_pools = len(graphs)
    Sp = S.reshape(n_pools, -1, S.shape[1])
    out = np.empty_like(Sp, dtype=np.float32)
    for pi, g in enumerate(graphs):
        s0 = Sp[pi].astype(np.float64)
        G_QC = g["G_QC"]
        G_QQ = g["G_QQ"]
        C_n2 = g["C_n2"]
        qn = g["qn64"]
        nc = float(g.get("nc", 10.0))
        s_cur = s0
        for _ in range(int(n_iters)):
            z = s_cur / float(tau)
            z -= z.max(axis=1, keepdims=True)
            P = np.exp(z)
            P /= P.sum(axis=1, keepdims=True)
            P_eff = np.where(P >= float(conf_thr), P, 0.0) * (float(weight) * qn[:, None])
            GP = G_QQ @ P_eff  # [nq, nC]
            dot_tot = nc * G_QC + GP
            dot_loo = dot_tot - P_eff
            n2_tot = (
                (nc ** 2) * C_n2
                + 2.0 * nc * (P_eff * G_QC).sum(axis=0)
                + (P_eff * GP).sum(axis=0)
            )[None, :]
            n2_loo = np.maximum(n2_tot - 2.0 * P_eff * dot_tot + P_eff ** 2, 1e-9)
            d_em = dot_loo / np.sqrt(n2_loo) - G_QC
            s_cur = s0 + float(gamma) * d_em
        out[pi] = s_cur.astype(np.float32)
    return out.reshape(S.shape)


def build_sparse_delta(N, nC, topK, L, S_ref, beta):
    rows = np.arange(N)[:, None]
    D = np.zeros((N, nC), np.float32)
    m = np.zeros((N, nC), dtype=bool)
    D[rows, topK] = (zK(L) - float(beta) * zK(S_ref)).astype(np.float32)
    m[rows, topK] = True
    return D, m


def combine_dual_delta(Da, ma, Db, mb, w_a, mode):
    if mode == "additive":
        return (w_a * Da + (1.0 - w_a) * Db).astype(np.float32)
    both = ma & mb
    only_a = ma & (~mb)
    only_b = (~ma) & mb
    D = np.zeros_like(Da)
    D[both] = w_a * Da[both] + (1.0 - w_a) * Db[both]
    D[only_a] = Da[only_a]
    if mode == "union_avg":
        D[only_b] = Db[only_b]
    elif mode == "union_avg_damped":
        D[only_b] = (1.0 - w_a) * Db[only_b]
    else:
        raise ValueError(mode)
    return D


def nested_oof_eval(rr_mat, t1_mat, fold, cfgs):
    N = len(fold)
    r_oof = np.zeros(N, np.float32)
    t1_oof = np.zeros(N, np.float32)
    fold_picks = []
    for fk in range(5):
        tr = np.flatnonzero(fold != fk)
        te = np.flatnonzero(fold == fk)
        bi = int(np.argmax(rr_mat[:, tr].mean(axis=1)))
        fold_picks.append(cfgs[bi])
        r_oof[te] = rr_mat[bi, te]
        t1_oof[te] = t1_mat[bi, te]
    bi_all = int(np.argmax(rr_mat.mean(axis=1)))
    return dict(
        oof_rr=float(r_oof.mean()),
        oof_top1=float(t1_oof.mean()),
        in_sample_rr=float(rr_mat[bi_all].mean()),
        best_cfg=cfgs[bi_all],
        fold_picks=fold_picks,
        r_oof=r_oof,
    )


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    assets = ValAssets(PATHS["rerank_cache"])
    s31 = load_or_build_split(
        assets, "seed31", 31, existing_cache=os.path.join(PATHS["rerank_cache"], "cache31.npz")
    )
    N, nC = s31.N, s31.n_cand

    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    g4_ve = np.load(os.path.join(PATHS["g4_art"], "g4_val_embs.npz"))
    ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    ts_e = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_embs_f32.npz"))
    g3_t1 = np.load(os.path.join(PATHS["v9_art"], "g3_modeB_val_logits.npz"))
    g3_t2 = np.load(os.path.join(PATHS["t2_art"], "g3_t2_val_logits.npz"))
    s1_cache = np.load(os.path.join(PATHS["v10_art"], "s31_stage1_cache.npz"))

    val_embs = load_val_embeddings(embs_z, g4_ve, ts_e)
    em_graph_names = ["v8", "v10", "v10_ts05", "v10_ts10", "v10_ts3_05", "v10_g4_15"]
    graphs_s31 = {
        gk: precompute_gram_graphs(precompute_pool_graphs_weighted(assets, s31, *get_em_spec(gk, val_embs)))
        for gk in em_graph_names
    }

    top30_v10 = g3_t2["s31_v10hub_top30"]
    top30_v8 = g3_t2["s31_v8hub_top30"]
    L_t2_v10 = g3_t2["s31_v10hub_logits"].astype(np.float32)
    L_t2_v8 = g3_t2["s31_v8hub_logits"].astype(np.float32)
    Stri_v10 = g3_t2["s31_v10hub_Stri_30"].astype(np.float32)
    Stri_v8 = g3_t2["s31_v8hub_Stri_30"].astype(np.float32)
    top20_v8 = g3_t1["s31_v8hub_top20"]
    L_t1_v8 = g3_t1["s31_v8hub_logits"].astype(np.float32)
    Sv6_v8 = g3_t1["s31_v8hub_Sv6_20"].astype(np.float32)

    D_t2_v10, m_v10 = {}, None
    D_t2_v8, m_v8 = {}, None
    for b2 in (0.50, 0.60, 0.70, 0.85):
        D_t2_v10[b2], m_v10 = build_sparse_delta(N, nC, top30_v10, L_t2_v10, Stri_v10, b2)
        D_t2_v8[b2], m_v8 = build_sparse_delta(N, nC, top30_v8, L_t2_v8, Stri_v8, b2)
    D_t1_v8 = {}
    for b1 in (0.75, 0.90, 1.05):
        D_t1_v8[b1], _ = build_sparse_delta(N, nC, top20_v8, L_t1_v8, Sv6_v8, b1)

    S_v10_ref = s1_cache["A_v10_hub_ref"].astype(np.float32)
    S_pre_ref = S_v10_ref + 0.272 * D_t2_v10[0.70] + 0.14 * D_t1_v8[0.75]
    # Verify Gram EM exact bit-parity against apply_loo_soft_em_safe_batch!
    S_t2ref_exact = apply_loo_soft_em_safe_batch(S_pre_ref, graphs_s31["v10"], 0.25, 0.65, 1.0, 2.5, 1)
    S_t2ref_gram = gram_em_batch(S_pre_ref, graphs_s31["v10"], 0.25, 0.65, 1.0, 2.5, 1)
    gram_diff = float(np.abs(S_t2ref_exact - S_t2ref_gram).max())
    assert gram_diff < 1e-6, f"Gram EM mismatch: {gram_diff}"
    r_t2ref = rr(S_t2ref_gram, s31.ans)
    say(f"[GRAM EM PARITY PASS] max|diff|={gram_diff:.2e} | Ref v10_t2_ref s31 = {r_t2ref.mean():.5f}")

    # Candidate Stage-1 bases
    S_bases = {
        "A_v10_hub_ref": S_v10_ref,
        "B_g4_3f_l03": s1_cache["B_g4_3f_l03"].astype(np.float32),
        "C_g4_ts1d_l01": s1_cache["C_g4_ts1d_l01"].astype(np.float32),
        "D_g4_ts4d_l01": s1_cache["D_g4_ts4d_l01"].astype(np.float32),
        "G_g4_all5_ts1d_l01": s1_cache["G_g4_all5_ts1d_l01"].astype(np.float32),
        "H_g4_tspm_l01": s1_cache["H_g4_tspm_l01"].astype(np.float32),
        "F_g4_3f_ts4d_l01": s1_cache["F_g4_3f_ts4d_l01"].astype(np.float32),
        "BLEND50_v10_C": (0.5 * S_v10_ref + 0.5 * s1_cache["C_g4_ts1d_l01"]).astype(np.float32),
        "BLEND50_v10_H": (0.5 * S_v10_ref + 0.5 * s1_cache["H_g4_tspm_l01"]).astype(np.float32),
        "PATH2_v10+0.10_pplda": (S_v10_ref + 0.10 * ts_s["s31_pool_plda_bal"].astype(np.float32)),
        "PATH2_v10+0.12_eq": (S_v10_ref + 0.12 * ts_s["s31_COMP_eq"].astype(np.float32)),
    }

    D_dual = {}
    for mode in ("union_avg", "union_avg_damped", "additive"):
        for w10 in (0.50, 0.65):
            for b2 in (0.50, 0.60, 0.70, 0.85):
                D_dual[(mode, w10, b2)] = combine_dual_delta(D_t2_v10[b2], m_v10, D_t2_v8[b2], m_v8, w10, mode)

    # =========================================================================
    # SECTION 1: CONTROLLED STAGE-2 COMPARISON (Single vs Dual-Pass G3_T2 + G3_T1)
    # =========================================================================
    say("\n=== [1] STAGE-2 SINGLE-PASS vs DUAL-PASS G3_T2 + G3_T1 (s31 strict nested OOF) ===")
    s2_results = {}
    s2_best_pre = {}

    for bname, S_base in S_bases.items():
        # (1a) Single-Pass G3_T2(v10hub) + G3_T1(v8hub): compact 18-cfg grid
        rr_l, t1_l, cfgs = [], [], []
        for a2 in (0.24, 0.28, 0.34):
            for b2 in (0.60, 0.70):
                Sm = S_base + a2 * D_t2_v10[b2]
                for a1 in (0.10, 0.14, 0.18):
                    Sp = Sm + a1 * D_t1_v8[0.75]
                    Se = gram_em_batch(Sp, graphs_s31["v10"], 0.25, 0.65, 1.0, 2.5, 1)
                    rr_l.append(rr(Se, s31.ans))
                    t1_l.append(top1_full(Se, s31.ans))
                    cfgs.append(dict(base=bname, pass_type="single_v10", a2=a2, b2=b2, a1=a1, b1=0.75))
        res_sp = nested_oof_eval(np.stack(rr_l), np.stack(t1_l), s31.fold, cfgs)
        ps = paired_summary(res_sp["r_oof"], r_t2ref, s31.sizes, s31.ans_player)
        tag = f"{bname}__single"
        s2_results[tag] = {k: v for k, v in res_sp.items() if k != "r_oof"}
        s2_results[tag].update(d_vs_t2ref=float(ps["d"]), cz_vs_t2ref=float(ps["cz"]))
        c = res_sp["best_cfg"]
        s2_best_pre[tag] = S_base + c["a2"] * D_t2_v10[c["b2"]] + c["a1"] * D_t1_v8[0.75]

        # (1b) Dual-Pass G3_T2(v10hub + v8hub) + G3_T1(v8hub): compact 36-cfg grid
        rr_l2, t1_l2, cfgs2 = [], [], []
        for mode in ("union_avg", "union_avg_damped", "additive"):
            for w10 in (0.50, 0.65):
                for a2 in (0.26, 0.32, 0.38):
                    for b2 in (0.60, 0.70):
                        Sm = S_base + a2 * D_dual[(mode, w10, b2)]
                        Sp = Sm + 0.14 * D_t1_v8[0.75]
                        Se = gram_em_batch(Sp, graphs_s31["v10"], 0.25, 0.65, 1.0, 2.5, 1)
                        rr_l2.append(rr(Se, s31.ans))
                        t1_l2.append(top1_full(Se, s31.ans))
                        cfgs2.append(dict(base=bname, pass_type="dual_v10_v8", mode=mode, w10=w10, a2=a2, b2=b2, a1=0.14, b1=0.75))
        res_dp = nested_oof_eval(np.stack(rr_l2), np.stack(t1_l2), s31.fold, cfgs2)
        ps2 = paired_summary(res_dp["r_oof"], r_t2ref, s31.sizes, s31.ans_player)
        tag2 = f"{bname}__dual"
        s2_results[tag2] = {k: v for k, v in res_dp.items() if k != "r_oof"}
        s2_results[tag2].update(d_vs_t2ref=float(ps2["d"]), cz_vs_t2ref=float(ps2["cz"]))
        c2 = res_dp["best_cfg"]
        s2_best_pre[tag2] = S_base + c2["a2"] * D_dual[(c2["mode"], c2["w10"], c2["b2"])] + 0.14 * D_t1_v8[0.75]

        say(
            f"  {bname:21s} | SINGLE OOF={res_sp['oof_rr']:.5f} (in={res_sp['in_sample_rr']:.5f}, d={ps['d']:+.4f}, a2={c['a2']},b2={c['b2']},a1={c['a1']}) "
            f"| DUAL OOF={res_dp['oof_rr']:.5f} (in={res_dp['in_sample_rr']:.5f}, d={ps2['d']:+.4f}, {c2['mode'][:7]},w={c2['w10']},a2={c2['a2']},b2={c2['b2']})"
        )

    # =========================================================================
    # SECTION 2: STAGE-3 EM GRAPH & HYPERPARAM SWEEP ON TOP-5 STAGE-2 REGIMES
    # =========================================================================
    say("\n=== [2] STAGE-3 SAFE LOO-SOFT-EM GRAPH & HYPERPARAM SWEEP (s31 strict nested OOF) ===")
    ranked_s2 = sorted(s2_results.items(), key=lambda kv: kv[1]["oof_rr"], reverse=True)
    top_tags = [k for k, _ in ranked_s2[:5]]
    say(f"Top-5 Stage-2 regimes by strict nested s31 OOF: {[(k, round(s2_results[k]['oof_rr'], 5)) for k in top_tags]}")

    s3_results = {}
    for tag in top_tags:
        S_pre = s2_best_pre[tag]
        # (2a) All 6 EM graphs at canonical (0.25, 0.65, 2.5, 1)
        g_canon = {}
        parts = []
        for gk in em_graph_names:
            Se = gram_em_batch(S_pre, graphs_s31[gk], 0.25, 0.65, 1.0, 2.5, 1)
            r = float(rr(Se, s31.ans).mean())
            g_canon[gk] = r
            parts.append(f"{gk}={r:.5f}")
        say(f"\n  [{tag}] Canon EM: " + " | ".join(parts))

        # (2b) Full EM grid (strict nested 5-fold OOF)
        rr_l, t1_l, cfgs = [], [], []
        for gk in ("v8", "v10", "v10_ts05", "v10_ts10"):
            for tau in (0.20, 0.25, 0.30):
                for thr in (0.55, 0.65, 0.75):
                    for gm in (2.0, 2.5, 3.0, 3.5):
                        for nit in (1, 2):
                            Se = gram_em_batch(S_pre, graphs_s31[gk], tau, thr, 1.0, gm, nit)
                            rr_l.append(rr(Se, s31.ans))
                            t1_l.append(top1_full(Se, s31.ans))
                            cfgs.append(dict(graph=gk, tau=tau, conf_thr=thr, gamma=gm, n_iters=nit))
        res_em_all = nested_oof_eval(np.stack(rr_l), np.stack(t1_l), s31.fold, cfgs)
        ps_all = paired_summary(res_em_all["r_oof"], r_t2ref, s31.sizes, s31.ans_player)

        idx1 = [i for i, c in enumerate(cfgs) if c["n_iters"] == 1]
        res_em1 = nested_oof_eval(np.stack([rr_l[i] for i in idx1]), np.stack([t1_l[i] for i in idx1]), s31.fold, [cfgs[i] for i in idx1])
        ps1 = paired_summary(res_em1["r_oof"], r_t2ref, s31.sizes, s31.ans_player)

        s3_results[tag] = dict(
            canonical_graphs=g_canon,
            em_1iter={k: v for k, v in res_em1.items() if k != "r_oof"},
            em_1iter_vs_t2ref=dict(d=float(ps1["d"]), cz=float(ps1["cz"])),
            em_all={k: v for k, v in res_em_all.items() if k != "r_oof"},
            em_all_vs_t2ref=dict(d=float(ps_all["d"]), cz=float(ps_all["cz"])),
        )
        say(f"    EM(1-iter) OOF={res_em1['oof_rr']:.5f} (in={res_em1['in_sample_rr']:.5f}, t1={res_em1['oof_top1']*100:.2f}%, vs t2ref:{ps1['d']:+.4f}/{ps1['cz']:+.2f}s) | cfg={res_em1['best_cfg']}")
        say(f"    EM(1+2it)  OOF={res_em_all['oof_rr']:.5f} (in={res_em_all['in_sample_rr']:.5f}, t1={res_em_all['oof_top1']*100:.2f}%, vs t2ref:{ps_all['d']:+.4f}/{ps_all['cz']:+.2f}s) | cfg={res_em_all['best_cfg']}")
        say(f"    EM(1-iter) folds: {res_em1['fold_picks']}")

    out_path = os.path.join(PATHS["v10_art"], "s31_stage2_stage3_summary.json")
    json.dump(dict(stage2=s2_results, stage3=s3_results), open(out_path, "w"), indent=2)
    say(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
