#!/usr/bin/env python3
"""Step 3a: Frozen Layer 2 Verification on clean_full520_g4/sing83 (400q x 520c, full 5 pillars)
and clean_full600/sing83 (400q x 600c, 4 pillars without G4).

Computes EXACT G2-A S1 (14 embeddings -> 4fam bal_blend), TacticalSeqNet H (3 embeddings ->
pool_plda_bal), and SeqNet3 (3 embeddings -> bal_blend / mix) on all 16 frozen Layer 2 pools,
combines them with cached v8/G4/TacSeq scores using STRICTLY s31-fitted frozen weights, and
evaluates Stage-3 Dual-Softmax candidates (`No-Postproc`, `tc040_bc020`, `tc035_bc025`, `EM_v10`).
"""
from __future__ import annotations

import json
import os
import sys
import time
import numpy as np

from common_v11 import (
    PATHS,
    ValClean600Evaluator,
    apply_hub_fast,
    apply_stage3_postproc,
    fit_cl_torch,
    l2norm,
    paired_stats_honest,
    rr,
    sweep_hub_fast,
    update_state,
    zrow,
)

from player_id.val_clean600.benchmark import (
    CACHE_DIR,
    _fast_bal_l2,
    _fast_pool_plda_bal,
    _fast_pool_plda_unbal,
    build_or_load_layer2,
)


def score_g2a_4fam_bal_blend_pools(
    emb_z,
    g2r: np.ndarray,
    val_scol: np.ndarray,
    pools: list[dict],
    shrink: float = 0.5,
    lam: float = 0.5,
) -> dict[str, np.ndarray]:
    """Exact parity with score_g2a_s1.py for 4-family bal_blend = zrow(bal_l2 + 0.5 * pool_plda)."""
    # Verify exact alignment of games with val assets
    games = emb_z["games"].astype(np.int64)
    n_all = len(g2r)
    g2e = np.full(n_all, -1, dtype=np.int32)
    g2e[games] = np.arange(len(games), dtype=np.int32)

    fam_keys = {
        "full5": ["full_s0", "full_s1", "full_s2", "full_s3", "full_s4"],
        "mp3": ["mp_s0", "mp_s1", "mp_s2"],
        "inv3": ["inv_s0", "inv_s1", "inv_s2"],
        "lda3": ["lda_full_256", "lda_full_128", "lda_mp_256"],
    }

    # Pre-resolve local indices per pool for fast scoring
    nq_tot = sum(len(p["q"]) for p in pools)
    nc_pool = len(pools[0]["cand"])
    pool_idx = []
    pos = 0
    for p in pools:
        cidx = g2e[np.stack(p["cand"]).astype(np.int64)]
        q_list = [g2e[np.asarray(g, dtype=np.int64)] for g in p["q"]]
        assert (cidx >= 0).all()
        assert all((g >= 0).all() for g in q_list)
        pool_idx.append((pos, pos + len(q_list), cidx, q_list))
        pos += len(q_list)

    # Map val_scol indexed by g2r -> indexed by g2e (note: emb_z['games'] == assets.vg so identical order!)
    scol_e = np.zeros(len(games), dtype=np.int8)
    scol_e[g2e[games]] = val_scol[g2r[games]]

    out = {}
    for fam, keys in fam_keys.items():
        acc_b, acc_p = [], []
        for k in keys:
            E = l2norm(emb_z[k].astype(np.float32))
            B = np.empty((nq_tot, nc_pool), np.float32)
            P = np.empty((nq_tot, nc_pool), np.float32)
            for a, b, cidx, q_list in pool_idx:
                # Unbalanced pool_plda (exact match to score_g2a_s1.pool_plda_scores_fast)
                P[a:b] = zrow(_fast_pool_plda_unbal(E, cidx, q_list, shrink=shrink))
                # Color-balanced L2 centroid (exact match to score_g2a_s1.score_single_emb_on_pools)
                Ec = E[cidx]  # [nC, nc, D]
                Sc = scol_e[cidx]  # [nC, nc]
                eb = Ec.mean(axis=1)
                mb = (Sc == 0).astype(np.float32)
                mw = (Sc == 1).astype(np.float32)
                nb = mb.sum(axis=1, keepdims=True)
                nw = mw.sum(axis=1, keepdims=True)
                sb = l2norm((np.einsum("ijk,ij->ik", Ec, mb) + lam * eb) / (nb + lam))
                sw = l2norm((np.einsum("ijk,ij->ik", Ec, mw) + lam * eb) / (nw + lam))
                cent_bal = l2norm(0.5 * sb + 0.5 * sw)
                qlens = np.array([len(g) for g in q_list], np.int32)
                q_all = np.concatenate(q_list)
                q_off = np.cumsum([0] + qlens.tolist())[:-1]
                B[a:b] = zrow(np.add.reduceat(E[q_all] @ cent_bal.T, q_off, axis=0) / qlens[:, None])
            acc_b.append(B)
            acc_p.append(P)
        Bm = zrow(np.mean(acc_b, axis=0))
        Pm = zrow(np.mean(acc_p, axis=0))
        out[f"{fam}_bal_blend"] = zrow(Bm + 0.5 * Pm)
    return out


def score_seqnet3_ens_mix_pools(
    seq3_ve,
    g2r: np.ndarray,
    val_scol: np.ndarray,
    pools: list[dict],
) -> np.ndarray:
    """Compute SeqNet3 768-d concat ensemble (bal_l2 + pool_plda_bal) on arbitrary Layer 2 pools."""
    games = seq3_ve["games"].astype(np.int64)
    g2e = np.full(len(g2r), -1, dtype=np.int32)
    g2e[games] = np.arange(len(games), dtype=np.int32)
    scol_e = np.zeros(len(games), dtype=np.int8)
    scol_e[g2e[games]] = val_scol[g2r[games]]

    E_cat = l2norm(
        np.concatenate(
            [
                l2norm(seq3_ve["emb_ecapa_conf"].astype(np.float32)),
                l2norm(seq3_ve["emb_colorinv_grl"].astype(np.float32)),
                l2norm(seq3_ve["emb_bigru_attn"].astype(np.float32)),
            ],
            axis=1,
        )
    )
    B = _fast_bal_l2(E_cat, scol_e, pools, g2e, lam=0.5)
    P = _fast_pool_plda_bal(E_cat, scol_e, pools, g2e, shrink=0.5, lam=0.5)
    return zrow(B + P)


def fit_l2_v11_combiners_strict_s31(ev: ValClean600Evaluator, say) -> dict:
    """Fit frozen 2nd-level Stage-1 combiners STRICTLY on s31 (zero Layer 2 / s32 leakage!)."""
    s31 = ev.splits["s31"]
    l2_p = json.load(open(os.path.join(CACHE_DIR, "l2_s31_fit_params.json")))
    t2_f = np.load(os.path.join(PATHS["rerank_cache"], "track2_feats.npz"))
    X31_v7 = np.stack(
        [
            s31.F["D"],
            s31.F["A"],
            t2_f["s31_A_bal_l2"].astype(np.float32),
            t2_f["s31_A_both"].astype(np.float32),
            t2_f["s31_A_pplda_bal"].astype(np.float32),
            zrow(s31.F["plda_f2"]),
            t2_f["s31_M_cent"].astype(np.float32),
            t2_f["s31_M_pplda_bal"].astype(np.float32),
            t2_f["s31_seq_bal_l2"].astype(np.float32),
            t2_f["s31_seq_both"].astype(np.float32),
            t2_f["s31_seq_pplda_bal"].astype(np.float32),
            s31.seq5,
        ],
        axis=-1,
    ).astype(np.float32)

    st_tac = np.load(os.path.join(PATHS["stylo_work"], "scores_tac_full.npz"))["s31__tac_pool_plda_bal"].astype(np.float32)
    st_svd = zrow(
        (
            np.load(os.path.join(PATHS["stylo_work"], "scores_svd_local.npz"))["s31__svd_local_pool_plda_bal"].astype(np.float32)
            + np.load(os.path.join(PATHS["stylo_work"], "scores_svd_joseki.npz"))["s31__svd_joseki_pool_plda_bal"].astype(np.float32)
            + np.load(os.path.join(PATHS["stylo_work"], "scores_svd_midinv.npz"))["s31__svd_midinv_pool_plda_bal"].astype(np.float32)
        )
        / 3.0
    )
    st_mlp_z = np.load(os.path.join(PATHS["stylo_work"], "scores_mlp_full.npz"))
    st_cc = zrow(
        (
            st_mlp_z["s31__ccmlp_bal_l2"].astype(np.float32)
            + st_mlp_z["s31__ccmlp_pool_plda_bal"].astype(np.float32)
            + st_mlp_z["s31__ccmlp_inv_bal_l2"].astype(np.float32)
            + st_mlp_z["s31__ccmlp_inv_pool_plda_bal"].astype(np.float32)
        )
        / 4.0
    )
    X31_v8d = np.concatenate([X31_v7, np.stack([st_tac, st_svd, st_cc], axis=-1)], axis=-1)
    p8 = l2_p["v8_dense"]
    S31_v8d_hub = apply_hub_fast(
        np.einsum("ijk,k->ij", X31_v8d, np.array(p8["w"], np.float32)).astype(np.float32),
        len(s31.pools),
        p8["hub"][0],
        p8["hub"][1],
        p8["scale"],
    )

    g4_vs = np.load(os.path.join(PATHS["g4_art"], "g4_val_scores.npz"))
    g4_31 = zrow(
        (
            g4_vs["s31_lda_pool"].astype(np.float32)
            + g4_vs["s31_mlp3_cbcent"].astype(np.float32)
            + g4_vs["s31_mlp3_pool"].astype(np.float32)
        )
        / 3.0
    )
    ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    ts0 = ts_s["s31_conv_tf_d192_s0_pool_plda_bal"].astype(np.float32)
    ts1 = ts_s["s31_ecapa_tf_d192_s1_pool_plda_bal"].astype(np.float32)
    ts2 = ts_s["s31_conv_tf_inv_d192_s2_pool_plda_bal"].astype(np.float32)
    g2a_vs = np.load(os.path.join(PATHS["g2a_art"], "g2a_s1_val_scores.npz"))
    g2a_cols = [g2a_vs[f"s31_{f}_bal_blend"].astype(np.float32) for f in ("full5", "mp3", "inv3", "lda3")]
    seq3_vs = np.load(os.path.join(PATHS["seq3_art"], "seqnet3_val_scores.npz"))
    seq3_bp = zrow(seq3_vs["s31_bal_l2"].astype(np.float32) + seq3_vs["s31_pool_plda_bal"].astype(np.float32))

    # Fit compact frozen combiners strictly on s31 (z-scored inputs -> CL + hubness)
    out = {}
    specs = {
        "full520_v11_s1": np.stack([zrow(S31_v8d_hub), g4_31, ts0, ts1, ts2] + g2a_cols, axis=-1),
        "full520_v11_s1_plus_seq3": np.stack([zrow(S31_v8d_hub), g4_31, ts0, ts1, ts2] + g2a_cols + [seq3_bp], axis=-1),
        "full600_v11_s1_nog4": np.stack([zrow(S31_v8d_hub), ts0, ts1, ts2] + g2a_cols, axis=-1),
        "full600_v11_s1_nog4_plus_seq3": np.stack([zrow(S31_v8d_hub), ts0, ts1, ts2] + g2a_cols + [seq3_bp], axis=-1),
    }
    for name, Xtr in specs.items():
        w = fit_cl_torch(Xtr, s31.ans, lam=0.01, max_iter=50)
        Sr = np.einsum("ijk,k->ij", Xtr, w).astype(np.float32)
        sc = float(Sr.std(1).mean())
        al, kf = sweep_hub_fast(Sr, len(s31.pools), np.arange(s31.N), s31.ans, sc)
        Sh = apply_hub_fast(Sr, len(s31.pools), al, kf, sc)
        out[name] = dict(w=w.tolist(), scale=sc, hub=[float(al), float(kf)], s31_rr=round(float(rr(Sh, s31.ans).mean()), 6))
        say(f"  [L2 s31-fit] {name:30s}: s31_rr={out[name]['s31_rr']:.5f} hub={[float(al), float(kf)]} w={[round(x,3) for x in w.tolist()]}")
    return out


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    os.makedirs(PATHS["v11_art"], exist_ok=True)

    ev = ValClean600Evaluator(load_layer2=False, load_test=False, say=say)
    assets = ev.assets
    g2r = np.full(assets.n_all, -1, dtype=np.int32)
    g2r[assets.vg] = np.arange(len(assets.vg), dtype=np.int32)
    val_scol = assets.g_scol.astype(np.int8)

    g2a_ve = np.load(os.path.join(PATHS["g2a_art"], "g2a_s1_val_embs.npz"))
    ts_e = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_embs_f32.npz"))
    seq3_ve = np.load(os.path.join(PATHS["seq3_art"], "seqnet3_val_embs.npz"))

    # Quick parity check of score_g2a_4fam_bal_blend_pools on s31 pool 0 vs g2a_s1_val_scores.npz
    say("=== [L2 PARITY CHECK] Verifying G2-A 4fam bal_blend fast scorer on s31 pool 0 ===")
    s31_p0 = [ev.splits["s31"].pools[0]]
    g2a_p0 = score_g2a_4fam_bal_blend_pools(g2a_ve, g2r, val_scol, s31_p0)
    g2a_vs = np.load(os.path.join(PATHS["g2a_art"], "g2a_s1_val_scores.npz"))
    nq0 = len(s31_p0[0]["q"])
    for fam in ("full5", "mp3", "inv3", "lda3"):
        md = float(np.max(np.abs(g2a_p0[f"{fam}_bal_blend"] - g2a_vs[f"s31_{fam}_bal_blend"][:nq0])))
        assert md < 1e-4, f"G2-A L2 parity failed on {fam}: {md}"
        say(f"  G2-A {fam:5s}_bal_blend parity max_abs_diff = {md:.2e} [PASS]")

    # Fit strict s31-only combiners
    say("\n=== [L2 COMBINERS] Fitting strict s31-only combiners ===")
    comb = fit_l2_v11_combiners_strict_s31(ev, say)

    # Stage-3 candidates to evaluate FROZEN on Layer 2
    s3_list = [
        ("0_no_postproc", dict(method="none")),
        ("dualsm_tc040_bc020_def", dict(method="dual_softmax", temp_c=0.40, beta_c=0.20)),
        ("dualsm_tc035_bc020", dict(method="dual_softmax", temp_c=0.35, beta_c=0.20)),
        ("dualsm_tc035_bc025_s31sel", dict(method="dual_softmax", temp_c=0.35, beta_c=0.25)),
        ("dualsm_tc040_bc025", dict(method="dual_softmax", temp_c=0.40, beta_c=0.25)),
        ("1_em_v10_g45_i2_legacy", dict(method="em", tau=0.20, conf_thr=0.75, weight=1.0, gamma=4.5, n_iters=2)),
    ]

    E_ts_list = [
        ts_e["E_val_conv_tf_d192_s0"].astype(np.float32),
        ts_e["E_val_ecapa_tf_d192_s1"].astype(np.float32),
        ts_e["E_val_conv_tf_inv_d192_s2"].astype(np.float32),
    ]

    l2_results = {}
    for kind, base_key, gkey in [
        ("full520_g4", "S_v10_hub", "v10"),
        ("full600", "S_v8ts_hub", "v8"),
    ]:
        say(f"\n=== [LAYER 2 FROZEN EVAL: {kind} / sing83 (16 pools)] ===")
        ev.l2[kind] = build_or_load_layer2(assets, kind=kind, with_scores=True, slices_filter=("sing83",))
        pools = ev.l2[kind]["slices"]["sing83"]
        sc_d = ev.l2[kind]["scores"]["sing83"]
        R = len(pools)

        t_sc = time.time()
        g2a_d = score_g2a_4fam_bal_blend_pools(g2a_ve, g2r, val_scol, pools)
        ts_h = [_fast_pool_plda_bal(Em, val_scol, pools, g2r) for Em in E_ts_list]
        seq3_s = score_seqnet3_ens_mix_pools(seq3_ve, g2r, val_scol, pools)
        say(f"  Scored G2-A(14 embs) + TacSeq_H(3) + SeqNet3(3) on {kind}/sing83 in {time.time()-t_sc:.1f}s")

        S_v8h = sc_d["S_v8_hub"].astype(np.float32)
        S_base_ref = sc_d[base_key].astype(np.float32)
        g2a_list = [g2a_d[f"{f}_bal_blend"] for f in ("full5", "mp3", "inv3", "lda3")]

        if kind == "full520_g4":
            S_g4 = sc_d["S_g4"].astype(np.float32)
            X_v11 = np.stack([zrow(S_v8h), S_g4] + ts_h + g2a_list, axis=-1)
            X_v11_s3 = np.stack([zrow(S_v8h), S_g4] + ts_h + g2a_list + [seq3_s], axis=-1)
            p_v11 = comb["full520_v11_s1"]
            p_v11_s3 = comb["full520_v11_s1_plus_seq3"]
        else:
            X_v11 = np.stack([zrow(S_v8h)] + ts_h + g2a_list, axis=-1)
            X_v11_s3 = np.stack([zrow(S_v8h)] + ts_h + g2a_list + [seq3_s], axis=-1)
            p_v11 = comb["full600_v11_s1_nog4"]
            p_v11_s3 = comb["full600_v11_s1_nog4_plus_seq3"]

        S_v11 = apply_hub_fast(
            np.einsum("ijk,k->ij", X_v11, np.array(p_v11["w"], np.float32)).astype(np.float32),
            R, p_v11["hub"][0], p_v11["hub"][1], p_v11["scale"],
        )
        S_v11_s3 = apply_hub_fast(
            np.einsum("ijk,k->ij", X_v11_s3, np.array(p_v11_s3["w"], np.float32)).astype(np.float32),
            R, p_v11_s3["hub"][0], p_v11_s3["hub"][1], p_v11_s3["scale"],
        )

        # Reference evaluations
        r_v6 = ev.eval_layer2_slice(kind, "sing83", score_key="S_v6", stage3_cfg=dict(method="none"), graph_key=gkey)
        r_v8 = ev.eval_layer2_slice(kind, "sing83", score_key="S_v8_hub", stage3_cfg=dict(method="none"), graph_key=gkey)
        r_base_noem = ev.eval_layer2_slice(kind, "sing83", S_base=S_base_ref, stage3_cfg=dict(method="none"), graph_key=gkey)
        r_base_ds = ev.eval_layer2_slice(kind, "sing83", S_base=S_base_ref, stage3_cfg=dict(method="dual_softmax", temp_c=0.40, beta_c=0.20), graph_key=gkey)
        r_base_em = ev.eval_layer2_slice(kind, "sing83", S_base=S_base_ref, stage3_cfg=dict(method="em", tau=0.20, conf_thr=0.75, weight=1.0, gamma=4.5, n_iters=2), graph_key=gkey)

        r_v11_no = ev.eval_layer2_slice(kind, "sing83", S_base=S_v11, stage3_cfg=dict(method="none"), graph_key=gkey)
        r_v11s3_no = ev.eval_layer2_slice(kind, "sing83", S_base=S_v11_s3, stage3_cfg=dict(method="none"), graph_key=gkey)

        ps_v11_vs_base = paired_stats_honest(r_v11_no["rr_vec"], r_base_noem["rr_vec"], r_v11_no["ans_player"], r_v11_no["pool_ids"])
        ps_seq3_vs_v11 = paired_stats_honest(r_v11s3_no["rr_vec"], r_v11_no["rr_vec"], r_v11_no["ans_player"], r_v11_no["pool_ids"])

        say(f"  Stage-1 Progression ({kind}/sing83, 16 pools = {r_v11_no['n_eval']} q):")
        say(f"    S_v6          = {r_v6['rr']:.5f} (top1={r_v6['top1']:.4f})")
        say(f"    S_v8_hub      = {r_v8['rr']:.5f} (top1={r_v8['top1']:.4f})")
        say(f"    {base_key:13s} = {r_base_noem['rr']:.5f} (top1={r_base_noem['top1']:.4f}) | +DS_def={r_base_ds['rr']:.5f} | +EM_v10={r_base_em['rr']:.5f}")
        say(f"    v11_s1 (NoPP) = {r_v11_no['rr']:.5f} (top1={r_v11_no['top1']:.4f}) | vs {base_key}: {ps_v11_vs_base['d']:+.5f}±{ps_v11_vs_base['cse']:.5f} (cz={ps_v11_vs_base['cz']:+.2f}, pse={ps_v11_vs_base['pool_se']:.5f})")
        say(f"    v11_s1+Seq3   = {r_v11s3_no['rr']:.5f} (top1={r_v11s3_no['top1']:.4f}) | vs v11_s1: {ps_seq3_vs_v11['d']:+.5f}±{ps_seq3_vs_v11['cse']:.5f} (cz={ps_seq3_vs_v11['cz']:+.2f})")

        s3_rows = {}
        say(f"  Stage-3 Frozen Check on {kind}/sing83 (v11_s1 Stage-1):")
        for s3n, s3c in s3_list:
            r = ev.eval_layer2_slice(kind, "sing83", S_base=S_v11, stage3_cfg=s3c, graph_key=gkey)
            vs_nopp = paired_stats_honest(r["rr_vec"], r_v11_no["rr_vec"], r["ans_player"], r["pool_ids"])
            vs_base_ds = paired_stats_honest(r["rr_vec"], r_base_ds["rr_vec"], r["ans_player"], r["pool_ids"])
            vs_base_em = paired_stats_honest(r["rr_vec"], r_base_em["rr_vec"], r["ans_player"], r["pool_ids"])
            s3_rows[s3n] = dict(
                cfg=s3c,
                rr=round(r["rr"], 6),
                top1=round(r["top1"], 6),
                vs_v11_nopp=vs_nopp,
                vs_v10clean_ds=vs_base_ds,
                vs_v10_em=vs_base_em,
            )
            say(
                f"    {s3n:26s} | RR={r['rr']:.5f} (top1={r['top1']:.4f}) | "
                f"vs NoPP={vs_nopp['d']:+.5f}±{vs_nopp['cse']:.5f} (cz={vs_nopp['cz']:+.2f}) | "
                f"vs v10_ds={vs_base_ds['d']:+.5f}±{vs_base_ds['cse']:.5f} (cz={vs_base_ds['cz']:+.2f})"
            )

        l2_results[kind] = dict(
            base_key=base_key,
            n_pools=R,
            n_eval=r_v11_no["n_eval"],
            s1_progression=dict(
                v6=round(r_v6["rr"], 6),
                v8_hub=round(r_v8["rr"], 6),
                base_noem=round(r_base_noem["rr"], 6),
                base_ds_def=round(r_base_ds["rr"], 6),
                base_em_v10=round(r_base_em["rr"], 6),
                v11_s1_noem=round(r_v11_no["rr"], 6),
                v11_s1_plus_seq3_noem=round(r_v11s3_no["rr"], 6),
            ),
            paired_v11_vs_base_noem=ps_v11_vs_base,
            paired_seq3_vs_v11_noem=ps_seq3_vs_v11,
            stage3=s3_rows,
        )

    out_p = os.path.join(PATHS["v11_art"], "step3a_layer2_frozen_results.json")
    with open(out_p, "w") as f:
        json.dump(dict(s31_combiners=comb, layer2=l2_results), f, indent=2)
    update_state("step3a_layer2_frozen_done", "in_progress")
    say(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
