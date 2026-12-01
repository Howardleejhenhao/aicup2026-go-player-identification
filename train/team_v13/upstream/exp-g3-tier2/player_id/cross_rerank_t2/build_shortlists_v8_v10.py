#!/usr/bin/env python3
"""Build strictly zero-leakage v8_hub and v10_hub (v8 + G4 base35) score matrices & shortlists
for s31 (5-fold player-disjoint OOF), frozen s32, and pub2/priv2 test pools.

Pure lightweight CPU (torch.set_num_threads(2), zero Mac MPS).
Selects v10_hub feature bundle & EM graph EXCLUSIVELY by s31 5-fold player-disjoint OOF.
Verifies exact test v8_stylo parity (max|diff| < 1e-4) against saved pub2/priv2_v8_stylo_score.npy.
"""
import os
import sys
import json
import time
import pickle
import numpy as np
import torch

torch.set_num_threads(2)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
V9_WT = os.path.join(REPO_ROOT, ".worktrees", "fuse-v9-stylo-g3")

for p in (
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(V9_WT, "player_id", "stylometry"),
    os.path.join(V9_WT, "player_id", "fusion_v9"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from player_id.rerank.harness import SEQ_MODELS, ValAssets, load_or_build_split, zrow, l2norm, rr, paired_summary
from player_id.rerank.exp1_calib_qmf import fit_cl_torch, sweep_hub_fast, apply_hub_fast
from player_id.rerank.exp4_id1_and_stack import apply_loo_soft_em_safe
from fuse_v8_stylo import (
    load_all_stylo_scores,
    build_stylo_composites,
    precompute_pool_graphs_with_stylo,
    apply_loo_soft_em_single_pool_ext,
)
from step4_eval_all_modes import add_top20_delta
import hsl_fuse
import hsl_infer
import hsl_submit_v7 as V7S


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    v7_cache = os.path.join(REPO_ROOT, ".worktrees/v7-submit/.cache_data/test")
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    v8_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-stylometry-full")
    v9_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-v9-fusion")
    v9_cache = os.path.join(REPO_ROOT, "work/.cache/exp-v9-fusion")
    g4_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g4-deploy")
    out_dir = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g3-tier2")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load validation assets & splits
    assets = ValAssets(rerank_cache)
    s31 = load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(rerank_cache, "cache31.npz"))
    s32 = load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(rerank_cache, "cache32.npz"))
    splits = {"s31": s31, "s32": s32}

    t2 = np.load(os.path.join(rerank_cache, "track2_feats.npz"))
    S_raw = load_all_stylo_scores(stylo_work)
    for sn in ("s31", "s32", "pub2", "priv2"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))

    embs_z = np.load(os.path.join(stylo_work, "stylo_embs_full.npz"))
    g4_vs = np.load(os.path.join(g4_art, "g4_val_scores.npz"))
    g4_ve = np.load(os.path.join(g4_art, "g4_val_embs.npz"))
    g4_ts = np.load(os.path.join(g4_art, "g4_test_scores.npz"))
    s1 = np.load(os.path.join(v9_cache, "val_stage1_cache.npz"))
    g3B = np.load(os.path.join(v9_art, "g3_modeB_val_logits.npz"))

    wp = json.load(open(os.path.join(v8_art, "v8_stylo_results.json")))["winner_params"]
    w_v8 = np.array(wp["w31"], np.float32)
    sc_v8 = float(wp["scale31"])
    hb_v8 = tuple(wp["hub31"])
    skeys_v8 = list(wp["stylo_keys"])

    # Align G4 val embeddings (30,163) to assets.val_games (41,347) for v10 EM graph
    vg = embs_z["val_games"].astype(np.int64)
    g4_map = np.full(int(max(vg.max(), g4_ve["games"].max())) + 1, -1, np.int32)
    g4_map[g4_ve["games"]] = np.arange(len(g4_ve["games"]), dtype=np.int32)
    idx_in_g4 = g4_map[vg]
    E_g4_val = np.zeros((len(vg), 768), np.float32)
    ok = idx_in_g4 >= 0
    E_g4_val[ok] = np.concatenate(
        [
            g4_ve["emb_s0"][idx_in_g4[ok]].astype(np.float32),
            g4_ve["emb_s1"][idx_in_g4[ok]].astype(np.float32),
            g4_ve["emb_s2"][idx_in_g4[ok]].astype(np.float32),
        ],
        axis=1,
    )
    E_g4_val = l2norm(E_g4_val)

    graphs_v8 = {
        k: precompute_pool_graphs_with_stylo(
            assets, sp, [embs_z["E_full_val"].astype(np.float32), embs_z["E_inv_val"].astype(np.float32)], 1.0
        )
        for k, sp in splits.items()
    }
    graphs_v10 = {
        k: precompute_pool_graphs_with_stylo(
            assets, sp, [embs_z["E_full_val"].astype(np.float32), embs_z["E_inv_val"].astype(np.float32), E_g4_val], 1.0
        )
        for k, sp in splits.items()
    }

    def get_18f(k):
        sp = splits[k]
        return np.stack(
            [
                sp.F["D"], sp.F["A"],
                t2[f"{k}_A_bal_l2"].astype(np.float32), t2[f"{k}_A_both"].astype(np.float32), t2[f"{k}_A_pplda_bal"].astype(np.float32),
                zrow(sp.F["plda_f2"]),
                t2[f"{k}_M_cent"].astype(np.float32), t2[f"{k}_M_pplda_bal"].astype(np.float32),
                t2[f"{k}_seq_bal_l2"].astype(np.float32), t2[f"{k}_seq_both"].astype(np.float32), t2[f"{k}_seq_pplda_bal"].astype(np.float32),
                sp.seq5,
            ]
            + [S_raw[k][sk].astype(np.float32) for sk in skeys_v8],
            -1,
        ).astype(np.float32)

    X31_18, X32_18 = get_18f("s31"), get_18f("s32")
    EM_CFG = (0.25, 0.65, 2.5)

    def eval_config(name, g4_keys, graphs):
        if g4_keys:
            X31 = np.concatenate([X31_18] + [g4_vs[f"s31_{gk}"][..., None].astype(np.float32) for gk in g4_keys], -1)
            X32 = np.concatenate([X32_18] + [g4_vs[f"s32_{gk}"][..., None].astype(np.float32) for gk in g4_keys], -1)
        else:
            X31, X32 = X31_18, X32_18

        # Strict 5-fold player-disjoint OOF on s31
        S31_hub_oof = np.zeros((s31.N, s31.n_cand), np.float32)
        S31_em_oof = np.zeros((s31.N, s31.n_cand), np.float32)
        for f in range(5):
            tr = np.flatnonzero(s31.fold != f)
            te = np.flatnonzero(s31.fold == f)
            wf = fit_cl_torch(X31[tr], s31.ans[tr], lam=1e-2, max_iter=50)
            S_all_raw = np.einsum("ijk,k->ij", X31, wf).astype(np.float32)
            scf = float(S_all_raw[tr].std(1).mean())
            alf, kff = sweep_hub_fast(S_all_raw, len(s31.pools), tr, s31.ans[tr], scf)
            S_all_hub = apply_hub_fast(S_all_raw, len(s31.pools), alf, kff, scf)
            S_all_em = apply_loo_soft_em_safe(S_all_hub, graphs["s31"], tau=EM_CFG[0], conf_thr=EM_CFG[1], weight=1.0, gamma=EM_CFG[2])
            S31_hub_oof[te] = S_all_hub[te]
            S31_em_oof[te] = S_all_em[te]

        # Single fit on all s31 -> strictly frozen s32
        w_all = fit_cl_torch(X31, s31.ans, lam=1e-2, max_iter=50)
        S31_raw = np.einsum("ijk,k->ij", X31, w_all).astype(np.float32)
        S32_raw = np.einsum("ijk,k->ij", X32, w_all).astype(np.float32)
        sc_all = float(S31_raw.std(1).mean())
        al_all, kf_all = sweep_hub_fast(S31_raw, len(s31.pools), np.arange(s31.N), s31.ans, sc_all)
        S32_hub = apply_hub_fast(S32_raw, len(s32.pools), al_all, kf_all, sc_all)
        S32_em = apply_loo_soft_em_safe(S32_hub, graphs["s32"], tau=EM_CFG[0], conf_thr=EM_CFG[1], weight=1.0, gamma=EM_CFG[2])

        # Also check + G3 Tier-1 (v8_hub Top-20) on frozen s32
        S32_t1 = apply_loo_soft_em_safe(
            add_top20_delta(S32_hub, g3B["s32_v8hub_top20"], g3B["s32_v8hub_logits"], g3B["s32_v8hub_Sv6_20"], "resid_z", 0.16, 1.05),
            graphs["s32"], tau=EM_CFG[0], conf_thr=EM_CFG[1], weight=1.0, gamma=EM_CFG[2],
        )

        r31_hub = float(rr(S31_hub_oof, s31.ans).mean())
        r31_em = float(rr(S31_em_oof, s31.ans).mean())
        r32_hub = float(rr(S32_hub, s32.ans).mean())
        r32_em = float(rr(S32_em, s32.ans).mean())
        r32_t1 = float(rr(S32_t1, s32.ans).mean())

        t20_31 = (np.argpartition(-S31_hub_oof, 20, axis=1)[:, :20] == s31.ans[:, None]).any(1).mean()
        t30_31 = (np.argpartition(-S31_hub_oof, 30, axis=1)[:, :30] == s31.ans[:, None]).any(1).mean()
        t20_32 = (np.argpartition(-S32_hub, 20, axis=1)[:, :20] == s32.ans[:, None]).any(1).mean()
        t30_32 = (np.argpartition(-S32_hub, 30, axis=1)[:, :30] == s32.ans[:, None]).any(1).mean()

        say(
            f"{name:28s} | hub=({al_all},{kf_all}) | s31_OOF: hub={r31_hub:.4f} em={r31_em:.4f} (R@30={t30_31:.4f}) "
            f"| s32_FRZ: hub={r32_hub:.4f} em={r32_em:.4f} (R@20={t20_32:.4f}, R@30={t30_32:.4f}) | +T1={r32_t1:.4f}"
        )
        return dict(
            name=name,
            g4_keys=list(g4_keys),
            em_graph="v10" if graphs is graphs_v10 else "v8",
            w=w_all.tolist(),
            scale=sc_all,
            hub=[float(al_all), float(kf_all)],
            s31_hub_oof=r31_hub,
            s31_em_oof=r31_em,
            s31_r20=float(t20_31),
            s31_r30=float(t30_31),
            s32_hub_frz=r32_hub,
            s32_em_frz=r32_em,
            s32_r20=float(t20_32),
            s32_r30=float(t30_32),
            s32_plus_t1_frz=r32_t1,
            S31_hub_oof_arr=S31_hub_oof,
            S32_hub_arr=S32_hub,
        )

    candidates = [
        eval_config("v8_18f (ref)", [], graphs_v8),
        eval_config("v8 + G4_mix_cb (v8_EM)", ["mix_cb"], graphs_v8),
        eval_config("v8 + G4_mix_all5 (v8_EM)", ["mix_all5"], graphs_v8),
        eval_config("v8 + G4_mix_cb (v10_EM)", ["mix_cb"], graphs_v10),
        eval_config("v8 + G4_mix_all5 (v10_EM)", ["mix_all5"], graphs_v10),
        eval_config("v8 + G4_3f (v8_EM)", ["plda", "mlp3_pool", "mlp3_cbcent"], graphs_v8),
        eval_config("v8 + G4_3f (v10_EM)", ["plda", "mlp3_pool", "mlp3_cbcent"], graphs_v10),
    ]

    # Select v10_hub strictly by s31 5-fold OOF EM (excluding v8 ref)!
    winner = max(candidates[1:], key=lambda d: d["s31_em_oof"])
    say(f"STRICT s31 5f-OOF WINNER for v10_hub: {winner['name']} (s31_em_oof={winner['s31_em_oof']:.4f}, s32_em_frz={winner['s32_em_frz']:.4f})")

    # 2. Reconstruct EXACT pub2 & priv2 v8_hub and v10_hub (with bit-exact parity check!)
    T = pickle.load(open(os.path.join(v7_cache, "test.pkl"), "rb"))
    n_test = len(T["hd"])
    scol_t = T["scol"].astype(np.int8)
    id2_games = embs_z["id2_games"].astype(np.int64)

    E_seq_test = []
    for m in SEQ_MODELS:
        z = np.load(os.path.join(v7_cache, "seq_emb", f"{m}_test_fp32.npz"))
        E_seq_test.append(hsl_fuse.l2_table(n_test, z["games"].astype(np.int64), z["emb"]))
    ta = np.load(os.path.join(v7_cache, "test_out.npz"))
    E_A_test = l2norm(ta["emb"].astype(np.float32))

    meta_tr = np.load(os.path.join(rerank_cache, "meta.npz"))
    val_pkl = pickle.load(open(os.path.join(rerank_cache, "val.pkl"), "rb"))
    pl_tr = meta_tr["player"]
    n_all = len(pl_tr)
    isv = np.zeros(int(pl_tr.max()) + 1, dtype=bool)
    isv[val_pkl["val_players"]] = True
    gf = np.load(os.path.join(v7_cache, "gf2_target.npz"))
    m_tr = gf["gidx"] < n_all
    gids, Fm = gf["gidx"][m_tr], gf["F"][m_tr]
    trm = ~isv[pl_tr[gids]]
    plda = hsl_fuse.PLDA(Fm[trm], pl_tr[gids][trm])

    tgf = np.load(os.path.join(v7_cache, "test_gf2.npz"))
    t_ids, Ft = tgf["gidx"].astype(np.int64), tgf["F"].astype(np.float32)
    ZG_test = np.zeros((n_test, Fm.shape[1]), np.float32)
    ZG_test[t_ids] = plda.transform(Ft)
    E_mlp_test = hsl_fuse.l2_table(
        n_test, t_ids, hsl_infer.mlp_embed(os.path.join(stylo_work, "test_assets", "mlp_f2_v2.pt"), Ft)
    )
    E_st_full_tbl = hsl_fuse.l2_table(n_test, id2_games, embs_z["E_full_test"].astype(np.float32))
    E_st_inv_tbl = hsl_fuse.l2_table(n_test, id2_games, embs_z["E_inv_test"].astype(np.float32))

    sub_scores_dir = os.path.join(rerank_cache, "sub")
    w_v10 = np.array(winner["w"], np.float32)
    sc_v10 = float(winner["scale"])
    hb_v10 = tuple(winner["hub"])
    g4_keys_win = winner["g4_keys"]

    test_out = {}
    for p in T["pools"]:
        if p["kind"] != "id2":
            continue
        pname = p["name"]
        q_list = [np.asarray(g, dtype=np.int64) for _, g in p["q"]]
        d3 = np.load(os.path.join(sub_scores_dir, f"sub_d3_alarge_{pname}_score.npy")).astype(np.float32)
        Dd = zrow(np.load(os.path.join(sub_scores_dir, f"sub_d1_{pname}_score.npy")).astype(np.float32))
        Aa = (d3 - Dd).astype(np.float32)
        cidx = np.stack(p["cand"]).astype(np.int64)
        plda_raw = plda.scores(ZG_test, p["cand"], q_list, 10)
        _, v7_inter = V7S.score_id2_pool_v7(
            D_z=Dd, A_z=Aa, plda_z=plda_raw,
            E_seq_list=E_seq_test, E_A=E_A_test, E_mlp=E_mlp_test,
            scol=scol_t, cidx=cidx, q_list=q_list, return_intermediates=True,
        )
        Xs_v8 = np.stack([S_raw[pname][sk] for sk in skeys_v8], -1).astype(np.float32)
        X_v8 = np.concatenate([v7_inter["X"], Xs_v8], -1).astype(np.float32)
        S_v8_hub = V7S.apply_hub_single_pool((X_v8 @ w_v8).astype(np.float32), alpha=hb_v8[0], kfrac=hb_v8[1], scale=sc_v8)
        S_v8_em = apply_loo_soft_em_single_pool_ext(
            S_v8_hub,
            list(E_seq_test) + [E_A_test, E_mlp_test, E_st_full_tbl, E_st_inv_tbl],
            [1.0] * 8, cidx, q_list, tau=EM_CFG[0], conf_thr=EM_CFG[1], weight=1.0, gamma=EM_CFG[2],
        )
        S_v8_ref = np.load(os.path.join(v8_art, f"{pname}_v8_stylo_score.npy")).astype(np.float32)
        maxd = float(np.max(np.abs(S_v8_em - S_v8_ref)))
        assert maxd < 1e-4, f"v8_stylo parity mismatch on {pname}: {maxd}"

        Xg4 = np.stack([g4_ts[f"{pname}_{gk}"].astype(np.float32) for gk in g4_keys_win], -1)
        X_v10 = np.concatenate([X_v8, Xg4], -1).astype(np.float32)
        S_v10_hub = V7S.apply_hub_single_pool((X_v10 @ w_v10).astype(np.float32), alpha=hb_v10[0], kfrac=hb_v10[1], scale=sc_v10)
        assert np.isfinite(S_v10_hub).all()
        top1_agree = float((S_v8_hub.argmax(1) == S_v10_hub.argmax(1)).mean())
        say(f"  [test:{pname:5s}] v8 parity max|diff|={maxd:.2e} PASS | v10_hub shape={S_v10_hub.shape} | top1_agree(v8,v10)={top1_agree:.4f}")
        test_out[f"{pname}_v8_hub"] = S_v8_hub.astype(np.float32)
        test_out[f"{pname}_v10_hub"] = S_v10_hub.astype(np.float32)

    out_npz = os.path.join(out_dir, "shortlists_v8_v10.npz")
    np.savez(
        out_npz,
        s31_v8_hub=s1["s31_S_v8hub"].astype(np.float32),
        s32_v8_hub=s1["s32_S_v8hub"].astype(np.float32),
        s31_v10_hub=winner["S31_hub_oof_arr"].astype(np.float32),
        s32_v10_hub=winner["S32_hub_arr"].astype(np.float32),
        **test_out,
    )
    say(f"Saved {out_npz} ({os.path.getsize(out_npz)/1e6:.1f} MB)")

    summary = {
        "v10_winner": {k: v for k, v in winner.items() if not k.endswith("_arr")},
        "all_candidates": [{k: v for k, v in c.items() if not k.endswith("_arr")} for c in candidates],
    }
    out_json = os.path.join(out_dir, "baselines_summary.json")
    json.dump(summary, open(out_json, "w"), indent=2)
    say(f"Saved {out_json}")


if __name__ == "__main__":
    main()
