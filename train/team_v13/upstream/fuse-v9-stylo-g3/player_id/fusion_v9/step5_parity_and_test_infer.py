#!/usr/bin/env python3
"""Step 5:
  --stage parity : End-to-end single-pool s32 deployment parity (max|diff|<1e-5) & determinism (==0.0).
  --stage test   : Exact Mac MPS test inference on pub2 (400x600) & priv2 (400x600) ->
                   pub2_v9_score.npy, priv2_v9_score.npy, test_g3_logits_v6_and_v8hub.npz,
                   and 100% verified 1,600-row submission_player_d3_hsl_v9_stylo_g3.csv (NO UPLOAD!).

Winning config selected strictly by s31 5-fold player-disjoint OOF:
  Mode C(B1): (v8_hub + 0.16 * (z20(L_G3(v8_hub_top20)) - 1.05 * z20(Sv6_20)))
              -> Safe LOO-Soft-EM (v8 graph, tau=0.25, conf_thr=0.65, gamma=2.5)
"""
import os
import sys
import json
import time
import pickle
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
G3_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-g3-cross-rerank")
os.environ.setdefault("PLAYER_ID_SRC", os.path.join(REPO_ROOT, "player_id"))

for p in (
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(WORKTREE, "player_id", "stylometry"),
    os.path.join(G3_WT, "player_id", "cross_rerank"),
    THIS_DIR,
):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import sgf_color
import feat_d
import hsl_fuse
import hsl_infer
import hsl_submit_v7 as V7S

from player_id.rerank.harness import SEQ_MODELS, ValAssets, load_or_build_split, zrow, l2norm, rr
from player_id.rerank.exp4_id1_and_stack import apply_loo_soft_em_safe
from fuse_v8_stylo import (
    load_all_stylo_scores,
    build_stylo_composites,
    precompute_pool_graphs_with_stylo,
    apply_loo_soft_em_single_pool_ext,
)
from g3_mac_infer import (
    MODELS_V5,
    make_color_demeaned,
    build_tfidf_views,
    plda_whitened_table,
    load_g3_models,
    build_semantic_game_table,
    prepare_pool_context,
    extract_episodes_from_context,
    run_g3_ensemble,
)

WIN_ALPHA = 0.16
WIN_BETA = 1.05
WIN_EM_CFG = (0.25, 0.65, 2.5)


def z20(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)


def score_single_pool_v9(
    X_v7_p,
    S_st_p,
    w_v8,
    sc_v8,
    hb_v8,
    skeys_v8,
    top20_B,
    L_B,
    Sv6_B,
    E_seq_list,
    E_A,
    E_mlp,
    E_st_list,
    cidx,
    q_list,
    alpha=WIN_ALPHA,
    beta=WIN_BETA,
    em_cfg=WIN_EM_CFG,
):
    """Exact single-pool v9 deployment scorer (v8_hub -> G3 residual on v8_hub Top-20 -> Safe LOO-Soft-EM)."""
    Xs = np.stack([S_st_p[k] for k in skeys_v8], -1).astype(np.float32)
    X = np.concatenate([X_v7_p, Xs], -1).astype(np.float32)
    S_lin = (X @ w_v8).astype(np.float32)
    S_hub = V7S.apply_hub_single_pool(S_lin, alpha=hb_v8[0], kfrac=hb_v8[1], scale=sc_v8)

    # Inject zero-mean orthogonal G3 residual inside v8_hub Top-20
    S_pre_em = S_hub.copy()
    rows = np.arange(S_pre_em.shape[0])[:, None]
    delta = z20(L_B) - float(beta) * z20(Sv6_B)
    S_pre_em[rows, top20_B] = S_pre_em[rows, top20_B] + float(alpha) * delta

    tau, thr, gm = em_cfg
    E_list = list(E_seq_list) + [E_A, E_mlp] + list(E_st_list)
    wts = [1.0] * len(E_list)
    S_out = apply_loo_soft_em_single_pool_ext(
        S_pre_em, E_list, wts, cidx, q_list, tau=tau, conf_thr=thr, weight=1.0, gamma=gm
    )
    return S_out.astype(np.float32), S_hub.astype(np.float32)


def run_s32_parity(args, say):
    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    v8_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-stylometry-full")
    out_dir = os.path.join(REPO_ROOT, ".bot/artifacts/exp-v9-fusion")
    cache_dir = os.path.join(REPO_ROOT, "work/.cache/exp-v9-fusion")

    assets = ValAssets(rerank_cache)
    s32 = load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(rerank_cache, "cache32.npz"))
    t2 = np.load(os.path.join(rerank_cache, "track2_feats.npz"))
    S_raw = load_all_stylo_scores(stylo_work)
    S_raw["s32"].update(build_stylo_composites(S_raw["s32"]))
    embs_z = np.load(os.path.join(stylo_work, "stylo_embs_full.npz"))
    E_st_full_val = embs_z["E_full_val"].astype(np.float32)
    E_st_inv_val = embs_z["E_inv_val"].astype(np.float32)
    graphs_v8_s32 = precompute_pool_graphs_with_stylo(assets, s32, [E_st_full_val, E_st_inv_val], stylo_weight=1.0)

    wp = json.load(open(os.path.join(v8_art, "v8_stylo_results.json")))["winner_params"]
    w_v8 = np.array(wp["w31"], np.float32)
    sc_v8 = float(wp["scale31"])
    hb_v8 = tuple(wp["hub31"])
    skeys_v8 = list(wp["stylo_keys"])

    X_v7_s32 = np.stack([
        s32.F["D"], s32.F["A"],
        t2["s32_A_bal_l2"].astype(np.float32), t2["s32_A_both"].astype(np.float32), t2["s32_A_pplda_bal"].astype(np.float32),
        zrow(s32.F["plda_f2"]),
        t2["s32_M_cent"].astype(np.float32), t2["s32_M_pplda_bal"].astype(np.float32),
        t2["s32_seq_bal_l2"].astype(np.float32), t2["s32_seq_both"].astype(np.float32), t2["s32_seq_pplda_bal"].astype(np.float32),
        s32.seq5,
    ], -1).astype(np.float32)

    s1 = np.load(os.path.join(cache_dir, "val_stage1_cache.npz"))
    g3B = np.load(os.path.join(out_dir, "g3_modeB_val_logits.npz"))
    top20_B = g3B["s32_v8hub_top20"]
    L_B = g3B["s32_v8hub_logits"]
    Sv6_B = g3B["s32_v8hub_Sv6_20"]

    # Batch reference
    S_ref_pre = s1["s32_S_v8hub"].copy()
    rows = np.arange(s32.N)[:, None]
    S_ref_pre[rows, top20_B] += WIN_ALPHA * (z20(L_B) - WIN_BETA * z20(Sv6_B))
    S32_ref = apply_loo_soft_em_safe(S_ref_pre, graphs_v8_s32, tau=WIN_EM_CFG[0], conf_thr=WIN_EM_CFG[1], weight=1.0, gamma=WIN_EM_CFG[2])

    # Single-pool deployment scoring (run twice for exact determinism check!)
    E_seq_val_list = [assets.E_seq[m] for m in SEQ_MODELS]
    run1_parts, run2_parts = [], []
    nq = s32.N // 8
    for pi, p in enumerate(s32.pools):
        sl = slice(pi * nq, (pi + 1) * nq)
        cidx = assets.loc(np.stack(p["cand"]))
        q_list = [assets.loc(g) for g in p["q"]]
        S_st_p = {k: S_raw["s32"][k][sl] for k in skeys_v8}
        sp1, _ = score_single_pool_v9(
            X_v7_s32[sl], S_st_p, w_v8, sc_v8, hb_v8, skeys_v8,
            top20_B[sl], L_B[sl], Sv6_B[sl],
            E_seq_val_list, assets.E_A, assets.E_mlp, [E_st_full_val, E_st_inv_val],
            cidx, q_list,
        )
        sp2, _ = score_single_pool_v9(
            X_v7_s32[sl], S_st_p, w_v8, sc_v8, hb_v8, skeys_v8,
            top20_B[sl], L_B[sl], Sv6_B[sl],
            E_seq_val_list, assets.E_A, assets.E_mlp, [E_st_full_val, E_st_inv_val],
            cidx, q_list,
        )
        run1_parts.append(sp1)
        run2_parts.append(sp2)

    S32_run1 = np.concatenate(run1_parts, axis=0)
    S32_run2 = np.concatenate(run2_parts, axis=0)
    det_diff = float(np.max(np.abs(S32_run1 - S32_run2)))
    par_diff = float(np.max(np.abs(S32_run1 - S32_ref)))
    rr_sp = float(rr(S32_run1, s32.ans).mean())
    rr_ref = float(rr(S32_ref, s32.ans).mean())
    say(
        f"[s32 SINGLE-POOL PARITY] max|diff|={par_diff:.2e} (<1e-5 PASS) | "
        f"determinism max|diff|={det_diff:.2e} (==0.0 PASS) | rr={rr_sp:.6f} vs ref={rr_ref:.6f}"
    )
    assert det_diff == 0.0, f"Non-deterministic: {det_diff}"
    assert par_diff < 1e-5, f"Parity failed: {par_diff}"

    out_p = os.path.join(out_dir, "s32_parity_check.json")
    with open(out_p, "w") as f:
        json.dump(dict(max_diff=par_diff, det_diff=det_diff, rr_single_pool=rr_sp, rr_batch_ref=rr_ref), f, indent=2)
    say(f"Saved -> {out_p}")


def run_test_infer(args, say):
    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    v7_cache = os.path.join(REPO_ROOT, ".worktrees/v7-submit/.cache_data/test")
    v7_sub_dir = os.path.join(REPO_ROOT, ".bot/artifacts/player-humansl/submission")
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    v8_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-stylometry-full")
    g3_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g3-cross-rerank")
    out_dir = os.path.join(REPO_ROOT, ".bot/artifacts/exp-v9-fusion")
    os.makedirs(out_dir, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    say(f"Running exact Mac test inference on device={device} (0 CCU, zero remote GPU)")

    # 1. Load v8 winner params & stylometry test scores/embeddings
    wp = json.load(open(os.path.join(v8_art, "v8_stylo_results.json")))["winner_params"]
    w_v8 = np.array(wp["w31"], np.float32)
    sc_v8 = float(wp["scale31"])
    hb_v8 = tuple(wp["hub31"])
    skeys_v8 = list(wp["stylo_keys"])

    S_raw = load_all_stylo_scores(stylo_work)
    for pname in ("pub2", "priv2"):
        S_raw[pname].update(build_stylo_composites(S_raw[pname]))
    embs_z = np.load(os.path.join(stylo_work, "stylo_embs_full.npz"))
    E_st_full_test = embs_z["E_full_test"].astype(np.float32)
    E_st_inv_test = embs_z["E_inv_test"].astype(np.float32)
    id2_games = embs_z["id2_games"].astype(np.int64)

    # 2. Load test.pkl & all cached local test dense embeddings
    T = pickle.load(open(os.path.join(v7_cache, "test.pkl"), "rb"))
    n_test = len(T["hd"])
    scol_t = T["scol"].astype(np.int8)
    hd_t = T["hd"]
    glen_t = np.diff(T["offs"]).astype(np.int32)
    id2_pools = [p for p in T["pools"] if p["kind"] == "id2"]
    need = np.unique(
        np.concatenate([np.concatenate([gs for _, gs in p["q"]] + p["cand"]) for p in id2_pools])
    )
    say(f"Loaded test.pkl: n_test={n_test}, id2 unique games={len(need)}")

    E_seq_test, E_seq_test_deb = [], []
    for m in MODELS_V5:
        z = np.load(os.path.join(v7_cache, "seq_emb", f"{m}_test_fp32.npz"))
        Em = hsl_fuse.l2_table(n_test, z["games"].astype(np.int64), z["emb"])
        Emd, _, _ = make_color_demeaned(Em, need, scol_t)
        E_seq_test.append(Em)
        E_seq_test_deb.append(Emd)

    ta = np.load(os.path.join(v7_cache, "test_out.npz"))
    E_A_test = l2norm(ta["emb"].astype(np.float32))
    E_A_test_deb, _, _ = make_color_demeaned(E_A_test, need, scol_t)

    # Fit exact train PLDA & MLP test embeddings (identical to fuse_v8_stylo.py & verify_test_ready.py)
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
    E_plda_t = plda_whitened_table(n_test, t_ids, Ft, plda.mu, plda.sd, plda.Sw)
    E_plda_t_deb, _, _ = make_color_demeaned(E_plda_t, need, scol_t)

    E_mlp_test = hsl_fuse.l2_table(
        n_test, t_ids, hsl_infer.mlp_embed(os.path.join(stylo_work, "test_assets", "mlp_f2_v2.pt"), Ft)
    )
    E_mlp_test_deb, _, _ = make_color_demeaned(E_mlp_test, need, scol_t)

    E_st_full_tbl = hsl_fuse.l2_table(n_test, id2_games, E_st_full_test)
    E_st_inv_tbl = hsl_fuse.l2_table(n_test, id2_games, E_st_inv_test)
    say("Prepared all test dense embeddings (seq4, A_large, MLP, PLDA, stylo2)")

    # 3. Compute sparse D tokens for 14,200 id2 test games locally on Mac!
    t_tok = time.time()
    fw = pickle.load(open(os.path.join(rerank_cache, "D_fuse_weights.pkl"), "rb"))
    d_names = fw["names"]
    wD = np.array([fw["W"][("id2", 0.01)][nm] for nm in d_names], np.float32)
    db = np.load(os.path.join(rerank_cache, "dbg.npz"))
    idf, bg = db["idf"], db["bg"]

    feat_d._G.update(moves=T["moves"], offs=T["offs"], color=scol_t, hd=hd_t)
    X_need = feat_d._work(need)
    rl_t = np.zeros(n_test, np.int64)
    rl_t[need] = np.diff(X_need.indptr)
    X_t_csr = sp.csr_matrix(
        (X_need.data, X_need.indices, np.concatenate([[0], np.cumsum(rl_t)])),
        shape=(n_test, X_need.shape[1]),
    )
    X_t_tf = build_tfidf_views(X_t_csr, idf)
    say(f"Built sparse D CSR + 3 TF-IDF views for {len(need)} test games in {time.time()-t_tok:.1f}s")

    # 4. Load 5-seed G3 SetToSetListwiseReranker & build test semantic game table
    ck, models = load_g3_models(os.path.join(g3_art, "tier1_set2set_5seed.pt"), device)
    G_sem_t = torch.from_numpy(
        build_semantic_game_table(n_test, t_ids, Ft, ck["sem_mu"], ck["sem_sd"], scol_t, hd_t, glen_t)
    )

    sub_scores_dir = os.path.join(rerank_cache, "sub")
    rows = []
    test_audit = {}
    g3_test_export = {}

    for p in T["pools"]:
        pname = p["name"]
        q_list = [np.asarray(g, dtype=np.int64) for _, g in p["q"]]
        d3 = np.load(os.path.join(sub_scores_dir, f"sub_d3_alarge_{pname}_score.npy")).astype(np.float32)

        if p["kind"] == "id1":
            S_out = V7S.hungarian_rerank(d3, boost=1e3)
            top5 = np.argsort(-S_out, axis=1)[:, :5]
            test_audit[pname] = dict(
                kind="id1",
                distinct_top1=int(len(set(top5[:, 0].tolist()))),
            )
            say(f"  [test:{pname:5s}] id1 Hungarian: distinct={test_audit[pname]['distinct_top1']}/400")
        else:
            tp = time.time()
            Dd = zrow(np.load(os.path.join(sub_scores_dir, f"sub_d1_{pname}_score.npy")).astype(np.float32))
            Aa = (d3 - Dd).astype(np.float32)
            cidx = np.stack(p["cand"]).astype(np.int64)
            plda_raw = plda.scores(ZG_test, p["cand"], q_list, 10)

            # Reconstruct exact v7_clean 12 features
            _, v7_inter = V7S.score_id2_pool_v7(
                D_z=Dd, A_z=Aa, plda_z=plda_raw,
                E_seq_list=E_seq_test, E_A=E_A_test, E_mlp=E_mlp_test,
                scol=scol_t, cidx=cidx, q_list=q_list,
                return_intermediates=True,
            )

            # Verify exact v8_stylo parity against saved pub2/priv2_v8_stylo_score.npy!
            Xs_v8 = np.stack([S_raw[pname][k] for k in skeys_v8], -1).astype(np.float32)
            X_v8 = np.concatenate([v7_inter["X"], Xs_v8], -1).astype(np.float32)
            S_v8_hub = V7S.apply_hub_single_pool((X_v8 @ w_v8).astype(np.float32), alpha=hb_v8[0], kfrac=hb_v8[1], scale=sc_v8)
            S_v8_em_chk = apply_loo_soft_em_single_pool_ext(
                S_v8_hub,
                list(E_seq_test) + [E_A_test, E_mlp_test, E_st_full_tbl, E_st_inv_tbl],
                [1.0] * 8, cidx, q_list, tau=WIN_EM_CFG[0], conf_thr=WIN_EM_CFG[1], weight=1.0, gamma=WIN_EM_CFG[2],
            )
            S_v8_ref = np.load(os.path.join(v8_art, f"{pname}_v8_stylo_score.npy")).astype(np.float32)
            v8_maxd = float(np.max(np.abs(S_v8_em_chk - S_v8_ref)))
            v8_corr = float(np.corrcoef(S_v8_em_chk.ravel(), S_v8_ref.ravel())[0, 1])
            say(f"  [test:{pname:5s}] v8_stylo parity vs saved {pname}_v8_stylo_score.npy: max|diff|={v8_maxd:.2e}, corr={v8_corr:.8f}")
            assert v8_maxd < 1e-4 and v8_corr > 0.999999, f"v8 parity failed on {pname}: {v8_maxd}"

            # Prepare G3 pool context & cross-check S_v6 against sub_d3_hsl_v6_{pname}_score.npy!
            p_dict = dict(cand=p["cand"], q=[gs for _, gs in p["q"]], ans=None)
            ctx = prepare_pool_context(
                p_dict, X_t_csr, X_t_tf, idf, bg, wD, d_names,
                E_A_test, E_A_test_deb, E_seq_test, E_seq_test_deb,
                E_mlp_test, E_mlp_test_deb, E_plda_t, E_plda_t_deb,
                plda.scores, ZG_test, scol_t, hd_t, glen_t,
                precomputed_stage1=None, rng_seed=9001,
            )
            S_v6_ref = np.load(os.path.join(sub_scores_dir, f"sub_d3_hsl_v6_{pname}_score.npy")).astype(np.float32)
            fd_corr = float(np.corrcoef(ctx["F_D"].ravel(), Dd.ravel())[0, 1])
            sv6_corr = float(np.corrcoef(ctx["S_v6"].ravel(), S_v6_ref.ravel())[0, 1])
            say(f"  [test:{pname:5s}] G3 Stage-1 parity: corr(F_D, sub_d1)={fd_corr:.7f}, corr(S_v6, sub_v6)={sv6_corr:.7f}")
            assert fd_corr > 0.9999 and sv6_corr > 0.995, f"Stage-1 test parity mismatch on {pname}"

            # Pass A: G3 on v6 Top-20 (cross-checks verify_test_ready.py + exported for downstream v10!)
            ep_A = extract_episodes_from_context(ctx, custom_top20=None, K=20)
            L_A = run_g3_ensemble(models, ep_A, G_sem_t, device)
            g3_top1_chg_v6 = float((L_A.argmax(1) != ep_A["Sv6_20"].argmax(1)).mean())

            # Pass B (WINNING Mode C(B1)): G3 on v8_hub Top-20 (sorted by S_v6 inside the 20)
            t20_v8hub = np.argsort(-S_v8_hub, axis=1)[:, :20].astype(np.int32)
            ep_B = extract_episodes_from_context(ctx, custom_top20=t20_v8hub, K=20, sort_by_v6=True)
            L_B = run_g3_ensemble(models, ep_B, G_sem_t, device)
            L_B_det = run_g3_ensemble(models, ep_B, G_sem_t, device) if pname == "pub2" else L_B
            g3_det_diff = float(np.max(np.abs(L_B - L_B_det)))
            assert g3_det_diff == 0.0, f"G3 MPS non-deterministic: {g3_det_diff}"

            # Export reusable dual-pass test G3 logits!
            g3_test_export[f"{pname}_v6_top20"] = ep_A["top20"].astype(np.int32)
            g3_test_export[f"{pname}_v6_logits"] = L_A.astype(np.float32)
            g3_test_export[f"{pname}_v6_Sv6_20"] = ep_A["Sv6_20"].astype(np.float32)
            g3_test_export[f"{pname}_v8hub_top20"] = ep_B["top20"].astype(np.int32)
            g3_test_export[f"{pname}_v8hub_logits"] = L_B.astype(np.float32)
            g3_test_export[f"{pname}_v8hub_Sv6_20"] = ep_B["Sv6_20"].astype(np.float32)

            # Score winning v9 (Mode C(B1))!
            S_out, _ = score_single_pool_v9(
                v7_inter["X"], S_raw[pname], w_v8, sc_v8, hb_v8, skeys_v8,
                ep_B["top20"], L_B, ep_B["Sv6_20"],
                E_seq_test, E_A_test, E_mlp_test, [E_st_full_tbl, E_st_inv_tbl],
                cidx, q_list,
            )
            assert np.isfinite(S_out).all(), f"Non-finite v9 scores on {pname}!"
            np.save(os.path.join(out_dir, f"{pname}_v9_score.npy"), S_out.astype(np.float32))

            top5 = np.argsort(-S_out, axis=1)[:, :5]
            t_v8 = np.argsort(-S_v8_ref, axis=1)[:, :5]
            t_v6 = np.argsort(-S_v6_ref, axis=1)[:, :5]
            qlens = np.array([len(g) for g in q_list])
            _, mcnt = np.unique(top5[:, 0], return_counts=True)
            hist_m = {int(k): int(v) for k, v in zip(*np.unique(mcnt, return_counts=True))}
            by_n = {f"n{n}": int((top5[qlens == n, 0] != t_v8[qlens == n, 0]).sum()) for n in (1, 2, 3, 5)}
            test_audit[pname] = dict(
                kind="id2",
                runtime_sec=round(time.time() - tp, 1),
                v8_parity_max_diff=v8_maxd,
                v8_parity_corr=v8_corr,
                fd_corr_vs_sub_d1=fd_corr,
                sv6_corr_vs_sub_v6=sv6_corr,
                g3_v6_top1_changed_pct=round(g3_top1_chg_v6 * 100.0, 2),
                g3_mps_det_diff=g3_det_diff,
                score_min=round(float(S_out.min()), 4),
                score_max=round(float(S_out.max()), 4),
                score_std=round(float(S_out.std()), 4),
                top1_changed_vs_v8=int((top5[:, 0] != t_v8[:, 0]).sum()),
                top5_set_changed_vs_v8=int(sum(set(a) != set(b) for a, b in zip(top5, t_v8))),
                top1_changed_vs_v6=int((top5[:, 0] != t_v6[:, 0]).sum()),
                distinct_top1=int(len(set(top5[:, 0].tolist()))),
                top1_mult_hist=hist_m,
                top1_changed_vs_v8_by_n=by_n,
            )
            say(
                f"  [test:{pname:5s}] v9 DONE in {test_audit[pname]['runtime_sec']}s | "
                f"g3_v6_chg={test_audit[pname]['g3_v6_top1_changed_pct']}% | "
                f"distinct_top1={test_audit[pname]['distinct_top1']}/400 | "
                f"chg_vs_v8={test_audit[pname]['top1_changed_vs_v8']}/400 ({by_n}) | "
                f"chg_vs_v6={test_audit[pname]['top1_changed_vs_v6']}/400 | mult={hist_m}"
            )

        for (qid, _), tt in zip(p["q"], top5):
            assert all(p["cand_ids"][j].split("_p_")[0] == qid.split("_q_")[0] for j in tt)
            rows.append([qid] + [p["cand_ids"][j] for j in tt])

    # Save reusable test G3 logits
    g3_exp_path = os.path.join(out_dir, "test_g3_logits_v6_and_v8hub.npz")
    np.savez(g3_exp_path, **g3_test_export)
    say(f"Saved reusable test G3 logits -> {g3_exp_path} ({os.path.getsize(g3_exp_path)/1e6:.2f} MB)")

    # Write & strictly verify 1,600-row candidate CSV (NO UPLOAD!)
    csv_path = os.path.join(out_dir, "submission_player_d3_hsl_v9_stylo_g3.csv")
    sub = pd.DataFrame(rows, columns=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
    ref_sample = pd.read_csv(os.path.join(v7_cache, "sample_submission_player_v2.csv"))
    ref_v8 = pd.read_csv(os.path.join(v8_art, "submission_player_d3_hsl_v8_stylo.csv"))
    ref_v6 = pd.read_csv(os.path.join(v7_sub_dir, "submission_player_d3_hsl_v6.csv"))

    assert len(sub) == 1600
    assert list(sub.columns) == list(ref_sample.columns)
    assert set(sub.question_id) == set(ref_sample.question_id)
    assert (sub.question_id.values == ref_v8.question_id.values).all()
    assert (sub.question_id.values == ref_v6.question_id.values).all()
    assert not sub.isna().any().any()
    assert all(len(set(r[1:])) == 5 for r in rows)

    is_id1 = np.array([q.startswith("pub_q_") or q.startswith("priv_q_") for q in sub.question_id.values])
    assert (sub.values[is_id1] == ref_v8.values[is_id1]).all(), "id1 rows differ from verified v7/v8 Hungarian!"
    sub.to_csv(csv_path, index=False)

    # Re-read CSV & verify 800/800 id2 rows match saved score matrices bit-for-bit!
    sub_r = pd.read_csv(csv_path)
    for p in T["pools"]:
        if p["kind"] == "id2":
            pname = p["name"]
            S_saved = np.load(os.path.join(out_dir, f"{pname}_v9_score.npy"))
            t_exp = np.argsort(-S_saved, axis=1)[:, :5]
            qids = [qid for qid, _ in p["q"]]
            sub_p = sub_r.set_index("question_id").loc[qids].values
            for qi in range(len(qids)):
                exp_ids = [p["cand_ids"][j] for j in t_exp[qi]]
                assert list(sub_p[qi]) == exp_ids, f"CSV row mismatch on {pname} q={qi}"
    say(f"CSV INTEGRITY & SCORE-MATRIX PARITY 100% PASS -> {csv_path}")

    out_audit = os.path.join(out_dir, "test_inference_audit.json")
    with open(out_audit, "w") as f:
        json.dump(dict(
            winner="Mode C(B1): (v8_hub + 0.16*(z20(L_B) - 1.05*z20(Sv6_B))) -> Safe LOO-Soft-EM(v8 graph)",
            alpha=WIN_ALPHA, beta=WIN_BETA, em_cfg=list(WIN_EM_CFG),
            csv_path=os.path.abspath(csv_path),
            test_audit=test_audit,
        ), f, indent=2)
    say(f"Saved -> {out_audit}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["parity", "test"], required=True)
    args = ap.parse_args()
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)
    if args.stage == "parity":
        run_s32_parity(args, say)
    else:
        run_test_infer(args, say)


if __name__ == "__main__":
    main()
