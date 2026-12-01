#!/usr/bin/env python3
"""Strictly Paired s31-OOF -> Frozen s32 Evaluation & Reusable Val/Test Export for Track SeqNet3.

Lightweight CPU only (torch.set_num_threads(4), zero Mac MPS).
Supports modular --phase {score,eval,all} so scoring/export and paired evaluation stay fast & resumable.

Anti-leakage protocol:
  - ALL weights, lambdas, alphas, hubness parameters, and EM graph choices are selected EXCLUSIVELY by
    s31 5-fold player-disjoint OOF.
  - s32 is evaluated STRICTLY FROZEN (fitted once on all s31).
  - Explicitly separates **No-EM (Zero Transductive Leakage)** suites from **With-EM** suites:
      * No-EM: v6, v8_hub, v9_pre_em (G3-T1), v10_hub (v8+G4), v10_dual_g3_pre_em (v10+Dual-G3),
               plus Replace-vs-Add legacy SeqNet2 ablation on v8_hub (No-EM).
      * With-EM: v8_stylo, v9_stylo_g3, v10_em, v10_mega (Dual-G3 + 2-iter EM).
  - Computes player-cluster SE, cz, player-cluster bootstrap 95% CI, paired win/loss/tie rates,
    and test vs val_hd0 embedding/score distribution parity.
  - Exports reusable float32 score matrices & float16 game embeddings aligned 100% with g4_test_scores.npz IDs:
      * seqnet3_val_scores.npz
      * seqnet3_test_scores.npz
      * seqnet3_val_embs.npz
      * seqnet3_test_embs.npz
"""
import os
import sys
import json
import time
import pickle
import argparse
import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "4")
torch.set_num_threads(4)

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
    os.path.join(WORKTREE, "player_id", "stylometry"),
    os.path.join(WORKTREE, "player_id", "fusion_v9"),
    os.path.join(V9_WT, "player_id", "stylometry"),
    os.path.join(V9_WT, "player_id", "fusion_v9"),
    THIS_DIR,
):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from player_id.rerank.harness import (
    ValAssets,
    load_or_build_split,
    zrow,
    l2norm,
    rr,
    paired_summary,
)
from player_id.rerank.exp1_calib_qmf import (
    fit_cl_torch,
    sweep_hub_fast,
    apply_hub_fast,
    compute_observable_meta,
)
from player_id.rerank.exp4_id1_and_stack import apply_loo_soft_em_safe
from fuse_v8_stylo import (
    load_all_stylo_scores,
    build_stylo_composites,
    precompute_pool_graphs_with_stylo,
)
from scale_full import score_dense_pool_extended, build_test_pools
from step1_parity_and_modeA import STYLO_6_STD, z20

WIN_ALPHA = 0.16
WIN_BETA = 1.05
WIN_EM_CFG = (0.25, 0.65, 2.5)
COMP_KEYS = ("bal_l2", "both", "g2g", "pool_plda_bal")


def top1_acc(S, ans):
    return float((S.argmax(axis=1) == ans).mean())


def row_pearson(A, B):
    a = A - A.mean(axis=1, keepdims=True)
    b = B - B.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)) + 1e-12
    return float((num / den).mean())


def cluster_bootstrap_ci(diff, ans_player, n_boot=1000, seed=42):
    up, inv = np.unique(ans_player, return_inverse=True)
    n_p = len(up)
    p_sum = np.bincount(inv, weights=diff, minlength=n_p).astype(np.float64)
    p_cnt = np.bincount(inv, minlength=n_p).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))
    boot = p_sum[idx].sum(axis=1) / np.maximum(p_cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi), float((boot > 0).mean())


def metrics_vs_ref(rk, ref, split, meta, mult_mask, S=None, do_boot=True):
    ps = paired_summary(rk, ref, split.sizes, split.ans_player)
    diff = rk - ref
    m1 = split.sizes == 1
    sc_ans = meta["same_col"][np.arange(split.N), split.ans]
    no_hd = ~meta["q_has_hd"]
    m_sing, m_rep = mult_mask
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int(len(diff) - wins - losses)
    win_rate_nonzero = float(wins / max(1, wins + losses))
    ci_lo, ci_hi, p_pos = cluster_bootstrap_ci(diff, split.ans_player) if do_boot else (None, None, None)
    return dict(
        all=float(rk.mean()),
        top1=top1_acc(S, split.ans) if S is not None else None,
        d=float(ps["d"]),
        se=float(ps["cse"]),
        cz=float(ps["cz"]),
        boot_ci95=[ci_lo, ci_hi] if do_boot else None,
        boot_p_pos=p_pos,
        wins=wins,
        losses=losses,
        ties=ties,
        win_rate_nz=win_rate_nonzero,
        nohd=float(rk[no_hd].mean()),
        d_nohd=float(diff[no_hd].mean()),
        n1=float(ps["n1"]),
        dn1=float(ps["dn1"]),
        n2=float(ps["n2"]),
        dn2=float(ps["dn2"]),
        n3=float(ps["n3"]),
        dn3=float(ps["dn3"]),
        n5=float(ps["n5"]),
        dn5=float(ps["dn5"]),
        n1_lo=float(rk[m1 & (sc_ans <= 0.4)].mean()),
        dn1_lo=float(diff[m1 & (sc_ans <= 0.4)].mean()),
        n1_hi=float(rk[m1 & (sc_ans >= 0.6)].mean()),
        dn1_hi=float(diff[m1 & (sc_ans >= 0.6)].mean()),
        d_sing=float(diff[m_sing].mean()),
        d_rep=float(diff[m_rep].mean()),
    )


def build_v9_pre_em(S_hub, top20_B, L_B, Sv6_B, alpha=WIN_ALPHA, beta=WIN_BETA):
    S_out = S_hub.copy()
    rows = np.arange(S_out.shape[0])[:, None]
    delta = z20(L_B) - float(beta) * z20(Sv6_B)
    S_out[rows, top20_B] = S_out[rows, top20_B] + float(alpha) * delta
    return S_out.astype(np.float32)


def zrow_k(M):
    mu = M.mean(axis=1, keepdims=True)
    sd = M.std(axis=1, keepdims=True)
    return (M - mu) / np.maximum(sd, 1e-6)


def build_dual_g3_pre_em(S_hub, top30_t2, L_t2, Sv6_t2, top20_t1, L_t1, Sv6_t1,
                         a2=0.24, b2=0.10, a1=0.18, b1=0.75):
    S_out = S_hub.copy()
    rows = np.arange(S_out.shape[0])[:, None]
    d2 = zrow_k(L_t2) - float(b2) * zrow_k(Sv6_t2)
    S_out[rows, top30_t2] = S_out[rows, top30_t2] + float(a2) * d2
    d1 = z20(L_t1) - float(b1) * z20(Sv6_t1)
    S_out[rows, top20_t1] = S_out[rows, top20_t1] + float(a1) * d1
    return S_out.astype(np.float32)


def apply_iter_em(S_pre, graphs, tau=0.20, conf_thr=0.75, gamma=4.5, n_iters=2):
    S_cur = S_pre
    for _ in range(n_iters):
        S_cur = apply_loo_soft_em_safe(S_cur, graphs, tau=tau, conf_thr=conf_thr, weight=1.0, gamma=gamma)
    return S_cur


def player_disjoint_folds(ans_player, n_folds=5):
    up = np.unique(ans_player)
    fold_of = {int(p): i % n_folds for i, p in enumerate(up)}
    fids = np.array([fold_of[int(p)] for p in ans_player], dtype=np.int32)
    return [(fids != fi, fids == fi) for fi in range(n_folds)]


def fit_joint_oof_and_frozen(X31, X32, s31, lam=0.01):
    folds = player_disjoint_folds(s31.ans_player, n_folds=5)
    S31_h = np.zeros((s31.N, s31.n_cand), dtype=np.float32)
    for tr, te in folds:
        w = fit_cl_torch(X31[tr], s31.ans[tr], lam=lam, max_iter=30)
        Sr = X31 @ w
        sc = float(Sr[tr].std(1).mean())
        hb = sweep_hub_fast(Sr, 8, np.flatnonzero(tr), s31.ans[tr], sc)
        S31_h[te] = apply_hub_fast(Sr, 8, hb[0], hb[1], sc)[te]
    w_full = fit_cl_torch(X31, s31.ans, lam=lam, max_iter=30)
    Sr_full = X31 @ w_full
    sc_full = float(Sr_full.std(1).mean())
    hb_full = sweep_hub_fast(Sr_full, 8, np.arange(s31.N), s31.ans, sc_full)
    S32_h = apply_hub_fast(X32 @ w_full, 8, hb_full[0], hb_full[1], sc_full)
    return S31_h, S32_h, w_full, sc_full, hb_full


def score_dist_stats(S):
    top1 = S.max(axis=1)
    part = np.partition(S, -2, axis=1)
    margin = part[:, -1] - part[:, -2]
    return dict(
        top1_mean=round(float(top1.mean()), 4),
        top1_std=round(float(top1.std()), 4),
        margin_mean=round(float(margin.mean()), 4),
        margin_p50=round(float(np.median(margin)), 4),
        margin_p90=round(float(np.percentile(margin, 90)), 4),
    )


def emb_cos_stats(E, seed=0):
    rng = np.random.default_rng(seed)
    n = len(E)
    i1 = rng.integers(0, n, size=10000)
    i2 = rng.integers(0, n, size=10000)
    m = i1 != i2
    cos = (E[i1[m]] * E[i2[m]]).sum(axis=1)
    norms = np.linalg.norm(E, axis=1)
    return dict(
        n=int(n),
        norm_err_max=float(np.abs(norms - 1.0).max()),
        rand_cos_mean=round(float(cos.mean()), 4),
        rand_cos_std=round(float(cos.std()), 4),
        rand_cos_p95=round(float(np.percentile(cos, 95)), 4),
    )


def run_phase_score(args, say, assets, splits, val_games, val_scol, val_hd, g2r_val):
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    g4_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g4-deploy")
    test_pkl_path = os.path.join(stylo_work, "test_assets/test.pkl")

    T = pickle.load(open(test_pkl_path, "rb"))
    test_pools_map = build_test_pools(T)
    id2_pools = [p for p in T["pools"] if p["kind"] == "id2"]
    pub2_p = [p for p in id2_pools if p["name"] == "pub2"][0]
    priv2_p = [p for p in id2_pools if p["name"] == "priv2"][0]
    pub2_qids = np.array([qid for qid, _ in pub2_p["q"]])
    pub2_cids = np.array(pub2_p["cand_ids"])
    priv2_qids = np.array([qid for qid, _ in priv2_p["q"]])
    priv2_cids = np.array(priv2_p["cand_ids"])

    g4_ts = np.load(os.path.join(g4_art, "g4_test_scores.npz"))
    g4_te = np.load(os.path.join(g4_art, "g4_test_embs.npz"))
    assert np.array_equal(pub2_qids, g4_ts["pub2_qids"]), "pub2_qids mismatch vs g4_test_scores!"
    assert np.array_equal(pub2_cids, g4_ts["pub2_cand_ids"]), "pub2_cand_ids mismatch vs g4_test_scores!"
    assert np.array_equal(priv2_qids, g4_ts["priv2_qids"]), "priv2_qids mismatch vs g4_test_scores!"
    assert np.array_equal(priv2_cids, g4_ts["priv2_cand_ids"]), "priv2_cand_ids mismatch vs g4_test_scores!"
    id2_games = g4_te["games"].astype(np.int32)
    test_scol = T["scol"][id2_games].astype(np.int64)
    test_hd = T["hd"][id2_games].astype(np.int64)
    g2r_test = np.full(len(T["hd"]), -1, dtype=np.int32)
    g2r_test[id2_games] = np.arange(len(id2_games), dtype=np.int32)
    say("Verified 100% ID parity with g4_test_scores.npz & g4_test_embs.npz (14,200 test games).")

    models = {}
    E_val_list, E_test_list = [], []
    short_names = []
    emb_parity = {}
    val_hd0_mask = (val_hd == 0)
    test_hd0_mask = (test_hd == 0)
    for tag in args.tags:
        vp = os.path.join(args.raw_dir, f"{tag}_val_emb.npz")
        tp = os.path.join(args.raw_dir, f"{tag}_test_emb.npz")
        zv = np.load(vp)
        zt = np.load(tp)
        assert np.array_equal(zv["games"].astype(np.int32), val_games), f"{tag}: val games mismatch!"
        assert np.array_equal(zt["games"].astype(np.int32), id2_games), f"{tag}: test games mismatch!"
        Ev_raw = zv["emb"].astype(np.float32)
        Et_raw = zt["emb"].astype(np.float32)
        assert np.isfinite(Ev_raw).all() and np.isfinite(Et_raw).all(), f"{tag}: NaN/Inf!"
        Ev = l2norm(Ev_raw)
        Et = l2norm(Et_raw)
        short = tag.replace("seq3_", "")
        short_names.append(short)
        models[short] = (Ev, Et)
        E_val_list.append(Ev)
        E_test_list.append(Et)
        emb_parity[short] = dict(
            val_hd0=emb_cos_stats(Ev[val_hd0_mask], seed=10),
            test_all=emb_cos_stats(Et, seed=11),
            test_hd0=emb_cos_stats(Et[test_hd0_mask], seed=12),
        )
        say(
            f"Loaded {short}: val_hd0 cos={emb_parity[short]['val_hd0']['rand_cos_mean']:.4f} vs "
            f"test_hd0={emb_parity[short]['test_hd0']['rand_cos_mean']:.4f} (test_all={emb_parity[short]['test_all']['rand_cos_mean']:.4f})"
        )

    models["ENS_concat"] = (
        l2norm(np.concatenate(E_val_list, axis=1)),
        l2norm(np.concatenate(E_test_list, axis=1)),
    )
    main_m = "ENS_concat"

    all_scores = {}
    t_sc = time.time()
    target_models = set(args.score_only) if args.score_only else set(models.keys())
    score_keys_save = ("cent", "bal_l2", "both", "g2g", "pool_plda_bal", "mix_cb")
    for name, (Ev, Et) in models.items():
        if name not in target_models:
            continue
        cache_p = os.path.join(args.raw_dir, f"_score_cache_{name}.npz")
        if os.path.exists(cache_p) and not args.no_cache:
            zc = np.load(cache_p)
            sc = {sn: {sk: zc[f"{sn}__{sk}"].astype(np.float32) for sk in score_keys_save}
                  for sn in ("s31", "s32", "pub2", "priv2")}
            all_scores[name] = sc
            say(
                f"Cached {name:14s}: s31 mix_cb={rr(sc['s31']['mix_cb'], splits['s31'].ans).mean():.4f} | "
                f"s32 mix_cb={rr(sc['s32']['mix_cb'], splits['s32'].ans).mean():.4f}"
            )
            continue
        sc = {}
        target_splits = set(args.score_splits) if args.score_splits else {"s31", "s32", "pub2", "priv2"}
        for sn in ("s31", "s32", "pub2", "priv2"):
            sp_cache = os.path.join(args.raw_dir, f"_score_cache_{name}_{sn}.npz")
            if os.path.exists(sp_cache) and not args.no_cache:
                zsp = np.load(sp_cache)
                sc[sn] = {sk: zsp[sk].astype(np.float32) for sk in score_keys_save}
                say(f"  Cached {name}:{sn}")
                continue
            if sn not in target_splits:
                continue
            t_sp = time.time()
            if sn in ("s31", "s32"):
                sc[sn] = score_dense_pool_extended(
                    Ev, val_scol, splits[sn].pools, g2r_val,
                    plda_model=None, shrink=0.5, lam=0.5, compute_g2g=True, compute_plda=True,
                )
            else:
                sc[sn] = score_dense_pool_extended(
                    Et, test_scol, test_pools_map[sn], g2r_test,
                    plda_model=None, shrink=0.5, lam=0.5, compute_g2g=True, compute_plda=True,
                )
            sc[sn]["mix_cb"] = zrow(np.mean([sc[sn][ck] for ck in COMP_KEYS], axis=0)).astype(np.float32)
            np.savez(sp_cache, **{sk: sc[sn][sk].astype(np.float32) for sk in score_keys_save})
            say(f"  Scored {name}:{sn} in {time.time()-t_sp:.1f}s")
        if len(sc) < 4:
            continue
        flat_save = {f"{sn}__{sk}": sc[sn][sk].astype(np.float32)
                     for sn in ("s31", "s32", "pub2", "priv2") for sk in score_keys_save}
        np.savez(cache_p, **flat_save)
        all_scores[name] = sc
        say(
            f"Scored {name:14s}: s31 mix_cb={rr(sc['s31']['mix_cb'], splits['s31'].ans).mean():.4f} | "
            f"s32 mix_cb={rr(sc['s32']['mix_cb'], splits['s32'].ans).mean():.4f}"
        )
    if args.score_only:
        say(f"Partial --score_only {args.score_only} cached in {time.time()-t_sc:.1f}s; exiting before export.")
        return
    say(f"Scored/loaded all {len(models)} models x 4 splits in {time.time()-t_sc:.1f}s")

    # Fit s31 5-fold OOF CL composite across all SeqNet3 models x COMP_KEYS
    cl_pairs = [(mn, sk) for mn in short_names for sk in COMP_KEYS] + [("ENS_concat", sk) for sk in COMP_KEYS]
    X_cl = {
        sn: np.stack([all_scores[mn][sn][sk] for mn, sk in cl_pairs], axis=-1).astype(np.float32)
        for sn in ("s31", "s32", "pub2", "priv2")
    }
    folds31 = player_disjoint_folds(splits["s31"].ans_player, n_folds=5)
    S_cl = {"s31": np.zeros((splits["s31"].N, splits["s31"].n_cand), dtype=np.float32)}
    for tr, te in folds31:
        w_f = fit_cl_torch(X_cl["s31"][tr], splits["s31"].ans[tr], lam=0.05, max_iter=30)
        S_cl["s31"][te] = zrow(X_cl["s31"][te] @ w_f)
    w_cl_full = fit_cl_torch(X_cl["s31"], splits["s31"].ans, lam=0.05, max_iter=30)
    for sn in ("s32", "pub2", "priv2"):
        S_cl[sn] = zrow(X_cl[sn] @ w_cl_full).astype(np.float32)

    # Export all 4 reusable artifacts
    val_scores_out = dict(
        s31_cl_comp=S_cl["s31"].astype(np.float32),
        s32_cl_comp=S_cl["s32"].astype(np.float32),
    )
    test_scores_out = dict(
        pub2_cl_comp=S_cl["pub2"].astype(np.float32),
        priv2_cl_comp=S_cl["priv2"].astype(np.float32),
        pub2_qids=pub2_qids,
        pub2_cand_ids=pub2_cids,
        priv2_qids=priv2_qids,
        priv2_cand_ids=priv2_cids,
    )
    for sk in ("cent", "bal_l2", "both", "g2g", "pool_plda_bal", "mix_cb"):
        for sn in ("s31", "s32"):
            val_scores_out[f"{sn}_{sk}"] = all_scores[main_m][sn][sk].astype(np.float32)
        for sn in ("pub2", "priv2"):
            test_scores_out[f"{sn}_{sk}"] = all_scores[main_m][sn][sk].astype(np.float32)
    for mn in short_names:
        for sk in ("cent", "bal_l2", "both", "g2g", "pool_plda_bal", "mix_cb"):
            for sn in ("s31", "s32"):
                val_scores_out[f"{sn}_{mn}_{sk}"] = all_scores[mn][sn][sk].astype(np.float32)
            for sn in ("pub2", "priv2"):
                test_scores_out[f"{sn}_{mn}_{sk}"] = all_scores[mn][sn][sk].astype(np.float32)

    for k, arr in val_scores_out.items():
        assert arr.shape == (4000, 400) and arr.dtype == np.float32 and np.isfinite(arr).all(), f"Bad val score {k}"
    for k, arr in test_scores_out.items():
        if k.endswith("_qids") or k.endswith("_cand_ids"):
            continue
        assert arr.shape == (400, 600) and arr.dtype == np.float32 and np.isfinite(arr).all(), f"Bad test score {k}"

    p_vs = os.path.join(args.out_dir, "seqnet3_val_scores.npz")
    p_ts = os.path.join(args.out_dir, "seqnet3_test_scores.npz")
    np.savez(p_vs, **val_scores_out)
    np.savez(p_ts, **test_scores_out)

    val_embs_out = {"games": val_games.astype(np.int32)}
    test_embs_out = {"games": id2_games.astype(np.int32)}
    for mn in short_names:
        Ev, Et = models[mn]
        val_embs_out[f"emb_{mn}"] = Ev.astype(np.float16)
        test_embs_out[f"emb_{mn}"] = Et.astype(np.float16)
    p_ve = os.path.join(args.out_dir, "seqnet3_val_embs.npz")
    p_te = os.path.join(args.out_dir, "seqnet3_test_embs.npz")
    np.savez(p_ve, **val_embs_out)
    np.savez(p_te, **test_embs_out)

    score_meta = dict(
        short_names=short_names,
        emb_parity=emb_parity,
        cl_comp_pairs=[f"{m}__{s}" for m, s in cl_pairs],
        cl_comp_weights=w_cl_full.tolist(),
        exported_files=dict(
            val_scores=dict(path=p_vs, keys=sorted(val_scores_out.keys())),
            test_scores=dict(path=p_ts, keys=sorted(test_scores_out.keys())),
            val_embs=dict(path=p_ve, keys=sorted(val_embs_out.keys())),
            test_embs=dict(path=p_te, keys=sorted(test_embs_out.keys())),
        ),
    )
    with open(os.path.join(args.out_dir, "score_meta.json"), "w") as f:
        json.dump(score_meta, f, indent=2)
    say("Phase SCORE complete! Saved all 4 .npz + score_meta.json:")
    for fp in (p_vs, p_ts, p_ve, p_te):
        say(f"  {os.path.basename(fp):26s} {os.path.getsize(fp)/1e6:6.1f} MB")


def run_phase_eval(args, say, assets, splits, val_games):
    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    v9_out = os.path.join(REPO_ROOT, ".bot/artifacts/exp-v9-fusion")
    v9_cache = os.path.join(REPO_ROOT, "work/.cache/exp-v9-fusion")
    g4_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g4-deploy")
    t2_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g3-tier2")
    v10_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-v10-fusion")

    metas = {k: compute_observable_meta(assets, sp) for k, sp in splits.items()}
    mult_masks = {}
    for k, sp in splits.items():
        mult = np.zeros(sp.N, dtype=np.int32)
        nq = sp.N // 8
        for pi in range(8):
            sl = slice(pi * nq, (pi + 1) * nq)
            vc = np.bincount(sp.ans[sl], minlength=sp.n_cand)
            mult[sl] = vc[sp.ans[sl]]
        mult_masks[k] = (mult == 1, mult >= 2)

    score_meta = json.load(open(os.path.join(args.out_dir, "score_meta.json")))
    short_names = score_meta["short_names"]
    vs = np.load(os.path.join(args.out_dir, "seqnet3_val_scores.npz"))
    ts = np.load(os.path.join(args.out_dir, "seqnet3_test_scores.npz"))
    ve = np.load(os.path.join(args.out_dir, "seqnet3_val_embs.npz"))

    # Reconstruct all_scores view from exported npz (verifies exported artifacts directly!)
    all_scores = {}
    for mn in short_names + ["ENS_concat"]:
        all_scores[mn] = {"s31": {}, "s32": {}, "pub2": {}, "priv2": {}}
        for sk in ("cent", "bal_l2", "both", "g2g", "pool_plda_bal", "mix_cb"):
            pfx = "" if mn == "ENS_concat" else f"{mn}_"
            for sn in ("s31", "s32"):
                all_scores[mn][sn][sk] = vs[f"{sn}_{pfx}{sk}"].astype(np.float32)
            for sn in ("pub2", "priv2"):
                all_scores[mn][sn][sk] = ts[f"{sn}_{pfx}{sk}"].astype(np.float32)
    S_cl = {
        "s31": vs["s31_cl_comp"].astype(np.float32),
        "s32": vs["s32_cl_comp"].astype(np.float32),
        "pub2": ts["pub2_cl_comp"].astype(np.float32),
        "priv2": ts["priv2_cl_comp"].astype(np.float32),
    }
    E_s3_ens = l2norm(np.concatenate([ve[f"emb_{mn}"].astype(np.float32) for mn in short_names], axis=1))

    # Score distribution parity (s32_hd0 vs pub2/priv2)
    no_hd_32 = ~metas["s32"]["q_has_hd"]
    score_parity = {}
    for mn in short_names + ["ENS_concat"]:
        score_parity[mn] = dict(
            s32_hd0=score_dist_stats(all_scores[mn]["s32"]["mix_cb"][no_hd_32]),
            pub2=score_dist_stats(all_scores[mn]["pub2"]["mix_cb"]),
            priv2=score_dist_stats(all_scores[mn]["priv2"]["mix_cb"]),
        )
    score_parity["SEQNET3_CL_COMP"] = dict(
        s32_hd0=score_dist_stats(S_cl["s32"][no_hd_32]),
        pub2=score_dist_stats(S_cl["pub2"]),
        priv2=score_dist_stats(S_cl["priv2"]),
    )

    # Load baselines (both No-EM and With-EM!)
    t2 = np.load(os.path.join(rerank_cache, "track2_feats.npz"))
    S_raw = load_all_stylo_scores(stylo_work)
    for sn in ("s31", "s32"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))

    def get_v8_X(k):
        sp = splits[k]
        Xb = np.stack([
            sp.F["D"], sp.F["A"],
            t2[f"{k}_A_bal_l2"].astype(np.float32), t2[f"{k}_A_both"].astype(np.float32), t2[f"{k}_A_pplda_bal"].astype(np.float32),
            zrow(sp.F["plda_f2"]),
            t2[f"{k}_M_cent"].astype(np.float32), t2[f"{k}_M_pplda_bal"].astype(np.float32),
            t2[f"{k}_seq_bal_l2"].astype(np.float32), t2[f"{k}_seq_both"].astype(np.float32), t2[f"{k}_seq_pplda_bal"].astype(np.float32),
            sp.seq5,
        ], -1).astype(np.float32)
        Xs = np.stack([S_raw[k][f] for f in STYLO_6_STD], -1).astype(np.float32)
        return np.concatenate([Xb, Xs], -1)

    X_v8 = {"s31": get_v8_X("s31"), "s32": get_v8_X("s32")}
    # v8_noseq2: drop indices 8,9,10,11 (legacy SeqNet2) for replace-vs-add ablation
    keep_ns2 = [i for i in range(18) if i not in (8, 9, 10, 11)]
    X_v8_noseq2 = {k: X_v8[k][:, :, keep_ns2] for k in ("s31", "s32")}
    X_v6 = {k: X_v8[k][:, :, :12] for k in ("s31", "s32")}

    g4_vs = np.load(os.path.join(g4_art, "g4_val_scores.npz"))
    g4_ve = np.load(os.path.join(g4_art, "g4_val_embs.npz"))
    X_v10 = {
        k: np.concatenate([X_v8[k], zrow(g4_vs[f"{k}_mix_cb"].astype(np.float32))[:, :, None]], axis=-1)
        for k in ("s31", "s32")
    }

    s1 = np.load(os.path.join(v9_cache, "val_stage1_cache.npz"))
    g3B = np.load(os.path.join(v9_out, "g3_modeB_val_logits.npz"))
    g3T2 = np.load(os.path.join(t2_art, "g3_t2_val_logits.npz"))
    embs_v8 = np.load(os.path.join(stylo_work, "stylo_embs_full.npz"))
    E_v8_list = [embs_v8["E_full_val"].astype(np.float32), embs_v8["E_inv_val"].astype(np.float32)]

    g4_map = np.full(int(max(val_games.max(), g4_ve["games"].max())) + 1, -1, dtype=np.int32)
    g4_map[g4_ve["games"]] = np.arange(len(g4_ve["games"]), dtype=np.int32)
    idx_g4 = g4_map[val_games]
    E_g4_val = np.zeros((len(val_games), 768), dtype=np.float32)
    ok_g4 = idx_g4 >= 0
    E_g4_val[ok_g4] = np.concatenate([
        g4_ve["emb_s0"][idx_g4[ok_g4]].astype(np.float32),
        g4_ve["emb_s1"][idx_g4[ok_g4]].astype(np.float32),
        g4_ve["emb_s2"][idx_g4[ok_g4]].astype(np.float32),
    ], axis=1)
    E_g4_val = l2norm(E_g4_val)

    seq3_bundles = {
        "ens_mix_cb": (["ENS_mix_cb"], lambda k: all_scores["ENS_concat"][k]["mix_cb"][:, :, None]),
        "cl_comp": (["SEQNET3_CL_COMP"], lambda k: S_cl[k][:, :, None]),
        "ens_4sc": (
            ["ENS_bal_l2", "ENS_both", "ENS_g2g", "ENS_pplda_bal"],
            lambda k: np.stack([all_scores["ENS_concat"][k][sk] for sk in COMP_KEYS], axis=-1),
        ),
        "per_model_mix": (
            [f"{mn}_mix_cb" for mn in short_names],
            lambda k: np.stack([all_scores[mn][k]["mix_cb"] for mn in short_names], axis=-1),
        ),
        "per_model_mix+ens_pplda": (
            [f"{mn}_mix_cb" for mn in short_names] + ["ENS_pplda_bal"],
            lambda k: np.stack([all_scores[mn][k]["mix_cb"] for mn in short_names] + [all_scores["ENS_concat"][k]["pool_plda_bal"]], axis=-1),
        ),
    }

    fit_cache = {}
    def get_fit(base_key, base_X, bname, lam):
        ck = (base_key, bname, lam)
        if ck not in fit_cache:
            fnames, get_s3 = seq3_bundles[bname]
            fp = os.path.join(args.raw_dir, f"_fit_{base_key}_{bname}_{lam}.npz")
            if os.path.exists(fp) and not args.no_cache:
                zf = np.load(fp)
                fit_cache[ck] = (zf["S31"], zf["S32"], zf["w_f"], (float(zf["hb"][0]), float(zf["hb"][1])), fnames, base_X["s31"].shape[-1])
            else:
                X31_j = np.concatenate([base_X["s31"], get_s3("s31")], axis=-1).astype(np.float32)
                X32_j = np.concatenate([base_X["s32"], get_s3("s32")], axis=-1).astype(np.float32)
                S31_h, S32_h, w_f, sc_f, hb_f = fit_joint_oof_and_frozen(X31_j, X32_j, splits["s31"], lam=lam)
                np.savez(fp, S31=S31_h.astype(np.float32), S32=S32_h.astype(np.float32),
                         w_f=w_f.astype(np.float32), hb=np.array([hb_f[0], hb_f[1]], dtype=np.float32))
                fit_cache[ck] = (S31_h, S32_h, w_f, hb_f, fnames, base_X["s31"].shape[-1])
        return fit_cache[ck]

    if args.fit_only:
        base_map = {"v6": X_v6, "v8": X_v8, "v8_ns2": X_v8_noseq2, "v10": X_v10}
        t_f = time.time()
        n_new = 0
        for bk in args.fit_only:
            for bname in seq3_bundles.keys():
                for lam in (0.01, 0.03):
                    fp = os.path.join(args.raw_dir, f"_fit_{bk}_{bname}_{lam}.npz")
                    existed = os.path.exists(fp) and not args.no_cache
                    if existed:
                        continue
                    get_fit(bk, base_map[bk], bname, lam)
                    n_new += 1
                    say(f"  Cached {bk}:{bname}:lam={lam} (new={n_new}, {time.time()-t_f:.1f}s)")
                    if args.max_new and n_new >= args.max_new:
                        say(f"Reached --max_new={args.max_new}; exiting cleanly.")
                        return
            say(f"Finished {bk} (new={n_new}, {time.time()-t_f:.1f}s)")
        return

    graphs_v8 = {k: precompute_pool_graphs_with_stylo(assets, splits[k], E_v8_list, 1.0) for k in ("s31", "s32")}
    graphs_v10 = {k: precompute_pool_graphs_with_stylo(assets, splits[k], E_v8_list + [E_g4_val], 1.0) for k in ("s31", "s32")}
    graphs_v8_s3 = {k: precompute_pool_graphs_with_stylo(assets, splits[k], E_v8_list + [E_s3_ens], 1.0) for k in ("s31", "s32")}
    graphs_v10_s3 = {k: precompute_pool_graphs_with_stylo(assets, splits[k], E_v8_list + [E_g4_val, E_s3_ens], 1.0) for k in ("s31", "s32")}

    tau, thr, gm = WIN_EM_CFG
    S_v6 = {"s31": s1["s31_S_v6"], "s32": s1["s32_S_v6"]}
    S_v8hub = {"s31": s1["s31_S_v8hub"], "s32": s1["s32_S_v8hub"]}
    S_v8em = {"s31": s1["s31_S_v8em"], "s32": s1["s32_S_v8em"]}
    S_v9pre = {
        k: build_v9_pre_em(S_v8hub[k], g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"])
        for k in ("s31", "s32")
    }
    S_v9em = {k: apply_loo_soft_em_safe(S_v9pre[k], graphs_v8[k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm) for k in ("s31", "s32")}

    fp_v10b = os.path.join(args.raw_dir, "_fit_v10_base_0.01.npz")
    if os.path.exists(fp_v10b) and not args.no_cache:
        zv10 = np.load(fp_v10b)
        S_v10hub_31, S_v10hub_32 = zv10["S31"].astype(np.float32), zv10["S32"].astype(np.float32)
    else:
        S_v10hub_31, S_v10hub_32, _, _, _ = fit_joint_oof_and_frozen(X_v10["s31"], X_v10["s32"], splits["s31"], lam=0.01)
        np.savez(fp_v10b, S31=S_v10hub_31.astype(np.float32), S32=S_v10hub_32.astype(np.float32))
    S_v10hub = {"s31": S_v10hub_31, "s32": S_v10hub_32}
    S_v10em = {k: apply_loo_soft_em_safe(S_v10hub[k], graphs_v10[k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm) for k in ("s31", "s32")}
    S_v10dual_pre = {
        k: build_dual_g3_pre_em(
            S_v10hub[k],
            g3T2[f"{k}_v10hub_top30"], g3T2[f"{k}_v10hub_logits"], g3T2[f"{k}_v10hub_Sv6_30"],
            g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"],
        )
        for k in ("s31", "s32")
    }
    S_v10mega = {
        "s31": np.load(os.path.join(v10_art, "s31_v10_score.npy")).astype(np.float32),
        "s32": np.load(os.path.join(v10_art, "s32_v10_score.npy")).astype(np.float32),
    }

    baselines_S = dict(
        v6=S_v6,
        v8_hub_noem=S_v8hub,
        v8_stylo_em=S_v8em,
        v9_pre_noem=S_v9pre,
        v9_stylo_g3_em=S_v9em,
        v10_hub_noem=S_v10hub,
        v10_em=S_v10em,
        v10_dual_g3_noem=S_v10dual_pre,
        v10_mega_em=S_v10mega,
    )
    baselines_r = {nm: {k: rr(Sm[k], splits[k].ans) for k in ("s31", "s32")} for nm, Sm in baselines_S.items()}

    say("\n[BASELINE PARITY CHECK (No-EM vs With-EM)]")
    for nm, rk in baselines_r.items():
        Sm = baselines_S[nm]
        say(
            f"  {nm:18s}: s31={rk['s31'].mean():.4f} (t1={top1_acc(Sm['s31'], splits['s31'].ans):.4f}) | "
            f"s32={rk['s32'].mean():.4f} (t1={top1_acc(Sm['s32'], splits['s32'].ans):.4f})"
        )

    # Standalone summary + legacy SeqNet2 comparison
    legacy_s2 = {}
    for lname, get_m in [
        ("SeqNet2_seq5", lambda k: splits[k].seq5),
        ("SeqNet2_bal_l2", lambda k: t2[f"{k}_seq_bal_l2"].astype(np.float32)),
        ("SeqNet2_both", lambda k: t2[f"{k}_seq_both"].astype(np.float32)),
        ("SeqNet2_pplda_bal", lambda k: t2[f"{k}_seq_pplda_bal"].astype(np.float32)),
    ]:
        r31 = rr(get_m("s31"), splits["s31"].ans)
        r32 = rr(get_m("s32"), splits["s32"].ans)
        m32 = metrics_vs_ref(r32, baselines_r["v6"]["s32"], splits["s32"], metas["s32"], mult_masks["s32"], S=get_m("s32"), do_boot=False)
        legacy_s2[lname] = dict(
            s31_rr=float(r31.mean()), s32_rr=float(r32.mean()), s32_top1=m32["top1"],
            s32_hd0=m32["nohd"], s32_n1=m32["n1"], s32_n1_lo=m32["n1_lo"], s32_n1_hi=m32["n1_hi"],
        )

    say("\n=== (a) STANDALONE SEQNET3 SUMMARY ===")
    standalone_summary = {}
    for name in short_names + ["ENS_concat"]:
        standalone_summary[name] = {}
        for skey in ("cent", "bal_l2", "both", "g2g", "pool_plda_bal", "mix_cb"):
            r31 = rr(all_scores[name]["s31"][skey], splits["s31"].ans)
            r32 = rr(all_scores[name]["s32"][skey], splits["s32"].ans)
            m32 = metrics_vs_ref(r32, baselines_r["v6"]["s32"], splits["s32"], metas["s32"], mult_masks["s32"], S=all_scores[name]["s32"][skey], do_boot=False)
            standalone_summary[name][skey] = dict(
                s31_rr=float(r31.mean()), s32_rr=float(r32.mean()), s32_top1=m32["top1"],
                s32_hd0=m32["nohd"], s32_n1=m32["n1"], s32_n2=m32["n2"], s32_n3=m32["n3"], s32_n5=m32["n5"],
                s32_n1_lo=m32["n1_lo"], s32_n1_hi=m32["n1_hi"],
            )
            if skey in ("bal_l2", "pool_plda_bal", "mix_cb"):
                say(
                    f"  {name:14s} {skey:13s} | s31={r31.mean():.4f} | s32={r32.mean():.4f} "
                    f"(t1={m32['top1']:.4f}, HD0={m32['nohd']:.4f}, n1={m32['n1']:.4f}, lo={m32['n1_lo']:.4f}, hi={m32['n1_hi']:.4f})"
                )
    r31_cl = rr(S_cl["s31"], splits["s31"].ans)
    r32_cl = rr(S_cl["s32"], splits["s32"].ans)
    m32_cl = metrics_vs_ref(r32_cl, rr(t2["s32_seq_bal_l2"].astype(np.float32), splits["s32"].ans),
                            splits["s32"], metas["s32"], mult_masks["s32"], S=S_cl["s32"], do_boot=True)
    standalone_summary["SEQNET3_CL_COMP"] = dict(
        s31_rr=float(r31_cl.mean()), s32_rr=float(r32_cl.mean()), s32_top1=m32_cl["top1"],
        s32_hd0=m32_cl["nohd"], s32_n1=m32_cl["n1"], s32_n1_lo=m32_cl["n1_lo"], s32_n1_hi=m32_cl["n1_hi"],
        vs_seqnet2_bal_l2_s32=dict(d=m32_cl["d"], se=m32_cl["se"], cz=m32_cl["cz"], ci95=m32_cl["boot_ci95"]),
    )
    say(
        f"  {'SEQNET3_CL_COMP':14s} {'s31_oof/frz':13s} | s31={r31_cl.mean():.4f} | s32={r32_cl.mean():.4f} "
        f"(t1={m32_cl['top1']:.4f}, HD0={m32_cl['nohd']:.4f}, n1={m32_cl['n1']:.4f}, lo={m32_cl['n1_lo']:.4f}, hi={m32_cl['n1_hi']:.4f})"
    )

    # Row-Pearson correlations on s32
    say("\n=== (b) ROW-PEARSON CORRELATIONS ON s32 ===")
    corrs_s32 = {}
    refs_corr = {
        "SeqNet2_seq5": splits["s32"].seq5,
        "SeqNet2_bal_l2": t2["s32_seq_bal_l2"].astype(np.float32),
        "v6": S_v6["s32"],
        "v8_hub": S_v8hub["s32"],
        "G4_mix_cb": g4_vs["s32_mix_cb"].astype(np.float32),
        "v10_mega": S_v10mega["s32"],
    }
    for mn in short_names + ["ENS_concat", "SEQNET3_CL_COMP"]:
        Sm = S_cl["s32"] if mn == "SEQNET3_CL_COMP" else all_scores[mn]["s32"]["mix_cb"]
        corrs_s32[mn] = {rn: round(row_pearson(Sm, rm), 4) for rn, rm in refs_corr.items()}
        say(f"  {mn:16s}: " + " | ".join(f"{rn}={v:.4f}" for rn, v in corrs_s32[mn].items()))
    inter_seq3_corr = {
        a: {b: round(row_pearson(all_scores[a]["s32"]["mix_cb"], all_scores[b]["s32"]["mix_cb"]), 4) for b in short_names}
        for a in short_names
    }
    say("  Inter-SeqNet3 s32 mix_cb corr: " + json.dumps(inter_seq3_corr))

    say("\n=== (c) STRICTLY PAIRED JOINT PRE-HUBNESS CL EVALUATION (No-EM & With-EM) ===")

    paired_results = {}

    def eval_suite(suite_name, base_key, base_X, ref_rk, ref_name, graphs_map, g3_mode="none", has_old_seq2=True):
        best_cfg = None
        best_s31 = -1.0
        best_out = None
        best_S31 = best_S32 = None
        all_cands = {}
        pre_cands = []
        for bname in seq3_bundles.keys():
            for lam in (0.01, 0.03):
                S31_h, S32_h, w_f, hb_f, fnames, base_d = get_fit(base_key, base_X, bname, lam)
                if g3_mode == "t1":
                    S31_p = build_v9_pre_em(S31_h, g3B["s31_v8hub_top20"], g3B["s31_v8hub_logits"], g3B["s31_v8hub_Sv6_20"])
                    S32_p = build_v9_pre_em(S32_h, g3B["s32_v8hub_top20"], g3B["s32_v8hub_logits"], g3B["s32_v8hub_Sv6_20"])
                elif g3_mode == "dual_v10":
                    S31_p = build_dual_g3_pre_em(
                        S31_h,
                        g3T2["s31_v10hub_top30"], g3T2["s31_v10hub_logits"], g3T2["s31_v10hub_Sv6_30"],
                        g3B["s31_v8hub_top20"], g3B["s31_v8hub_logits"], g3B["s31_v8hub_Sv6_20"],
                    )
                    S32_p = build_dual_g3_pre_em(
                        S32_h,
                        g3T2["s32_v10hub_top30"], g3T2["s32_v10hub_logits"], g3T2["s32_v10hub_Sv6_30"],
                        g3B["s32_v8hub_top20"], g3B["s32_v8hub_logits"], g3B["s32_v8hub_Sv6_20"],
                    )
                else:
                    S31_p, S32_p = S31_h, S32_h
                pre_cands.append((float(rr(S31_p, splits["s31"].ans).mean()), bname, lam, S31_p, S32_p, w_f, hb_f, fnames, base_d))
        pre_cands.sort(key=lambda x: x[0], reverse=True)
        top2_pre = set((x[1], x[2]) for x in pre_cands[:2])
        top3_pre = set((x[1], x[2]) for x in pre_cands[:3])
        gkeys_list = list(graphs_map.keys())
        primary_g = gkeys_list[0]
        has_em = any(v is not None for v in graphs_map.values())
        for _, bname, lam, S31_p, S32_p, w_f, hb_f, fnames, base_d in pre_cands:
            if has_em and (bname, lam) not in top3_pre:
                continue
            for gkey, gmap in graphs_map.items():
                if gkey != primary_g and (bname, lam) not in top2_pre:
                    continue
                if gmap is None:
                    S31_e, S32_e = S31_p, S32_p
                elif g3_mode == "dual_v10":
                    S31_e = apply_iter_em(S31_p, gmap["s31"], tau=0.20, conf_thr=0.75, gamma=4.5, n_iters=2)
                    S32_e = apply_iter_em(S32_p, gmap["s32"], tau=0.20, conf_thr=0.75, gamma=4.5, n_iters=2)
                else:
                    S31_e = apply_loo_soft_em_safe(S31_p, gmap["s31"], tau=tau, conf_thr=thr, weight=1.0, gamma=gm)
                    S32_e = apply_loo_soft_em_safe(S32_p, gmap["s32"], tau=tau, conf_thr=thr, weight=1.0, gamma=gm)

                rk31 = rr(S31_e, splits["s31"].ans)
                rk32 = rr(S32_e, splits["s32"].ans)
                m31 = metrics_vs_ref(rk31, ref_rk["s31"], splits["s31"], metas["s31"], mult_masks["s31"], S=S31_e, do_boot=False)
                m32 = metrics_vs_ref(rk32, ref_rk["s32"], splits["s32"], metas["s32"], mult_masks["s32"], S=S32_e, do_boot=False)
                ck = f"{bname}|lam={lam}|g={gkey}"
                rec = dict(
                    bundle=bname, feat_names=fnames, lam=lam, gkey=gkey,
                    w_seq3=w_f[base_d:].tolist(),
                    w_old_seq=(w_f[8:12].tolist() if has_old_seq2 else []),
                    hub=[float(hb_f[0]), float(hb_f[1])],
                    s31=m31, s32=m32,
                )
                all_cands[ck] = rec
                if m31["all"] > best_s31:
                    best_s31 = m31["all"]
                    best_cfg = ck
                    best_out = rec
                    best_S31, best_S32 = S31_e, S32_e
        best_out["s31"] = metrics_vs_ref(rr(best_S31, splits["s31"].ans), ref_rk["s31"], splits["s31"], metas["s31"], mult_masks["s31"], S=best_S31, do_boot=True)
        best_out["s32"] = metrics_vs_ref(rr(best_S32, splits["s32"].ans), ref_rk["s32"], splits["s32"], metas["s32"], mult_masks["s32"], S=best_S32, do_boot=True)
        b32 = best_out["s32"]
        say(f"  [{suite_name:26s} vs {ref_name:16s}] WINNER={best_cfg}")
        say(f"     s31-OOF: {best_out['s31']['all']:.4f} (d={best_out['s31']['d']:+.4f}+/-{best_out['s31']['se']:.4f}, cz={best_out['s31']['cz']:+.2f})")
        say(
            f"     s32-FRZ: {b32['all']:.4f} (d={b32['d']:+.4f}+/-{b32['se']:.4f}, cz={b32['cz']:+.2f}, "
            f"CI95=[{b32['boot_ci95'][0]:+.4f},{b32['boot_ci95'][1]:+.4f}], P>0={b32['boot_p_pos']:.3f}, "
            f"W/L={b32['wins']}/{b32['losses']}[{b32['win_rate_nz']*100:.1f}%], "
            f"t1={b32['top1']:.4f}, HD0={b32['nohd']:.4f}, n1={b32['n1']:.4f}[{b32['dn1']:+.4f}], lo={b32['n1_lo']:.4f}[{b32['dn1_lo']:+.4f}])"
        )
        say(f"     w_seq3={np.round(best_out['w_seq3'], 3).tolist()} | w_old_seq2={np.round(best_out['w_old_seq'], 3).tolist()}")
        paired_results[suite_name] = dict(winner_key=best_cfg, winner=best_out, all=all_cands)

    # --- NO-EM (ZERO TRANSDUCTIVE LEAKAGE) SUITES ---
    say("\n  --- [A] PURE NO-EM SUITES (Zero Transductive EM Leakage) ---")
    eval_suite("NOEM_v6+SeqNet3", "v6", X_v6, baselines_r["v6"], "v6", {"no_em": None}, g3_mode="none")
    eval_suite("NOEM_v8_hub+SeqNet3", "v8", X_v8, baselines_r["v8_hub_noem"], "v8_hub_noem", {"no_em": None}, g3_mode="none")
    eval_suite("NOEM_v8_replace_seq2", "v8_ns2", X_v8_noseq2, baselines_r["v8_hub_noem"], "v8_hub_noem", {"no_em": None}, g3_mode="none", has_old_seq2=False)
    eval_suite("NOEM_v9_pre+SeqNet3", "v8", X_v8, baselines_r["v9_pre_noem"], "v9_pre_noem", {"no_em": None}, g3_mode="t1")
    eval_suite("NOEM_v10_hub+SeqNet3", "v10", X_v10, baselines_r["v10_hub_noem"], "v10_hub_noem", {"no_em": None}, g3_mode="none")
    eval_suite("NOEM_v10_dualG3+SeqNet3", "v10", X_v10, baselines_r["v10_dual_g3_noem"], "v10_dual_g3_noem", {"no_em": None}, g3_mode="dual_v10")

    # Post-add directly on top of frozen No-EM v10_dual_g3 (zero EM leakage)
    best_noem_add_s31 = -1.0
    best_noem_add_rec = None
    best_noem_S31 = best_noem_S32 = None
    for s3_name, s3_pair in [
        ("ENS_mix_cb", (all_scores["ENS_concat"]["s31"]["mix_cb"], all_scores["ENS_concat"]["s32"]["mix_cb"])),
        ("CL_COMP", (S_cl["s31"], S_cl["s32"])),
    ]:
        Z31_b, Z32_b = zrow(S_v10dual_pre["s31"]), zrow(S_v10dual_pre["s32"])
        Z31_s, Z32_s = zrow(s3_pair[0]), zrow(s3_pair[1])
        for alpha in (0.04, 0.08, 0.12, 0.16, 0.20, 0.25):
            S31_c = Z31_b + alpha * Z31_s
            r31_c = float(rr(S31_c, splits["s31"].ans).mean())
            if r31_c > best_noem_add_s31:
                best_noem_add_s31 = r31_c
                best_noem_add_rec = dict(src=s3_name, alpha=alpha)
                best_noem_S31, best_noem_S32 = S31_c, Z32_b + alpha * Z32_s
    m31_na = metrics_vs_ref(rr(best_noem_S31, splits["s31"].ans), baselines_r["v10_dual_g3_noem"]["s31"], splits["s31"], metas["s31"], mult_masks["s31"], S=best_noem_S31, do_boot=True)
    m32_na = metrics_vs_ref(rr(best_noem_S32, splits["s32"].ans), baselines_r["v10_dual_g3_noem"]["s32"], splits["s32"], metas["s32"], mult_masks["s32"], S=best_noem_S32, do_boot=True)
    best_noem_add_rec["s31"], best_noem_add_rec["s32"] = m31_na, m32_na
    paired_results["NOEM_v10_dualG3_postadd+SeqNet3"] = dict(winner_key=f"{best_noem_add_rec['src']}|alpha={best_noem_add_rec['alpha']}", winner=best_noem_add_rec)
    say(
        f"  [{'NOEM_v10_dualG3_postadd':26s} vs {'v10_dual_g3_noem':16s}] WINNER={best_noem_add_rec['src']}|alpha={best_noem_add_rec['alpha']} | "
        f"s31={m31_na['all']:.4f} (d={m31_na['d']:+.4f}, cz={m31_na['cz']:+.2f}) | "
        f"s32={m32_na['all']:.4f} (d={m32_na['d']:+.4f}+/-{m32_na['se']:.4f}, cz={m32_na['cz']:+.2f}, "
        f"CI95=[{m32_na['boot_ci95'][0]:+.4f},{m32_na['boot_ci95'][1]:+.4f}], W/L={m32_na['wins']}/{m32_na['losses']}[{m32_na['win_rate_nz']*100:.1f}%])"
    )

    # --- WITH-EM SUITES (Historical Reference Parity) ---
    say("\n  --- [B] WITH-EM SUITES (Historical Reference; note s32 EM cross-q leakage caveat) ---")
    eval_suite("EM_v8_stylo+SeqNet3", "v8", X_v8, baselines_r["v8_stylo_em"], "v8_stylo_em", {"v8": graphs_v8, "v8_s3": graphs_v8_s3}, g3_mode="none")
    eval_suite("EM_v9_stylo_g3+SeqNet3", "v8", X_v8, baselines_r["v9_stylo_g3_em"], "v9_stylo_g3_em", {"v8": graphs_v8, "v8_s3": graphs_v8_s3}, g3_mode="t1")
    eval_suite("EM_v10_em+SeqNet3", "v10", X_v10, baselines_r["v10_em"], "v10_em", {"v10": graphs_v10, "v10_s3": graphs_v10_s3}, g3_mode="none")
    eval_suite("EM_v10_mega_pipe+SeqNet3", "v10", X_v10, baselines_r["v10_mega_em"], "v10_mega_em", {"v10": graphs_v10, "v10_s3": graphs_v10_s3}, g3_mode="dual_v10")

    # Post-EM additive blend directly on top of frozen v10_mega
    best_add_s31 = -1.0
    best_add_rec = None
    best_add_S31 = best_add_S32 = None
    for s3_name, s3_pair in [
        ("ENS_mix_cb", (all_scores["ENS_concat"]["s31"]["mix_cb"], all_scores["ENS_concat"]["s32"]["mix_cb"])),
        ("CL_COMP", (S_cl["s31"], S_cl["s32"])),
    ]:
        Z31_base = zrow(S_v10mega["s31"])
        Z32_base = zrow(S_v10mega["s32"])
        Z31_s3 = zrow(s3_pair[0])
        Z32_s3 = zrow(s3_pair[1])
        for alpha in (0.04, 0.08, 0.12, 0.16, 0.20, 0.25):
            S31_c = Z31_base + alpha * Z31_s3
            r31_c = float(rr(S31_c, splits["s31"].ans).mean())
            if r31_c > best_add_s31:
                best_add_s31 = r31_c
                best_add_rec = dict(src=s3_name, alpha=alpha)
                best_add_S31 = S31_c
                best_add_S32 = Z32_base + alpha * Z32_s3
    m31_add = metrics_vs_ref(rr(best_add_S31, splits["s31"].ans), baselines_r["v10_mega_em"]["s31"], splits["s31"], metas["s31"], mult_masks["s31"], S=best_add_S31, do_boot=True)
    m32_add = metrics_vs_ref(rr(best_add_S32, splits["s32"].ans), baselines_r["v10_mega_em"]["s32"], splits["s32"], metas["s32"], mult_masks["s32"], S=best_add_S32, do_boot=True)
    best_add_rec["s31"] = m31_add
    best_add_rec["s32"] = m32_add
    paired_results["EM_v10_mega_postadd+SeqNet3"] = dict(winner_key=f"{best_add_rec['src']}|alpha={best_add_rec['alpha']}", winner=best_add_rec)
    say(
        f"  [{'EM_v10_mega_postadd':26s} vs {'v10_mega_em':16s}] WINNER={best_add_rec['src']}|alpha={best_add_rec['alpha']} | "
        f"s31={m31_add['all']:.4f} (d={m31_add['d']:+.4f}, cz={m31_add['cz']:+.2f}) | "
        f"s32={m32_add['all']:.4f} (d={m32_add['d']:+.4f}+/-{m32_add['se']:.4f}, cz={m32_add['cz']:+.2f}, "
        f"CI95=[{m32_add['boot_ci95'][0]:+.4f},{m32_add['boot_ci95'][1]:+.4f}], W/L={m32_add['wins']}/{m32_add['losses']}[{m32_add['win_rate_nz']*100:.1f}%])"
    )

    eval_json = dict(
        baselines={nm: dict(s31=float(rk["s31"].mean()), s32=float(rk["s32"].mean()),
                            s31_top1=top1_acc(baselines_S[nm]["s31"], splits["s31"].ans),
                            s32_top1=top1_acc(baselines_S[nm]["s32"], splits["s32"].ans))
                   for nm, rk in baselines_r.items()},
        emb_parity=score_meta["emb_parity"],
        score_parity=score_parity,
        legacy_seqnet2=legacy_s2,
        standalone=standalone_summary,
        corrs_s32=corrs_s32,
        inter_seq3_corr=inter_seq3_corr,
        cl_comp_pairs=score_meta["cl_comp_pairs"],
        cl_comp_weights=score_meta["cl_comp_weights"],
        paired=paired_results,
        exported_files=score_meta["exported_files"],
    )
    p_json = os.path.join(args.out_dir, "eval_results.json")
    with open(p_json, "w") as f:
        json.dump(eval_json, f, indent=2)
    say(f"Phase EVAL complete! Saved {p_json} ({os.path.getsize(p_json)/1e3:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", default=os.path.join(REPO_ROOT, ".bot/artifacts/exp-seqnet3"))
    ap.add_argument("--tags", nargs="+", default=["seq3_ecapa_conf", "seq3_colorinv_grl", "seq3_bigru_attn"])
    ap.add_argument("--phase", default="all", choices=["score", "eval", "all"])
    ap.add_argument("--score_only", nargs="+", default=None)
    ap.add_argument("--score_splits", nargs="+", default=None)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--fit_only", nargs="+", default=None)
    ap.add_argument("--max_new", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    assets = ValAssets(rerank_cache)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(rerank_cache, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(rerank_cache, "cache32.npz")),
    }
    val_games = assets.vg.astype(np.int32)
    val_scol = assets.scol[val_games].astype(np.int64)
    val_hd = assets.hd[val_games].astype(np.int64)
    g2r_val = np.full(assets.n_all, -1, dtype=np.int32)
    g2r_val[val_games] = np.arange(len(val_games), dtype=np.int32)

    if args.phase in ("score", "all"):
        run_phase_score(args, say, assets, splits, val_games, val_scol, val_hd, g2r_val)
    if args.phase in ("eval", "all"):
        run_phase_eval(args, say, assets, splits, val_games)


if __name__ == "__main__":
    main()
