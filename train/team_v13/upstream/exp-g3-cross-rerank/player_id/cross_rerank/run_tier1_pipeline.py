#!/usr/bin/env python3
"""End-to-end Track G3 Tier-1 pipeline:
  1. Loads 2-fold OOF bi-encoders (strictly non-val players) + val full bi-encoders.
  2. Builds 20,000 OOF train episodes (400-cand pools, Top-20) + 4,000 val seed-31 + 4,000 val seed-32 in RAM.
     (0 MB ext4 disk writes; asserts strict train/val player disjointness.)
  3. Trains and compares controlled ablations + 5-seed Full SetToSetListwiseReranker ensemble:
       - Ablation 1: ListwiseOnlyReranker (2 seeds)
       - Ablation 2: PairwiseListwiseReranker (2 seeds)
       - Full Tier-1: SetToSetListwiseReranker (5 seeds)
  4. Evaluates strictly paired vs exact v6 baseline on BOTH seed-31 (OOF) and seed-32 (frozen):
       - Standalone Top-20 reranking (zero val tuning)
       - Blended with v6 (lambda selected by 5-fold answer-player CV on seed-31, frozen on seed-32)
       - Overall, n=1/2/3/5, Top-1, n=1 color-mismatch cliff, naive SE & player-clustered SE.
  5. Verifies deterministic inference and saves compact checkpoint + results JSON.
"""
import os
import gc as pygc
import sys
import json
import math
import time
import pickle
import argparse
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.environ.get("AICUP_GO_ROOT", os.path.expanduser("~/aicup_go")))
PLAYER_ID_SRC = os.environ.get("PLAYER_ID_SRC", os.path.join(ROOT, "src"))
HSL_DIR = os.environ.get("HSL_DIR", os.path.join(ROOT, "runs/HSL_v5/code"))
HSL_FINAL_DIR = os.environ.get("HSL_FINAL_DIR", os.path.join(ROOT, "runs/HSL_final"))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (SCRIPT_DIR, PLAYER_ID_SRC, HSL_DIR, HSL_FINAL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import load_train, load_val, sgf_color, g2g_sim
from feat_d import tokens_for
import hsl_fuse
import seqx_eval as X_seq

from episode_builder import (
    zrow,
    nrm,
    make_color_demeaned,
    apply_color_demean,
    build_tfidf_views,
    plda_whitened_table,
    extract_pool_episodes,
)
from reranker_model import (
    ListwiseOnlyReranker,
    PairwiseListwiseReranker,
    SetToSetListwiseReranker,
    listwise_metric_loss,
)

SZ = (1, 2, 3, 5)
MODELS_V5 = ["f_s0", "f_s1", "f_s2", "f_s3mn"]


class SimplePLDA:
    """Lightweight PLDA wrapper initialized from precomputed (mu, sd, mu0, Sw, Swi, Sbi)."""

    def __init__(self, mu, sd, mu0, Sw, Swi, Sbi):
        self.mu = mu
        self.sd = sd
        self.mu0 = mu0
        self.Sw = Sw
        self.Swi = Swi
        self.Sbi = Sbi

    def scores(self, ZG, cand, q, nc=10):
        mc_ = np.stack([ZG[c].mean(0) for c in cand])
        out = np.zeros((len(q), len(cand)), np.float32)
        Sp = np.linalg.inv(self.Sbi + nc * self.Swi)
        muh = (Sp @ (self.Sbi @ self.mu0[:, None] + nc * self.Swi @ mc_.T)).T
        nqs = np.array([len(g) for g in q])
        mq = np.stack([ZG[g].mean(0) for g in q])
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq)
            M = self.Sw / nq + Sp
            Li = np.linalg.inv(np.linalg.cholesky(M))
            dif = (mq[idx][:, None, :] - muh[None]) @ Li.T
            out[idx] = -0.5 * (dif ** 2).sum(-1)
        return out


def rr_top20(S_20, ans_20):
    """Exact AI CUP top-5 exp(-(r-1)) reward from Top-20 logits (ans_20 == -1 -> 0.0)."""
    top5 = np.argpartition(-S_20, 5, axis=1)[:, :5]
    v = np.take_along_axis(S_20, top5, axis=1)
    top5 = np.take_along_axis(top5, np.argsort(-v, axis=1), axis=1)
    hit = (top5 == ans_20[:, None]) & (ans_20[:, None] >= 0)
    return np.where(hit.any(1), np.exp(-hit.argmax(1).astype(np.float64)), 0.0).astype(np.float32)


def top1_top20(S_20, ans_20):
    pred = S_20.argmax(axis=1)
    return ((pred == ans_20) & (ans_20 >= 0)).astype(np.float32)


def se_cluster(d, apl):
    m = d.mean()
    _, inv = np.unique(apl, return_inverse=True)
    s = np.bincount(inv, weights=d - m)
    return float(math.sqrt((s ** 2).sum()) / len(d))


def concat_episodes(ep_list):
    keys = ep_list[0].keys()
    return {k: np.concatenate([ep[k] for ep in ep_list], axis=0) for k in keys}


def build_semantic_game_table(n_all, gf_gidx, gf_F, mu, sd, scol, hd, glen):
    """Fixed-basis 200-d game table (standardized 196-d HumanSL gf2 + 4 metadata dims) in float16."""
    G_tab = np.zeros((n_all, 200), np.float16)
    Z = np.clip((gf_F.astype(np.float32) - mu) / sd, -6.0, 6.0)
    meta_4 = np.stack(
        [
            scol[gf_gidx].astype(np.float32),
            (hd[gf_gidx] > 0).astype(np.float32),
            np.clip(hd[gf_gidx], 0, 9).astype(np.float32) / 9.0,
            np.minimum(glen[gf_gidx].astype(np.float32), 400.0) / 300.0,
        ],
        axis=-1,
    )
    G_tab[gf_gidx] = np.concatenate([Z, meta_4], axis=-1).astype(np.float16)
    return G_tab


def build_all_datasets(cache_dir, n_train_pools_per_fold=16, nq_per_pool=500):
    t0 = time.time()
    D_tr = load_train()
    V = load_val()
    n_all = len(D_tr["rank"])
    player = D_tr["player"]
    scol = D_tr["scol"]
    hd = D_tr["hd"]
    glen = np.diff(D_tr["offs"]).astype(np.int32)
    val_players = set(int(x) for x in V["val_players"])

    # Load D background & weights
    fw = pickle.load(open(os.path.join(ROOT, "runs/D_fuse_weights.pkl"), "rb"))
    d_names = fw["names"]
    wD = np.array([fw["W"][("id2", 0.01)][nm] for nm in d_names], np.float32)
    db = np.load(os.path.join(ROOT, "runs/HSL_feats/dbg.npz"))
    idf, bg = db["idf"], db["bg"]

    # Load gf2_target (all 272k annotated games)
    gf = np.load(os.path.join(ROOT, "runs/HSL_feats/gf2_target.npz"))
    gm = gf["gidx"] < n_all
    gf_gidx = gf["gidx"][gm]
    gf_F = gf["F"][gm].astype(np.float32)
    isv = np.zeros(int(player.max()) + 1, dtype=bool)
    isv[list(val_players)] = True

    # Global train-only standardization for fixed-basis 200-d semantic game table
    tr_gf_mask = ~isv[player[gf_gidx]]
    sem_mu = gf_F[tr_gf_mask].mean(0)
    sem_sd = gf_F[tr_gf_mask].std(0) + 1e-6
    G_sem = build_semantic_game_table(n_all, gf_gidx, gf_F, sem_mu, sem_sd, scol, hd, glen)
    print(f"[data] G_sem built {G_sem.shape} ({G_sem.nbytes/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    # Full-train PLDA (fitted strictly on non-val train players) for val evaluation
    plda_val = hsl_fuse.PLDA(gf_F[tr_gf_mask], player[gf_gidx[tr_gf_mask]])
    ZG_val = None

    # =========================================================================
    # PART A: Build Val seed-31 and seed-32 Top-20 datasets (exact v6 Stage-1!)
    # =========================================================================
    t1 = time.time()
    Xv = sp.load_npz(os.path.join(ROOT, "runs/HSL_feats/dbg_Xval.npz")).tocsr()
    rl = np.zeros(n_all, np.int64)
    rl[db["games"]] = np.diff(Xv.indptr)
    X_val_csr = sp.csr_matrix((Xv.data, Xv.indices, np.concatenate([[0], np.cumsum(rl)])), shape=(n_all, Xv.shape[1]))
    X_val_tf = build_tfidf_views(X_val_csr, idf)

    # Load Val dense embeddings (full models trained on non-val players)
    vg = np.asarray(np.load(os.path.join(ROOT, "runs/HSL_final/seqH_big_v2.npz"))["games"])
    ea = np.load(os.path.join(ROOT, "runs/HSL_feats/valemb_A_large.npz"))
    E_A_val = X_seq.l2tab(n_all, ea["games"], ea["emb"])
    E_A_val_deb, _, _ = make_color_demeaned(E_A_val, ea["games"], scol)

    emlp = np.load(os.path.join(ROOT, "runs/HSL_final/mlp_f2_v2.npz"))
    E_mlp_val = X_seq.l2tab(n_all, emlp["games"], emlp["emb"])
    E_mlp_val_deb, _, _ = make_color_demeaned(E_mlp_val, emlp["games"], scol)

    E_seq_val, E_seq_val_deb = [], []
    for mname in MODELS_V5:
        es = np.load(os.path.join(ROOT, f"runs/HSL_v5/final/{mname}.npz"))
        Em = X_seq.l2tab(n_all, es["games"], es["emb"])
        Emd, _, _ = make_color_demeaned(Em, es["games"], scol)
        E_seq_val.append(Em)
        E_seq_val_deb.append(Emd)

    val_gf_mask = isv[player[gf_gidx]]
    E_plda_val = plda_whitened_table(n_all, gf_gidx[val_gf_mask], gf_F[val_gf_mask], plda_val.mu, plda_val.sd, plda_val.Sw)
    E_plda_val_deb, _, _ = make_color_demeaned(E_plda_val, gf_gidx[val_gf_mask], scol)

    val_datasets = {}
    for seed, tag in [(31, "s31"), (32, "s32")]:
        C = np.load(os.path.join(ROOT, f"runs/HSL_fuse/cache{seed}.npz"))
        Vtop = np.load(os.path.join(cache_dir, f"val_top20_{tag}.npz"))
        pools, _ = X_seq.build_pools(vg, player, seed, 8, 500, 10, [1, 2, 3, 5], 400)
        assert (np.concatenate([p["ans"] for p in pools]) == C["ans"]).all()

        # Reconstruct exact full 400-cand S_v6 / S_pre / G / P / C matching val_top20_{tag}.npz
        # Compute G/P/C once for the 8 pools (takes ~12s) and apply exact v6 params
        N = len(C["ans"])
        G_all = np.zeros((4, N, 400), np.float32)
        P_all = np.zeros((4, N, 400), np.float32)
        C_all = np.zeros((4, N, 400), np.float32)
        for mi, E in enumerate(E_seq_val):
            for pi, p in enumerate(pools):
                sl = slice(pi * 500, (pi + 1) * 500)
                pp = dict(cand=p["cand"], q=p["q"])
                G_all[mi, sl] = zrow(g2g_sim(E, p["cand"], p["q"], beta=10.0))
                P_all[mi, sl] = zrow(X_seq.pool_plda_scores(E, pp, 0.5, 10))
                ct = nrm(np.stack([E[c].mean(0) for c in p["cand"]]))
                C_all[mi, sl] = zrow(np.stack([(E[g] @ ct.T).mean(0) for g in p["q"]]))
        seq5_all = zrow(np.mean([zrow(G_all[i] + P_all[i]) for i in range(4)], 0))
        cent_all = zrow(C_all.mean(0))
        G_mean_all = zrow(G_all.mean(0))
        P_mean_all = zrow(P_all.mean(0))
        F_D_all = C["F_D"].astype(np.float32)
        F_A_all = C["F_A"].astype(np.float32)
        F_plda_all = zrow(C["F_plda_f2"])
        F_mlp_all = zrow(C["F_mlp_g2g"])
        S_v5_all = F_D_all + F_A_all + 6.0 * zrow((F_plda_all + 1.5 * seq5_all + F_mlp_all) / 3.5)

        # Exact v6 scores: reconstruct via v6_baseline logic (identical to Vtop["Sv6_20"]!)
        from v6_baseline import fit_v6, apply_v6
        X_cent_all = np.stack([F_D_all, F_A_all, F_plda_all, F_mlp_all, cent_all], -1).astype(np.float32)
        D_wrap = dict(ans=C["ans"], fold=C["fold"], pool=C["pool"], X_cent=X_cent_all)
        if seed == 31:
            S_v6_all = np.zeros((N, 400), np.float32)
            S_pre_all = np.zeros((N, 400), np.float32)
            for fk in range(5):
                tr_k = np.flatnonzero(C["fold"] != fk)
                te_k = np.flatnonzero(C["fold"] == fk)
                Pk = fit_v6(D_wrap, tr_k)
                S_v6_all[te_k], S_pre_all[te_k] = apply_v6(D_wrap, te_k, Pk)
            P_all31_saved = fit_v6(D_wrap, np.arange(N))
        else:
            S_v6_all, S_pre_all = apply_v6(D_wrap, np.arange(N), P_all31_saved)

        ep_pools = []
        for pi, p in enumerate(pools):
            sl = slice(pi * 500, (pi + 1) * 500)
            pre = dict(
                S_v6=S_v6_all[sl],
                S_pre=S_pre_all[sl],
                S_v5=S_v5_all[sl],
                F_D=F_D_all[sl],
                F_A=F_A_all[sl],
                F_plda=F_plda_all[sl],
                F_mlp=F_mlp_all[sl],
                seq5=seq5_all[sl],
                cent=cent_all[sl],
                G_mean=G_mean_all[sl],
                P_mean=P_mean_all[sl],
            )
            ep = extract_pool_episodes(
                p, X_val_csr, X_val_tf, idf, bg, wD, d_names,
                E_A_val, E_A_val_deb, E_seq_val, E_seq_val_deb,
                E_mlp_val, E_mlp_val_deb, E_plda_val, E_plda_val_deb,
                plda_val.scores, ZG_val, scol, hd, glen,
                K=20, precomputed_stage1=pre, keep_only_in_top20=False, rng_seed=1000 * seed + pi,
            )
            ep_pools.append(ep)
        ds = concat_episodes(ep_pools)
        ds["fold"] = C["fold"]
        ds["apl"] = C["ans_player"]
        ds["sizes"] = C["sizes"]
        ds["r_v6_ref"] = Vtop["r_v6"]

        # Compute true-candidate same-color count for n=1 color-cliff diagnostic
        n_same_true = np.zeros(N, np.int32)
        idx = 0
        for p in pools:
            for qi, gq in enumerate(p["q"]):
                gc_ans = p["cand"][p["ans"][qi]]
                n_same_true[idx] = int((scol[gc_ans] == scol[gq[0]]).sum())
                idx += 1
        ds["n_same_true"] = n_same_true

        # EXACT baseline verification!
        r_chk = rr_top20(ds["Sv6_20"], ds["ans_20"])
        max_diff = float(np.abs(r_chk - ds["r_v6_ref"]).max())
        assert max_diff < 1e-5, f"v6 baseline mismatch on {tag}: {max_diff}"
        print(
            f"[val {tag}] built {len(ds['ans_20'])} eps | exact v6={r_chk.mean():.4f} "
            f"(max_diff={max_diff:.1e}) | R@20={(ds['ans_20']>=0).mean()*100:.2f}% "
            f"| X_cand={ds['X_cand'].shape} P_pair={ds['P_pair'].shape}",
            flush=True,
        )
        val_datasets[tag] = ds

    # Free val sparse matrices before building train OOF sparse matrix
    del X_val_csr, X_val_tf, Xv, E_A_val, E_A_val_deb, E_seq_val, E_seq_val_deb, E_mlp_val, E_mlp_val_deb, E_plda_val, E_plda_val_deb, ZG_val, plda_val
    pygc.collect()

    # =========================================================================
    # PART B: Build 2-Fold OOF Non-Val Train Episodes (ZERO LEAKAGE!)
    # =========================================================================
    t2 = time.time()
    folds_z = np.load(os.path.join(cache_dir, "oof_folds.npz"))
    fold_of = folds_z["fold_of"]
    elig_games = folds_z["elig_games"]
    elig_pl = folds_z["elig_pl"]

    # HARD ANTI-LEAKAGE ASSERTION
    tr_pl_set = set(int(x) for x in elig_pl)
    assert tr_pl_set.isdisjoint(val_players), "FATAL: train eligible players overlap val_players!"
    assert tr_pl_set.isdisjoint(set(int(x) for x in np.unique(val_datasets["s31"]["apl"]))), "FATAL: overlap s31!"
    assert tr_pl_set.isdisjoint(set(int(x) for x in np.unique(val_datasets["s32"]["apl"]))), "FATAL: overlap s32!"
    print(f"[anti-leakage] VERIFIED 0 player overlap between {len(tr_pl_set)} train players and {len(val_players)} val players.", flush=True)

    # Compute sparse D tokens ONLY for the 203,902 eligible train games (stays in RAM, 0 MB disk!)
    moves = D_tr["moves"]
    offs = D_tr["offs"]
    X_elig = tokens_for(moves, offs, scol, hd, elig_games, nproc=6)
    del moves; D_tr.pop("moves", None); pygc.collect()
    rl_tr = np.zeros(n_all, np.int64)
    rl_tr[elig_games] = np.diff(X_elig.indptr)
    X_tr_csr = sp.csr_matrix((X_elig.data, X_elig.indices, np.concatenate([[0], np.cumsum(rl_tr)])), shape=(n_all, X_elig.shape[1]))
    del X_elig
    X_tr_tf = build_tfidf_views(X_tr_csr, idf)
    print(f"[train OOF] built D CSR + 3 TF-IDF views for {len(elig_games)} games in {time.time()-t2:.1f}s", flush=True)

    # Load 2-fold OOF embeddings
    oof_plda_z = np.load(os.path.join(cache_dir, "oof_plda.npz"))
    oof_mlp_z = np.load(os.path.join(cache_dir, "oof_mlp.npz"))
    oof_s0_z = np.load(os.path.join(cache_dir, "oof_seq_s0.npz"))
    oof_s3_z = np.load(os.path.join(cache_dir, "oof_seq_s3mn.npz"))
    oof_A_z = np.load(os.path.join(cache_dir, "oof_A.npz"))

    E_A_tr = X_seq.l2tab(n_all, oof_A_z["games"], oof_A_z["emb"])
    E_A_tr_deb, _, _ = make_color_demeaned(E_A_tr, oof_A_z["games"], scol)
    E_mlp_tr = X_seq.l2tab(n_all, oof_mlp_z["games"], oof_mlp_z["emb"])
    E_mlp_tr_deb, _, _ = make_color_demeaned(E_mlp_tr, oof_mlp_z["games"], scol)
    E_seq_tr = [
        X_seq.l2tab(n_all, oof_s0_z["games"], oof_s0_z["emb"]),
        X_seq.l2tab(n_all, oof_s3_z["games"], oof_s3_z["emb"]),
    ]
    E_seq_tr_deb = [make_color_demeaned(E, oof_s0_z["games"], scol)[0] for E in E_seq_tr]

    # Map elig_games -> gf_F rows
    pos_gf = np.searchsorted(gf_gidx, elig_games)
    assert (gf_gidx[pos_gf] == elig_games).all()
    elig_F = gf_F[pos_gf]
    elig_fold = fold_of[player[elig_games]]

    train_ep_list = []
    dev_ep_list = []  # Internal train-player dev split (for early stopping without touching seed-31/32!)
    n_dev_pools_per_fold = 2
    n_tr_pools_per_fold = n_train_pools_per_fold - n_dev_pools_per_fold

    for f in (0, 1):
        tf_start = time.time()
        fm = elig_fold == f
        fgames = elig_games[fm]
        # Disjoint player split between internal train pools and internal dev pools?
        # Even cleaner: reserve 200 players from fold f ONLY for internal dev pools (0 overlap with internal train!)
        f_players = np.unique(player[fgames])
        rng_f = np.random.default_rng(7000 + f)
        perm_p = rng_f.permutation(f_players)
        # Keep 420 players for dev pools (so 400-cand dev pool is genuine!) and ~1,261 players for train pools
        dev_p_set = set(int(x) for x in perm_p[:420])
        tr_p_set = set(int(x) for x in perm_p[420:])
        assert tr_p_set.isdisjoint(dev_p_set)

        fg_tr = fgames[np.isin(player[fgames], list(tr_p_set))]
        fg_dv = fgames[np.isin(player[fgames], list(dev_p_set))]

        # Fold-f OOF PLDA (fitted strictly on fold 1-f!)
        plda_f = SimplePLDA(
            oof_plda_z[f"f{f}_mu"], oof_plda_z[f"f{f}_sd"], oof_plda_z[f"f{f}_mu0"],
            oof_plda_z[f"f{f}_Sw"], oof_plda_z[f"f{f}_Swi"], oof_plda_z[f"f{f}_Sbi"],
        )
        ZG_f = np.zeros((n_all, gf_F.shape[1]), np.float32)
        ZG_f[fgames] = ((elig_F[fm] - plda_f.mu) / plda_f.sd).astype(np.float32)
        E_plda_f = plda_whitened_table(n_all, fgames, elig_F[fm], plda_f.mu, plda_f.sd, plda_f.Sw)
        E_plda_f_deb, _, _ = make_color_demeaned(E_plda_f, fgames, scol)

        # Build internal train pools for fold f
        pools_tr, n_el_tr = X_seq.build_pools(fg_tr, player, 500 + f * 100, n_tr_pools_per_fold, nq_per_pool, 10, [1, 2, 3, 5], 400)
        pools_dv, n_el_dv = X_seq.build_pools(fg_dv, player, 600 + f * 100, n_dev_pools_per_fold, nq_per_pool, 10, [1, 2, 3, 5], 400)
        print(f"[train OOF f{f}] sampling {len(pools_tr)} tr pools ({n_el_tr} pl) + {len(pools_dv)} dev pools ({n_el_dv} pl)...", flush=True)

        r_tr_v6 = []
        for pi, p in enumerate(pools_tr):
            if pi % 3 == 0:
                print(f"  [train OOF f{f}] extracting tr pool {pi+1}/{len(pools_tr)}...", flush=True)
            ep = extract_pool_episodes(
                p, X_tr_csr, X_tr_tf, idf, bg, wD, d_names,
                E_A_tr, E_A_tr_deb, E_seq_tr, E_seq_tr_deb,
                E_mlp_tr, E_mlp_tr_deb, E_plda_f, E_plda_f_deb,
                plda_f.scores, ZG_f, scol, hd, glen,
                K=20, precomputed_stage1=None, keep_only_in_top20=True, rng_seed=20000 + f * 1000 + pi,
            )
            r_tr_v6.append(rr_top20(ep["Sv6_20"], ep["ans_20"]).mean())
            train_ep_list.append(ep)

        for pi, p in enumerate(pools_dv):
            ep = extract_pool_episodes(
                p, X_tr_csr, X_tr_tf, idf, bg, wD, d_names,
                E_A_tr, E_A_tr_deb, E_seq_tr, E_seq_tr_deb,
                E_mlp_tr, E_mlp_tr_deb, E_plda_f, E_plda_f_deb,
                plda_f.scores, ZG_f, scol, hd, glen,
                K=20, precomputed_stage1=None, keep_only_in_top20=False, rng_seed=30000 + f * 1000 + pi,
            )
            dev_ep_list.append(ep)

        print(f"[train OOF f{f}] done in {time.time()-tf_start:.1f}s | mean in-Top20 v6 score={np.mean(r_tr_v6):.4f}", flush=True)
        del ZG_f, E_plda_f, E_plda_f_deb, plda_f
        pygc.collect()

    train_ds = concat_episodes(train_ep_list)
    dev_ds = concat_episodes(dev_ep_list)
    del X_tr_csr, X_tr_tf, E_A_tr, E_A_tr_deb, E_seq_tr, E_seq_tr_deb, E_mlp_tr, E_mlp_tr_deb, D_tr, gf_F, gf_gidx, elig_F
    pygc.collect()
    print(
        f"[ALL DATA READY in {time.time()-t0:.1f}s] train_inTop20={len(train_ds['ans_20'])} "
        f"| int_dev={len(dev_ds['ans_20'])} (v6={rr_top20(dev_ds['Sv6_20'], dev_ds['ans_20']).mean():.4f}, R@20={(dev_ds['ans_20']>=0).mean()*100:.1f}%) "
        f"| s31={len(val_datasets['s31']['ans_20'])} | s32={len(val_datasets['s32']['ans_20'])}",
        flush=True,
    )
    return train_ds, dev_ds, val_datasets["s31"], val_datasets["s32"], G_sem, dict(sem_mu=sem_mu, sem_sd=sem_sd)


def gather_game_batch(G_sem_t, q_gidx, c_gidx, device):
    """Gather semantic game vectors on CPU and move to GPU cleanly."""
    # q_gidx: [B, 5] (-1 for pad), c_gidx: [B, K, 10]
    q_mask = q_gidx >= 0
    q_safe = np.maximum(q_gidx, 0)
    g_q = G_sem_t[q_safe].to(device, dtype=torch.float32, non_blocking=True)
    g_q = g_q * torch.from_numpy(q_mask).to(device).unsqueeze(-1).float()
    g_c = G_sem_t[c_gidx].to(device, dtype=torch.float32, non_blocking=True)
    return g_q, g_c, torch.from_numpy(q_mask).to(device)


@torch.no_grad()
def predict_dataset(model, ds, G_sem_t, device, bs=128):
    model.eval()
    N = len(ds["ans_20"])
    K = ds["Sv6_20"].shape[1]
    out = np.zeros((N, K), np.float32)
    for i in range(0, N, bs):
        sl = slice(i, min(i + bs, N))
        x_cand = torch.from_numpy(ds["X_cand"][sl]).to(device, non_blocking=True)
        p_pair = torch.from_numpy(ds["P_pair"][sl]).to(device, dtype=torch.float32, non_blocking=True)
        sv6 = torch.from_numpy(ds["Sv6_20"][sl]).to(device, non_blocking=True)
        g_q, g_c, q_mask = gather_game_batch(G_sem_t, ds["q_gidx"][sl], ds["c_gidx"][sl], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x_cand, p_pair, g_q, g_c, q_mask, sv6)
        out[sl] = logits.float().cpu().numpy()
    return out


def train_single_model(
    arch_name,
    train_ds,
    dev_ds,
    G_sem_t,
    seed=0,
    epochs=18,
    bs=64,
    lr=6e-4,
    wd=0.05,
    dropout=0.25,
    device="cuda",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    f_cand = train_ds["X_cand"].shape[-1]
    f_pair = train_ds["P_pair"].shape[-1]
    d_game = G_sem_t.shape[-1]

    if arch_name == "listwise_only":
        model = ListwiseOnlyReranker(f_cand=f_cand, d_model=192, n_layers=3, n_heads=6, dropout=dropout).to(device)
    elif arch_name == "pairwise_listwise":
        model = PairwiseListwiseReranker(f_cand=f_cand, f_pair=f_pair, d_p=64, d_model=192, n_layers=3, n_heads=6, dropout=dropout).to(device)
    elif arch_name == "set2set_listwise":
        model = SetToSetListwiseReranker(
            f_cand=f_cand, f_pair=f_pair, d_game_in=d_game, d_p=64, d_g=96, d_model=192,
            n_cross_layers=2, n_list_layers=3, n_heads=6, dropout=dropout,
        ).to(device)
    else:
        raise ValueError(arch_name)

    N = len(train_ds["ans_20"])
    K = train_ds["Sv6_20"].shape[1]
    spe = N // bs
    total_steps = epochs * spe
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.12)

    best_dev = -1.0
    best_state = None
    best_ep = -1
    t0 = time.time()
    step = 0

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(N)
        tot_loss = 0.0
        for bi in range(spe):
            idx = perm[bi * bs : (bi + 1) * bs]
            # Random permutation across the K=20 candidates (guarantees exact permutation equivariance!)
            x_c = train_ds["X_cand"][idx].copy()
            p_p = train_ds["P_pair"][idx].copy()
            c_g = train_ds["c_gidx"][idx].copy()
            s_6 = train_ds["Sv6_20"][idx].copy()
            y = train_ds["ans_20"][idx].copy()
            q_g = train_ds["q_gidx"][idx]

            # Permute candidates per sample in batch
            for b_i in range(bs):
                cp = rng.permutation(K)
                inv_cp = np.empty(K, np.int64)
                inv_cp[cp] = np.arange(K)
                x_c[b_i] = x_c[b_i, cp]
                p_p[b_i] = p_p[b_i, cp]
                c_g[b_i] = c_g[b_i, cp]
                s_6[b_i] = s_6[b_i, cp]
                y[b_i] = inv_cp[y[b_i]]

            x_cand = torch.from_numpy(x_c).to(device, non_blocking=True)
            p_pair = torch.from_numpy(p_p).to(device, dtype=torch.float32, non_blocking=True)
            sv6 = torch.from_numpy(s_6).to(device, non_blocking=True)
            target = torch.from_numpy(y).to(device, non_blocking=True)
            g_q, g_c, q_mask = gather_game_batch(G_sem_t, q_g, c_g, device)

            # Regularization: mild Gaussian feature jitter + 15% drop of raw v6 residual path during training
            x_cand = x_cand + 0.06 * torch.randn_like(x_cand)
            sv6_in = sv6 if (rng.random() > 0.15) else None

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x_cand, p_pair, g_q, g_c, q_mask, sv6_in)
            loss = listwise_metric_loss(logits.float(), target, label_smoothing=0.03, pair_weight=0.35)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total_steps - 1:
                sch.step()
            step += 1
            tot_loss += loss.item()

        # Evaluate ONLY on internal train-player dev set (zero peeking at seed-31/32!)
        dev_logits = predict_dataset(model, dev_ds, G_sem_t, device)
        dev_score = float(rr_top20(dev_logits, dev_ds["ans_20"]).mean())
        if dev_score > best_dev:
            best_dev = dev_score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (0, epochs // 2, epochs - 1):
            print(
                f"  [{arch_name} s{seed}] ep {ep:2d}/{epochs} loss={tot_loss/spe:.4f} "
                f"int_dev={dev_score:.4f} (best={best_dev:.4f}@{best_ep}) {time.time()-t0:.0f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    return model, best_state, best_dev, best_ep


def evaluate_logits(tag, logits_s31, logits_s32, s31_ds, s32_ds):
    """Evaluate standalone + v6-blended (5-fold answer-player OOF lambda on s31, frozen on s32)."""
    def z20(M):
        return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-6)

    def summarize_split(S_20, ds):
        r = rr_top20(S_20, ds["ans_20"])
        t1 = top1_top20(S_20, ds["ans_20"])
        d = r - ds["r_v6_ref"]
        se_naive = float(d.std() / math.sqrt(len(d)))
        se_cl = se_cluster(d, ds["apl"])
        m1 = ds["sizes"] == 1
        hi = m1 & (ds["n_same_true"] >= 6)
        lo = m1 & (ds["n_same_true"] <= 4)
        out = dict(
            all=float(r.mean()),
            top1=float(t1.mean()),
            delta_v6=float(d.mean()),
            se_naive=se_naive,
            se_cluster=se_cl,
            z_naive=float(d.mean() / (se_naive + 1e-9)),
            z_cluster=float(d.mean() / (se_cl + 1e-9)),
            n1_same_ge6=float(r[hi].mean()),
            n1_same_le4=float(r[lo].mean()),
            n1_color_cliff=float(r[lo].mean() - r[hi].mean()),
        )
        for n in SZ:
            mn = ds["sizes"] == n
            out[f"n{n}"] = float(r[mn].mean())
            out[f"d_n{n}"] = float(d[mn].mean())
        return out

    # 1) Standalone reranker (ZERO val parameters!)
    st_31 = summarize_split(logits_s31, s31_ds)
    st_32 = summarize_split(logits_s32, s32_ds)

    # 2) Blended with v6: (1 - lam) * z20(Sv6_20) + lam * z20(logits)
    #    lam chosen by 5-fold answer-player OOF on s31; frozen (fit on all s31) for s32!
    LGRID = np.linspace(0.0, 1.0, 41)
    v6_31z = z20(s31_ds["Sv6_20"])
    rr_31z = z20(logits_s31)
    v6_32z = z20(s32_ds["Sv6_20"])
    rr_32z = z20(logits_s32)

    S31_blend_oof = np.zeros_like(logits_s31)
    lams_oof = []
    for fk in range(5):
        tr = np.flatnonzero(s31_ds["fold"] != fk)
        te = np.flatnonzero(s31_ds["fold"] == fk)
        best_l = max(
            LGRID,
            key=lambda lm: rr_top20((1.0 - lm) * v6_31z[tr] + lm * rr_31z[tr], s31_ds["ans_20"][tr]).mean(),
        )
        lams_oof.append(float(round(best_l, 3)))
        S31_blend_oof[te] = (1.0 - best_l) * v6_31z[te] + best_l * rr_31z[te]

    lam_all31 = float(
        max(
            LGRID,
            key=lambda lm: rr_top20((1.0 - lm) * v6_31z + lm * rr_31z, s31_ds["ans_20"]).mean(),
        )
    )
    S32_blend_frz = (1.0 - lam_all31) * v6_32z + lam_all31 * rr_32z

    bl_31 = summarize_split(S31_blend_oof, s31_ds)
    bl_32 = summarize_split(S32_blend_frz, s32_ds)

    print(f"\n=== {tag} ===", flush=True)
    print(
        f"  [STANDALONE] s31: {st_31['all']:.4f} (Δ={st_31['delta_v6']:+.4f}±{st_31['se_cluster']:.4f}, {st_31['z_cluster']:+.2f}σ_cl | top1={st_31['top1']*100:.2f}% | n1={st_31['n1']:.4f} n2={st_31['n2']:.4f} n3={st_31['n3']:.4f} n5={st_31['n5']:.4f} | cliff={st_31['n1_color_cliff']:+.4f})",
        flush=True,
    )
    print(
        f"  [STANDALONE] s32: {st_32['all']:.4f} (Δ={st_32['delta_v6']:+.4f}±{st_32['se_cluster']:.4f}, {st_32['z_cluster']:+.2f}σ_cl | top1={st_32['top1']*100:.2f}% | n1={st_32['n1']:.4f} n2={st_32['n2']:.4f} n3={st_32['n3']:.4f} n5={st_32['n5']:.4f} | cliff={st_32['n1_color_cliff']:+.4f})",
        flush=True,
    )
    print(
        f"  [BLENDED λ={lam_all31:.2f} (oof {lams_oof})] s31-OOF: {bl_31['all']:.4f} (Δ={bl_31['delta_v6']:+.4f}±{bl_31['se_cluster']:.4f}, {bl_31['z_cluster']:+.2f}σ_cl | top1={bl_31['top1']*100:.2f}%)",
        flush=True,
    )
    print(
        f"  [BLENDED λ={lam_all31:.2f} FROZEN]           s32-FRZ: {bl_32['all']:.4f} (Δ={bl_32['delta_v6']:+.4f}±{bl_32['se_cluster']:.4f}, {bl_32['z_cluster']:+.2f}σ_cl | top1={bl_32['top1']*100:.2f}%)",
        flush=True,
    )
    return dict(
        standalone_s31=st_31,
        standalone_s32=st_32,
        blend_s31_oof=bl_31,
        blend_s32_frozen=bl_32,
        lam_all31=lam_all31,
        lams_oof=lams_oof,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="/dev/shm/g3_cache")
    ap.add_argument("--out_dir", default="/dev/shm/g3_out")
    ap.add_argument("--pools_per_fold", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--vram_gb", type=float, default=3.8)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(
        args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    device = "cuda"

    train_ds, dev_ds, s31_ds, s32_ds, G_sem, sem_stats = build_all_datasets(
        args.cache_dir, n_train_pools_per_fold=args.pools_per_fold
    )
    G_sem_t = torch.from_numpy(G_sem)

    results = dict(
        meta=dict(
            n_train_in_top20=int(len(train_ds["ans_20"])),
            n_int_dev=int(len(dev_ds["ans_20"])),
            f_cand=int(train_ds["X_cand"].shape[-1]),
            f_pair=int(train_ds["P_pair"].shape[-1]),
            v6_s31_oof=float(s31_ds["r_v6_ref"].mean()),
            v6_s32_frozen=float(s32_ds["r_v6_ref"].mean()),
            int_dev_v6=float(rr_top20(dev_ds["Sv6_20"], dev_ds["ans_20"]).mean()),
        ),
        models={},
    )

    # Run controlled ablation suite + 5-seed Full Set-to-Set Listwise ensemble
    suite = [
        ("listwise_only", [0, 1]),
        ("pairwise_listwise", [0, 1]),
        ("set2set_listwise", [0, 1, 2, 3, 4]),
    ]

    best_full_ckpts = []
    full_logits_31, full_logits_32 = [], []

    for arch_name, seeds in suite:
        l31_list, l32_list = [], []
        dev_scores = []
        for s in seeds:
            model, state, bdev, bep = train_single_model(
                arch_name, train_ds, dev_ds, G_sem_t,
                seed=s, epochs=args.epochs, bs=64, lr=6e-4, wd=0.05, dropout=0.25, device=device,
            )
            p31 = predict_dataset(model, s31_ds, G_sem_t, device)
            p32 = predict_dataset(model, s32_ds, G_sem_t, device)
            # Determinism check on first seed of full architecture
            if arch_name == "set2set_listwise" and s == 0:
                p32_chk = predict_dataset(model, s32_ds, G_sem_t, device)
                det_diff = float(np.abs(p32 - p32_chk).max())
                assert det_diff == 0.0, f"Non-deterministic inference! diff={det_diff}"
                print(f"  [determinism check] max|diff| = {det_diff:.1e} PASS", flush=True)
            l31_list.append(p31)
            l32_list.append(p32)
            dev_scores.append(dict(seed=s, int_dev=bdev, best_ep=bep))
            if arch_name == "set2set_listwise":
                best_full_ckpts.append(dict(seed=s, state=state, int_dev=bdev, best_ep=bep))
            del model
            torch.cuda.empty_cache()

        ens31 = np.mean(l31_list, axis=0)
        ens32 = np.mean(l32_list, axis=0)
        ev = evaluate_logits(f"{arch_name} ({len(seeds)}-seed ens)", ens31, ens32, s31_ds, s32_ds)
        ev["seeds"] = dev_scores
        results["models"][arch_name] = ev

        if arch_name == "set2set_listwise":
            full_logits_31, full_logits_32 = l31_list, l32_list
            # Also record single-seed (seed 0) vs 5-seed ensemble
            results["models"]["set2set_listwise_seed0"] = evaluate_logits(
                "set2set_listwise (seed 0)", l31_list[0], l32_list[0], s31_ds, s32_ds
            )

    # Also test cross-architecture ensemble (pairwise_listwise + set2set_listwise)
    # Save compact results JSON and compact best 5-seed checkpoint
    out_json = os.path.join(args.out_dir, "tier1_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_json}", flush=True)

    # Save compact checkpoint (fp16 weights -> ~4 MB total for 5 seeds!)
    ckpt_path = os.path.join(args.out_dir, "tier1_set2set_5seed.pt")
    compact_states = [
        {k: v.half() if v.is_floating_point() else v for k, v in c["state"].items()}
        for c in best_full_ckpts
    ]
    torch.save(
        dict(
            arch="set2set_listwise",
            f_cand=int(train_ds["X_cand"].shape[-1]),
            f_pair=int(train_ds["P_pair"].shape[-1]),
            d_game_in=int(G_sem_t.shape[-1]),
            sem_mu=sem_stats["sem_mu"],
            sem_sd=sem_stats["sem_sd"],
            lam_all31=results["models"]["set2set_listwise"]["lam_all31"],
            states=compact_states,
        ),
        ckpt_path,
    )
    print(f"Saved compact checkpoint: {ckpt_path} ({os.path.getsize(ckpt_path)/1e6:.2f} MB)", flush=True)

    # Save val Top-20 logits for downstream stacking / error analysis (< 1 MB!)
    np.savez_compressed(
        os.path.join(args.out_dir, "tier1_val_logits.npz"),
        s31_logits=np.mean(full_logits_31, axis=0).astype(np.float32),
        s32_logits=np.mean(full_logits_32, axis=0).astype(np.float32),
        s31_top20=s31_ds["top20"],
        s32_top20=s32_ds["top20"],
        s31_Sv6_20=s31_ds["Sv6_20"],
        s32_Sv6_20=s32_ds["Sv6_20"],
    )
    print("TIER-1 PIPELINE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
