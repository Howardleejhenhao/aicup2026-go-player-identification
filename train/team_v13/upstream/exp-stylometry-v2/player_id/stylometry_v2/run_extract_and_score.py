#!/usr/bin/env python3
"""Step 1: Resumable, Ultra-Low-Disk (< 75 MB peak) Stylo-v2 Extraction, rSVD, PLDA & Zero-Leakage Scoring.

Split into 4 fast (< 65s each) deterministic stages so every command stays well under timeout
and peak disk never exceeds 80 MB (strictly < 150 MB red-line):
  --stage idf200k      : Stream all 200,000 non-val train games (parts 0..3) -> exact 200k DF/IDF,
                         per-group avgdl, train color means (muB/muW), and 200k D_v2 stats + dense Global PLDA.
                         Saves compact `_tmp_idf200k.npz` (~15 MB).
  --stage svd_emb      : Extract 100k non-val train (parts 0..1, 7,000+ players) + val (41.3k) + test (14.2k),
                         fit 4-block rSVD (using exact 200k IDF) + Global PLDA, project val/test, and save
                         compact `stylo_v2_embs.npz` (~28 MB) + `_tmp_plda_psi.npz` (< 1 MB).
  --stage score_sparse : Extract val + test sparse CSR and score all 9 orthogonal sparse families across
                         s31, s32, pub2, priv2 (cresid, tresid, cmatch, bm25, g2g) -> `_tmp_sparse_scores.npz`.
  --stage score_emb    : Score Global PLDA + Candidate-Only Pool-Local Joint-PLDA/NAP/CORAL/Set2Set across
                         s31, s32, pub2, priv2, merge with sparse scores into final `stylo_v2_val_scores.npz`
                         & `stylo_v2_test_scores.npz`, and delete all `_tmp_*` files!

Guarantees:
  - Pure local 2-thread CPU (OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2, 0 CCU).
  - ZERO label leakage: 200k train verified 0 overlap with val_players; all pool-local
    scoring fitted strictly on candidate games ONLY (0 query labels, identical math on s31/s32/pub2/priv2).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import time
from datetime import datetime

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TORCH_NUM_THREADS"] = "2"

import numpy as np
import scipy.sparse as sp

from player_id.stylometry_v2 import dna_engine as DE
from player_id.stylometry_v2.common_v2 import (
    INPUT_DIR,
    OUT_DIR,
    RERANK_WT,
    V7_WT,
    apply_color_std,
    extract_moves_npz,
    fit_color_std,
    fit_global_plda,
    l2_csr,
    l2_dense,
    project_global_plda,
    randomized_svd_csr,
    score_emb_pool_local,
    score_global_plda_pools,
    score_sparse_group_v2,
    sublinear_tf_csr,
    update_state,
)
from player_id.rerank.harness import ValAssets, load_or_build_split, rr

ALL_GROUPS = {**DE.V2_GROUPS, **DE.V2_SUBGROUPS}
SVD_BLOCKS = {
    "svd_open": (DE.OFF_FUSEKI, DE.OFF_REL_DISP, 64),
    "svd_micro": (DE.OFF_REL_DISP, DE.OFF_EXT_RAD3, 64),
    "svd_ext": (DE.OFF_EXT_RAD3, DE.OFF_SECTOR_MKV, 64),
    "svd_mkv": (DE.OFF_SECTOR_MKV, DE.VOC_V2, 48),
}
SPARSE_MODES = {
    "fuseki_constell": ("cresid", "tresid", "cmatch", "bm25", "g2g"),
    "open_skip_exact": ("cresid", "tresid", "cmatch", "bm25", "g2g"),
    "rel_disp_ngram": ("cresid", "tresid", "bm25"),
    "local_traj34": ("cresid", "tresid", "bm25", "g2g"),
    "ext_rad3_lib": ("cresid", "tresid", "bm25"),
    "sector_markov": ("cresid", "tresid", "bm25"),
    "p3_lib_last": ("cresid", "g2g"),
    "rad3_star": ("cresid", "g2g"),
    "edge_yose": ("cresid",),
}


def say(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def quick_rr(S: np.ndarray, ans: np.ndarray) -> float:
    return float(rr(S, ans).mean())


def load_pools():
    assets = ValAssets(os.path.join(RERANK_WT, ".cache_data"))
    s31 = load_or_build_split(
        assets, "seed31", 31, existing_cache=os.path.join(RERANK_WT, ".cache_data", "cache31.npz")
    )
    s32 = load_or_build_split(
        assets, "seed32", 32, existing_cache=os.path.join(RERANK_WT, ".cache_data", "cache32.npz")
    )
    T = pickle.load(open(os.path.join(V7_WT, ".cache_data", "test", "test.pkl"), "rb"))
    test_pools = {}
    for p in T["pools"]:
        if p["kind"] == "id2":
            test_pools[p["name"]] = [dict(cand=p["cand"], q=[g for _, g in p["q"]])]
    return assets, s31, s32, test_pools


def stage_idf200k():
    """Stream all 4 non-val train parts (200k games) -> exact 200k DF/IDF, avgdl, dense stats & dense PLDA."""
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    val_pkl = pickle.load(open(os.path.join(RERANK_WT, ".cache_data", "val.pkl"), "rb"))
    val_player_set = set(val_pkl["val_players"].tolist())

    df = np.zeros(DE.VOC_V2, dtype=np.int64)
    dl_sum = {gn: 0.0 for gn in ALL_GROUPS}
    n_tot = 0
    D_parts, pl_parts, sc_parts = [], [], []

    # Streaming pass 1: exact 200k DF + avgdl + D_v2 (peak RAM < 600 MB!)
    say("[idf200k] Streaming 200k non-val train games (4 parts)...")
    for part in range(4):
        tp = time.time()
        Xp, Dp, mp = extract_moves_npz(os.path.join(INPUT_DIR, f"moves_tr_s1_part{part}.npz"), chunk=10000)
        ov = len(val_player_set.intersection(mp["player"].tolist()))
        assert ov == 0, f"LEAKAGE DETECTED in part {part}: {ov} val players!"
        df += np.bincount(Xp.indices, minlength=DE.VOC_V2)
        Xp_csc = Xp.tocsc()
        for gn, (c0, c1) in ALL_GROUPS.items():
            dl_sum[gn] += float(Xp_csc[:, c0:c1].sum())
        n_tot += Xp.shape[0]
        D_parts.append(Dp)
        pl_parts.append(mp["player"])
        sc_parts.append(mp["scol"])
        del Xp, Xp_csc
        gc.collect()
        say(f"  part{part}: 50000 games in {time.time()-tp:.1f}s (0 val overlap)")

    idf_all = (np.log((n_tot + 1.0) / (df.astype(np.float64) + 1.0)) + 1.0).astype(np.float32)
    avgdl_arr = np.array([dl_sum[gn] / n_tot for gn in ALL_GROUPS], dtype=np.float32)

    # Fit 200k color-std & Global PLDA on D_v2 (256d -> 96d)
    D_tr = np.concatenate(D_parts, axis=0)
    tr_pl = np.concatenate(pl_parts, axis=0)
    tr_sc = np.concatenate(sc_parts, axis=0)
    del D_parts, pl_parts, sc_parts
    gc.collect()

    d_stats = fit_color_std(D_tr, tr_sc)
    D_tr_std = apply_color_std(D_tr, tr_sc, d_stats)
    del D_tr
    gc.collect()
    dense_plda = fit_global_plda(D_tr_std, tr_pl, tr_sc, out_dim=96, shrink=0.25)

    out_p = os.path.join(OUT_DIR, "_tmp_idf200k.npz")
    np.savez_compressed(
        out_p,
        idf_all=idf_all,
        group_names=np.array(list(ALL_GROUPS.keys())),
        avgdl_arr=avgdl_arr,
        d_mu0=d_stats[0][0],
        d_sd0=d_stats[0][1],
        d_mu1=d_stats[1][0],
        d_sd1=d_stats[1][1],
        dp_mu0=dense_plda["mu_c"][0],
        dp_mu1=dense_plda["mu_c"][1],
        dp_mu_all=dense_plda["mu_all"],
        dp_W=dense_plda["W"],
        dp_psi=dense_plda["psi"],
    )
    say(f"[idf200k] Saved {out_p} ({os.path.getsize(out_p)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    update_state("step1a_idf200k_done", "in_progress")


def stage_svd_emb():
    """Fit 100k train muB/muW + 4-block rSVD (with exact 200k IDF) + Global PLDA, project val/test."""
    t0 = time.time()
    z_idf = np.load(os.path.join(OUT_DIR, "_tmp_idf200k.npz"))
    idf_all = z_idf["idf_all"]
    d_stats = {0: (z_idf["d_mu0"], z_idf["d_sd0"]), 1: (z_idf["d_mu1"], z_idf["d_sd1"])}
    dense_plda = dict(
        mu_c={0: z_idf["dp_mu0"], 1: z_idf["dp_mu1"]},
        mu_all=z_idf["dp_mu_all"],
        W=z_idf["dp_W"],
        psi=z_idf["dp_psi"],
    )

    say("[svd_emb] Extracting 100k non-val train (parts 0..1)...")
    X_list, D_list, pl_list, sc_list = [], [], [], []
    for part in (0, 1):
        tp = time.time()
        Xp, Dp, mp = extract_moves_npz(os.path.join(INPUT_DIR, f"moves_tr_s1_part{part}.npz"), chunk=10000)
        X_list.append(Xp)
        D_list.append(Dp)
        pl_list.append(mp["player"])
        sc_list.append(mp["scol"])
        say(f"  part{part}: 50000 games in {time.time()-tp:.1f}s")

    X_tr_csc = sp.vstack(X_list, format="csr").tocsc()
    D_tr_std = apply_color_std(np.concatenate(D_list, 0), np.concatenate(sc_list, 0), d_stats)
    tr_pl = np.concatenate(pl_list, 0)
    tr_sc = np.concatenate(sc_list, 0)
    del X_list, D_list, pl_list, sc_list
    gc.collect()

    # Compute 100k train per-group color means (muB/muW) for tresid sparse scorer (~8 MB float16!)
    mB, mW = (tr_sc == 0), (tr_sc == 1)
    mu_pack = {}
    for gn, (c0, c1) in ALL_GROUPS.items():
        Xg_n = l2_csr(sublinear_tf_csr(X_tr_csc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1]))
        mu_pack[f"muB__{gn}"] = np.asarray(Xg_n[mB].mean(0)).ravel().astype(np.float16)
        mu_pack[f"muW__{gn}"] = np.asarray(Xg_n[mW].mean(0)).ravel().astype(np.float16)
    mu_p = os.path.join(OUT_DIR, "_tmp_mu_bw.npz")
    np.savez_compressed(mu_p, **mu_pack)
    say(f"  Saved 100k color means: {mu_p} ({os.path.getsize(mu_p)/1e6:.2f} MB)")
    del mu_pack

    # Fit 4-block rSVD on 100k train (strictly non-val!)
    svd_V, Z_tr_svd = {}, {}
    for bn, (c0, c1, k) in SVD_BLOCKS.items():
        ts = time.time()
        Xb = l2_csr(sublinear_tf_csr(X_tr_csc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1]))
        Vk, Sk = randomized_svd_csr(Xb, k=k, oversample=16, n_iter=1, seed=42)
        svd_V[bn] = Vk
        Z_tr_svd[bn] = (Xb @ Vk).astype(np.float32)
        say(f"  rSVD {bn} ({c1-c0}->{k}) sv={Sk[0]:.1f}/{Sk[-1]:.1f} in {time.time()-ts:.1f}s")
    del X_tr_csc
    gc.collect()

    # Fit Global PLDA on SVD blocks + combined DNA_v2 + pure-midgame DNA_noopen
    plda_models = {"dense": dense_plda}
    for bn in ("svd_open", "svd_micro", "svd_ext", "svd_mkv"):
        out_d = 48 if bn == "svd_mkv" else 64
        plda_models[bn] = fit_global_plda(Z_tr_svd[bn], tr_pl, tr_sc, out_dim=out_d, shrink=0.25)

    E_tr_comb = np.concatenate(
        [l2_dense(D_tr_std), l2_dense(Z_tr_svd["svd_open"]), l2_dense(Z_tr_svd["svd_micro"]),
         l2_dense(Z_tr_svd["svd_ext"]), l2_dense(Z_tr_svd["svd_mkv"])], axis=1
    ).astype(np.float32)
    plda_models["dna_comb"] = fit_global_plda(E_tr_comb, tr_pl, tr_sc, out_dim=192, shrink=0.25)

    E_tr_noopen = np.concatenate(
        [l2_dense(D_tr_std), l2_dense(Z_tr_svd["svd_micro"]),
         l2_dense(Z_tr_svd["svd_ext"]), l2_dense(Z_tr_svd["svd_mkv"])], axis=1
    ).astype(np.float32)
    plda_models["dna_noopen"] = fit_global_plda(E_tr_noopen, tr_pl, tr_sc, out_dim=160, shrink=0.25)

    del D_tr_std, Z_tr_svd, E_tr_comb, E_tr_noopen, tr_pl, tr_sc
    gc.collect()

    # Extract VAL (41,347) and TEST (14,200) and project to all PLDA spaces!
    say("[svd_emb] Extracting & projecting val (41,347) + test (14,200)...")
    tv = time.time()
    X_val, D_val, m_val = extract_moves_npz(os.path.join(INPUT_DIR, "moves_val.npz"), chunk=10000)
    X_test, D_test, m_test = extract_moves_npz(os.path.join(INPUT_DIR, "moves_test.npz"), chunk=10000)
    X_val_csc, X_test_csc = X_val.tocsc(), X_test.tocsc()
    del X_val, X_test
    gc.collect()

    D_val_std = apply_color_std(D_val, m_val["scol"], d_stats)
    D_test_std = apply_color_std(D_test, m_test["scol"], d_stats)
    Z_val_svd, Z_test_svd = {}, {}
    for bn, (c0, c1, _) in SVD_BLOCKS.items():
        Xvb = l2_csr(sublinear_tf_csr(X_val_csc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1]))
        Xtb = l2_csr(sublinear_tf_csr(X_test_csc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1]))
        Z_val_svd[bn] = (Xvb @ svd_V[bn]).astype(np.float32)
        Z_test_svd[bn] = (Xtb @ svd_V[bn]).astype(np.float32)

    E_val_comb = np.concatenate(
        [l2_dense(D_val_std), l2_dense(Z_val_svd["svd_open"]), l2_dense(Z_val_svd["svd_micro"]),
         l2_dense(Z_val_svd["svd_ext"]), l2_dense(Z_val_svd["svd_mkv"])], axis=1
    ).astype(np.float32)
    E_test_comb = np.concatenate(
        [l2_dense(D_test_std), l2_dense(Z_test_svd["svd_open"]), l2_dense(Z_test_svd["svd_micro"]),
         l2_dense(Z_test_svd["svd_ext"]), l2_dense(Z_test_svd["svd_mkv"])], axis=1
    ).astype(np.float32)
    E_val_noopen = np.concatenate(
        [l2_dense(D_val_std), l2_dense(Z_val_svd["svd_micro"]),
         l2_dense(Z_val_svd["svd_ext"]), l2_dense(Z_val_svd["svd_mkv"])], axis=1
    ).astype(np.float32)
    E_test_noopen = np.concatenate(
        [l2_dense(D_test_std), l2_dense(Z_test_svd["svd_micro"]),
         l2_dense(Z_test_svd["svd_ext"]), l2_dense(Z_test_svd["svd_mkv"])], axis=1
    ).astype(np.float32)

    # Save compact reusable game embeddings (float16, ~38 MB total!) + raw un-L2 PLDA projections for exact scoring
    pack = dict(
        val_games=m_val["gidx"],
        val_scol=m_val["scol"],
        test_games=m_test["gidx"],
        test_scol=m_test["scol"],
    )
    for bn, Xv, Xt in (
        ("dense", D_val_std, D_test_std),
        ("svd_open", Z_val_svd["svd_open"], Z_test_svd["svd_open"]),
        ("svd_micro", Z_val_svd["svd_micro"], Z_test_svd["svd_micro"]),
        ("svd_ext", Z_val_svd["svd_ext"], Z_test_svd["svd_ext"]),
        ("svd_mkv", Z_val_svd["svd_mkv"], Z_test_svd["svd_mkv"]),
        ("dna_comb", E_val_comb, E_test_comb),
        ("dna_noopen", E_val_noopen, E_test_noopen),
    ):
        Zv = project_global_plda(Xv, m_val["scol"], plda_models[bn])
        Zt = project_global_plda(Xt, m_test["scol"], plda_models[bn])
        pack[f"val_{bn}"] = Zv.astype(np.float16)
        pack[f"test_{bn}"] = Zt.astype(np.float16)
        pack[f"psi_{bn}"] = plda_models[bn]["psi"].astype(np.float32)

    emb_p = os.path.join(OUT_DIR, "stylo_v2_embs.npz")
    np.savez_compressed(emb_p, **pack)
    say(f"[svd_emb] Saved {emb_p} ({os.path.getsize(emb_p)/1e6:.2f} MB) in {time.time()-t0:.1f}s (val+test proj {time.time()-tv:.1f}s)")
    update_state("step1b_svd_emb_done", "in_progress")


def stage_score_sparse():
    """Score all 9 orthogonal sparse groups across s31, s32, pub2, priv2."""
    t0 = time.time()
    assets, s31, s32, test_pools = load_pools()
    z_idf = np.load(os.path.join(OUT_DIR, "_tmp_idf200k.npz"))
    idf_all = z_idf["idf_all"]
    gnames = list(z_idf["group_names"])
    avgdl_map = {gnames[i]: float(z_idf["avgdl_arr"][i]) for i in range(len(gnames))}
    z_mu = np.load(os.path.join(OUT_DIR, "_tmp_mu_bw.npz"))

    say("[score_sparse] Extracting val (41,347) and test (14,200)...")
    X_val, _, m_val = extract_moves_npz(os.path.join(INPUT_DIR, "moves_val.npz"), chunk=10000)
    assert np.array_equal(m_val["gidx"], assets.vg), "moves_val gidx != assets.vg!"
    X_test, _, m_test = extract_moves_npz(os.path.join(INPUT_DIR, "moves_test.npz"), chunk=10000)
    X_val_csc, X_test_csc = X_val.tocsc(), X_test.tocsc()
    del X_val, X_test
    gc.collect()

    g2r_val = np.full(int(m_val["gidx"].max()) + 1, -1, np.int32)
    g2r_val[m_val["gidx"]] = np.arange(len(m_val["gidx"]), dtype=np.int32)
    g2r_test = np.full(int(m_test["gidx"].max()) + 1, -1, np.int32)
    g2r_test[m_test["gidx"]] = np.arange(len(m_test["gidx"]), dtype=np.int32)

    val_scores, test_scores, s31_rr = {}, {}, {}
    for gn, modes in SPARSE_MODES.items():
        ts = time.time()
        c0, c1 = ALL_GROUPS[gn]
        Xvg = X_val_csc[:, c0:c1].tocsr()
        Xtg = X_test_csc[:, c0:c1].tocsr()
        idf_g = idf_all[c0:c1]
        adl = avgdl_map[gn]
        mB = z_mu[f"muB__{gn}"].astype(np.float32)
        mW = z_mu[f"muW__{gn}"].astype(np.float32)

        r31 = score_sparse_group_v2(Xvg, idf_g, adl, mB, mW, m_val["scol"], s31.pools, g2r_val, modes=modes)
        r32 = score_sparse_group_v2(Xvg, idf_g, adl, mB, mW, m_val["scol"], s32.pools, g2r_val, modes=modes)
        rpub = score_sparse_group_v2(Xtg, idf_g, adl, mB, mW, m_test["scol"], test_pools["pub2"], g2r_test, modes=modes)
        rprv = score_sparse_group_v2(Xtg, idf_g, adl, mB, mW, m_test["scol"], test_pools["priv2"], g2r_test, modes=modes)

        parts = []
        for m in modes:
            k = f"sp_{gn}_{m}"
            val_scores[f"s31__{k}"] = r31[m].astype(np.float16)
            val_scores[f"s32__{k}"] = r32[m].astype(np.float16)
            test_scores[f"pub2__{k}"] = rpub[m].astype(np.float32)
            test_scores[f"priv2__{k}"] = rprv[m].astype(np.float32)
            rr31 = quick_rr(r31[m], s31.ans)
            s31_rr[k] = round(rr31, 6)
            parts.append(f"{m}={rr31:.4f}")
        say(f"  {gn:16s}: " + " ".join(parts) + f" ({time.time()-ts:.1f}s)")

    np.savez_compressed(os.path.join(OUT_DIR, "_tmp_sparse_val.npz"), **val_scores)
    np.savez_compressed(os.path.join(OUT_DIR, "_tmp_sparse_test.npz"), **test_scores)
    with open(os.path.join(OUT_DIR, "_tmp_sparse_rr.json"), "w") as f:
        json.dump(s31_rr, f, indent=2)
    say(f"[score_sparse] Done in {time.time()-t0:.1f}s ({len(s31_rr)} sparse features)")
    update_state("step1c_score_sparse_done", "in_progress")


def stage_score_emb():
    """Score Global PLDA & Candidate-Only Pool-Local Joint-PLDA/NAP/CORAL/Set2Set, merge & cleanup _tmp_*."""
    t0 = time.time()
    assets, s31, s32, test_pools = load_pools()
    ze = np.load(os.path.join(OUT_DIR, "stylo_v2_embs.npz"))
    val_games, val_scol = ze["val_games"], ze["val_scol"]
    test_games, test_scol = ze["test_games"], ze["test_scol"]

    g2r_val = np.full(int(val_games.max()) + 1, -1, np.int32)
    g2r_val[val_games] = np.arange(len(val_games), dtype=np.int32)
    g2r_test = np.full(int(test_games.max()) + 1, -1, np.int32)
    g2r_test[test_games] = np.arange(len(test_games), dtype=np.int32)

    z_sv = np.load(os.path.join(OUT_DIR, "_tmp_sparse_val.npz"))
    z_st = np.load(os.path.join(OUT_DIR, "_tmp_sparse_test.npz"))
    val_scores = {k: z_sv[k] for k in z_sv.files}
    test_scores = {k: z_st[k] for k in z_st.files}
    s31_rr = json.load(open(os.path.join(OUT_DIR, "_tmp_sparse_rr.json")))

    say("[score_emb] Scoring Global PLDA on 7 DNA blocks...")
    for bn in ("dense", "svd_open", "svd_micro", "svd_ext", "svd_mkv", "dna_comb", "dna_noopen"):
        Zv = ze[f"val_{bn}"].astype(np.float32)
        Zt = ze[f"test_{bn}"].astype(np.float32)
        psi = ze[f"psi_{bn}"].astype(np.float32)
        a31, b31 = score_global_plda_pools(Zv, val_scol, psi, s31.pools, g2r_val)
        a32, b32 = score_global_plda_pools(Zv, val_scol, psi, s32.pools, g2r_val)
        apub, bpub = score_global_plda_pools(Zt, test_scol, psi, test_pools["pub2"], g2r_test)
        aprv, bprv = score_global_plda_pools(Zt, test_scol, psi, test_pools["priv2"], g2r_test)
        for suf, v31, v32, vpub, vprv in (("gplda", a31, a32, apub, aprv), ("gplda_bal", b31, b32, bpub, bprv)):
            k = f"emb_{bn}_{suf}"
            val_scores[f"s31__{k}"] = v31.astype(np.float16)
            val_scores[f"s32__{k}"] = v32.astype(np.float16)
            test_scores[f"pub2__{k}"] = vpub.astype(np.float32)
            test_scores[f"priv2__{k}"] = vprv.astype(np.float32)
            s31_rr[k] = round(quick_rr(v31, s31.ans), 6)
        say(f"  Global-PLDA {bn:12s}: all={s31_rr[f'emb_{bn}_gplda']:.4f} bal={s31_rr[f'emb_{bn}_gplda_bal']:.4f}")

    say("[score_emb] Scoring Candidate-Only Pool-Local Joint-PLDA/NAP/CORAL/Set2Set...")
    for bn in ("dense", "dna_comb", "dna_noopen"):
        ts = time.time()
        Zv = ze[f"val_{bn}"].astype(np.float32)
        Zt = ze[f"test_{bn}"].astype(np.float32)
        r31 = score_emb_pool_local(Zv, val_scol, s31.pools, g2r_val, shrink=0.45, nap_gamma=0.5)
        r32 = score_emb_pool_local(Zv, val_scol, s32.pools, g2r_val, shrink=0.45, nap_gamma=0.5)
        rpub = score_emb_pool_local(Zt, test_scol, test_pools["pub2"], g2r_test, shrink=0.45, nap_gamma=0.5)
        rprv = score_emb_pool_local(Zt, test_scol, test_pools["priv2"], g2r_test, shrink=0.45, nap_gamma=0.5)
        parts = []
        for mk in r31.keys():
            k = f"pool_{bn}_{mk}"
            val_scores[f"s31__{k}"] = r31[mk].astype(np.float16)
            val_scores[f"s32__{k}"] = r32[mk].astype(np.float16)
            test_scores[f"pub2__{k}"] = rpub[mk].astype(np.float32)
            test_scores[f"priv2__{k}"] = rprv[mk].astype(np.float32)
            rr31 = quick_rr(r31[mk], s31.ans)
            s31_rr[k] = round(rr31, 6)
            parts.append(f"{mk}={rr31:.4f}")
        say(f"  Pool-Local {bn:10s}: " + " ".join(parts) + f" ({time.time()-ts:.1f}s)")

    val_p = os.path.join(OUT_DIR, "stylo_v2_val_scores.npz")
    test_p = os.path.join(OUT_DIR, "stylo_v2_test_scores.npz")
    np.savez_compressed(val_p, **val_scores)
    np.savez_compressed(test_p, **test_scores)

    # Clean up ALL _tmp_* files immediately!
    for fn in os.listdir(OUT_DIR):
        if fn.startswith("_tmp_"):
            os.remove(os.path.join(OUT_DIR, fn))

    s31_top = sorted(s31_rr.items(), key=lambda kv: -kv[1])
    with open(os.path.join(OUT_DIR, "step1_s31_standalone.json"), "w") as f:
        json.dump(
            dict(
                generated_at=datetime.now().astimezone().isoformat(),
                n_features=len(s31_rr),
                s31_standalone_rr=dict(s31_top),
            ),
            f,
            indent=2,
        )

    tot_mb = sum(os.path.getsize(os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR)) / 1e6
    say(f"[score_emb] DONE in {time.time()-t0:.1f}s! n_features={len(s31_rr)}, total_artifacts={tot_mb:.2f} MB")
    say("Top 12 standalone s31 Stylo-v2 features:")
    for k, v in s31_top[:12]:
        say(f"  {k:34s}: s31_rr={v:.6f}")
    update_state(
        "step1_extract_score_done",
        "in_progress",
        extra=dict(n_features=len(s31_rr), top_s31_standalone=s31_top[:8], artifact_mb=round(tot_mb, 2)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("idf200k", "svd_emb", "score_sparse", "score_emb", "all"))
    args = ap.parse_args()
    if args.stage in ("idf200k", "all"):
        stage_idf200k()
    if args.stage in ("svd_emb", "all"):
        stage_svd_emb()
    if args.stage in ("score_sparse", "all"):
        stage_score_sparse()
    if args.stage in ("score_emb", "all"):
        stage_score_emb()


if __name__ == "__main__":
    main()
