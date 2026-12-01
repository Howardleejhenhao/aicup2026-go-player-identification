#!/usr/bin/env python3
"""StyloV3 Extraction, Streaming rSVD + Global PLDA, and Zero-Leakage Scoring Pipeline.

Supports two deterministic modes:
  --mode gate_b_100k : Fast ~90s Gate B benchmark on 100k non-val train games
                       (`moves_tr_s1_part0..1.npz`, exact same split as StyloV2!),
                       evaluating ONLY on s31 (ZERO s32 contact!) for:
                         (a) 4-thread speed extrapolation to 846k
                         (b) Standalone RR@5 vs StyloV2 on s31
                         (c) Exact PartY controlling for v11_s1 (target >= +0.08)
                         (d) Orthogonal gain on v12_ultra Stage-1 (orig_s31, sing83, slices)
  --mode full_846k   : Full 845,946 non-val train game streaming extraction + exact 846k
                       DF/IDF, muB/muW, 5-block Streaming HMT rSVD (1 power iter over ALL 846k!),
                       846k Global PLDA (7,207 players, ~117 games/player!), and candidate-only
                       pool-local scoring across s31, s32, pub2, priv2.
                       Outputs ONLY compact embeddings + score matrices (< 180 MB total disk!).
                       NOTE: During full_846k, ONLY s31 metrics are printed/logged; s32 stays
                       strictly untouched/blind until one-shot locked acceptance!

Strict invariants:
  - Strictly <= 4 CPU threads/workers (`ProcessPoolExecutor(max_workers=4)`, OMP/OPENBLAS/MKL/TORCH=4).
  - ZERO label leakage: asserts 0 overlap between train players/games and val_players/val_games.
  - Strictly read-only on main checkout, .cache_data/, work/.cache/.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "4"

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

import common_v3 as V3  # noqa: E402
import engine_v3 as E3  # noqa: E402
from common_v3 import C11, CV, CQA, V12, OUT_DIR, RAW_PROC_DIR, G2A_INPUT_DIR, RERANK_WT, V7_WT, STYLO_V2_WT, say  # noqa: E402

# Import verified zero-leakage scoring primitives from read-only stylometry_v2
if STYLO_V2_WT not in sys.path:
    sys.path.insert(0, STYLO_V2_WT)
from player_id.stylometry_v2.common_v2 import (  # noqa: E402
    apply_color_std,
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
)
from player_id.rerank.harness import ValAssets, load_or_build_split, rr  # noqa: E402
from player_id.rerank.exp1_calib_qmf import fit_cl_torch  # noqa: E402
from step1_stage1_and_joint import _build_stage1_X_val  # noqa: E402


SVD_BLOCKS_V3 = {
    "svd_p5": (E3.OFF_P5_TRANS, E3.OFF_RING7, 80),
    "svd_r7": (E3.OFF_RING7, E3.OFF_WHITE_TRIE, 80),
    "svd_wtrie": (E3.OFF_WHITE_TRIE, E3.OFF_YOSE, 80),
    "svd_yose": (E3.OFF_YOSE, E3.OFF_CROSS_TAC, 64),
    "svd_xtac": (E3.OFF_CROSS_TAC, E3.VOC_V3, 64),
}

SPARSE_MODES_V3 = {
    "p5_resp_trans": ("cresid", "tresid", "bm25", "g2g"),
    "ring7_midfight": ("cresid", "tresid", "bm25", "g2g"),
    "white_open_trie": ("cresid", "tresid", "cmatch", "bm25", "g2g"),
    "yose_endgame": ("cresid", "tresid", "bm25", "g2g"),
    "cross_tactical_dna": ("cresid", "tresid", "bm25", "g2g"),
}

V3_COMPOSITE_DEFS = {
    "V3_p5_trans": ["sp_p5_resp_trans_cresid", "sp_p5_resp_trans_tresid", "sp_p5_resp_trans_bm25", "sp_p5_resp_trans_g2g"],
    "V3_ring7_mid": ["sp_ring7_midfight_cresid", "sp_ring7_midfight_tresid", "sp_ring7_midfight_bm25", "sp_ring7_midfight_g2g"],
    "V3_white_trie": ["sp_white_open_trie_cresid", "sp_white_open_trie_tresid", "sp_white_open_trie_cmatch", "sp_white_open_trie_bm25", "sp_white_open_trie_g2g"],
    "V3_yose_end": ["sp_yose_endgame_cresid", "sp_yose_endgame_tresid", "sp_yose_endgame_bm25", "sp_yose_endgame_g2g"],
    "V3_cross_tac": ["sp_cross_tactical_dna_cresid", "sp_cross_tactical_dna_tresid", "sp_cross_tactical_dna_bm25", "sp_cross_tactical_dna_g2g"],
    "V3_dense_plda": ["emb_dense_gplda_all", "emb_dense_gplda_bal", "emb_dense_p_cc_jplda", "emb_dense_p_nap_jplda", "emb_dense_p_subcol_wcos"],
    "V3_emb_full": [
        "emb_v3_full_gplda_all", "emb_v3_full_gplda_bal",
        "emb_v3_full_p_cc_jplda", "emb_v3_full_p_nap_jplda", "emb_v3_full_p_coral_jplda",
        "emb_v3_full_p_subcol_wcos", "emb_v3_full_p_csoft", "emb_v3_full_p_topk",
    ],
    "V3_emb_noopen": [
        "emb_v3_noopen_gplda_all", "emb_v3_noopen_gplda_bal",
        "emb_v3_noopen_p_cc_jplda", "emb_v3_noopen_p_nap_jplda", "emb_v3_noopen_p_coral_jplda",
        "emb_v3_noopen_p_subcol_wcos", "emb_v3_noopen_p_csoft", "emb_v3_noopen_p_topk",
    ],
}

COL_V3 = list(V3_COMPOSITE_DEFS.keys())


# ---------------------------------------------------------------------------
# Multiprocessing worker (strictly <= 4 workers, 1 thread per worker!)
# ---------------------------------------------------------------------------
_W: dict = {}


def _init_worker_raw(moves_path: str, offs_path: str, hd: np.ndarray, scol: np.ndarray):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W["moves"] = np.load(moves_path, mmap_mode="r")
    _W["offs"] = np.load(offs_path)
    _W["hd"] = hd
    _W["scol"] = scol
    # Warmup JIT once per worker
    _ = E3.extract_single_game_v3(np.zeros(2, np.uint16), 0, 0)


def _worker_extract_raw(gids: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    moves = _W["moves"]
    offs = _W["offs"]
    hd = _W["hd"]
    scol = _W["scol"]
    n_g = len(gids)
    out_tok = np.empty(32768, np.int32)
    D = np.empty((n_g, E3.N_DENSE_V3), np.float32)
    rows, cols = [], []
    for i in range(n_g):
        g = int(gids[i])
        a, b = int(offs[g]), int(offs[g + 1])
        mv = np.asarray(moves[a:b], dtype=np.uint16)
        if len(mv) * 24 > len(out_tok):
            out_tok = np.empty(len(mv) * 24, np.int32)
        n = E3.extract_game_v3(
            mv, E3.SETUP_MAP.get(int(hd[g]), E3.EMPTY_SETUP), int(scol[g]),
            out_tok, D[i], E3.NB, E3.D4_PT, E3.DY8, E3.DX8, E3.DY24, E3.DX24,
            E3.DY_R7, E3.DX_R7, E3.PERM8, E3.PERM24, E3.PERM_R7, E3.REL24_LUT, E3.INV_PERM24,
        )
        if n > 0:
            cols.append(out_tok[:n].copy())
            rows.append(np.full(n, i, np.int32))
    if rows:
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        mat = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n_g, E3.VOC_V3))
        mat.sum_duplicates()
    else:
        mat = sp.csr_matrix((n_g, E3.VOC_V3), dtype=np.float32)
    return mat, D


def extract_moves_npz_v3(npz_path: str, chunk: int = 10000):
    """Single-process fast Numba extraction for moves_*.npz (val 41k ~5.5s, test 14k ~1.8s)."""
    z = np.load(npz_path, allow_pickle=False)
    moves, offs, hd, scol, gidx, player = z["moves"], z["offs"], z["hd"], z["scol"], z["gidx"], z["player"]
    n_games = len(gidx)
    out_tok = np.empty(32768, np.int32)
    D = np.empty((n_games, E3.N_DENSE_V3), np.float32)
    mats = []
    for start in range(0, n_games, chunk):
        end = min(n_games, start + chunk)
        rows, cols = [], []
        for i in range(start, end):
            a, b = int(offs[i]), int(offs[i + 1])
            mv = moves[a:b]
            if len(mv) * 24 > len(out_tok):
                out_tok = np.empty(len(mv) * 24, np.int32)
            n = E3.extract_game_v3(
                mv, E3.SETUP_MAP.get(int(hd[i]), E3.EMPTY_SETUP), int(scol[i]),
                out_tok, D[i], E3.NB, E3.D4_PT, E3.DY8, E3.DX8, E3.DY24, E3.DX24,
                E3.DY_R7, E3.DX_R7, E3.PERM8, E3.PERM24, E3.PERM_R7, E3.REL24_LUT, E3.INV_PERM24,
            )
            if n > 0:
                cols.append(out_tok[:n].copy())
                rows.append(np.full(n, i - start, np.int32))
        if rows:
            r = np.concatenate(rows)
            c = np.concatenate(cols)
            mat = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(end - start, E3.VOC_V3))
            mat.sum_duplicates()
        else:
            mat = sp.csr_matrix((end - start, E3.VOC_V3), dtype=np.float32)
        mats.append(mat)
    X = sp.vstack(mats, format="csr")
    return X, D, dict(gidx=gidx, player=player, hd=hd, scol=scol)


def _fit_and_apply_composites_s31(
    raw_s31: dict[str, np.ndarray],
    s31,
    other_splits: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], dict]:
    """Fit composite weights STRICTLY via 5-fold player-disjoint OOF CL on s31,
    apply full-s31 weights frozen to any other splits (s32, pub2, priv2)."""
    comp_s31 = {}
    comp_other = {sn: {} for sn in other_splits}
    weights_meta = {}

    for cname, keys in V3_COMPOSITE_DEFS.items():
        X31 = np.stack([raw_s31[k] for k in keys], axis=-1).astype(np.float32)
        S31_oof = np.zeros((s31.N, s31.n_cand), np.float32)
        for fk in range(5):
            tr = np.flatnonzero(s31.fold != fk)
            te = np.flatnonzero(s31.fold == fk)
            wf = fit_cl_torch(X31[tr], s31.ans[tr], lam=0.05, max_iter=40)
            S31_oof[te] = np.einsum("ijk,k->ij", X31[te], wf)
        # Row-zscore for exact compatibility with Stage-1 CL
        S31_oof = ((S31_oof - S31_oof.mean(1, keepdims=True)) / (S31_oof.std(1, keepdims=True) + 1e-9)).astype(np.float32)
        comp_s31[cname] = S31_oof

        w_all = fit_cl_torch(X31, s31.ans, lam=0.05, max_iter=40)
        weights_meta[cname] = {k: round(float(w), 5) for k, w in zip(keys, w_all)}
        for sn, rd in other_splits.items():
            Xs = np.stack([rd[k] for k in keys], axis=-1).astype(np.float32)
            Ss = np.einsum("ijk,k->ij", Xs, w_all).astype(np.float32)
            Ss = ((Ss - Ss.mean(1, keepdims=True)) / (Ss.std(1, keepdims=True) + 1e-9)).astype(np.float32)
            comp_other[sn][cname] = Ss

    # Also fit solo CL across all 8 V3 composites (strictly 5-fold OOF on s31)
    X31_c = np.stack([comp_s31[c] for c in COL_V3], axis=-1).astype(np.float32)
    solo_s31 = np.zeros((s31.N, s31.n_cand), np.float32)
    for fk in range(5):
        tr = np.flatnonzero(s31.fold != fk)
        te = np.flatnonzero(s31.fold == fk)
        wf = fit_cl_torch(X31_c[tr], s31.ans[tr], lam=0.05, max_iter=40)
        solo_s31[te] = np.einsum("ijk,k->ij", X31_c[te], wf)
    solo_s31 = ((solo_s31 - solo_s31.mean(1, keepdims=True)) / (solo_s31.std(1, keepdims=True) + 1e-9)).astype(np.float32)
    comp_s31["V3_solo_cl"] = solo_s31

    w_solo = fit_cl_torch(X31_c, s31.ans, lam=0.05, max_iter=40)
    weights_meta["V3_solo_cl"] = {c: round(float(w), 5) for c, w in zip(COL_V3, w_solo)}
    for sn in other_splits:
        Xs_c = np.stack([comp_other[sn][c] for c in COL_V3], axis=-1).astype(np.float32)
        Ss = np.einsum("ijk,k->ij", Xs_c, w_solo).astype(np.float32)
        Ss = ((Ss - Ss.mean(1, keepdims=True)) / (Ss.std(1, keepdims=True) + 1e-9)).astype(np.float32)
        comp_other[sn]["V3_solo_cl"] = Ss

    return comp_s31, comp_other, weights_meta


def _score_all_raw_for_pools(
    X_csc: sp.csc_matrix,
    scol: np.ndarray,
    idf_all: np.ndarray,
    avgdl_map: dict[str, float],
    muB_map: dict[str, np.ndarray],
    muW_map: dict[str, np.ndarray],
    embs: dict[str, np.ndarray],
    psis: dict[str, np.ndarray],
    pools: list[dict],
    g2r: np.ndarray,
) -> dict[str, np.ndarray]:
    """Score all 5 sparse families + 3 PLDA embeddings on a list of pools (zero-leakage!)."""
    raw = {}
    for gn, modes in SPARSE_MODES_V3.items():
        c0, c1 = E3.V3_GROUPS[gn]
        Xg = X_csc[:, c0:c1].tocsr()
        res_g = score_sparse_group_v2(
            Xg, idf_all[c0:c1], avgdl_map[gn], muB_map[gn], muW_map[gn], scol, pools, g2r, modes=modes
        )
        for m in modes:
            raw[f"sp_{gn}_{m}"] = res_g[m]

    for ename in ("dense", "v3_full", "v3_noopen"):
        Z = embs[ename]
        psi = psis[ename]
        s_all, s_bal = score_global_plda_pools(Z, scol, psi, pools, g2r)
        raw[f"emb_{ename}_gplda_all"] = s_all
        raw[f"emb_{ename}_gplda_bal"] = s_bal
        ploc = score_emb_pool_local(Z, scol, pools, g2r, shrink=0.45, nap_gamma=0.5)
        for pk, pv in ploc.items():
            raw[f"emb_{ename}_{pk}"] = pv
    return raw


def _eval_orthogonal_on_s31(ev, comp_s31: dict[str, np.ndarray], t0: float) -> dict:
    """Evaluate PartY vs v11_s1 AND orthogonal Stage-1 OOF lift on top of v12_ultra (pure s31!)."""
    s31 = ev.splits["s31"]
    meta31 = CV.compute_val_meta_extended(ev.assets, s31)
    slices31 = V3.compute_diagnostic_slices(ev.assets, s31, meta31)

    S_v11_s1 = np.load(os.path.join(V12.V11_ART_DIR, "s31_v11_s1_stage1_score.npy")).astype(np.float32)
    v2_val = np.load(os.path.join(V12.STYLO_V2_DIR, "stylo_v2_val_scores.npz"))
    S_v2_solo = v2_val["s31_stylo_v2_solo_cl_oof"].astype(np.float32)

    party_v2 = V3.compute_partial_corr_party(S_v2_solo, S_v11_s1, s31.ans)
    party_v3 = V3.compute_partial_corr_party(comp_s31["V3_solo_cl"], S_v11_s1, s31.ans)
    party_v3_per_comp = {
        c: dict(
            rr=round(float(rr(comp_s31[c], s31.ans).mean()), 6),
            **V3.compute_partial_corr_party(comp_s31[c], S_v11_s1, s31.ans),
        )
        for c in COL_V3
    }
    rr_v2_solo = float(rr(S_v2_solo, s31.ans).mean())
    rr_v3_solo = float(rr(comp_s31["V3_solo_cl"], s31.ans).mean())
    say(
        f"[Standalone s31] StyloV2_solo={rr_v2_solo:.6f} (PartY={party_v2['part_y']:+.5f}) vs "
        f"StyloV3_solo={rr_v3_solo:.6f} (PartY={party_v3['part_y']:+.5f})",
        t0,
    )
    for c, info in party_v3_per_comp.items():
        say(f"  {c:16s}: rr={info['rr']:.6f} | PartY={info['part_y']:+.5f} (r_xz={info['r_xz']:.4f})", t0)

    # Orthogonal Stage-1 OOF lift on top of v12_ultra 46-col Stage-1!
    res_v11 = C11.load_val_pillar_scores()
    v11_rec = CV.load_v11_recipe()
    s2_val = np.load(os.path.join(V12.DEFAULT_G2A_S2_DIR, "g2a_s2_val_scores.npz"))
    X_v8_31 = C11.build_base_v8_val("s31", ev.splits, res_v11)
    jz = np.load(os.path.join(OUT_DIR, "_tmp_jbc_s31_8p.npz"))
    jbc_31 = {c: jz[c].astype(np.float32) for c in CV.COL_BC}
    X31_base, _ = _build_stage1_X_val(
        "s31", X_v8_31, res_v11, v11_rec, jbc_31, v2_val, s2_val, g2a_variant="s2_only"
    )
    X31_v3 = np.stack([comp_s31[c] for c in COL_V3], axis=-1).astype(np.float32)
    X31_plus = np.concatenate([X31_base, X31_v3], axis=-1).astype(np.float32)

    fit_base = C11.fit_stage1_s31_oof_and_full(X31_base, s31, lam=0.01, max_iter=50)
    fit_plus = C11.fit_stage1_s31_oof_and_full(X31_plus, s31, lam=0.01, max_iter=50)
    S_base = fit_base["S31_oof"]
    S_plus = fit_plus["S31_oof"]

    sl_plus = V3.eval_slices_paired(S_plus, S_base, s31, slices31)
    res_ds_base = CQA.eval_clean_split_with_fn(ev, "s31", S_base, lambda S, ctx: V12.apply_stage3(S, V12.CFG_DUALSM))
    res_ds_plus = CQA.eval_clean_split_with_fn(ev, "s31", S_plus, lambda S, ctx: V12.apply_stage3(S, V12.CFG_DUALSM))

    # Also Stage-2 Backbone (frozen CV.V11_S2_CFG)
    S2_base = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S_base)
    S2_plus = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S_plus)
    sl_s2 = V3.eval_slices_paired(S2_plus, S2_base, s31, slices31)
    res_s2_ds_base = CQA.eval_clean_split_with_fn(ev, "s31", S2_base, lambda S, ctx: V12.apply_stage3(S, V12.CFG_DUALSM))
    res_s2_ds_plus = CQA.eval_clean_split_with_fn(ev, "s31", S2_plus, lambda S, ctx: V12.apply_stage3(S, V12.CFG_DUALSM))

    say(
        f"[v12_ultra Stage-1 + StyloV3 OOF] orig={sl_plus['all']['rr']:.6f} ({sl_plus['all']['delta_rr']:+.6f} cz={sl_plus['all']['cz']:+.2f}) | "
        f"sing83_ds={res_ds_plus['sing83']['rr']:.6f} ({res_ds_plus['sing83']['rr']-res_ds_base['sing83']['rr']:+.6f}) | "
        f"AllW_n1={sl_plus['all_white_n1']['delta_rr']:+.5f} Cross25={sl_plus['crosscol_lt25']['delta_rr']:+.5f} "
        f"6D={sl_plus['rank_6d']['delta_rr']:+.5f} ABC={sl_plus['rank_abc']['delta_rr']:+.5f} Len300={sl_plus['len_ge300']['delta_rr']:+.5f}",
        t0,
    )
    say(
        f"[Stage-2 Backbone + StyloV3 OOF] orig={sl_s2['all']['rr']:.6f} ({sl_s2['all']['delta_rr']:+.6f} cz={sl_s2['all']['cz']:+.2f}) | "
        f"sing83_ds={res_s2_ds_plus['sing83']['rr']:.6f} ({res_s2_ds_plus['sing83']['rr']-res_s2_ds_base['sing83']['rr']:+.6f}) | "
        f"AllW_n1={sl_s2['all_white_n1']['delta_rr']:+.5f} Cross25={sl_s2['crosscol_lt25']['delta_rr']:+.5f} "
        f"6D={sl_s2['rank_6d']['delta_rr']:+.5f} ABC={sl_s2['rank_abc']['delta_rr']:+.5f} Len300={sl_s2['len_ge300']['delta_rr']:+.5f}",
        t0,
    )

    return dict(
        stylo_v2_solo_rr=round(rr_v2_solo, 6),
        stylo_v2_party=party_v2,
        stylo_v3_solo_rr=round(rr_v3_solo, 6),
        stylo_v3_party=party_v3,
        stylo_v3_per_comp=party_v3_per_comp,
        stage1_base_sing83_ds=round(float(res_ds_base["sing83"]["rr"]), 6),
        stage1_plus_sing83_ds=round(float(res_ds_plus["sing83"]["rr"]), 6),
        stage1_plus_slices=sl_plus,
        stage2_base_sing83_ds=round(float(res_s2_ds_base["sing83"]["rr"]), 6),
        stage2_plus_sing83_ds=round(float(res_s2_ds_plus["sing83"]["rr"]), 6),
        stage2_plus_slices=sl_s2,
        v3_stage1_weights={c: round(float(w), 5) for c, w in zip(COL_V3, fit_plus["w_all"][-len(COL_V3):])},
    )


def run_gate_b_100k(t0: float):
    """Gate B: 100k zero-leakage subset validation (exact same split as StyloV2, pure s31!)."""
    say("=== Gate B: StyloV3 100k Zero-Leakage Benchmark (strictly s31, 0 s32 contact) ===", t0)
    V3.update_state("gate_b_started", "in_progress")

    val_pkl = pickle.load(open(os.path.join(RERANK_WT, ".cache_data", "val.pkl"), "rb"))
    val_player_set = set(val_pkl["val_players"].tolist())

    # 1. Extract 100k non-val train games (parts 0 & 1 = exact StyloV2 100k rSVD/PLDA split!)
    t_ex = time.time()
    X_parts, D_parts, pl_parts, sc_parts = [], [], [], []
    for part in (0, 1):
        Xp, Dp, mp = extract_moves_npz_v3(os.path.join(G2A_INPUT_DIR, f"moves_tr_s1_part{part}.npz"), chunk=10000)
        ov = len(val_player_set.intersection(mp["player"].tolist()))
        assert ov == 0, f"LEAKAGE DETECTED in part {part}: {ov} val players!"
        X_parts.append(Xp)
        D_parts.append(Dp)
        pl_parts.append(mp["player"])
        sc_parts.append(mp["scol"])
        say(f"  Extracted part{part} (50k games, 0 val overlap)", t0)
    ex_100k_s = time.time() - t_ex
    est_846k_4t_min = (ex_100k_s * (845946.0 / 100000.0) / 3.2) * 3.0 / 60.0
    say(f"100k 1-thread extraction: {ex_100k_s:.1f}s -> Est 846k 4-worker 3-pass: {est_846k_4t_min:.1f} min", t0)

    X_tr = sp.vstack(X_parts, format="csr")
    D_tr = np.concatenate(D_parts, axis=0)
    tr_pl = np.concatenate(pl_parts, axis=0)
    tr_sc = np.concatenate(sc_parts, axis=0)
    del X_parts, D_parts, pl_parts, sc_parts
    gc.collect()

    n_tot = X_tr.shape[0]
    df = np.bincount(X_tr.indices, minlength=E3.VOC_V3).astype(np.int64)
    idf_all = (np.log((n_tot + 1.0) / (df.astype(np.float64) + 1.0)) + 1.0).astype(np.float32)

    X_tr_csc = X_tr.tocsc()
    del X_tr
    gc.collect()

    avgdl_map, muB_map, muW_map = {}, {}, {}
    for gn, (c0, c1) in E3.V3_GROUPS.items():
        Xg = X_tr_csc[:, c0:c1].tocsr()
        avgdl_map[gn] = float(Xg.sum()) / float(n_tot)
        Xv = l2_csr(sublinear_tf_csr(Xg).multiply(idf_all[c0:c1]))
        muB_map[gn] = np.asarray(Xv[tr_sc == 0].mean(0)).ravel().astype(np.float32)
        muW_map[gn] = np.asarray(Xv[tr_sc == 1].mean(0)).ravel().astype(np.float32)

    # Fit 5-block rSVD + 3 Global PLDA spaces (dense, v3_full, v3_noopen)
    say("Fitting 5-block rSVD + 3 Global PLDA spaces on 100k non-val games...", t0)
    svd_V = {}
    Z_tr_svd = {}
    for bn, (c0, c1, k_dim) in SVD_BLOCKS_V3.items():
        Xb = l2_csr(sublinear_tf_csr(X_tr_csc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1]))
        Vk, _ = randomized_svd_csr(Xb, k=k_dim, oversample=16, n_iter=1, seed=42)
        svd_V[bn] = Vk
        Z_tr_svd[bn] = (Xb @ Vk).astype(np.float32)
    del X_tr_csc
    gc.collect()

    d_stats = fit_color_std(D_tr, tr_sc)
    D_tr_std = apply_color_std(D_tr, tr_sc, d_stats)
    del D_tr
    gc.collect()

    E_tr_full = np.concatenate(
        [l2_dense(D_tr_std)] + [l2_dense(Z_tr_svd[bn]) for bn in ("svd_p5", "svd_r7", "svd_wtrie", "svd_yose", "svd_xtac")],
        axis=1,
    ).astype(np.float32)
    E_tr_noopen = np.concatenate(
        [l2_dense(D_tr_std[:, 48:])] + [l2_dense(Z_tr_svd[bn]) for bn in ("svd_p5", "svd_r7", "svd_yose", "svd_xtac")],
        axis=1,
    ).astype(np.float32)

    plda_models = {
        "dense": fit_global_plda(D_tr_std, tr_pl, tr_sc, out_dim=96, shrink=0.25),
        "v3_full": fit_global_plda(E_tr_full, tr_pl, tr_sc, out_dim=144, shrink=0.25),
        "v3_noopen": fit_global_plda(E_tr_noopen, tr_pl, tr_sc, out_dim=128, shrink=0.25),
    }
    del D_tr_std, Z_tr_svd, E_tr_full, E_tr_noopen, tr_pl, tr_sc
    gc.collect()

    # Extract val (41,347 games) and score ONLY s31!
    say("Extracting val (41,347) & scoring s31 ONLY...", t0)
    X_val, D_val, m_val = extract_moves_npz_v3(os.path.join(G2A_INPUT_DIR, "moves_val.npz"), chunk=10000)
    X_val_csc = X_val.tocsc()
    del X_val
    gc.collect()

    D_val_std = apply_color_std(D_val, m_val["scol"], d_stats)
    Z_val_svd = {}
    for bn, (c0, c1, _) in SVD_BLOCKS_V3.items():
        Xvb = l2_csr(sublinear_tf_csr(X_val_csc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1]))
        Z_val_svd[bn] = (Xvb @ svd_V[bn]).astype(np.float32)
    E_val_full = np.concatenate(
        [l2_dense(D_val_std)] + [l2_dense(Z_val_svd[bn]) for bn in ("svd_p5", "svd_r7", "svd_wtrie", "svd_yose", "svd_xtac")],
        axis=1,
    ).astype(np.float32)
    E_val_noopen = np.concatenate(
        [l2_dense(D_val_std[:, 48:])] + [l2_dense(Z_val_svd[bn]) for bn in ("svd_p5", "svd_r7", "svd_yose", "svd_xtac")],
        axis=1,
    ).astype(np.float32)

    val_embs = {
        "dense": project_global_plda(D_val_std, m_val["scol"], plda_models["dense"]),
        "v3_full": project_global_plda(E_val_full, m_val["scol"], plda_models["v3_full"]),
        "v3_noopen": project_global_plda(E_val_noopen, m_val["scol"], plda_models["v3_noopen"]),
    }
    psis = {k: plda_models[k]["psi"] for k in ("dense", "v3_full", "v3_noopen")}

    ev = C11.ValClean600Evaluator()
    s31 = ev.splits["s31"]
    assert np.array_equal(m_val["gidx"], ev.assets.vg), "moves_val gidx mismatch!"
    g2r_val = np.full(int(m_val["gidx"].max()) + 1, -1, np.int32)
    g2r_val[m_val["gidx"]] = np.arange(len(m_val["gidx"]), dtype=np.int32)

    raw_s31 = _score_all_raw_for_pools(
        X_val_csc, m_val["scol"], idf_all, avgdl_map, muB_map, muW_map, val_embs, psis, s31.pools, g2r_val
    )
    raw_rr_s31 = {k: round(float(rr(v, s31.ans).mean()), 6) for k, v in raw_s31.items()}
    say("Top 10 raw StyloV3-100k features on s31:", t0)
    for k, v in sorted(raw_rr_s31.items(), key=lambda kv: -kv[1])[:10]:
        say(f"  {k:36s}: {v:.6f}", t0)

    comp_s31, _, weights_meta = _fit_and_apply_composites_s31(raw_s31, s31, {})
    ortho_res = _eval_orthogonal_on_s31(ev, comp_s31, t0)

    gate_b_pass = (
        est_846k_4t_min < 90.0
        and ortho_res["stylo_v3_party"]["part_y"] >= 0.08
        and ortho_res["stage1_plus_slices"]["all"]["delta_rr"] > 0.0
    )
    out = dict(
        gate_b_pass=bool(gate_b_pass),
        n_train_games=int(n_tot),
        zero_leakage_verified=True,
        ex_100k_1thread_s=round(ex_100k_s, 2),
        est_846k_4worker_min=round(est_846k_4t_min, 2),
        raw_rr_s31=raw_rr_s31,
        composite_weights=weights_meta,
        ortho_eval_s31=ortho_res,
        elapsed_s=round(time.time() - t0, 1),
    )
    out_p = os.path.join(OUT_DIR, "gate_b_100k_results.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    V3.update_state(
        "gate_b_done",
        "in_progress",
        dict(
            gate_b_pass=bool(gate_b_pass),
            gate_b_v3_solo_rr=ortho_res["stylo_v3_solo_rr"],
            gate_b_v3_party=ortho_res["stylo_v3_party"]["part_y"],
            gate_b_stage1_delta=ortho_res["stage1_plus_slices"]["all"]["delta_rr"],
            gate_b_stage2_delta=ortho_res["stage2_plus_slices"]["all"]["delta_rr"],
            gate_b_est_846k_min=round(est_846k_4t_min, 2),
        ),
    )
    say(f"=== Gate B VERDICT: {'PASS' if gate_b_pass else 'FAIL'} | Saved {out_p} ===", t0)


def run_full_846k(t0: float):
    """Full 845,946 non-val training game streaming extraction, rSVD, Global PLDA & Val/Test scoring.
    Strictly <= 4 CPU workers, peak disk < 220 MB, 0 leakage verified, s32 blind during run!"""
    say("=== Full StyloV3-846k Streaming Pipeline (4 workers, 0 leakage, < 250 MB disk) ===", t0)
    V3.update_state("full_846k_started", "in_progress")

    moves_path = os.path.join(RAW_PROC_DIR, "moves.npy")
    offs_path = os.path.join(RAW_PROC_DIR, "offs.npy")
    meta = np.load(os.path.join(RAW_PROC_DIR, "meta.npz"))
    val_pkl = pickle.load(open(os.path.join(RAW_PROC_DIR, "val.pkl"), "rb"))

    train_games = val_pkl["train_games"].astype(np.int64)
    val_games = val_pkl["val_games"].astype(np.int64)
    val_players = set(val_pkl["val_players"].tolist())
    all_player = meta["player"].astype(np.int32)
    all_hd = meta["hd"].astype(np.int8)
    all_scol = (meta["color"].astype(np.int8) ^ (all_hd >= 2)).astype(np.int8)

    # STRICT ZERO-LEAKAGE ASSERTIONS
    tr_pl = all_player[train_games]
    tr_sc = all_scol[train_games]
    ov_pl = len(val_players.intersection(set(tr_pl.tolist())))
    ov_g = len(set(val_games.tolist()).intersection(set(train_games.tolist())))
    assert ov_pl == 0, f"PLAYER LEAKAGE: {ov_pl}"
    assert ov_g == 0, f"GAME LEAKAGE: {ov_g}"
    # Verify scol matches moves_val.npz bit-for-bit!
    vz = np.load(os.path.join(G2A_INPUT_DIR, "moves_val.npz"), allow_pickle=False)
    assert np.array_equal(all_scol[vz["gidx"]], vz["scol"]), "scol formula mismatch vs moves_val.npz!"
    del vz

    n_tot = len(train_games)
    say(f"Verified ZERO leakage: train_games={n_tot:,} ({len(np.unique(tr_pl)):,} players), 0 val player/game overlap, 100% scol parity.", t0)

    # Chunk plan: 34 chunks of 25,000 games -> 4 workers process 4 chunks in parallel (~6,250/subchunk)
    CHUNK = 25000
    n_chunks = (n_tot + CHUNK - 1) // CHUNK

    # ------------------------------------------------------------------
    # PASS 1: Exact 845,946-game DF/IDF + avgdl + Dense D_v3 (846k x 192)
    # ------------------------------------------------------------------
    say(f"[Pass 1/3] Streaming {n_tot:,} games (4 workers) -> exact 846k DF/IDF + 846k Dense PLDA...", t0)
    t_p1 = time.time()
    df = np.zeros(E3.VOC_V3, dtype=np.int64)
    dl_sum = {gn: 0.0 for gn in E3.V3_GROUPS}
    D_tr = np.empty((n_tot, E3.N_DENSE_V3), dtype=np.float32)

    with ProcessPoolExecutor(
        max_workers=4,
        initializer=_init_worker_raw,
        initargs=(moves_path, offs_path, all_hd, all_scol),
    ) as ex:
        # Submit batches of 4 subchunks (25k games per wave) so peak RAM stays < 1.5 GB
        SUB = 6250
        pos = 0
        wave = 0
        while pos < n_tot:
            sub_ranges = []
            for _ in range(4):
                if pos >= n_tot:
                    break
                end = min(n_tot, pos + SUB)
                sub_ranges.append((pos, end, train_games[pos:end]))
                pos = end
            futs = [ex.submit(_worker_extract_raw, g) for _, _, g in sub_ranges]
            for (s0, s1, _), fut in zip(sub_ranges, futs):
                Xm, Dm = fut.result()
                D_tr[s0:s1] = Dm
                df += np.bincount(Xm.indices, minlength=E3.VOC_V3)
                Xcsc = Xm.tocsc()
                for gn, (c0, c1) in E3.V3_GROUPS.items():
                    dl_sum[gn] += float(Xcsc[:, c0:c1].sum())
                del Xm, Xcsc, Dm
            wave += 1
            if wave % 8 == 0 or pos >= n_tot:
                say(f"  Pass 1: {pos:,}/{n_tot:,} games ({time.time()-t_p1:.1f}s)", t0)

    idf_all = (np.log((n_tot + 1.0) / (df.astype(np.float64) + 1.0)) + 1.0).astype(np.float32)
    avgdl_map = {gn: dl_sum[gn] / float(n_tot) for gn in E3.V3_GROUPS}

    # Fit 846k color-std & Global Dense PLDA (96d)
    d_stats = fit_color_std(D_tr, tr_sc)
    D_tr_std = apply_color_std(D_tr, tr_sc, d_stats)
    del D_tr
    gc.collect()
    dense_plda = fit_global_plda(D_tr_std, tr_pl, tr_sc, out_dim=96, shrink=0.25)
    # Keep float16 L2-normalized D_tr_std for Pass 3 full/noopen PLDA (~325 MB RAM!)
    D_tr_full_l2 = l2_dense(D_tr_std).astype(np.float16)
    D_tr_noopen_l2 = l2_dense(D_tr_std[:, 48:]).astype(np.float16)
    del D_tr_std
    gc.collect()
    say(f"[Pass 1/3] Done in {time.time()-t_p1:.1f}s (exact 846k IDF & 846k Dense PLDA fitted).", t0)
    V3.update_state("full_846k_pass1_done", "in_progress")

    # ------------------------------------------------------------------
    # PASS 2: Exact 846k muB/muW + Streaming HMT Range Sketch Z_b = X_b^T (X_b Omega_b)
    # ------------------------------------------------------------------
    say(f"[Pass 2/3] Streaming {n_tot:,} games (4 workers) -> exact 846k muB/muW + Streaming rSVD sketch...", t0)
    t_p2 = time.time()
    rng = np.random.default_rng(42)
    ov_pad = 16
    Omega = {bn: rng.standard_normal((c1 - c0, k_dim + ov_pad)).astype(np.float32) for bn, (c0, c1, k_dim) in SVD_BLOCKS_V3.items()}
    Z_sketch = {bn: np.zeros((c1 - c0, k_dim + ov_pad), dtype=np.float64) for bn, (c0, c1, k_dim) in SVD_BLOCKS_V3.items()}
    muB_sum = {gn: np.zeros(c1 - c0, dtype=np.float64) for gn, (c0, c1) in E3.V3_GROUPS.items()}
    muW_sum = {gn: np.zeros(c1 - c0, dtype=np.float64) for gn, (c0, c1) in E3.V3_GROUPS.items()}
    nB_tot = int((tr_sc == 0).sum())
    nW_tot = int((tr_sc == 1).sum())

    with ProcessPoolExecutor(
        max_workers=4,
        initializer=_init_worker_raw,
        initargs=(moves_path, offs_path, all_hd, all_scol),
    ) as ex:
        SUB = 6250
        pos = 0
        wave = 0
        while pos < n_tot:
            sub_ranges = []
            for _ in range(4):
                if pos >= n_tot:
                    break
                end = min(n_tot, pos + SUB)
                sub_ranges.append((pos, end, train_games[pos:end]))
                pos = end
            futs = [ex.submit(_worker_extract_raw, g) for _, _, g in sub_ranges]
            for (s0, s1, _), fut in zip(sub_ranges, futs):
                Xm, _ = fut.result()
                sc_c = tr_sc[s0:s1]
                Xcsc = Xm.tocsc()
                del Xm
                for (gn, (c0, c1)), (bn, (_, _, _)) in zip(E3.V3_GROUPS.items(), SVD_BLOCKS_V3.items()):
                    Xv = l2_csr(sublinear_tf_csr(Xcsc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1]))
                    mB = sc_c == 0
                    mW = sc_c == 1
                    if mB.any():
                        muB_sum[gn] += np.asarray(Xv[mB].sum(0)).ravel()
                    if mW.any():
                        muW_sum[gn] += np.asarray(Xv[mW].sum(0)).ravel()
                    Y = (Xv @ Omega[bn]).astype(np.float32)  # [6250, l]
                    Z_sketch[bn] += (Xv.T @ Y).astype(np.float64)  # [V_b, l]
                del Xcsc
            wave += 1
            if wave % 8 == 0 or pos >= n_tot:
                say(f"  Pass 2: {pos:,}/{n_tot:,} games ({time.time()-t_p2:.1f}s)", t0)

    del Omega
    muB_map = {gn: (muB_sum[gn] / max(nB_tot, 1)).astype(np.float32) for gn in E3.V3_GROUPS}
    muW_map = {gn: (muW_sum[gn] / max(nW_tot, 1)).astype(np.float32) for gn in E3.V3_GROUPS}
    del muB_sum, muW_sum

    # Orthonormalize right singular subspace Q_b [V_b, l]
    Q_right = {}
    for bn in SVD_BLOCKS_V3:
        Qb, _ = np.linalg.qr(Z_sketch[bn].astype(np.float32), mode="reduced")
        Q_right[bn] = np.ascontiguousarray(Qb, dtype=np.float32)
    del Z_sketch
    gc.collect()
    say(f"[Pass 2/3] Done in {time.time()-t_p2:.1f}s (exact 846k muB/muW + 5-block right subspaces Q_b).", t0)
    V3.update_state("full_846k_pass2_done", "in_progress")

    # ------------------------------------------------------------------
    # PASS 3: Project ALL 845,946 games onto Q_b -> exact 846k SVD & 846k Global PLDA!
    # ------------------------------------------------------------------
    say(f"[Pass 3/3] Projecting ALL {n_tot:,} games onto 5-block subspaces -> exact 846k SVD & Global PLDA...", t0)
    t_p3 = time.time()
    # Accumulate Gram matrix G_b = (X Q_b)^T (X Q_b) [l, l] AND store compact float16 projections [846k, l]
    P_tr = {bn: np.empty((n_tot, k_dim + ov_pad), dtype=np.float16) for bn, (_, _, k_dim) in SVD_BLOCKS_V3.items()}
    G_gram = {bn: np.zeros((k_dim + ov_pad, k_dim + ov_pad), dtype=np.float64) for bn, (_, _, k_dim) in SVD_BLOCKS_V3.items()}

    with ProcessPoolExecutor(
        max_workers=4,
        initializer=_init_worker_raw,
        initargs=(moves_path, offs_path, all_hd, all_scol),
    ) as ex:
        SUB = 6250
        pos = 0
        wave = 0
        while pos < n_tot:
            sub_ranges = []
            for _ in range(4):
                if pos >= n_tot:
                    break
                end = min(n_tot, pos + SUB)
                sub_ranges.append((pos, end, train_games[pos:end]))
                pos = end
            futs = [ex.submit(_worker_extract_raw, g) for _, _, g in sub_ranges]
            for (s0, s1, _), fut in zip(sub_ranges, futs):
                Xm, _ = fut.result()
                Xcsc = Xm.tocsc()
                del Xm
                for bn, (c0, c1, _) in SVD_BLOCKS_V3.items():
                    Xv = l2_csr(sublinear_tf_csr(Xcsc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1]))
                    Pc = (Xv @ Q_right[bn]).astype(np.float32)  # [6250, l]
                    P_tr[bn][s0:s1] = Pc.astype(np.float16)
                    G_gram[bn] += Pc.T.astype(np.float64) @ Pc.astype(np.float64)
                del Xcsc
            wave += 1
            if wave % 8 == 0 or pos >= n_tot:
                say(f"  Pass 3: {pos:,}/{n_tot:,} games ({time.time()-t_p3:.1f}s)", t0)

    # Exact top-k right singular vectors V_k = Q_b @ U_k and exact 846k block embeddings!
    svd_V = {}
    Z_tr_l2 = {}
    for bn, (_, _, k_dim) in SVD_BLOCKS_V3.items():
        ev_g, U_g = np.linalg.eigh(0.5 * (G_gram[bn] + G_gram[bn].T))
        idx = np.argsort(ev_g)[::-1][:k_dim]
        Uk = U_g[:, idx].astype(np.float32)  # [l, k_dim]
        svd_V[bn] = (Q_right[bn] @ Uk).astype(np.float32)
        # Project stored 846k P_tr onto Uk in chunks to keep RAM tiny
        Zb = np.empty((n_tot, k_dim), dtype=np.float16)
        for s0 in range(0, n_tot, 50000):
            s1 = min(n_tot, s0 + 50000)
            Zb[s0:s1] = l2_dense(P_tr[bn][s0:s1].astype(np.float32) @ Uk).astype(np.float16)
        Z_tr_l2[bn] = Zb
        del P_tr[bn]
    del P_tr, Q_right, G_gram
    gc.collect()

    say("Fitting FULL 845,946-game Global PLDA (7,207 players) for v3_full & v3_noopen...", t0)
    E_tr_full = np.concatenate(
        [D_tr_full_l2.astype(np.float32)] + [Z_tr_l2[bn].astype(np.float32) for bn in ("svd_p5", "svd_r7", "svd_wtrie", "svd_yose", "svd_xtac")],
        axis=1,
    )
    plda_full = fit_global_plda(E_tr_full, tr_pl, tr_sc, out_dim=144, shrink=0.25)
    del E_tr_full, D_tr_full_l2
    gc.collect()

    E_tr_noopen = np.concatenate(
        [D_tr_noopen_l2.astype(np.float32)] + [Z_tr_l2[bn].astype(np.float32) for bn in ("svd_p5", "svd_r7", "svd_yose", "svd_xtac")],
        axis=1,
    )
    plda_noopen = fit_global_plda(E_tr_noopen, tr_pl, tr_sc, out_dim=128, shrink=0.25)
    del E_tr_noopen, D_tr_noopen_l2, Z_tr_l2
    gc.collect()

    plda_models = {"dense": dense_plda, "v3_full": plda_full, "v3_noopen": plda_noopen}
    psis = {k: plda_models[k]["psi"] for k in ("dense", "v3_full", "v3_noopen")}
    say(f"[Pass 3/3] 846k Global PLDA fitted cleanly in {time.time()-t_p3:.1f}s!", t0)
    V3.update_state("full_846k_pass3_plda_done", "in_progress")

    # ------------------------------------------------------------------
    # Extract & Project VAL (41,347) and TEST (14,200) -> Save compact embeddings + scores
    # ------------------------------------------------------------------
    say("Extracting val (41,347) & test (14,200) + scoring s31, s32, pub2, priv2...", t0)
    X_val, D_val, m_val = extract_moves_npz_v3(os.path.join(G2A_INPUT_DIR, "moves_val.npz"), chunk=10000)
    X_test, D_test, m_test = extract_moves_npz_v3(os.path.join(G2A_INPUT_DIR, "moves_test.npz"), chunk=10000)
    X_val_csc, X_test_csc = X_val.tocsc(), X_test.tocsc()
    del X_val, X_test
    gc.collect()

    D_val_std = apply_color_std(D_val, m_val["scol"], d_stats)
    D_test_std = apply_color_std(D_test, m_test["scol"], d_stats)
    Z_val_svd, Z_test_svd = {}, {}
    for bn, (c0, c1, _) in SVD_BLOCKS_V3.items():
        Z_val_svd[bn] = (l2_csr(sublinear_tf_csr(X_val_csc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1])) @ svd_V[bn]).astype(np.float32)
        Z_test_svd[bn] = (l2_csr(sublinear_tf_csr(X_test_csc[:, c0:c1].tocsr()).multiply(idf_all[c0:c1])) @ svd_V[bn]).astype(np.float32)

    E_val_full = np.concatenate(
        [l2_dense(D_val_std)] + [l2_dense(Z_val_svd[bn]) for bn in ("svd_p5", "svd_r7", "svd_wtrie", "svd_yose", "svd_xtac")],
        axis=1,
    ).astype(np.float32)
    E_test_full = np.concatenate(
        [l2_dense(D_test_std)] + [l2_dense(Z_test_svd[bn]) for bn in ("svd_p5", "svd_r7", "svd_wtrie", "svd_yose", "svd_xtac")],
        axis=1,
    ).astype(np.float32)
    E_val_noopen = np.concatenate(
        [l2_dense(D_val_std[:, 48:])] + [l2_dense(Z_val_svd[bn]) for bn in ("svd_p5", "svd_r7", "svd_yose", "svd_xtac")],
        axis=1,
    ).astype(np.float32)
    E_test_noopen = np.concatenate(
        [l2_dense(D_test_std[:, 48:])] + [l2_dense(Z_test_svd[bn]) for bn in ("svd_p5", "svd_r7", "svd_yose", "svd_xtac")],
        axis=1,
    ).astype(np.float32)

    val_embs = {
        "dense": project_global_plda(D_val_std, m_val["scol"], plda_models["dense"]),
        "v3_full": project_global_plda(E_val_full, m_val["scol"], plda_models["v3_full"]),
        "v3_noopen": project_global_plda(E_val_noopen, m_val["scol"], plda_models["v3_noopen"]),
    }
    test_embs = {
        "dense": project_global_plda(D_test_std, m_test["scol"], plda_models["dense"]),
        "v3_full": project_global_plda(E_test_full, m_test["scol"], plda_models["v3_full"]),
        "v3_noopen": project_global_plda(E_test_noopen, m_test["scol"], plda_models["v3_noopen"]),
    }

    # Save compact reusable embeddings (< 25 MB!)
    emb_p = os.path.join(OUT_DIR, "stylo_v3_846k_embs.npz")
    np.savez_compressed(
        emb_p,
        val_games=m_val["gidx"],
        val_scol=m_val["scol"],
        test_games=m_test["gidx"],
        test_scol=m_test["scol"],
        val_dense=val_embs["dense"].astype(np.float16),
        val_v3_full=val_embs["v3_full"].astype(np.float16),
        val_v3_noopen=val_embs["v3_noopen"].astype(np.float16),
        test_dense=test_embs["dense"].astype(np.float16),
        test_v3_full=test_embs["v3_full"].astype(np.float16),
        test_v3_noopen=test_embs["v3_noopen"].astype(np.float16),
        psi_dense=psis["dense"].astype(np.float32),
        psi_v3_full=psis["v3_full"].astype(np.float32),
        psi_v3_noopen=psis["v3_noopen"].astype(np.float32),
    )
    say(f"Saved {emb_p} ({os.path.getsize(emb_p)/1e6:.2f} MB)", t0)

    # Load pools & score s31, s32, pub2, priv2 (identical zero-leakage math!)
    ev = C11.ValClean600Evaluator()
    s31 = ev.splits["s31"]
    s32 = ev.splits["s32"]
    assert np.array_equal(m_val["gidx"], ev.assets.vg), "moves_val gidx mismatch!"
    g2r_val = np.full(int(m_val["gidx"].max()) + 1, -1, np.int32)
    g2r_val[m_val["gidx"]] = np.arange(len(m_val["gidx"]), dtype=np.int32)
    g2r_test = np.full(int(m_test["gidx"].max()) + 1, -1, np.int32)
    g2r_test[m_test["gidx"]] = np.arange(len(m_test["gidx"]), dtype=np.int32)

    T = pickle.load(open(os.path.join(V7_WT, ".cache_data", "test", "test.pkl"), "rb"))
    test_pools = {}
    test_ids = {}
    for p in T["pools"]:
        if p["kind"] == "id2":
            test_pools[p["name"]] = [dict(cand=p["cand"], q=[g for _, g in p["q"]])]
            test_ids[p["name"]] = dict(
                qids=np.array([qid for qid, _ in p["q"]]),
                cand_ids=np.array(p["cand_ids"]),
            )

    raw_s31 = _score_all_raw_for_pools(X_val_csc, m_val["scol"], idf_all, avgdl_map, muB_map, muW_map, val_embs, psis, s31.pools, g2r_val)
    raw_s32 = _score_all_raw_for_pools(X_val_csc, m_val["scol"], idf_all, avgdl_map, muB_map, muW_map, val_embs, psis, s32.pools, g2r_val)
    raw_pub2 = _score_all_raw_for_pools(X_test_csc, m_test["scol"], idf_all, avgdl_map, muB_map, muW_map, test_embs, psis, test_pools["pub2"], g2r_test)
    raw_priv2 = _score_all_raw_for_pools(X_test_csc, m_test["scol"], idf_all, avgdl_map, muB_map, muW_map, test_embs, psis, test_pools["priv2"], g2r_test)

    # Fit composite weights STRICTLY on s31 (5-fold OOF), apply frozen to s32, pub2, priv2!
    comp_s31, comp_other, weights_meta = _fit_and_apply_composites_s31(
        raw_s31, s31, {"s32": raw_s32, "pub2": raw_pub2, "priv2": raw_priv2}
    )

    # Save compact Val & Test composite score matrices (0 NaN/Inf assertions!)
    val_pack = {}
    for c in COL_V3 + ["V3_solo_cl"]:
        assert np.isfinite(comp_s31[c]).all() and np.isfinite(comp_other["s32"][c]).all(), f"Non-finite in {c}!"
        val_pack[f"s31_{c}"] = comp_s31[c].astype(np.float16)
        val_pack[f"s32_{c}"] = comp_other["s32"][c].astype(np.float16)
    val_p = os.path.join(OUT_DIR, "stylo_v3_846k_val_scores.npz")
    np.savez_compressed(val_p, **val_pack)

    test_pack = dict(
        pub2_qids=test_ids["pub2"]["qids"],
        pub2_cand_ids=test_ids["pub2"]["cand_ids"],
        priv2_qids=test_ids["priv2"]["qids"],
        priv2_cand_ids=test_ids["priv2"]["cand_ids"],
    )
    for pn in ("pub2", "priv2"):
        for c in COL_V3 + ["V3_solo_cl"]:
            arr = comp_other[pn][c].astype(np.float32)
            assert arr.shape == (400, 600) and np.isfinite(arr).all(), f"Bad test {pn}_{c}: {arr.shape}"
            test_pack[f"{pn}_{c}"] = arr.astype(np.float16)
    test_p = os.path.join(OUT_DIR, "stylo_v3_846k_test_scores.npz")
    np.savez_compressed(test_p, **test_pack)
    say(
        f"Saved val scores ({os.path.getsize(val_p)/1e6:.2f} MB) & test scores ({os.path.getsize(test_p)/1e6:.2f} MB) | "
        f"total artifact dir={V3.dir_size_mb(OUT_DIR):.2f} MB",
        t0,
    )

    # Evaluate ONLY on s31 (s32 stays strictly blind!)
    ortho_res = _eval_orthogonal_on_s31(ev, comp_s31, t0)
    raw_rr_s31 = {k: round(float(rr(v, s31.ans).mean()), 6) for k, v in raw_s31.items()}
    summary = dict(
        mode="full_846k",
        n_train_games=int(n_tot),
        n_train_players=int(len(np.unique(tr_pl))),
        zero_leakage_verified=True,
        s32_evaluated=False,
        raw_rr_s31=raw_rr_s31,
        composite_weights=weights_meta,
        ortho_eval_s31=ortho_res,
        artifact_dir_mb=round(V3.dir_size_mb(OUT_DIR), 2),
        elapsed_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(OUT_DIR, "stylo_v3_846k_s31_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    V3.update_state(
        "full_846k_done",
        "in_progress",
        dict(
            full_846k_v3_solo_rr_s31=ortho_res["stylo_v3_solo_rr"],
            full_846k_v3_party_s31=ortho_res["stylo_v3_party"]["part_y"],
            full_846k_stage1_delta_s31=ortho_res["stage1_plus_slices"]["all"]["delta_rr"],
            full_846k_stage2_delta_s31=ortho_res["stage2_plus_slices"]["all"]["delta_rr"],
            artifact_dir_mb=round(V3.dir_size_mb(OUT_DIR), 2),
            s32_touched=False,
        ),
    )
    say(f"=== Full StyloV3-846k COMPLETE in {time.time()-t0:.1f}s (dir={V3.dir_size_mb(OUT_DIR):.2f} MB) ===", t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate_b_100k", "full_846k"], required=True)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.mode == "gate_b_100k":
        run_gate_b_100k(t0)
    else:
        run_full_846k(t0)


if __name__ == "__main__":
    main()
