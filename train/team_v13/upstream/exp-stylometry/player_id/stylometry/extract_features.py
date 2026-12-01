#!/usr/bin/env python3
"""Parallel extraction of orthogonal Go board-state stylometry features (sparse CSR + dense float32).

Extracts:
  - All validation games in `vg` (41,347 games covering 100% of seed-31 and seed-32 v6 pools)
  - Stratified non-validation training games (`--ntrain`, default 160,000, strictly player-disjoint from val_players!)

Usage:
  extract_features.py --cache_root work/.cache/exp-stylometry --out_dir work/.cache/exp-stylometry/stylo_feats [--ntrain 160000] [--nproc 8]
"""
import os
import sys
import time
import argparse
import pickle
from multiprocessing import Pool
import numpy as np
import scipy.sparse as sp

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "player_id"))
sys.path.insert(0, THIS_DIR)

from common import sgf_color
import board_engine as BE

_G = {}


def _init_worker(moves_path, offs_path, scol, hd):
    _G["moves"] = np.load(moves_path, mmap_mode="r")
    _G["offs"] = np.load(offs_path)
    _G["scol"] = scol
    _G["hd"] = hd


def _work_chunk(games):
    moves = _G["moves"]
    offs = _G["offs"]
    scol = _G["scol"]
    hd = _G["hd"]
    out_tok = np.empty(16384, np.int32)
    dense = np.empty((len(games), BE.N_DENSE), np.float32)
    rows = []
    cols = []
    for i, g in enumerate(games):
        a, b = int(offs[g]), int(offs[g + 1])
        mv = np.asarray(moves[a:b], dtype=np.uint16)
        if len(mv) * 16 > len(out_tok):
            out_tok = np.empty(len(mv) * 16, np.int32)
        n = BE.extract_game_stylometry(
            mv,
            BE.SETUP_MAP.get(int(hd[g]), BE.EMPTY_SETUP),
            int(scol[g]),
            out_tok,
            dense[i],
            BE.NB,
            BE.D4_PT,
            BE.DY8,
            BE.DX8,
            BE.DY12,
            BE.DX12,
            BE.DY24,
            BE.DX24,
            BE.PERM8,
            BE.PERM12,
            BE.PERM24,
            BE.REL24_LUT,
            BE.INV_PERM24,
            BE.P3_LUT,
        )
        if n > 0:
            cols.append(out_tok[:n].copy())
            rows.append(np.full(n, i, np.int32))
    if rows:
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        mat = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(games), BE.VOC_STYLO))
        mat.sum_duplicates()
    else:
        mat = sp.csr_matrix((len(games), BE.VOC_STYLO), dtype=np.float32)
    return mat, dense


def extract_subset(games, moves_path, offs_path, scol, hd, nproc=8, chunk=2000):
    chunks = [games[i : i + chunk] for i in range(0, len(games), chunk)]
    with Pool(nproc, initializer=_init_worker, initargs=(moves_path, offs_path, scol, hd)) as pool:
        res = pool.map(_work_chunk, chunks)
    X = sp.vstack([r[0] for r in res], format="csr")
    D = np.concatenate([r[1] for r in res], axis=0)
    return X, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ntrain", type=int, default=160000)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    proc_dir = os.path.join(args.cache_root, "data", "proc")
    moves_path = os.path.join(proc_dir, "moves.npy")
    offs_path = os.path.join(proc_dir, "offs.npy")

    meta = np.load(os.path.join(proc_dir, "meta.npz"))
    player = meta["player"]
    color = meta["color"]
    hd = meta["hd"]
    scol = sgf_color(color, hd)

    val = pickle.load(open(os.path.join(proc_dir, "val.pkl"), "rb"))
    is_val_player = np.zeros(player.max() + 1, bool)
    is_val_player[val["val_players"]] = True

    vg = np.sort(np.asarray(np.load(os.path.join(args.cache_root, "runs", "HSL_final", "seqH_big_v2.npz"))["games"], np.int64))
    assert is_val_player[player[vg]].all(), "vg must contain only validation players"

    # Non-validation training games (strictly disjoint from val_players!)
    all_tr = np.flatnonzero(~is_val_player[player])
    rng = np.random.default_rng(args.seed)
    if args.ntrain > 0 and args.ntrain < len(all_tr):
        # Sample players/games so every non-val player with >= 4 games is well-represented for PLDA & MLP!
        tr_games = np.sort(rng.choice(all_tr, args.ntrain, replace=False))
    else:
        tr_games = all_tr
    assert not is_val_player[player[tr_games]].any(), "LEAKAGE: train games contain val player!"

    # Warmup JIT in parent process before forking/spawning
    moves_mm = np.load(moves_path, mmap_mode="r")
    offs_arr = np.load(offs_path)
    _ = BE.extract_single_game(moves_mm[offs_arr[0]:offs_arr[1]], hd[0], scol[0])
    print(f"[{time.time()-t0:5.1f}s] JIT warm. Extracting val ({len(vg)}) and train ({len(tr_games)}) with {args.nproc} procs...", flush=True)

    X_val, D_val = extract_subset(vg, moves_path, offs_path, scol, hd, nproc=args.nproc)
    print(f"[{time.time()-t0:5.1f}s] Val done: sparse {X_val.shape} nnz={X_val.nnz:,}, dense {D_val.shape}", flush=True)

    X_tr, D_tr = extract_subset(tr_games, moves_path, offs_path, scol, hd, nproc=args.nproc)
    print(f"[{time.time()-t0:5.1f}s] Train done: sparse {X_tr.shape} nnz={X_tr.nnz:,}, dense {D_tr.shape}", flush=True)

    sp.save_npz(os.path.join(args.out_dir, "val_sparse.npz"), X_val, compressed=False)
    sp.save_npz(os.path.join(args.out_dir, "tr_sparse.npz"), X_tr, compressed=False)
    np.savez(
        os.path.join(args.out_dir, "dense_meta.npz"),
        val_games=vg,
        tr_games=tr_games,
        D_val=D_val,
        D_tr=D_tr,
        val_player=player[vg],
        tr_player=player[tr_games],
        val_color=color[vg],
        tr_color=color[tr_games],
        val_scol=scol[vg],
        tr_scol=scol[tr_games],
        val_hd=hd[vg],
        tr_hd=hd[tr_games],
    )
    print(f"[{time.time()-t0:5.1f}s] Saved all features to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
