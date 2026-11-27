"""Compact HSL3 cache of one HumanSL shard directory (team shards humansl10_target/shard<k>/ or our own test annotation).

Input : DIR/part_*.npz with flat per-move rows: gidx int32, move_number (1-based), actual / maximum / value float32 [rows, 10] (10 KataGo
        HumanSL rank profiles: probability of the played move, maximum legal policy, one-visit winrate).
Output: PREFIX_g.npy (games, ascending), PREFIX_off.npy (row offsets, games + 1), PREFIX_t.npy (int16 turn = move_number - 1),
        PREFIX_x.npy float16 [rows, 30] = [log p(played) clipped -14..0, log(p / max p) clipped -14..2, value] per profile.
Duplicated (game, turn) rows are dropped; unreadable parts (still downloading) are skipped.
usage: python -m external.humansl.build_cache DIR PREFIX [--nproc 20]      (relative paths below AICUP_GO_ROOT)
"""
import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np

from aicup_go.paths import ensure_parent, resolve


def _load(p):
    """One part file -> (gidx int32, turn int16, X float16 [rows, 30]) or None if unreadable."""
    try:
        z = np.load(p); g = z["gidx"].astype(np.int32)
        lp = np.clip(np.log(z["actual"] + 1e-6), -14, 0); lr = np.clip(lp - np.log(z["maximum"] + 1e-6), -14, 2)
        X = np.concatenate([lp, lr, z["value"]], 1).astype(np.float16)
        return g, (z["move_number"].astype(np.int32) - 1).astype(np.int16), X
    except Exception as e:  # a part that is still being downloaded
        print("skip", os.path.basename(p), type(e).__name__, flush=True); return None


def build(d, pre, nproc):
    t0 = time.time(); files = sorted(glob.glob(os.path.join(d, "part_*.npz")))
    with Pool(nproc) as p:
        parts = [r for r in p.map(_load, files, chunksize=32) if r is not None]
    g = np.concatenate([r[0] for r in parts]); t = np.concatenate([r[1] for r in parts]); x = np.concatenate([r[2] for r in parts]); del parts
    o = np.lexsort((t, g)); g, t, x = g[o], t[o], x[o]
    dup = np.r_[False, (g[1:] == g[:-1]) & (t[1:] == t[:-1])]
    if dup.any():
        print("duplicate rows dropped", int(dup.sum())); k = ~dup; g, t, x = g[k], t[k], x[k]
    ug, st, cnt = np.unique(g, return_index=True, return_counts=True); off = np.r_[st, len(g)].astype(np.int64)
    assert np.isfinite(x.astype(np.float32)).all()
    for suf, arr in (("_g.npy", ug), ("_off.npy", off), ("_t.npy", t), ("_x.npy", x)): np.save(ensure_parent(pre + suf), arr)
    print(os.path.basename(d), "files", len(files), "games", len(ug), "rows", len(g), "rows/game", round(len(g) / len(ug), 1), "train games", int((ug < 1000000).sum()), "GB", round(x.nbytes / 2**30, 2), round(time.time() - t0), "s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir"); ap.add_argument("prefix"); ap.add_argument("--nproc", type=int, default=20)
    a = ap.parse_args(); build(resolve(a.dir), resolve(a.prefix), a.nproc)


if __name__ == "__main__":
    main()
