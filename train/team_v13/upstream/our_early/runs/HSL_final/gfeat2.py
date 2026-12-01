#!/usr/bin/env python3
"""Richer per-game HumanSL features (gfeat.py's 103 + move-bucket profile fits, histograms, winrate trajectory, board-position style).
Usage (work root): gfeat2.py {target|opponent} OUT.npz"""
import os, sys, glob, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gfeat
A = gfeat.A; DIRS = gfeat.DIRS; EPS = gfeat.EPS


def feats2(act, mx, val, mn, pos):
    base = gfeat.feats(act, mx, val, mn)
    lp = np.log(act + EPS); lm = np.log(mx + EPS); n = len(lp); ex = []
    # 6 buckets of 15 target moves (missing buckets filled with the game mean): mean log p per profile
    for b in range(6):
        s = slice(15 * b, 15 * b + 15); ex.append(lp[s].mean(0) if len(lp[s]) else lp.mean(0))
    # histograms of log p(1d) and of the profile spread lp(9d) - lp(10k), and of log(p/max) (1d)
    for x, e in ((lp[:, 5], [-12, -6, -4, -2.5, -1.2, -0.3, 1]), (lp[:, 9] - lp[:, 0], [-8, -2, -0.7, -0.2, 0.2, 0.7, 2, 8]), (lp[:, 5] - lm[:, 5], [-12, -6, -4, -2.5, -1.2, -0.01, 1])):
        ex.append(np.histogram(x, bins=e)[0] / n)
    # winrate trajectory (1d profile) and its roughness
    v = val[:, 5]; q = max(1, n // 4)
    ex.append([v[:q].mean(), v[q:2 * q].mean() if n > q else v.mean(), v[2 * q:3 * q].mean() if n > 2 * q else v.mean(), v[3 * q:].mean(), v.min(), v.max(), np.abs(np.diff(v)).mean() if n > 1 else 0.0])
    # board-position style of the played moves (line from the edge, corner-ness)
    y, x_ = pos // 19, pos % 19; line = np.minimum(np.minimum(y, 18 - y), np.minimum(x_, 18 - x_)); ex.append(np.bincount(np.minimum(line, 6), minlength=7) / n)
    return np.concatenate([base] + [np.asarray(e, np.float32).ravel() for e in ex])


def work(path):
    z = np.load(path); g = z["gidx"]; out = []; ids = []
    b = np.flatnonzero(np.diff(g)) + 1
    for s, e in zip(np.r_[0, b], np.r_[b, len(g)]):
        pos = z["action"][s:e].astype(np.int64); pos = np.where(pos == 361, 0, (18 - pos // 19) * 19 + pos % 19)   # undo the mirrored board
        out.append(feats2(z["actual"][s:e], z["maximum"][s:e], z["value"][s:e], z["move_number"][s:e], pos)); ids.append(g[s])
    return np.array(ids, np.int32), np.stack(out)


if __name__ == "__main__":
    kind, outp = sys.argv[1], sys.argv[2]
    fs = sorted(glob.glob(os.path.join(A, DIRS[kind], "part_*.npz")))
    with Pool(24) as p: res = p.map(work, fs, chunksize=16)
    ids = np.concatenate([r[0] for r in res]); F = np.concatenate([r[1] for r in res]); o = np.argsort(ids); np.savez(outp, gidx=ids[o], F=F[o]); print(kind, F.shape, np.isnan(F).sum())
