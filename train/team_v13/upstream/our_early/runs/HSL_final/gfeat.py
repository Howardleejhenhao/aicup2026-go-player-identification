#!/usr/bin/env python3
"""Per-game HumanSL feature vectors from the annotated shards (target or opponent).
Usage: gfeat.py {target|opponent} OUT.npz     (run from the work root; reads ext/strength_predict-artifacts only)
Each game -> F features computed over the annotated player's moves: for each of the 10 profiles k
  mean log p_k(actual), top-1 rate, mean log(p/max), mean log max, mean value, blunder rate (p<0.01),
  mean log p by phase (move_number <40, 40-119, >=120) and a histogram of the best-fitting profile.
"""
import os, sys, glob, re, numpy as np
from multiprocessing import Pool
A = "ext/strength_predict-artifacts"
DIRS = {"target": "humansl10_target/shard0", "opponent": "humansl10_opponent/train/shard3"}
EPS = 1e-6


MAXMN = 10 ** 9; PROF = list(range(10))


def feats(act, mx, val, mn):
    s0 = mn < MAXMN
    if not s0.any(): s0[:1] = True
    act, mx, val, mn = act[s0][:, PROF], mx[s0][:, PROF], val[s0][:, PROF], mn[s0]
    lp = np.log(act + EPS); lm = np.log(mx + EPS)
    f = [lp.mean(0), (act >= mx * 0.9999).mean(0), (lp - lm).mean(0), lm.mean(0), val.mean(0), (act < 0.01).mean(0)]
    for lo, hi in ((0, 40), (40, 120), (120, 10 ** 6)):
        s = (mn >= lo) & (mn < hi)
        f.append(lp[s].mean(0) if s.any() else lp.mean(0))
    best = np.bincount(lp.argmax(1), minlength=len(PROF)) / len(lp)
    f.append(best); f.append([np.log(len(lp)), lp.mean(), (lp - lm).mean()])
    return np.concatenate([np.asarray(x, np.float32).ravel() for x in f])


def _init(m, p):
    global MAXMN, PROF
    MAXMN, PROF = m, p


def work(path):
    z = np.load(path)
    g = z["gidx"]; out = []; ids = []
    b = np.flatnonzero(np.diff(g)) + 1
    for s, e in zip(np.r_[0, b], np.r_[b, len(g)]):
        out.append(feats(z["actual"][s:e], z["maximum"][s:e], z["value"][s:e], z["move_number"][s:e])); ids.append(g[s])
    return np.array(ids, np.int32), np.stack(out)


if __name__ == "__main__":
    kind, outp = sys.argv[1], sys.argv[2]
    for a in sys.argv[3:]:
        if a.startswith("--maxmn="): MAXMN = int(a.split("=")[1])        # keep only moves with move_number < N (both colours counted)
        if a.startswith("--prof="): PROF = [int(x) for x in a.split("=")[1].split(",")]   # profile indices into the 10 profiles
    fs = sorted(glob.glob(os.path.join(A, DIRS[kind], "part_*.npz")))
    with Pool(24, initializer=_init, initargs=(MAXMN, PROF)) as p:
        res = p.map(work, fs, chunksize=16)
    ids = np.concatenate([r[0] for r in res]); F = np.concatenate([r[1] for r in res])
    o = np.argsort(ids); np.savez(outp, gidx=ids[o], F=F[o])
    print(kind, len(ids), F.shape, np.isnan(F).sum())
