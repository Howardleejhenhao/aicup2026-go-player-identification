#!/usr/bin/env python3
"""Fast parallel loader for existing HumanSL per-move sequence shards (shard0 & test_parts).

Zero new test annotation, zero extra disk cache: loads directly into Host RAM (~3.1 GB for 272k games at L=176)
in ~13 seconds on the RTX 5060 workstation.
"""
import os
import glob
from multiprocessing import Pool
import numpy as np

MNMAX = 511
DEFAULT_L = 176


def parts_of(d):
    return sorted(glob.glob(os.path.join(d, "part_*.npz")))


def _load_part(arg):
    path, L = arg
    z = np.load(path)
    g = z["gidx"]
    b = np.flatnonzero(np.diff(g)) + 1
    lp = np.clip(np.log(z["actual"] + 1e-6), -14.0, 0.0)
    lr = np.clip(lp - np.log(z["maximum"] + 1e-6), -14.0, 2.0)
    X = np.concatenate([lp, lr, z["value"]], axis=1).astype(np.float16)
    act = z["action"].astype(np.int16)
    mn = np.minimum(z["move_number"], MNMAX).astype(np.int16)
    out = []
    for s, e in zip(np.r_[0, b], np.r_[b, len(g)]):
        end = min(int(e), int(s) + L)
        out.append((int(g[s]), X[s:end], act[s:end], mn[s:end]))
    return out


def load_dir(d, L=DEFAULT_L, games=None, nproc=16):
    """Load HumanSL part_*.npz directory -> (gid, lens, X[N,L,30] f16, A[N,L] i16, M[N,L] i16)."""
    files = parts_of(d)
    assert len(files) > 0, f"No part_*.npz found in {d}"
    with Pool(nproc) as p:
        parts = p.map(_load_part, [(f, L) for f in files], chunksize=16)
    rows = sorted((r for pp in parts for r in pp), key=lambda r: r[0])
    del parts
    if games is not None:
        keep = set(int(g) for g in games)
        rows = [r for r in rows if r[0] in keep]
    N = len(rows)
    gid = np.array([r[0] for r in rows], dtype=np.int32)
    lens = np.array([len(r[1]) for r in rows], dtype=np.int16)
    X = np.zeros((N, L, 30), dtype=np.float16)
    A = np.full((N, L), 362, dtype=np.int16)
    M = np.zeros((N, L), dtype=np.int16)
    for i, (_, x, ac, m) in enumerate(rows):
        n = len(x)
        X[i, :n] = x
        A[i, :n] = ac
        M[i, :n] = m
    return gid, lens, X, A, M
