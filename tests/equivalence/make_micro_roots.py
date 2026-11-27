"""Build the tiny data root of the training equivalence tests from the smoke-test subsets (scripts/smoke_test.sh "subset" step).

  python tests/equivalence/make_micro_roots.py --t1 SMOKE_T1_WORK --out OUT_DIR

OUT_DIR/t1: HumanSL shard caches restricted to the games of 120 training players + 30 validation players (all their
            games in the subset) and 1,200 pool-2 test games (test_id2); everything else (meta, val split, moves, shape codes, LZ vectors)
            is a symlink into SMOKE_T1_WORK.
The selection is deterministic (seed 0), so the original and the refactored code always see the same rows.
"""
import argparse
import os
import pickle

import numpy as np


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def cut_cache(src_pre, dst_pre, keep_games):
    """Copy the rows of the games in keep_games of a compact cache (_g/_off/_t[/_x])."""
    g = np.load(src_pre + "_g.npy"); off = np.load(src_pre + "_off.npy"); k = np.isin(g, keep_games); rm = np.repeat(k, np.diff(off))
    os.makedirs(os.path.dirname(dst_pre), exist_ok=True)
    np.save(dst_pre + "_g.npy", g[k]); np.save(dst_pre + "_off.npy", np.r_[0, np.cumsum(np.diff(off)[k])].astype(off.dtype))
    np.save(dst_pre + "_t.npy", np.load(src_pre + "_t.npy")[rm])
    if os.path.exists(src_pre + "_x.npy"): np.save(dst_pre + "_x.npy", np.load(src_pre + "_x.npy", mmap_mode="r")[np.flatnonzero(rm)])
    return int(k.sum())


def common_links(src, dst):
    for p in ("data/proc/meta.npz", "data/proc/moves.npy", "data/proc/offs.npy", "data/proc/val.pkl", "data/proc/test.pkl",
              "runs/HSL3/extra_train.npz", "runs/HSL3/extra_test.npz"):
        link(os.path.join(src, p), os.path.join(dst, p))
    for f in ("lz_own.npy", "lz_opp.npy", "lzt_own.npy", "lzt_opp.npy"):
        if os.path.exists(os.path.join(src, "runs/HSL3/cache", f)): link(os.path.join(src, "runs/HSL3/cache", f), os.path.join(dst, "runs/HSL3/cache", f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t1", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); rng = np.random.default_rng(0)
    src, dst = a.t1, os.path.join(a.out, "t1"); common_links(src, dst)
    player = np.load(os.path.join(src, "data/proc/meta.npz"))["player"]
    vp = np.asarray(pickle.load(open(os.path.join(src, "data/proc/val.pkl"), "rb"))["val_players"])
    g_all = np.unique(np.concatenate([np.load(os.path.join(src, f"runs/HSL3/cache/shard{s}_g.npy")) for s in range(4)]))
    g_all = g_all[g_all < 1_000_000]; pl = player[g_all]
    tp = rng.choice(np.setdiff1d(np.unique(pl), vp), 120, replace=False); vv = rng.choice(np.intersect1d(np.unique(pl), vp), 30, replace=False)
    keep = g_all[np.isin(pl, np.concatenate([tp, vv]))]
    for s in range(4):
        n = cut_cache(os.path.join(src, f"runs/HSL3/cache/shard{s}"), os.path.join(dst, f"runs/HSL3/cache/shard{s}"), keep); print("t1 shard", s, n, "games")
    tg = np.load(os.path.join(src, "runs/HSL3/cache/test_id2_g.npy")); tk = np.sort(rng.choice(tg, 1200, replace=False))
    print("t1 test_id2", cut_cache(os.path.join(src, "runs/HSL3/cache/test_id2"), os.path.join(dst, "runs/HSL3/cache/test_id2"), tk), "games")

if __name__ == "__main__":
    main()
