#!/usr/bin/env python3
"""Convert annotate_shards.py output (OUTDIR/shard_*.npz, one object array per game) into the layout of the shared humansl10_target shards
(part_<first>_<last+1>.npz with flat per-move arrays: gidx int32, move_number int16 (1-based = turn + 1), action int16, actual / maximum / value float32 [n, 10]),
so that external/humansl/build_cache.py reads test games exactly like the training games.
usage: python -m external.humansl.to_shards IN_DIR OUT_DIR [--games GAMES.npy] [--src test]      (paths relative to AICUP_GO_ROOT)
With --games every listed game must be present, fully annotated (no NaN) and have one row per target move of the test bundle."""
import os, glob, argparse, numpy as np
from aicup_go.games import load_test_bundle
from aicup_go.paths import resolve
ap = argparse.ArgumentParser(); ap.add_argument("indir"); ap.add_argument("outdir"); ap.add_argument("--games", default=""); ap.add_argument("--src", default="test")
a = ap.parse_args(); a.indir, a.outdir = resolve(a.indir), resolve(a.outdir); a.games = resolve(a.games) if a.games else ""; os.makedirs(a.outdir, exist_ok=True)
assert a.src == "test", "only the test bundle is annotated by us (the training games come from the team shards)"
seen = {}; nmove = 0
for f in sorted(glob.glob(os.path.join(a.indir, "shard_*.npz"))):
    if f.endswith(".tmp.npz") or f.endswith(".games.npy"): continue
    z = np.load(f, allow_pickle=True); g = z["gidx"]
    cols = {k: np.concatenate([np.asarray(x, np.float32) for x in z[k]]) for k in ("actual", "maximum", "value")}
    for k, v in cols.items(): assert np.isfinite(v).all(), f"{f}: non-finite {k}"
    n = np.array([len(t) for t in z["turns"]]); assert (n > 0).all(), f"{f}: game without target moves"
    np.savez(os.path.join(a.outdir, f"part_{int(g[0]):07d}_{int(g[-1]) + 1:07d}.npz"), gidx=np.repeat(g, n).astype(np.int32),
             move_number=(np.concatenate(list(z["turns"])) + 1).astype(np.int16), action=np.concatenate(list(z["action"])).astype(np.int16), **cols)
    for gi, ni in zip(g, n): assert int(gi) not in seen, f"duplicate game {gi}"; seen[int(gi)] = int(ni)
    nmove += int(n.sum())
print("games", len(seen), "moves", nmove)
if a.games:
    want = np.load(a.games); miss = [int(g) for g in want if int(g) not in seen]; assert not miss, f"{len(miss)} games missing, e.g. {miss[:5]}"
    T = load_test_bundle(); bad = 0
    for g in want:
        s = np.asarray(T["moves"][T["offs"][g]:T["offs"][g + 1]]); k = int(((s >> 9) == T["scol"][g]).sum()); bad += k != seen[int(g)]
    assert bad == 0, f"{bad} games with a different number of annotated moves than target moves"
    print("coverage ok:", len(want), "games, all target moves annotated")
