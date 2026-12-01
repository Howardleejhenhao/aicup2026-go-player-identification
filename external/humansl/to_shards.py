#!/usr/bin/env python3
"""Convert annotate_shards.py output (OUTDIR/shard_*.npz, one object array per game) into the layout of the shared humansl10_target shards
(part_<first>_<last+1>.npz with flat per-move arrays: gidx int32, move_number int16 (1-based = turn + 1), action int16, actual / maximum / value float32 [n, 10]),
so that external/humansl/build_cache.py reads test games exactly like the training games.
usage: python -m external.humansl.to_shards IN_DIR OUT_DIR [--games GAMES.npy] [--src test|train] [--side scol|label] [--team-layout]
       (paths relative to AICUP_GO_ROOT)
With --games every listed game must be present, fully annotated (no NaN) and have one row per target move of the source (test bundle, or
data/proc for --src train; target moves = the --side given to annotate.py).
--team-layout (regeneration of the team shards, external/humansl/regenerate_team_shards.sh): one part per 32-game chunk of game ids, written to
OUT_DIR/shard<chunk % 4>/part_<32 chunk>_<32 chunk + 32>.npz, the file layout of the team dataset humansl10_target/shard{0..3}; every chunk
must lie inside one input file (annotate_shards.py --shard 192 on the game lists of external/humansl/shard_games.py)."""
import os, glob, argparse, numpy as np
from aicup_go.games import load_test_bundle, sgf_color
from aicup_go.paths import path, resolve
TEAM_GAMES, CHUNK = 1_010_000, 32               # team shard selection = all 1,010,000 games, 32-game chunks, shard = chunk % 4
ap = argparse.ArgumentParser(); ap.add_argument("indir"); ap.add_argument("outdir"); ap.add_argument("--games", default=""); ap.add_argument("--src", default="test")
ap.add_argument("--side", choices=["scol", "label"], default="scol"); ap.add_argument("--team-layout", action="store_true")
a = ap.parse_args(); a.indir, a.outdir = resolve(a.indir), resolve(a.outdir); a.games = resolve(a.games) if a.games else ""; os.makedirs(a.outdir, exist_ok=True)
assert a.src in ("test", "train"), "--src is test (test bundle) or train (data/proc)"
seen = {}; nmove = 0; written = set()
for f in sorted(glob.glob(os.path.join(a.indir, "shard_*.npz"))):
    if f.endswith(".tmp.npz") or f.endswith(".games.npy"): continue
    z = np.load(f, allow_pickle=True); g = z["gidx"]
    cols = {k: np.concatenate([np.asarray(x, np.float32) for x in z[k]]) for k in ("actual", "maximum", "value")}
    for k, v in cols.items(): assert np.isfinite(v).all(), f"{f}: non-finite {k}"
    n = np.array([len(t) for t in z["turns"]]); assert (n > 0).all(), f"{f}: game without target moves"
    rows = dict(gidx=np.repeat(g, n).astype(np.int32), move_number=(np.concatenate(list(z["turns"])) + 1).astype(np.int16),
                action=np.concatenate(list(z["action"])).astype(np.int16), **cols)
    if a.team_layout:
        ch = rows["gidx"].astype(np.int64) // CHUNK
        for c in np.unique(ch):
            assert c not in written, f"chunk {c} is split across input files; give annotate_shards.py whole 32-game chunks (--shard 192)"
            written.add(int(c)); k = ch == c; d = os.path.join(a.outdir, f"shard{c % 4}"); os.makedirs(d, exist_ok=True)
            np.savez(os.path.join(d, f"part_{c * CHUNK:07d}_{min(c * CHUNK + CHUNK, TEAM_GAMES):07d}.npz"), **{key: v[k] for key, v in rows.items()})
    else:
        np.savez(os.path.join(a.outdir, f"part_{int(g[0]):07d}_{int(g[-1]) + 1:07d}.npz"), **rows)
    for gi, ni in zip(g, n): assert int(gi) not in seen, f"duplicate game {gi}"; seen[int(gi)] = int(ni)
    nmove += int(n.sum())
print("games", len(seen), "moves", nmove, "| team-layout chunks", len(written))
if a.games:
    want = np.load(a.games)
    if a.src == "test":
        T = load_test_bundle(); mv, offs, hd = T["moves"], T["offs"], np.asarray(T["hd"]); side = T["scol"] if a.side == "scol" else T["color"]
    else:
        m = np.load(path("meta")); mv, offs, hd = np.load(path("moves"), mmap_mode="r"), np.load(path("offs")), m["hd"]
        side = sgf_color(m["color"], hd) if a.side == "scol" else m["color"]
    if a.side == "scol": want = want[hd[want] < 2]                 # annotate.py --side scol skips HD>=2 games
    miss = [int(g) for g in want if int(g) not in seen]; assert not miss, f"{len(miss)} games missing, e.g. {miss[:5]}"
    bad = 0
    for g in want:
        s = np.asarray(mv[offs[g]:offs[g + 1]]); k = int(((s >> 9) == side[g]).sum()); bad += k != seen[int(g)]
    assert bad == 0, f"{bad} games with a different number of annotated moves than target moves"
    print("coverage ok:", len(want), "games, all target moves annotated")
