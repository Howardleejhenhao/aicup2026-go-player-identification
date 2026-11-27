"""Per-side move-row caches WITHOUT HumanSL numbers (moves / shapes only, so no KataGo is needed), for any game and either side.

  python -m aicup_go.prepare.move_caches train own|opp PREFIX   all 1,000,000 training games; own = the labelled player's moves
  python -m aicup_go.prepare.move_caches test  own|opp PREFIX   all games of the test bundle (data/proc/test.pkl)
PREFIX (relative paths below AICUP_GO_ROOT, e.g. runs/HSL3/cache/nh_own) gets the compact-cache layout of every HSL3 cache:
  PREFIX_g.npy   int64 [games]       games that have at least one row, ascending
  PREFIX_off.npy int64 [games + 1]   row offsets
  PREFIX_t.npy   int16 [rows]        turn (0-based move index in the game) of every kept move of that side (passes dropped)
"""
import argparse

import numpy as np

from ..games import load_meta, load_test_bundle, sgf_color
from ..paths import ensure_parent, path, resolve


def side_rows(moves, offs, scol, side):
    """-> (g, off, t) of the moves played by the labelled side (own) or the other side (opp), passes excluded."""
    n = len(offs) - 1; pc = (scol if side == "own" else 1 - scol).astype(np.uint8); N = int(offs[-1])
    grow = np.repeat(np.arange(n, dtype=np.int32), np.diff(offs)); keep = ((moves[:N] >> 9).astype(np.uint8) == pc[grow]) & ((moves[:N] & 511) < 361)
    turn = np.arange(N, dtype=np.int32) - offs.astype(np.int32)[grow]; t = turn[keep].astype(np.int16); del turn
    cnt = np.bincount(grow[keep], minlength=n); del grow, keep; has = cnt > 0
    g = np.flatnonzero(has).astype(np.int64); off = np.r_[0, np.cumsum(cnt[has])].astype(np.int64)
    return g, off, t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", choices=["train", "test"]); ap.add_argument("side", choices=["own", "opp"]); ap.add_argument("prefix")
    a = ap.parse_args(); pre = resolve(a.prefix)
    if a.src == "train":
        m = load_meta(); scol = sgf_color(m["color"], m["hd"]); moves = np.load(path("moves")); offs = np.load(path("offs"))
    else:
        B = load_test_bundle(); moves, offs, scol = np.asarray(B["moves"]), np.asarray(B["offs"]), np.asarray(B["scol"])
    g, off, t = side_rows(moves, offs, scol, a.side)
    np.save(ensure_parent(pre + "_g.npy"), g); np.save(ensure_parent(pre + "_off.npy"), off); np.save(ensure_parent(pre + "_t.npy"), t)
    print(a.src, a.side, "games", len(g), "of", len(offs) - 1, "rows", len(t), "rows/game", round(len(t) / len(g), 1))


if __name__ == "__main__":
    main()
