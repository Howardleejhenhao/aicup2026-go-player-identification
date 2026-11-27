"""Game list of our KataGo HumanSL annotation of the test bundle (Task 1 step S4): every game of the two pool-2 identification pools
(pub2, priv2: candidate and query games), as test-bundle game indices, sorted (14,200 games; identical to the saved cache
runs/HSL3/cache/test_id2_g.npy).  annotate.py itself skips HD >= 2 games.
usage: python -m external.humansl.pool2_games OUT.npy
"""
import argparse

import numpy as np

from aicup_go.games import load_test_bundle
from aicup_go.paths import ensure_parent, resolve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("out")
    a = ap.parse_args(); T = load_test_bundle()
    g = np.unique(np.concatenate([np.concatenate([np.asarray(c) for c in P["cand"]] + [np.asarray(q[1]) for q in P["q"]]) for P in T["pools"] if P["kind"] == "id2"]))
    hd = np.asarray(T["hd"]); print("pool-2 games", len(g), "| HD>=2 (skipped by annotate.py)", int((hd[g] >= 2).sum()))
    np.save(ensure_parent(resolve(a.out)), g.astype(np.int64))


if __name__ == "__main__":
    main()
