#!/usr/bin/env python3
"""Opponent-side view of a strength_predict.prep cache, for regenerating features/v2_f35_opponent.parquet.

strength_predict.annotate annotates the moves of the colour stored in games_meta.parquet (column color: +1 black / -1 white = the SGF
colour label of the labelled player).  The team file v2_f35_opponent.parquet has the same 807 columns as v2_f35.parquet and, for all
1,010,000 games, nply = the number of moves of the OTHER colour, i.e. it is the same annotation + aggregation on the other colour.  The
script that wrote the team file is not in our backups; this view reproduces it with the unchanged package code:
    OUT/games_meta.parquet  = CACHE/games_meta.parquet with color negated (everything else unchanged)
    OUT/games_acts.npy, OUT/games_off.npy -> relative symlinks to the CACHE files
usage: python external/strength_predict/opponent_cache.py CACHE OUT
then:  python -m strength_predict.annotate --cache OUT ... --set base35 ; python -m strength_predict.aggregate ... --teachers-set f35
       (external/strength_predict/regenerate.sh runs these steps).
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", help="output dir of strength_predict.prep"); ap.add_argument("out")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    m = pd.read_parquet(os.path.join(a.cache, "games_meta.parquet"))
    assert np.isin(m.color.to_numpy(), [1, -1]).all(), "color must be +1 / -1"
    m["color"] = (-m.color).astype(m.color.dtype)
    m.to_parquet(os.path.join(a.out, "games_meta.parquet"))
    for f in ("games_acts.npy", "games_off.npy"):
        dst = os.path.join(a.out, f)
        if os.path.lexists(dst): os.remove(dst)
        os.symlink(os.path.relpath(os.path.join(a.cache, f), a.out), dst)
    print(f"opponent view of {a.cache}: {len(m)} games, colour negated -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
