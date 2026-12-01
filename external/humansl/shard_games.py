"""Game lists for regenerating the team HumanSL shards humansl10_target/shard{0..3} (training games) from the official data.

Layout of the team shards (config.json of each shard directory, checked against the shard caches runs/HSL3/cache/shard{0..3}):
selection = all games of the strength_predict prep order (training games 0..999,999 = our data/proc order, then the 10,000 rank-test
games), cut into chunks of 32 consecutive game ids; shard k = the chunks whose index % 4 == k.  Player identification only reads
the training games, so only those are listed here.
-> OUT_DIR/train_shard{k}.npy (training-game indices of data/proc, sorted; whole 32-game chunks, so annotate_shards.py --shard 192
   keeps every chunk inside one output file, which to_shards.py --team-layout needs)
usage: python -m external.humansl.shard_games OUT_DIR      (path relative to AICUP_GO_ROOT)
"""
import argparse
import os

import numpy as np

from aicup_go.games import N_TRAIN_GAMES
from aicup_go.paths import resolve

CHUNK, NSHARD = 32, 4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("out")
    a = ap.parse_args(); out = resolve(a.out); os.makedirs(out, exist_ok=True)
    g = np.arange(N_TRAIN_GAMES, dtype=np.int64)
    for k in range(NSHARD):
        s = g[(g // CHUNK) % NSHARD == k]; np.save(os.path.join(out, f"train_shard{k}.npy"), s)
        print(f"shard{k}: {len(s)} training games", flush=True)


if __name__ == "__main__":
    main()
