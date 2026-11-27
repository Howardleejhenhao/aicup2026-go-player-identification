"""Official training CSVs -> compact arrays (step 1 of both tasks).

Input : data/raw/training/train_{D,C,B,A,1D..6D}.csv (columns game_id, player_id, rank, color, sgf_content; 100,000 games each)
Output: data/proc/moves.npy, offs.npy, meta.npz (player, rank, color, hd, players, game_id), stats.json (data summary)
usage : python -m aicup_go.prepare.train_arrays [--nproc 20]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from ..official import RANKS
from ..paths import ensure_parent, path
from ..sgf import PASS, pack, parse_many


def build(nproc: int) -> None:
    src = path("train_csv_dir")
    dst = path("proc_dir")
    os.makedirs(dst, exist_ok=True)
    dfs = []
    for r in RANKS:
        df = pd.read_csv(os.path.join(src, f"train_{r}.csv"))
        assert (df["rank"] == r).all(), r
        dfs.append(df)
        print(r, len(df), df.player_id.nunique(), flush=True)
    df = pd.concat(dfs, ignore_index=True)
    parsed, keys, sz = parse_many(df.sgf_content.tolist(), nproc)
    moves, offs, hd = pack(parsed)
    nsetup = sum(len(s) > 0 for _, _, s in parsed)
    pid, players = pd.factorize(df.player_id)
    rank = df["rank"].map({r: i for i, r in enumerate(RANKS)}).to_numpy(np.int8)
    color = (df.color == "W").to_numpy(np.int8)
    np.save(ensure_parent(path("moves")), moves)
    np.save(ensure_parent(path("offs")), offs)
    np.savez(ensure_parent(path("meta")), player=pid.astype(np.int32), rank=rank, color=color, hd=hd,
             players=np.array(players, dtype=str), game_id=df.game_id.to_numpy(str))
    lens = np.diff(offs)
    g = df.assign(pid=pid, r=rank, n=lens, hd=hd)
    per = g.groupby("pid").agg(n=("r", "size"), nr=("r", "nunique"), r=("r", "first"))
    st = {
        "games": int(len(df)), "players": int(len(players)), "sgf_keys": dict(keys), "sz": dict(sz),
        "games_with_setup_stones": int(nsetup),
        "len_quantiles": {str(q): float(np.quantile(lens, q)) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)},
        "hd_counts": {str(k): int(v) for k, v in g.hd.value_counts().sort_index().items()},
        "hd_by_rank_nonzero_frac": {RANKS[k]: float(v) for k, v in g.groupby("r").hd.apply(lambda x: (x > 0).mean()).items()},
        "players_per_rank": {RANKS[k]: int(v) for k, v in per.groupby("r").size().items()},
        "players_in_multiple_ranks": int((per.nr > 1).sum()),
        "games_per_player_quantiles": {str(q): float(np.quantile(per.n, q)) for q in (0, .05, .25, .5, .75, .95, 1)},
        "color_W_frac": float(color.mean()),
        "pass_frac": float(((moves & 511) == PASS).mean()),
        "dup_sgf": int(df.sgf_content.duplicated().sum()),
    }
    json.dump(st, open(ensure_parent(path("train_stats")), "w"), indent=1)
    print(json.dumps(st, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nproc", type=int, default=20, help="parser processes")
    build(ap.parse_args().nproc)


if __name__ == "__main__":
    main()
