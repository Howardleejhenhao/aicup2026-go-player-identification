"""Official test CSVs of both tasks -> one array bundle shared by every model (data/proc/test.pkl).

Bundle (dict):
  moves, offs, hd, color, scol   all test games concatenated (same layout as the training arrays; scol = aicup_go.games.sgf_color)
  rank_q   [(question_id, game-index array)]   800 rank questions (public then private)
  pools    [dict(name, kind, q=[(question_id, idx)], cand_ids=[player_id], cand=[idx arrays])]   pub, pub2, priv, priv2
           (kind id1 = the 5-20-game format of test_*.csv, id2 = the 1/2/3/5-game format of test2_*.csv)
Game indices number the games in reading order: rank public, rank private, then per pool the candidates, then the questions.
usage: python -m aicup_go.prepare.test_bundle
"""
import argparse
import hashlib
import pickle

import numpy as np
import pandas as pd

from ..games import sgf_color
from ..paths import ensure_parent, path
from ..sgf import parse_sgf

POOLS = (("pub", "test_public", "candidates_public", "id1"), ("pub2", "test2_public", "candidates2_public", "id2"),
         ("priv", "test_private", "candidates_private", "id1"), ("priv2", "test2_private", "candidates2_private", "id2"))


def build() -> dict:
    """Read the CSVs of data/tests, write data/proc/test.pkl and return the bundle."""
    td = path("tests_csv_dir")
    sgfs, cols = [], []

    def add(sgf, color):
        sgfs.append(sgf); cols.append(1 if color == "W" else 0); return len(sgfs) - 1

    def read_q(p):
        qs = []
        for r in pd.read_csv(p).itertuples(index=False):
            d = r._asdict(); n = int(d["num_games"])
            qs.append((d["question_id"], np.array([add(d[f"sgf_{i}"], d[f"color_{i}"]) for i in range(1, n + 1)])))
        return qs

    def read_c(p):
        df = pd.read_csv(p); df["gi"] = [add(s, c) for s, c in zip(df.sgf_content, df.color)]
        g = df.groupby("player_id", sort=True).gi.apply(list)
        return list(g.index), [np.array(v) for v in g.values]

    rank_q = read_q(f"{td}/rank_prediction_test_public.csv") + read_q(f"{td}/rank_prediction_test_private.csv")
    pools = []
    for name, q, c, kind in POOLS:
        ids, sets = read_c(f"{td}/player_identification_{c}.csv")
        pools.append(dict(name=name, kind=kind, q=read_q(f"{td}/player_identification_{q}.csv"), cand_ids=ids, cand=sets))
    parsed = [parse_sgf(s) for s in sgfs]
    lens = np.array([len(m) for m, _, _ in parsed]); hd = np.array([h for _, h, _ in parsed], np.int8)
    T = dict(moves=np.concatenate([m for m, _, _ in parsed]), offs=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), hd=hd,
             color=np.array(cols, np.int8), scol=sgf_color(np.array(cols, np.int8), hd), rank_q=rank_q, pools=pools)
    pickle.dump(T, open(ensure_parent(path("test_bundle")), "wb"), protocol=4)
    return T


def summary(T: dict) -> None:
    """Print counts, question sizes, colour shares and the number of duplicated move lists."""
    n = len(T["hd"])
    print("test games", n, "rank questions", len(T["rank_q"]), "pools", [(p["name"], len(p["q"]), len(p["cand"])) for p in T["pools"]])
    print("HD counts", np.bincount(T["hd"]), "white share", round(float(T["color"].mean()), 3))
    for p in T["pools"]:
        print(p["name"], "question sizes", np.bincount([len(g) for _, g in p["q"]]).nonzero()[0], "white share in questions",
              round(float(np.mean([T["color"][g].mean() for _, g in p["q"]])), 3), "in candidates", round(float(np.mean([T["color"][g].mean() for g in p["cand"]])), 3))
    rq = T["rank_q"]
    print("rank: sizes", np.bincount([len(g) for _, g in rq]).nonzero()[0], "white share", round(float(np.mean([T["color"][g].mean() for _, g in rq])), 3),
          "HD=1 share", round(float(np.mean([(T["hd"][g] == 1).mean() for _, g in rq])), 3))
    h = np.array([hashlib.md5(T["moves"][T["offs"][i]:T["offs"][i + 1]].tobytes()).hexdigest() for i in range(n)])
    _, c = np.unique(h, return_counts=True); print("identical move lists across all test games:", int((c > 1).sum()))


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    summary(build())


if __name__ == "__main__":
    main()
