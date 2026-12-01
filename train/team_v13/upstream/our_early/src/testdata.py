#!/usr/bin/env python3
"""Official test files -> one array bundle (cached in data/proc/test.pkl) shared by every model.

T = load_test():
  moves, offs, hd, scol          all test games concatenated (same layout as the training arrays)
  rank_q   [(question_id, game-index array)]          800 questions (public then private)
  pools    [dict(name, kind, q=[(question_id, idx)], cand_ids=[player_id], cand=[idx arrays])]   pub, pub2, priv, priv2
"""
import os, sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, P, sgf_color
from prep import parse_sgf

TD = os.path.join(ROOT, "data/tests"); CACHE = os.path.join(P, "test.pkl")


def build():
    sgfs, cols = [], []

    def add(sgf, color):
        sgfs.append(sgf); cols.append(1 if color == "W" else 0); return len(sgfs) - 1

    def read_q(path):
        qs = []
        for r in pd.read_csv(path).itertuples(index=False):
            d = r._asdict(); n = int(d["num_games"])
            qs.append((d["question_id"], np.array([add(d[f"sgf_{i}"], d[f"color_{i}"]) for i in range(1, n + 1)])))
        return qs

    def read_c(path):
        df = pd.read_csv(path); df["gi"] = [add(s, c) for s, c in zip(df.sgf_content, df.color)]
        g = df.groupby("player_id", sort=True).gi.apply(list)
        return list(g.index), [np.array(v) for v in g.values]

    rank_q = read_q(f"{TD}/rank_prediction_test_public.csv") + read_q(f"{TD}/rank_prediction_test_private.csv")
    pools = []
    for name, q, c, kind in (("pub", "test_public", "candidates_public", "id1"), ("pub2", "test2_public", "candidates2_public", "id2"),
                             ("priv", "test_private", "candidates_private", "id1"), ("priv2", "test2_private", "candidates2_private", "id2")):
        ids, sets = read_c(f"{TD}/player_identification_{c}.csv")
        pools.append(dict(name=name, kind=kind, q=read_q(f"{TD}/player_identification_{q}.csv"), cand_ids=ids, cand=sets))
    parsed = [parse_sgf(s) for s in sgfs]
    lens = np.array([len(m) for m, _, _ in parsed]); hd = np.array([h for _, h, _ in parsed], np.int8)
    T = dict(moves=np.concatenate([m for m, _, _ in parsed]), offs=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), hd=hd,
             color=np.array(cols, np.int8), scol=sgf_color(np.array(cols, np.int8), hd), rank_q=rank_q, pools=pools)
    pickle.dump(T, open(CACHE, "wb"), protocol=4)
    return T


def load_test():
    return pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else build()


if __name__ == "__main__":
    T = build(); n = len(T["hd"])
    print("test games", n, "rank questions", len(T["rank_q"]), "pools", [(p["name"], len(p["q"]), len(p["cand"])) for p in T["pools"]])
    print("HD counts", np.bincount(T["hd"]), "white share", round(float(T["color"].mean()), 3))
    for p in T["pools"]:
        print(p["name"], "question sizes", np.bincount([len(g) for _, g in p["q"]]).nonzero()[0], "white share in questions",
              round(float(np.mean([T["color"][g].mean() for _, g in p["q"]])), 3), "in candidates", round(float(np.mean([T["color"][g].mean() for g in p["cand"]])), 3))
    rq = T["rank_q"]; print("rank: sizes", np.bincount([len(g) for _, g in rq]).nonzero()[0], "white share", round(float(np.mean([T["color"][g].mean() for _, g in rq])), 3),
                            "HD=1 share", round(float(np.mean([(T["hd"][g] == 1).mean() for _, g in rq])), 3))
    # are games shared between the rank test and the ID pools (same held-out players)?
    import hashlib
    h = np.array([hashlib.md5(T["moves"][T["offs"][i]:T["offs"][i + 1]].tobytes()).hexdigest() for i in range(n)])
    u, c = np.unique(h, return_counts=True); print("identical move lists across all test games:", int((c > 1).sum()))
