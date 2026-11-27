"""Player-disjoint validation split with pseudo-test questions in the official formats (data/proc/val.pkl).

800 validation players (per rank 40 "heavy" players with >= 125 games and 40 "light" players with 15-124 games; rng seed 20261116)
never appear as training classes.  Their games form:
  id1  400 candidates (heavy players, 100 games each) x 400 questions of 5-20 games            (Task 1 old format)
  id2  400 candidates (200 heavy + 200 light, 10 games each) x 400 questions of 1/2/3/5 games  (Task 1 new format)
  rank 100 questions per rank of 5-20 games                                                   (Task 2)
Output dict: train_games, val_players, val_games, id1_cand, id1_q, id1_ans, id2_cand, id2_q, id2_ans, rank_q, rank_y.
usage: python -m aicup_go.prepare.val_split
"""
import argparse
import pickle

import numpy as np

from ..games import load_meta
from ..paths import ensure_parent, path

SEED = 20261116


def build() -> dict:
    rng = np.random.default_rng(SEED)
    m = load_meta()
    player, rank = m["player"], m["rank"]
    n_players = player.max() + 1
    order = np.argsort(player, kind="stable")
    cnt = np.bincount(player, minlength=n_players)
    start = np.concatenate([[0], np.cumsum(cnt)])
    games_of = lambda p: order[start[p]:start[p + 1]]
    prank = np.zeros(n_players, np.int8); prank[player] = rank

    heavy, light = [], []
    for r in range(10):
        ps = np.where(prank == r)[0]
        h = ps[cnt[ps] >= 125]; l = ps[(cnt[ps] >= 15) & (cnt[ps] < 125)]
        heavy += list(rng.choice(h, 40, replace=False)); light += list(rng.choice(l, 40, replace=False))
    heavy, light = np.array(heavy), np.array(light)
    val_players = np.concatenate([heavy, light])
    is_val = np.zeros(n_players, bool); is_val[val_players] = True
    train_games = np.where(~is_val[player])[0]

    # each validation player's games: candidate part / query part (disjoint)
    cand1, q_pool = {}, {}
    heavy_set = set(heavy)
    for p in val_players:
        g = rng.permutation(games_of(p))
        if p in heavy_set:
            cand1[p] = g[:100]; q_pool[p] = g[100:]
        else:
            q_pool[p] = g
    # id1: 400 heavy candidates x 100 games, 400 questions of 5-20 games
    id1_cand = [cand1[p] for p in heavy]
    id1_q, id1_ans = [], []
    for _ in range(400):
        k = rng.integers(len(heavy)); p = heavy[k]
        n = rng.integers(5, 21)
        id1_q.append(rng.choice(q_pool[p], n, replace=False)); id1_ans.append(k)
    # id2: 400 candidates (200 heavy + 200 light) x 10 games, questions of 1/2/3/5 games
    c2 = np.concatenate([rng.choice(heavy, 200, replace=False), rng.choice(light, 200, replace=False)])
    id2_cand, id2_rest = [], {}
    for p in c2:
        g = rng.permutation(q_pool[p]); id2_cand.append(g[:10]); id2_rest[p] = g[10:]
    id2_q, id2_ans = [], []
    for _ in range(400):
        k = rng.integers(len(c2)); p = c2[k]
        n = int(rng.choice([1, 2, 3, 5]))
        id2_q.append(rng.choice(id2_rest[p], n, replace=False)); id2_ans.append(k)
    # rank: 100 questions per rank, 5-20 games, from the validation players' query pools
    rank_q, rank_y = [], []
    for r in range(10):
        ps = val_players[prank[val_players] == r]
        for _ in range(100):
            p = rng.choice(ps); n = min(int(rng.integers(5, 21)), len(q_pool[p]))
            rank_q.append(rng.choice(q_pool[p], n, replace=False)); rank_y.append(r)
    val_games = np.unique(np.concatenate(id1_cand + id1_q + id2_cand + id2_q + rank_q))
    out = dict(train_games=train_games, val_players=val_players, val_games=val_games,
               id1_cand=id1_cand, id1_q=id1_q, id1_ans=np.array(id1_ans),
               id2_cand=id2_cand, id2_q=id2_q, id2_ans=np.array(id2_ans),
               rank_q=rank_q, rank_y=np.array(rank_y))
    pickle.dump(out, open(ensure_parent(path("val_split")), "wb"))
    print("train games", len(train_games), "train players", int((~is_val).sum()), "val games used", len(val_games))
    return out


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    build()


if __name__ == "__main__":
    main()
