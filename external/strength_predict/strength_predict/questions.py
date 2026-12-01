"""Simulated test-like questions on training players (unchanged from the experiment code, sim_data.py).

A test question = N in {5, 10, 15, 20} games of one player, all with the same colour. On training data we pick a
(player, colour) group with >= N games uniformly per (rank, N) and sample N of its games without replacement.
"""
import numpy as np

RANKS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
K = len(RANKS)
NS = (5, 10, 15, 20)
MAXN = max(NS)
_i = np.arange(K)
# competition score: 1 for the exact rank, e^-1 for an adjacent rank, 0 otherwise
SC = np.where(_i[:, None] == _i[None], 1.0, np.where(np.abs(_i[:, None] - _i[None]) == 1, np.exp(-1), 0.0))


def combos(meta, players=None):
    """(player, colour) groups of training games -> list of (gidx array, rank, player)."""
    tr = meta[meta.split == 'train']
    if players is not None:
        tr = tr[tr.player_id.isin(players)]
    out = []
    for (pid, col), g in tr.groupby(['player_id', 'color'], sort=True):
        out.append((g.gidx.to_numpy(), int(g.rank_idx.iloc[0]), pid))
    return out


def sample_questions(cmb, per_rank_n, seed):
    """Balanced: per (rank, N) draw `per_rank_n` questions; returns idx (Q, MAXN) of gidx padded with -1, y, n, player."""
    rng = np.random.default_rng(seed)
    sizes = np.array([len(c[0]) for c in cmb])
    ranks = np.array([c[1] for c in cmb])
    idx, ys, ns, pids = [], [], [], []
    for r in range(K):
        for n in NS:
            elig = np.flatnonzero((ranks == r) & (sizes >= n))
            if len(elig) == 0:
                continue
            for ci in rng.choice(elig, per_rank_n, replace=True):
                g = cmb[ci][0]
                row = np.full(MAXN, -1, dtype=np.int64)
                row[:n] = g[rng.choice(len(g), n, replace=False)]
                idx.append(row); ys.append(r); ns.append(n); pids.append(cmb[ci][2])
    return np.array(idx), np.array(ys), np.array(ns), np.array(pids)


def test_index(meta):
    """Test questions sorted by qid -> (qids, idx (Q, MAXN) of gidx padded with -1)."""
    te = meta[meta.split == 'test'].sort_values(['qid', 'qpos'])
    qids, idx = [], []
    for q, g in te.groupby('qid', sort=True):
        row = np.full(MAXN, -1, dtype=np.int64)
        row[:len(g)] = g.gidx.to_numpy()
        qids.append(q); idx.append(row)
    return np.array(qids), np.array(idx)


def expected_score_decision(P):
    """argmax_k sum_j P(j) SC[k, j] (rows of P are probabilities)."""
    return (P @ SC).argmax(1)


def round_rank(x):
    """Regression decision: .5 rounds up (not numpy banker's rounding), clipped to 0..9."""
    return np.clip(np.floor(x + 0.5), 0, K - 1).astype(int)
