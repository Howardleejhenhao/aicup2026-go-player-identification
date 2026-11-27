"""Official competition conventions shared by both tasks: rank labels, the two metrics, and the submission CSV formats.

Task 1 (player identification): each question gets 5 candidate ids; a hit at place k (0-based) scores exp(-k), a miss 0.
Task 2 (rank prediction): exact rank 1, one rank off exp(-1), else 0.
"""
import math

import numpy as np

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]   # label index 0..9, weakest first
INV_E = math.exp(-1)


def decode_rank(prob):
    """Rank index with the highest expected official score.  prob: [n, 10] (rows need not be normalised) -> int [n]."""
    e = prob.copy()
    e[:, 1:] += INV_E * prob[:, :-1]
    e[:, :-1] += INV_E * prob[:, 1:]
    return e.argmax(1)


def rank_points(pred, y):
    """Per-question official Task 2 score: 1 (exact), exp(-1) (one rank off), 0.  pred, y: int arrays [n] -> float [n]."""
    d = np.abs(np.asarray(pred) - np.asarray(y))
    return np.where(d == 0, 1.0, np.where(d == 1, np.exp(-1), 0.0))


def rank_score(P, y):
    """Mean official Task 2 score of the expected-score decoding of probabilities P [n, 10] against labels y [n]."""
    return float(rank_points(decode_rank(P), y).mean())


def id_points(M, ans):
    """Per-question official Task 1 score of a score matrix M [n_q, n_cand] (higher = better) and the true column ans [n_q]:
    exp(-(place)) for places 0..4 by strict ranking (ties count in favour of the truth), else 0 -> float [n_q]."""
    r = (M > M[np.arange(len(M)), ans][:, None]).sum(1) + 1
    return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)


def write_rank_csv(path, qids, pred):
    """Task 2 submission: header ``question_id,pred_rank``, one row per question, rank label strings."""
    with open(path, "w") as fh:
        fh.write("question_id,pred_rank\n")
        for q, r in zip(qids, pred):
            fh.write(f"{q},{RANKS[int(r)]}\n")
