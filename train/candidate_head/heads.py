"""Pool-local cosine classifier ("candidate head") on HSL3 game embeddings: question x candidate score matrices for Task 1.

For one identification pool, every candidate (and optionally every background player) is a class; the class vectors start at the
normalised sum of the class's game embeddings and are fitted for 150 Adam steps (lr 0.02) on a cosine softmax with scale 20.  A question
is the normalised sum of its game embeddings; its row of the score matrix is the row z-score of the cosines to the fitted candidate
vectors.  Two variants are kept because the final column mixes both and their float arithmetic differs:
  * scores_with_background  (validated models, fit_model_heads.py): 400 background players x 10 games are extra classes; sums and
    normalisation in torch.
  * scores_candidates_only  (all-player models, build_column.py): candidates only; sums and normalisation in numpy.
"""
import numpy as np
import torch
import torch.nn.functional as F

from aicup_go.scoring import unit, zrow

STEPS = 150
LR = 0.02
SCALE = 20.0


def fit_cosine_head(X, y, C0, scale=SCALE):
    """X [rows, d] (unit rows), y [rows] class index, C0 [classes, d] initial vectors (torch) -> fitted unit class vectors [classes, d]."""
    W = torch.nn.Parameter(C0.clone()); opt = torch.optim.Adam([W], lr=LR)
    for _ in range(STEPS):
        opt.zero_grad(); F.cross_entropy(scale * X @ F.normalize(W, dim=1).T, y).backward(); opt.step()
    return F.normalize(W.detach(), dim=1)


def _rows(a):
    return torch.from_numpy(np.asarray(a, dtype=np.int64))


def scores_with_background(Eu, cand_rows, q_rows, bg_rows):
    """Eu: torch [N, d] unit embeddings; cand_rows / q_rows / bg_rows: lists of row-index arrays (one per candidate / question /
    background player) -> zrow(question x candidate cosines) float32 [len(q_rows), len(cand_rows)]."""
    nc = len(cand_rows); allc = list(cand_rows) + list(bg_rows)
    y = _rows(np.repeat(np.arange(len(allc)), [len(r) for r in allc])); C0 = F.normalize(torch.stack([Eu[_rows(r)].sum(0) for r in allc]), dim=1); X = Eu[_rows(np.concatenate(allc))]
    Q = F.normalize(torch.stack([Eu[_rows(r)].sum(0) for r in q_rows]), dim=1)
    return zrow((Q @ fit_cosine_head(X, y, C0)[:nc].T).numpy())


def scores_candidates_only(E, cand_rows, q_rows):
    """E: numpy [N, d] unit embeddings; candidates are the only classes -> zrow(question x candidate cosines) float32."""
    C0 = unit(np.array([E[r].sum(0) for r in cand_rows])).astype(np.float32)
    y = np.repeat(np.arange(len(cand_rows)), [len(r) for r in cand_rows]).astype(np.int64)
    W = fit_cosine_head(torch.from_numpy(E[np.concatenate(cand_rows)]), torch.from_numpy(y), torch.from_numpy(C0.copy())).numpy()
    Q = unit(np.array([E[r].sum(0) for r in q_rows])).astype(np.float32)
    return zrow(Q @ W.T)


def centred_unit(emb, mu=None):
    """Unit rows, minus the mean (mu, default the mean of these rows), unit again (float32).  -> (E, mu)."""
    E = unit(emb.astype(np.float32)); mu = E.mean(0) if mu is None else mu
    return unit(E - mu), mu
