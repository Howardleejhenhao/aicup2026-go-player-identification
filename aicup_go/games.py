"""Game arrays shared by every step: colours, handicap stones, the game-fold hash and the loaders of the prepared data.

Prepared data (``aicup_go.prepare``), all below AICUP_GO_ROOT:
  data/proc/moves.npy  uint16 [total moves]   colour * 512 + point (point = y * 19 + x, 361 = pass), all training games concatenated
  data/proc/offs.npy   int64  [games + 1]     game g = moves[offs[g]:offs[g + 1]]
  data/proc/meta.npz   player int32, rank int8 (0..9), color int8 (0 B, 1 W: the labelled player's colour as written in the CSV),
                       hd int8 (handicap), players (id strings), game_id
  data/proc/test.pkl   the official test bundle (see aicup_go.prepare.test_bundle)
  data/proc/val.pkl    the player-disjoint validation split (see aicup_go.prepare.val_split)
"""
import pickle

import numpy as np

from .paths import path

N_TRAIN_GAMES = 1_000_000

# Handicap stones (y, x).  They are on the board but not written in the SGF move list.
_C4 = [(3, 15), (15, 3), (3, 3), (15, 15)]
HANDI = {2: _C4[:2], 3: _C4[:3], 4: _C4, 5: _C4 + [(9, 9)], 6: _C4 + [(9, 3), (9, 15)],
         7: _C4 + [(9, 3), (9, 15), (9, 9)], 8: _C4 + [(9, 3), (9, 15), (3, 9), (15, 9)],
         9: _C4 + [(9, 3), (9, 15), (3, 9), (15, 9), (9, 9)]}
SETUP = {h: np.array([y * 19 + x for y, x in pts], np.int64) for h, pts in HANDI.items()}   # handicap -> setup points
EMPTY = np.zeros(0, np.int64)


def sgf_color(color, hd):
    """Colour of the labelled player in the SGF move list (0 = B, 1 = W) -> int8 array.

    In handicap games (HD >= 2) the SGF writes the first mover as B although the handicap stones sit on the board as the other colour,
    i.e. SGF colours are swapped relative to the ``color`` column (checked on replay legality and on fingerprint retrieval).
    """
    return (np.asarray(color) ^ (np.asarray(hd) >= 2)).astype(np.int8)


def game_fold(gid, nfold):
    """Game-fold index in 0..nfold-1 from a multiplicative hash of the game id (int array -> int array)."""
    return (gid * 2654435761 % 4294967296 >> 7) % nfold


def load_meta():
    """``data/proc/meta.npz`` (lazy NpzFile)."""
    return np.load(path("meta"))


def load_val():
    """``data/proc/val.pkl`` dict (val_players, train_games, id1_*/id2_*/rank_* pseudo-test questions)."""
    with open(path("val_split"), "rb") as f:
        return pickle.load(f)


def load_test_bundle():
    """``data/proc/test.pkl`` dict: moves, offs, hd, color, scol, rank_q [(qid, game idx)], pools [dict]."""
    with open(path("test_bundle"), "rb") as f:
        return pickle.load(f)
