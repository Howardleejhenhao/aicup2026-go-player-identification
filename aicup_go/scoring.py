"""Small numeric helpers for embedding / score matrices shared by the Task 1 heads, the fusion and the Task 2 twin prior."""
import numpy as np


def unit(E):
    """Rows scaled to unit L2 norm (eps 1e-9), same dtype as E."""
    return E / (np.linalg.norm(E, axis=-1, keepdims=True) + 1e-9)


def zrow(M):
    """Row z-score of a 2-D matrix computed in M's own dtype, returned as float32 (the candidate-head convention)."""
    return ((M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)).astype(np.float32)


def zrow_f32(s):
    """Row z-score over the last axis computed in float32 (the late-fusion convention: the input is cast to float32 first)."""
    s = np.asarray(s, dtype=np.float32)
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)
