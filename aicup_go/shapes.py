"""Per-move local-shape and tactical codes from a numba board replay (input of every HSL3 model of both tasks).

For move t of a game (flat index offs[g] + t, same layout as moves.npy), computed on the board BEFORE the move, mover-relative
(0 empty, 1 own stone, 2 opponent stone, 3 off-board):
  pat3   uint16  dense id of the canonical 3x3 neighbourhood (the 8 board symmetries merged; NPAT3 distinct ids)
  pat12  uint16  hash bucket 0..8191 of the 12-point diamond (radius 2)
  pat24  uint16  hash bucket 0..16383 of the 5x5 square (24 points)
  tact   uint8   bits 0-1: min(liberties of the placed group, 4) - 1; bits 2-3: min(captured stones, 3); bit 4: gives atari;
                 bit 5: the placed stone joins a group (size > 1)
Passes get all-zero codes.  ``compute_shape_codes(moves, offs, hd, nproc)`` returns the four flat arrays.
"""
from multiprocessing import Pool

import numpy as np
from numba import njit

from .board import NB, play, group_libs
from .games import SETUP, EMPTY

DY8 = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); DX8 = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
D12 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if 0 < abs(dy) + abs(dx) <= 2]
DY12 = np.array([d[0] for d in D12]); DX12 = np.array([d[1] for d in D12])


def _lut():
    """int32 [65536]: canonical (minimum) 3x3 code of every 8-neighbour code under the 8 board symmetries."""
    codes = np.arange(65536)
    digs = np.stack([(codes >> (2 * (7 - k))) & 3 for k in range(8)], 1)  # digit k = neighbour k
    pos = {(int(DY8[k]), int(DX8[k])): k for k in range(8)}
    best = codes.copy()
    for f in range(8):
        def tr(dy, dx):
            if f & 1: dy = -dy
            if f & 2: dx = -dx
            if f & 4: dy, dx = dx, dy
            return dy, dx
        perm = [pos[tr(int(DY8[k]), int(DX8[k]))] for k in range(8)]
        c = np.zeros(65536, np.int64)
        for k in range(8):
            c = c * 4 + digs[:, perm[k]]
        best = np.minimum(best, c)
    return best.astype(np.int32)


LUT = _lut()


D24 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if (dy, dx) != (0, 0)]
DY24 = np.array([d[0] for d in D24]); DX24 = np.array([d[1] for d in D24])
UQ = np.unique(LUT); DENSE = np.zeros(65536, np.uint16); DENSE[UQ] = np.arange(len(UQ)); LUTD = DENSE[LUT].astype(np.int32); NPAT3 = int(len(UQ))


@njit(cache=True)
def game_extra(mv, setup, lutd, pat3, pat12, pat24, tact, nb, dy8, dx8, dy12, dx12, dy24, dx24):
    """Replay one game (mv uint16 [n], setup = handicap points placed as white) and fill pat3 / pat12 / pat24 / tact [n] in place."""
    board = np.zeros(361, np.int8); stack = np.empty(361, np.int32); mark = np.zeros(361, np.int64); stamp = 0
    for s in setup:
        board[s] = 2
    for t in range(len(mv)):
        m = mv[t]; col = 1 + (m >> 9); p = m & 511
        if p >= 361:
            pat3[t] = 0; pat12[t] = 0; pat24[t] = 0; tact[t] = 0
            continue
        y = p // 19; x = p % 19; code = 0
        for k in range(8):
            yy = y + dy8[k]; xx = x + dx8[k]
            if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                v = 3
            else:
                b = board[yy * 19 + xx]
                v = 0 if b == 0 else (1 if b == col else 2)
            code = code * 4 + v
        pat3[t] = lutd[code]
        h = 0
        for k in range(12):
            yy = y + dy12[k]; xx = x + dx12[k]
            if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                v = 3
            else:
                b = board[yy * 19 + xx]
                v = 0 if b == 0 else (1 if b == col else 2)
            h = h * 4 + v
        pat12[t] = (h * 2654435761 % 4294967296) >> 19
        h = 0
        for k in range(24):
            yy = y + dy24[k]; xx = x + dx24[k]
            if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                v = 3
            else:
                b = board[yy * 19 + xx]
                v = 0 if b == 0 else (1 if b == col else 2)
            h = h * 4 + v
        pat24[t] = (h % 2147483629) % 16384
        cap, stamp, ko = play(board, p, col, stack, mark, stamp, nb)
        val = min(cap, 3) << 2
        if board[p] != 0:
            stamp += 1
            ns, libs = group_libs(board, p, stack, mark, stamp, nb)
            atari = 0
            for k in range(4):
                r = nb[p, k]
                if r < 0:
                    break
                if board[r] == 3 - col:
                    stamp += 1
                    ns2, l2 = group_libs(board, r, stack, mark, stamp, nb)
                    if l2 == 1:
                        atari = 1
            val |= (min(max(libs, 1), 4) - 1) | (atari << 4) | ((1 if ns > 1 else 0) << 5)
        tact[t] = val


_G = {}


def _work(rng):
    """Shape codes of the games a..b-1 (Pool worker; the arrays are inherited through fork in _G)."""
    a, b = rng; moves, offs, hd = _G["moves"], _G["offs"], _G["hd"]; s0 = int(offs[a]); n = int(offs[b]) - s0
    p3 = np.zeros(n, np.uint16); p12 = np.zeros(n, np.uint16); p24 = np.zeros(n, np.uint16); tc = np.zeros(n, np.uint8)
    for g in range(a, b):
        s, e = int(offs[g]) - s0, int(offs[g + 1]) - s0
        game_extra(np.asarray(moves[s0 + s:s0 + e]), SETUP.get(int(hd[g]), EMPTY), LUTD, p3[s:e], p12[s:e], p24[s:e], tc[s:e], NB, DY8, DX8, DY12, DX12, DY24, DX24)
    return p3, p12, p24, tc


def compute_shape_codes(moves, offs, hd, nproc=20, chunk=4000):
    """moves uint16 [total], offs int64 [games + 1], hd int [games] -> (pat3, pat12, pat24, tact) flat arrays [total] (chunks of games
    in a fork Pool of nproc processes; the order of the output equals the order of the moves)."""
    _G.update(moves=moves, offs=offs, hd=hd); n = len(offs) - 1; rngs = [(i, min(n, i + chunk)) for i in range(0, n, chunk)]
    with Pool(nproc) as p:
        res = p.map(_work, rngs, chunksize=1)
    return (np.concatenate([r[k] for r in res]) for k in range(4))
