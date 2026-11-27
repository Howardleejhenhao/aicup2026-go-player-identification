#!/usr/bin/env python3
"""Architecture D features: per-game sparse counts of local-shape / position / response tokens for the labelled player.

Usage: feat_d.py [nproc]   -> data/proc/feat_d.npz (scipy CSR, games x VOC, float32 counts)
Library: tokens_for(moves, offs, color, hd, games, nproc) -> CSR
"""
import os, sys, numpy as np, scipy.sparse as sp, time
from multiprocessing import Pool
from numba import njit
sys.path.insert(0, os.path.dirname(__file__))
from gocore import NB, play, group_libs
from common import HANDI, P

OFF_P3 = 0; OFF_D12 = 65536; OFF_REL = OFF_D12 + 131072; OFF_REL2 = OFF_REL + 64; OFF_POS = OFF_REL2 + 64
OFF_LINE = OFF_POS + 4 * 361; OFF_OPEN = OFF_LINE + 400; OFF_CAP = OFF_OPEN + 8 * 361; OFF_NLIB = OFF_CAP + 8
OFF_LEN = OFF_NLIB + 8; OFF_OPENC = OFF_LEN + 16; OFF_RESP = OFF_OPENC + 2 * 12 * 361; OFF_BI = OFF_RESP + 65536
OFF_PREF = OFF_BI + 65536; VOC = OFF_PREF + 131072
GROUPS = dict(p3=(OFF_P3, OFF_D12), d12=(OFF_D12, OFF_REL), rel=(OFF_REL, OFF_POS), pos=(OFF_POS, OFF_LINE),
              line=(OFF_LINE, OFF_OPEN), open=(OFF_OPEN, OFF_CAP), misc=(OFF_CAP, OFF_OPENC),
              openc=(OFF_OPENC, OFF_RESP), resp=(OFF_RESP, OFF_BI), bi=(OFF_BI, OFF_PREF), pref=(OFF_PREF, VOC))
DY8 = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); DX8 = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
D12 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if 0 < abs(dy) + abs(dx) <= 2]
DY12 = np.array([d[0] for d in D12]); DX12 = np.array([d[1] for d in D12])


def _lut():
    """Canonical 3x3 code under the 8 board symmetries."""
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


@njit(cache=True)
def game_tokens(mv, setup, pcol, lut, out, nb, dy8, dx8, dy12, dx12):
    board = np.zeros(361, np.int8); stack = np.empty(361, np.int32); mark = np.zeros(361, np.int64); stamp = 0
    for s in setup:
        board[s] = 2
    n = 0; L = len(mv); prev = -1; prev_own = -1; own = 0; pref = 7
    for t in range(L):
        m = mv[t]; col = 1 + (m >> 9); p = m & 511; y = p // 19; x = p % 19
        mine = (col - 1) == pcol
        if t < 16:
            pref = (pref * 1000003 + p + 1) % 2305843009213693951
        if mine:
            if own < 12:
                out[n] = 201500 + (pcol * 12 + own) * 361 + p; n += 1      # colour-specific opening move
            if t < 40 and prev >= 0:
                out[n] = 210164 + (prev * 361 + p) % 65521; n += 1         # reply to the opponent move
            if own < 20 and prev_own >= 0:
                out[n] = 275700 + (prev_own * 361 + p) % 65521; n += 1     # own consecutive moves
            if t < 16:
                out[n] = 341236 + pref % 131071; n += 1                    # exact opening prefix
            code = 0
            for k in range(8):
                yy = y + dy8[k]; xx = x + dx8[k]
                if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                    v = 3
                else:
                    b = board[yy * 19 + xx]
                    v = 0 if b == 0 else (1 if b == col else 2)
                code = code * 4 + v
            out[n] = lut[code]; n += 1
            h = 0
            for k in range(12):
                yy = y + dy12[k]; xx = x + dx12[k]
                if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                    v = 3
                else:
                    b = board[yy * 19 + xx]
                    v = 0 if b == 0 else (1 if b == col else 2)
                h = h * 4 + v
            out[n] = 65536 + h % 131071; n += 1
            if prev >= 0:
                a = min(abs(y - prev // 19), 7); b2 = min(abs(x - prev % 19), 7)
                out[n] = 196608 + min(a, b2) * 8 + max(a, b2); n += 1
            if prev_own >= 0:
                a = min(abs(y - prev_own // 19), 7); b2 = min(abs(x - prev_own % 19), 7)
                out[n] = 196672 + min(a, b2) * 8 + max(a, b2); n += 1
            ph = 0 if t < 20 else (1 if t < 60 else (2 if t < 120 else 3))
            out[n] = 196736 + ph * 361 + p; n += 1
            d1 = min(x, 18 - x); d2 = min(y, 18 - y)
            out[n] = 198180 + ph * 100 + min(d1, d2) * 10 + max(d1, d2); n += 1
            if own < 8:
                out[n] = 198580 + own * 361 + p; n += 1
            own += 1
        cap, stamp, ko = play(board, p, col, stack, mark, stamp, nb)
        if mine:
            out[n] = 201468 + min(cap, 3); n += 1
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
                out[n] = 201476 + (min(libs, 4) - 1) * 2 + atari; n += 1
            prev_own = p
        else:
            out[n] = 201468 + 4 + min(cap, 3); n += 1
        prev = p
    out[n] = 201484 + min(L // 25, 15); n += 1
    return n


assert OFF_REL == 196608 and OFF_POS == 196736 and OFF_LINE == 198180 and OFF_OPEN == 198580 and OFF_CAP == 201468 \
    and OFF_NLIB == 201476 and OFF_LEN == 201484 and OFF_OPENC == 201500 and OFF_RESP == 210164 and OFF_BI == 275700 \
    and OFF_PREF == 341236, "offset constants out of sync"
_G = {}
SETUP = {h: np.array([y * 19 + x for y, x in pts], np.int64) for h, pts in HANDI.items()}
EMPTY = np.zeros(0, np.int64)


def _work(games):
    moves, offs, color, hd = _G["moves"], _G["offs"], _G["color"], _G["hd"]
    out = np.empty(4096, np.int32); rows, cols = [], []
    for i, g in enumerate(games):
        mv = np.asarray(moves[offs[g]:offs[g + 1]])
        n = game_tokens(mv, SETUP.get(int(hd[g]), EMPTY), int(color[g]), LUT, out, NB, DY8, DX8, DY12, DX12)
        cols.append(out[:n].copy()); rows.append(np.full(n, i, np.int32))
    r = np.concatenate(rows); c = np.concatenate(cols)
    m = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(games), VOC))
    m.sum_duplicates()
    return m


def tokens_for(moves, offs, color, hd, games, nproc=24, chunk=4000):
    _G.update(moves=moves, offs=offs, color=color, hd=hd)
    chunks = [games[i:i + chunk] for i in range(0, len(games), chunk)]
    with Pool(nproc) as p:
        mats = p.map(_work, chunks)
    return sp.vstack(mats, format="csr")


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    m = np.load(os.path.join(P, "meta.npz"))
    moves = np.load(os.path.join(P, "moves.npy"), mmap_mode="r"); offs = np.load(os.path.join(P, "offs.npy"))
    t0 = time.time()
    from common import sgf_color
    X = tokens_for(moves, offs, sgf_color(m["color"], m["hd"]), m["hd"], np.arange(len(offs) - 1), nproc)
    sp.save_npz(os.path.join(P, "feat_d.npz"), X, compressed=False)
    print("feat_d", X.shape, "nnz", X.nnz, "sec", round(time.time() - t0, 1))
