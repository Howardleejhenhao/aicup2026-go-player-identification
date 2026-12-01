"""Fast Go replay + MiniZero-compatible 18-plane features for AI CUP SGFs.

Board index convention matches MiniZero: SGF "xy" -> (18 - y) * 19 + x.
boards[k] = position after the first k moves (boards[0] is empty); +1 black, -1 white.
Features for position k follow GoEnv::getFeatures: planes 2i / 2i+1 are the
to-move / opponent stones of boards[k - i] (zero if k - i < 0), plane 16 = black
to move, plane 17 = white to move. The player to move at k is the colour of move k
(the game alternates strictly; verified on all training data).
"""
import re
import numpy as np
import numba as nb

FEAT_VERSION = 'gofeat-v1'
MOVE_RE = re.compile(r';([BW])\[([a-t]{0,2})\]')
HD_RE = re.compile(r'HD\[(\d+)\]')
PASS = 361

_nb = np.full((361, 4), -1, np.int32)
for p in range(361):
    r, c = divmod(p, 19)
    k = 0
    for q in ((p - 19) if r > 0 else -1, (p + 19) if r < 18 else -1, (p - 1) if c > 0 else -1, (p + 1) if c < 18 else -1):
        if q >= 0:
            _nb[p, k] = q
            k += 1
NEIGH = _nb


def parse(sgf):
    """Return (colors int8 [+1 B/-1 W], actions int16 [0..360, 361=pass], hd)."""
    mv = MOVE_RE.findall(sgf)
    cols = np.array([1 if c == 'B' else -1 for c, _ in mv], np.int8)
    acts = np.array([PASS if len(s) != 2 or s == 'tt' else (18 - (ord(s[1]) - 97)) * 19 + (ord(s[0]) - 97)
                     for _, s in mv], np.int16)
    m = HD_RE.search(sgf)
    return cols, acts, int(m.group(1)) if m else 0


@nb.njit(cache=True)
def _flood(board, start, color, mark, stamp, stack, out):
    """Collect group at start into out; return (count, has_liberty)."""
    n = 0
    top = 0
    stack[top] = start; top += 1
    mark[start] = stamp
    lib = False
    while top > 0:
        top -= 1
        p = stack[top]
        out[n] = p; n += 1
        for j in range(4):
            q = NEIGH[p, j]
            if q < 0:
                break
            v = board[q]
            if v == 0:
                lib = True
            elif v == color and mark[q] != stamp:
                mark[q] = stamp
                stack[top] = q; top += 1
    return n, lib


@nb.njit(cache=True)
def replay(cols, acts):
    """Replay; return boards (n+1, 361) int8 and number of illegal events
    (occupied point, suicide, or simple-ko recapture)."""
    n = acts.shape[0]
    boards = np.zeros((n + 1, 361), np.int8)
    board = np.zeros(361, np.int8)
    mark = np.zeros(361, np.int32)
    stack = np.zeros(400, np.int32)
    grp = np.zeros(361, np.int32)
    stamp = 0
    illegal = 0
    ko = -1
    for i in range(n):
        a = acts[i]
        c = cols[i]
        if a < 361:
            if board[a] != 0:
                illegal += 1
            if a == ko:
                illegal += 1
            board[a] = c
            captured = 0
            last_cap = -1
            for j in range(4):
                q = NEIGH[a, j]
                if q < 0:
                    break
                if board[q] == -c:
                    stamp += 1
                    cnt, lib = _flood(board, q, -c, mark, stamp, stack, grp)
                    if not lib:
                        for t in range(cnt):
                            board[grp[t]] = 0
                        captured += cnt
                        last_cap = grp[0]
            stamp += 1
            cnt, lib = _flood(board, a, c, mark, stamp, stack, grp)
            if not lib:
                illegal += 1
            ko = -1
            if captured == 1 and cnt == 1:
                # single stone captured by a single stone with exactly one liberty -> ko point
                libs = 0
                for j in range(4):
                    q = NEIGH[a, j]
                    if q < 0:
                        break
                    if board[q] == 0:
                        libs += 1
                if libs == 1:
                    ko = last_cap
        else:
            ko = -1
        boards[i + 1] = board
    return boards, illegal


@nb.njit(cache=True)
def features_at(boards, cols, k, out):
    """Fill out (18,361) float32 with features of position k (k moves played)."""
    n = cols.shape[0]
    if k < n:
        turn = cols[k]
    else:
        turn = -cols[n - 1]
    out[:] = 0.0
    for i in range(8):
        kk = k - i
        if kk < 0:
            break
        b = boards[kk]
        for p in range(361):
            v = b[p]
            if v == turn:
                out[2 * i, p] = 1.0
            elif v == -turn:
                out[2 * i + 1, p] = 1.0
    if turn == 1:
        out[16, :] = 1.0
    else:
        out[17, :] = 1.0


@nb.njit(cache=True)
def features_many(boards, cols, ks):
    out = np.zeros((ks.shape[0], 18, 361), np.float32)
    for j in range(ks.shape[0]):
        features_at(boards, cols, ks[j], out[j])
    return out
