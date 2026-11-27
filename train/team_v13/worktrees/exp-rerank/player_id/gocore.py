"""Fast Go board replay in numba (19x19). Points are y*19+x; colors 1=black 2=white."""
import numpy as np
from numba import njit

N = 19
NN = 361
PASS = 361


def _nb():
    nb = -np.ones((NN, 4), np.int32)
    for p in range(NN):
        y, x = divmod(p, N)
        k = 0
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < N and 0 <= xx < N:
                nb[p, k] = yy * N + xx
                k += 1
    return nb


NB = _nb()


@njit(cache=True)
def group_libs(board, p, stack, mark, stamp, nb):
    """Flood fill the group at p. Returns (n_stones, n_liberties); stones are left in stack[:n]."""
    col = board[p]
    n = 1
    stack[0] = p
    mark[p] = stamp
    libs = 0
    i = 0
    while i < n:
        q = stack[i]
        i += 1
        for k in range(4):
            r = nb[q, k]
            if r < 0:
                break
            if mark[r] == stamp:
                continue
            if board[r] == 0:
                mark[r] = stamp
                libs += 1
            elif board[r] == col:
                mark[r] = stamp
                stack[n] = r
                n += 1
    return n, libs


@njit(cache=True)
def play(board, p, col, stack, mark, stamp, nb):
    """Place a stone, remove captures. Returns (captured_count, new_stamp, ko_point or -1)."""
    if p >= NN or board[p] != 0:
        return 0, stamp, -1
    board[p] = col
    opp = 3 - col
    cap = 0
    last_cap = -1
    for k in range(4):
        r = nb[p, k]
        if r < 0:
            break
        if board[r] == opp:
            stamp += 1
            n, libs = group_libs(board, r, stack, mark, stamp, nb)
            if libs == 0:
                for i in range(n):
                    board[stack[i]] = 0
                cap += n
                last_cap = stack[0]
    stamp += 1
    n, libs = group_libs(board, p, stack, mark, stamp, nb)
    if libs == 0:
        for i in range(n):
            board[stack[i]] = 0
    ko = -1
    if cap == 1 and n == 1 and libs == 1:
        ko = last_cap
    return cap, stamp, ko


@njit(cache=True)
def liberty_map(board, libmap, stack, mark, stamp, nb):
    """libmap[p] = liberties of the group at p (0 for empty)."""
    done = np.zeros(NN, np.uint8)
    for p in range(NN):
        libmap[p] = 0
    for p in range(NN):
        if board[p] != 0 and done[p] == 0:
            stamp += 1
            n, libs = group_libs(board, p, stack, mark, stamp, nb)
            for i in range(n):
                libmap[stack[i]] = libs
                done[stack[i]] = 1
    return stamp


NPLANES = 20


@njit(cache=True)
def board_planes(mv, setup, ts, out, nb):
    """Replay one game and write feature planes for the positions *before* move index ts[j].

    mv: uint16 moves (color*512+point). ts: sorted move indices. out: (len(ts), NPLANES, 19, 19) float32/uint8.
    Planes (from the point of view of the player to move at ts[j]):
     0 own stones, 1 opponent stones, 2-5 own libs 1,2,3,>=4, 6-9 opp libs 1,2,3,>=4,
     10-14 last 5 moves (most recent first), 15 ko point, 16 the move actually played,
     17 the opponent's reply, 18 ones, 19 mover is white
    Returns the number of positions written.
    """
    board = np.zeros(NN, np.int8)
    stack = np.empty(NN, np.int32)
    mark = np.zeros(NN, np.int64)
    libmap = np.zeros(NN, np.int32)
    stamp = 0
    for s in setup:
        board[s & 511] = 1 + (s >> 9)
    ko = -1
    j = 0
    nt = len(ts)
    L = len(mv)
    for t in range(L):
        if j >= nt:
            break
        m = mv[t]
        col = 1 + (m >> 9)
        p = m & 511
        while j < nt and ts[j] == t:
            o = out[j]
            o[:] = 0
            stamp = liberty_map(board, libmap, stack, mark, stamp, nb)
            for q in range(NN):
                b = board[q]
                if b == 0:
                    continue
                y = q // N
                x = q - y * N
                lb = libmap[q]
                if lb > 4:
                    lb = 4
                if b == col:
                    o[0, y, x] = 1
                    o[1 + lb, y, x] = 1
                else:
                    o[1, y, x] = 1
                    o[5 + lb, y, x] = 1
            for h in range(5):
                tt = t - 1 - h
                if tt >= 0:
                    q = mv[tt] & 511
                    if q < NN:
                        o[10 + h, q // N, q % N] = 1
            if ko >= 0:
                o[15, ko // N, ko % N] = 1
            if p < NN:
                o[16, p // N, p % N] = 1
            if t + 1 < L:
                q = mv[t + 1] & 511
                if q < NN:
                    o[17, q // N, q % N] = 1
            o[18] = 1
            if col == 2:
                o[19] = 1
            j += 1
        cap, stamp, ko = play(board, p, col, stack, mark, stamp, nb)
    return j


@njit(cache=True)
def replay_boards(mv, setup, boards, caps, nb):
    """boards[t] = board before move t (int8 361), caps[t] = stones captured by move t."""
    board = np.zeros(NN, np.int8)
    stack = np.empty(NN, np.int32)
    mark = np.zeros(NN, np.int64)
    stamp = 0
    for s in setup:
        board[s & 511] = 1 + (s >> 9)
    for t in range(len(mv)):
        boards[t] = board
        m = mv[t]
        cap, stamp, ko = play(board, m & 511, 1 + (m >> 9), stack, mark, stamp, nb)
        caps[t] = cap
