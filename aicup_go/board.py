"""Go board replay in numba (19 x 19).  Points are y * 19 + x; board values 0 empty, 1 black, 2 white.

Only the two primitives used by the shape codes (aicup_go.shapes) are kept: ``group_libs`` (flood fill) and ``play`` (place a stone,
remove captures).  ``NB`` [361, 4] lists the orthogonal neighbours of each point (-1 = none).
"""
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
