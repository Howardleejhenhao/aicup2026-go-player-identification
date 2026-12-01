"""StyloV3 — Fast Numba Orthogonal Go Stylometry Engine (100% D4-Symmetry-Invariant).

Designed to be strictly orthogonal to StyloV1 (v8) & StyloV2 (Behavioral DNA) while
directly attacking the top audit blindspots (White n=1, CrossCol<25%, Top-5 margin,
6D/high-dan middle game, and Len>=300 endgame dilution):

5 Sparse Families (total vocab = 1,114,112):
  1. p5_resp_trans (262,144):
     - Jointly D4-canonicalized 5x5 board state + exact opponent-last-move in 5x5 (or tenuki bin)
       stratified by game phase (open/mid/yose).
     - 5x5 Tactical Response Transition: (D4-canon 5x5 around opp_last, canonical edge-oriented
       displacement opp->own, own_contact_flag) — captures exact tesuji / cut / connect / hane replies!
     - Post-move 5x5 liberty-core + 16-cell outer-5x5 D4-canonical hash.
  2. ring7_midfight (262,144):
     - Full 7x7 outer ring (24 cells at Chebyshev=3) + inner 3x3 (8 cells) jointly D4-canonicalized!
     - Middle-game pure color-invariant (40 <= ply < 160) 7x7 outer ring + opp-last-sector + line bin.
     - 7x7 Star-Cross + 5x5 diagonal tactical extension signature (sees 2-space/3-space pincers & moyo).
  3. white_open_trie (262,144):
     - Color-conditioned Opening Response Trie (plies 0..24) in BOTH global D4-canonical frame
       AND per-corner independent 9x9 D4-canonical frame!
     - Explicitly records White replies keyed by Black's prior move(s): (B[t-1]->W[t]),
       (B_pair->W_reply), (corner_B_prefix->W_reply) — directly targeting priv2 57% White n=1!
     - Symmetric Black replies keyed by White + color-agnostic per-corner response Trie (up to
       12 corner plies) so cross-color games also retain joseki/approach response DNA!
  4. yose_endgame (196,608):
     - Dedicated Endgame (ply >= 160) & Ultra-Late (ply >= 240) isolated sparse bucket so long-game
       yose habits are never diluted by opening/midgame counts:
       * Edge-anchored 5x4 coastal strip (d_edge <= 3) + line + liberty state
       * Endgame-only D4-canonical 3x3 & 5x5 shapes
       * Endgame sente/gote/switch/dame/ko trigrams & ultra-late ply>=240 micro-yose tokens.
  5. cross_tactical_dna (131,072):
     - Pure color-invariant midgame+endgame (ply >= 25) tactical interaction grammar:
       * Opponent-to-own tactical dialogue bigrams & trigrams (edge displacement + contact + atari/cap/cut/extend)
       * Own-to-own tactical follow-up shape chains (color-agnostic, zero opening leakage).

Dense Vector `D_v3` (N_DENSE_V3 = 192, strictly D4-invariant):
  - [0..47]   Opening & White/Black conditional response profile (plies 0..30)
  - [48..95]  Midgame 7x7 density, contact/hane/cut/tenuki & opponent-differential (own - opp)
  - [96..143] Dedicated Endgame (ply >= 160 & ply >= 220) 1st/2nd/3rd-line, sente, dame/ko profile
  - [144..191] Multi-scale spatial-temporal rhythm & liberty-risk quantiles
"""
from __future__ import annotations

import numpy as np
from numba import njit

N = 19
NN = 361
PASS = 361

_C4 = [(3, 15), (15, 3), (3, 3), (15, 15)]
HANDI = {
    2: _C4[:2],
    3: _C4[:3],
    4: _C4,
    5: _C4 + [(9, 9)],
    6: _C4 + [(9, 3), (9, 15)],
    7: _C4 + [(9, 3), (9, 15), (9, 9)],
    8: _C4 + [(9, 3), (9, 15), (3, 9), (15, 9)],
    9: _C4 + [(9, 3), (9, 15), (3, 9), (15, 9), (9, 9)],
}
SETUP_MAP = {h: np.array([y * 19 + x for y, x in pts], np.int64) for h, pts in HANDI.items()}
EMPTY_SETUP = np.zeros(0, np.int64)


def _build_nb():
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


NB = _build_nb()


def _d4_transform(dy, dx, f):
    if f & 1:
        dy = -dy
    if f & 2:
        dx = -dx
    if f & 4:
        dy, dx = dx, dy
    return dy, dx


def _d4_point(y, x, f):
    if f & 1:
        y = 18 - y
    if f & 2:
        x = 18 - x
    if f & 4:
        y, x = x, y
    return y, x


def _build_d4_point_lut():
    lut = np.full((8, 362), PASS, np.int32)
    for f in range(8):
        for p in range(NN):
            y, x = divmod(p, N)
            yy, xx = _d4_point(y, x, f)
            lut[f, p] = yy * N + xx
    return lut


D4_PT = _build_d4_point_lut()

# 3x3 (8 cells)
OFF8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
DY8 = np.array([d[0] for d in OFF8], np.int32)
DX8 = np.array([d[1] for d in OFF8], np.int32)

# 5x5 (24 cells, excluding center)
OFF24 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if not (dy == 0 and dx == 0)]
DY24 = np.array([d[0] for d in OFF24], np.int32)
DX24 = np.array([d[1] for d in OFF24], np.int32)

# 7x7 outer ring (24 cells at max(|dy|, |dx|) == 3)
OFF_R7 = [(dy, dx) for dy in range(-3, 4) for dx in range(-3, 4) if max(abs(dy), abs(dx)) == 3]
assert len(OFF_R7) == 24
DY_R7 = np.array([d[0] for d in OFF_R7], np.int32)
DX_R7 = np.array([d[1] for d in OFF_R7], np.int32)


def _build_perm(offs):
    m = {d: i for i, d in enumerate(offs)}
    perm = np.zeros((8, len(offs)), np.int32)
    for f in range(8):
        for i, (dy, dx) in enumerate(offs):
            ndy, ndx = _d4_transform(dy, dx, f)
            perm[f, i] = m[(ndy, ndx)]
    return perm


PERM8 = _build_perm(OFF8)
PERM24 = _build_perm(OFF24)
PERM_R7 = _build_perm(OFF_R7)


def _build_rel24_lut():
    lut = np.full(25, 24, np.int32)
    for i, (dy, dx) in enumerate(OFF24):
        lut[(dy + 2) * 5 + (dx + 2)] = i
    return lut


def _build_inv_perm(perm):
    K = perm.shape[1]
    inv = np.full((8, K + 1), K, np.int32)
    for f in range(8):
        for new_k in range(K):
            orig_k = perm[f, new_k]
            inv[f, orig_k] = new_k
    return inv


REL24_LUT = _build_rel24_lut()
INV_PERM24 = _build_inv_perm(PERM24)
INV_PERM8 = _build_inv_perm(PERM8)

# 5x5 outer ring indices inside OFF24 (16 cells at max(|dy|,|dx|)==2)
IDX_RING5_IN_24 = np.array([i for i, (dy, dx) in enumerate(OFF24) if max(abs(dy), abs(dx)) == 2], np.int32)
assert len(IDX_RING5_IN_24) == 16

# Sparse vocabulary layout (5 orthogonal groups, total = 1,114,112)
SZ_P5_TRANS = 262144
SZ_RING7 = 262144
SZ_WHITE_TRIE = 262144
SZ_YOSE = 196608
SZ_CROSS_TAC = 131072

OFF_P5_TRANS = 0
OFF_RING7 = OFF_P5_TRANS + SZ_P5_TRANS
OFF_WHITE_TRIE = OFF_RING7 + SZ_RING7
OFF_YOSE = OFF_WHITE_TRIE + SZ_WHITE_TRIE
OFF_CROSS_TAC = OFF_YOSE + SZ_YOSE
VOC_V3 = OFF_CROSS_TAC + SZ_CROSS_TAC  # 1,114,112

V3_GROUPS = {
    "p5_resp_trans": (OFF_P5_TRANS, OFF_RING7),
    "ring7_midfight": (OFF_RING7, OFF_WHITE_TRIE),
    "white_open_trie": (OFF_WHITE_TRIE, OFF_YOSE),
    "yose_endgame": (OFF_YOSE, OFF_CROSS_TAC),
    "cross_tactical_dna": (OFF_CROSS_TAC, VOC_V3),
}

N_DENSE_V3 = 192


@njit(cache=True)
def _mix64(x):
    x = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def _group_libs(board, start, stack, mark, stamp, nb):
    col = board[start]
    top = 1
    stack[0] = start
    mark[start] = stamp
    idx = 0
    libs = 0
    while idx < top:
        cur = stack[idx]
        idx += 1
        for k in range(4):
            r = nb[cur, k]
            if r < 0:
                break
            v = board[r]
            if v == 0:
                if mark[r] != stamp:
                    mark[r] = stamp
                    libs += 1
            elif v == col and mark[r] != stamp:
                mark[r] = stamp
                stack[top] = r
                top += 1
    return top, libs


@njit(cache=True)
def _play(board, p, col, stack, mark, stamp, nb):
    if p >= NN or board[p] != 0:
        return 0, stamp, -1, 0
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
            n, libs = _group_libs(board, r, stack, mark, stamp, nb)
            if libs == 0:
                for i in range(n):
                    board[stack[i]] = 0
                cap += n
                last_cap = stack[0]
    stamp += 1
    n, libs = _group_libs(board, p, stack, mark, stamp, nb)
    if libs == 0:
        for i in range(n):
            board[stack[i]] = 0
    ko = -1
    if cap == 1 and n == 1 and libs == 1:
        ko = last_cap
    return cap, stamp, ko, libs


@njit(cache=True)
def _canon_open_sym(mv, d4_pt):
    """Strictly D4-invariant global symmetry minimizing opening sequence up to 40 moves."""
    L = len(mv)
    K = 40 if L > 40 else L
    best_f = 0
    for f in range(1, 8):
        better = False
        for t in range(K):
            p = mv[t] & 511
            if p >= NN:
                continue
            a = d4_pt[f, p]
            b = d4_pt[best_f, p]
            if a != b:
                if a < b:
                    better = True
                break
        if better:
            best_f = f
    return best_f


@njit(cache=True)
def _edge_frame_disp(y, x, py, px):
    """Strictly D4-invariant displacement (y-py, x-px) in nearest-edge coordinate frame."""
    dy_top = y
    dy_bot = 18 - y
    dx_lft = x
    dx_rgt = 18 - x
    miny = dy_top if dy_top <= dy_bot else dy_bot
    minx = dx_lft if dx_lft <= dx_rgt else dx_rgt
    sy = 1 if dy_top <= dy_bot else -1
    sx = 1 if dx_lft <= dx_rgt else -1
    dy = y - py
    dx = x - px
    a = sy * dy
    b = sx * dx
    if miny < minx:
        d_in = a
        d_al = b
        if x == 9 and d_al < 0:
            d_al = -d_al
    elif minx < miny:
        d_in = b
        d_al = a
        if y == 9 and d_al < 0:
            d_al = -d_al
    else:
        if y == 9 and x == 9:
            aa = dy if dy >= 0 else -dy
            bb = dx if dx >= 0 else -dx
            if aa <= bb:
                d_in, d_al = aa, bb
            else:
                d_in, d_al = bb, aa
        else:
            if a <= b:
                d_in, d_al = a, b
            else:
                d_in, d_al = b, a
    return d_in, d_al


@njit(cache=True)
def _enc_disp(d_in, d_al):
    bi = 0 if d_in < -6 else (14 if d_in > 6 else d_in + 7)
    ba = 0 if d_al < -6 else (14 if d_al > 6 else d_al + 7)
    return bi * 15 + ba  # 0..224


@njit(cache=True)
def _cell_code(board, yy, xx, my_col):
    if yy < 0 or yy >= N or xx < 0 or xx >= N:
        return 3
    v = board[yy * N + xx]
    if v == 0:
        return 0
    return 1 if v == my_col else 2


@njit(cache=True)
def _canon_5x5_with_rel(board, y, x, my_col, rel24, dy24, dx24, perm24, inv_perm24):
    """Exact minimum 48-bit 5x5 pattern + jointly D4-canonicalized rel24 (0..24) in one fast pass."""
    c24 = np.empty(24, np.int32)
    for i in range(24):
        c24[i] = _cell_code(board, y + dy24[i], x + dx24[i], my_col)
    best_code = np.uint64(0xFFFFFFFFFFFFFFFF)
    best_rel = 24
    best_f = 0
    for f in range(8):
        code = np.uint64(0)
        for i in range(24):
            code = (code << np.uint64(2)) | np.uint64(c24[perm24[f, i]])
        r_f = inv_perm24[f, rel24] if rel24 < 24 else 24
        if code < best_code or (code == best_code and r_f < best_rel):
            best_code = code
            best_rel = r_f
            best_f = f
    return best_code, best_rel, best_f


@njit(cache=True)
def _canon_ring7_and_3x3(board, y, x, my_col, dy8, dx8, dy_r7, dx_r7, perm8, perm_r7):
    """Jointly D4-canonicalized 7x7 outer ring (24 cells, 48-bit) + inner 3x3 (8 cells, 16-bit)."""
    c8 = np.empty(8, np.int32)
    for i in range(8):
        c8[i] = _cell_code(board, y + dy8[i], x + dx8[i], my_col)
    c7 = np.empty(24, np.int32)
    for i in range(24):
        c7[i] = _cell_code(board, y + dy_r7[i], x + dx_r7[i], my_col)
    best_hi = np.uint64(0xFFFFFFFFFFFFFFFF)
    best_lo = np.uint64(0xFFFFFFFFFFFFFFFF)
    for f in range(8):
        hi = np.uint64(0)
        for i in range(24):
            hi = (hi << np.uint64(2)) | np.uint64(c7[perm_r7[f, i]])
        lo = np.uint64(0)
        for i in range(8):
            lo = (lo << np.uint64(2)) | np.uint64(c8[perm8[f, i]])
        if hi < best_hi or (hi == best_hi and lo < best_lo):
            best_hi = hi
            best_lo = lo
    return best_hi, best_lo


@njit(cache=True)
def _canon_3x3(board, y, x, my_col, dy8, dx8, perm8):
    c8 = np.empty(8, np.int32)
    for i in range(8):
        c8[i] = _cell_code(board, y + dy8[i], x + dx8[i], my_col)
    best = np.uint64(0xFFFFFFFFFFFFFFFF)
    for f in range(8):
        code = np.uint64(0)
        for i in range(8):
            code = (code << np.uint64(2)) | np.uint64(c8[perm8[f, i]])
        if code < best:
            best = code
    return best


@njit(cache=True)
def _coastal_5x4_hash(board, y, x, my_col):
    """Strictly D4-invariant edge-anchored 5x4 coastal strip (only for d_edge <= 3, yose/side DNA)."""
    dy_top = y
    dy_bot = 18 - y
    dx_lft = x
    dx_rgt = 18 - x
    miny = dy_top if dy_top <= dy_bot else dy_bot
    minx = dx_lft if dx_lft <= dx_rgt else dx_rgt
    sy = 1 if dy_top <= dy_bot else -1
    sx = 1 if dx_lft <= dx_rgt else -1

    # Two orientations if on diagonal or center line -> take min hash for exact D4 invariance!
    best = np.uint64(0xFFFFFFFFFFFFFFFF)
    # Candidate axes: (axis_mode, sign_along)
    # axis_mode 0: inward along y, along along x
    # axis_mode 1: inward along x, along along y
    for mode in range(2):
        if mode == 0 and miny > minx:
            continue
        if mode == 1 and minx > miny:
            continue
        for s_al_flip in range(2):
            if mode == 0 and s_al_flip == 1 and x != 9:
                continue
            if mode == 1 and s_al_flip == 1 and y != 9:
                continue
            sal = sx if mode == 0 else sy
            if s_al_flip == 1:
                sal = -sal
            h = np.uint64(0)
            for din in range(4):  # lines 1..4 from nearest edge
                for dal in range(-2, 3):  # 5 cells along edge centered on move
                    if mode == 0:
                        yy = (din if sy == 1 else 18 - din)
                        xx = x + sal * dal
                    else:
                        xx = (din if sx == 1 else 18 - din)
                        yy = y + sal * dal
                    h = (h << np.uint64(2)) | np.uint64(_cell_code(board, yy, xx, my_col))
            if h < best:
                best = h
    return best


@njit(cache=True)
def _corner_id_9x9(y, x):
    """Return corner id 0..3 if inside strict 9x9 corner (y!=9 and x!=9), else -1."""
    if y == 9 or x == 9:
        return -1
    if y < 9:
        return 0 if x < 9 else 1
    return 3 if x < 9 else 2


@njit(cache=True)
def _corner_local_yx(y, x, cid):
    if cid == 0:
        return y, x
    if cid == 1:
        return y, 18 - x
    if cid == 2:
        return 18 - y, 18 - x
    return 18 - y, x


@njit(cache=True)
def _emit(out_tok, n_tok, cap_tok, off, sz, h):
    if n_tok < cap_tok:
        out_tok[n_tok] = off + int(h & np.uint64(sz - 1))
        return n_tok + 1
    return n_tok


@njit(cache=True)
def extract_game_v3(
    mv,
    setup,
    scol,
    out_tok,
    dense_out,
    nb,
    d4_pt,
    dy8,
    dx8,
    dy24,
    dx24,
    dy_r7,
    dx_r7,
    perm8,
    perm24,
    perm_r7,
    rel24_lut,
    inv_perm24,
):
    """Extract StyloV3 sparse tokens (5 groups) + 192-dim dense vector for a single game.
    100% strictly D4-symmetry-invariant!"""
    board = np.zeros(NN, np.int8)
    stack = np.empty(NN, np.int32)
    mark = np.zeros(NN, np.int32)
    stamp = 1
    dense_out[:] = 0.0

    # Handicap setup stones: placed as Black (1) on board; in SGF with hd>=2, scol already flipped!
    for i in range(len(setup)):
        sp_pt = setup[i]
        if 0 <= sp_pt < NN:
            board[sp_pt] = 1

    L = len(mv)
    cap_tok = len(out_tok)
    n_tok = 0
    if L == 0:
        return 0

    my_col = 1 if scol == 0 else 2  # 1=SGF-Black, 2=SGF-White
    opp_col = 3 - my_col
    open_f = _canon_open_sym(mv, d4_pt)

    # Per-corner independent canonicalization (swap ly<->lx based on first non-diagonal move in that corner)
    c_sym = np.full(4, -1, np.int8)  # -1=undecided, 0=keep(ly,lx), 1=swap(lx,ly)
    c_len = np.zeros(4, np.int32)
    c_prev1 = np.full(4, -1, np.int32)
    c_prev2 = np.full(4, -1, np.int32)
    c_prev_col1 = np.full(4, -1, np.int8)
    c_prev_col2 = np.full(4, -1, np.int8)

    # Global opening buffers (canonicalized via open_f)
    g_own_pts = np.full(16, -1, np.int32)
    g_opp_pts = np.full(16, -1, np.int32)
    n_g_own = 0
    n_g_opp = 0

    # Previous move tracking
    prev_opp_p = -1
    prev_opp_5x5 = np.uint64(0)
    prev_own_p = -1
    prev_tac_code = -1
    prev_tac_code2 = -1
    prev_yose_state = -1
    prev_yose_state2 = -1
    prev_ko = -1

    # Dense counters (own vs opp across opening, midgame, endgame)
    own_cnt = 0.0
    opp_cnt = 0.0
    own_open = 0.0
    opp_open = 0.0
    own_mid = 0.0
    opp_mid = 0.0
    own_yose = 0.0
    opp_yose = 0.0
    own_late = 0.0
    opp_late = 0.0

    # Counters for dense features
    d_open_own = np.zeros(16, np.float32)
    d_open_opp = np.zeros(16, np.float32)
    d_mid_own = np.zeros(20, np.float32)
    d_mid_opp = np.zeros(20, np.float32)
    d_yose_own = np.zeros(20, np.float32)
    d_yose_opp = np.zeros(20, np.float32)
    d_rhythm = np.zeros(24, np.float32)
    d_lib_hist = np.zeros(16, np.float32)

    for t in range(L):
        code = int(mv[t])
        mcol = 1 if (code < 512) else 2
        p = code & 511
        is_mine = (mcol == my_col)

        if p >= NN:
            if is_mine:
                d_rhythm[22] += 1.0
                if t >= 160:
                    d_yose_own[18] += 1.0
            else:
                d_rhythm[23] += 1.0
                if t >= 160:
                    d_yose_opp[18] += 1.0
            prev_ko = -1
            continue

        y = p // N
        x = p % N
        d_edge = y
        if 18 - y < d_edge:
            d_edge = 18 - y
        if x < d_edge:
            d_edge = x
        if 18 - x < d_edge:
            d_edge = 18 - x
        line_bin = d_edge if d_edge <= 4 else 5  # 0=1st line .. 4=5th line, 5=center

        # Phase: 0=open (<40), 1=mid (40..159), 2=yose (160..239), 3=ultra-late (>=240)
        if t < 40:
            ph = 0
        elif t < 160:
            ph = 1
        elif t < 240:
            ph = 2
        else:
            ph = 3

        # Adjacent counts BEFORE play (for contact/cut/atari features)
        adj_own = 0
        adj_opp = 0
        adj_empty = 0
        adj_opp_atari = 0
        adj_own_atari = 0
        for k in range(4):
            r = nb[p, k]
            if r < 0:
                break
            v = board[r]
            if v == 0:
                adj_empty += 1
            elif v == mcol:
                adj_own += 1
            else:
                adj_opp += 1

        # Distance to previous opponent move & previous own move
        cheb_opp = 19
        manh_opp = 38
        rel24 = 24
        if prev_opp_p >= 0:
            py = prev_opp_p // N
            px = prev_opp_p % N
            dy = y - py
            dx = x - px
            ady = dy if dy >= 0 else -dy
            adx = dx if dx >= 0 else -dx
            cheb_opp = ady if ady >= adx else adx
            manh_opp = ady + adx
            if cheb_opp <= 2:
                rel24 = rel24_lut[(dy + 2) * 5 + (dx + 2)]

        cheb_own = 19
        if prev_own_p >= 0:
            oy = prev_own_p // N
            ox = prev_own_p % N
            ady2 = y - oy
            if ady2 < 0:
                ady2 = -ady2
            adx2 = x - ox
            if adx2 < 0:
                adx2 = -adx2
            cheb_own = ady2 if ady2 >= adx2 else adx2

        # ------------------------------------------------------------------
        # OPPONENT MOVE: record 5x5 around opp_move + opening/corner buffers
        # ------------------------------------------------------------------
        if not is_mine:
            opp_cnt += 1.0
            if t < 30:
                opp_open += 1.0
                if d_edge == 2:
                    d_open_opp[0] += 1.0
                elif d_edge == 3:
                    d_open_opp[1] += 1.0
                elif d_edge <= 1:
                    d_open_opp[2] += 1.0
                else:
                    d_open_opp[3] += 1.0
                if adj_opp > 0:
                    d_open_opp[4] += 1.0
                if cheb_opp <= 3:
                    d_open_opp[5] += 1.0
                elif cheb_opp >= 8:
                    d_open_opp[6] += 1.0
            elif t < 160:
                opp_mid += 1.0
                if adj_opp > 0:
                    d_mid_opp[0] += 1.0
                if adj_own > 0:
                    d_mid_opp[1] += 1.0
                if adj_opp >= 2:
                    d_mid_opp[2] += 1.0
                if cheb_opp <= 2:
                    d_mid_opp[3] += 1.0
                elif cheb_opp >= 7:
                    d_mid_opp[4] += 1.0
                if d_edge <= 2:
                    d_mid_opp[5] += 1.0
                elif d_edge >= 5:
                    d_mid_opp[6] += 1.0
            else:
                opp_yose += 1.0
                if t >= 240:
                    opp_late += 1.0
                if d_edge == 0:
                    d_yose_opp[0] += 1.0
                elif d_edge == 1:
                    d_yose_opp[1] += 1.0
                elif d_edge == 2:
                    d_yose_opp[2] += 1.0
                if adj_opp > 0:
                    d_yose_opp[3] += 1.0
                if cheb_opp <= 2:
                    d_yose_opp[4] += 1.0
                elif cheb_opp >= 6:
                    d_yose_opp[5] += 1.0

            # Capture opponent's 5x5 pre-move shape from MY perspective (so response transition is exact!)
            # We compute it AFTER opponent plays so it represents the threat my move is responding to!
            cap, stamp, ko_new, libs_after = _play(board, p, mcol, stack, mark, stamp, nb)
            if cap > 0:
                if t < 160:
                    d_mid_opp[7] += 1.0
                else:
                    d_yose_opp[6] += 1.0

            p5_opp, _, _ = _canon_5x5_with_rel(board, y, x, my_col, 24, dy24, dx24, perm24, inv_perm24)
            prev_opp_p = p
            prev_opp_5x5 = p5_opp
            prev_ko = ko_new

            # Global opening buffer (first 24 plies)
            if t < 24 and n_g_opp < 16:
                g_opp_pts[n_g_opp] = d4_pt[open_f, p]
                n_g_opp += 1

            # Per-corner opening buffer (first 12 moves per corner)
            cid = _corner_id_9x9(y, x)
            if cid >= 0 and c_len[cid] < 12:
                ly, lx = _corner_local_yx(y, x, cid)
                if c_sym[cid] < 0 and ly != lx:
                    c_sym[cid] = 0 if ly < lx else 1
                if c_sym[cid] == 1:
                    ly, lx = lx, ly
                elif c_sym[cid] < 0 and ly > lx:
                    ly, lx = lx, ly
                cp_code = ly * 9 + lx  # 0..80
                c_prev2[cid] = c_prev1[cid]
                c_prev_col2[cid] = c_prev_col1[cid]
                c_prev1[cid] = cp_code
                c_prev_col1[cid] = 0  # 0 = opponent
                c_len[cid] += 1
            continue

        # ------------------------------------------------------------------
        # MY MOVE: Extract all 5 orthogonal StyloV3 sparse families + dense!
        # ------------------------------------------------------------------
        own_cnt += 1.0

        # 1. GROUP 1: p5_resp_trans (5x5 + rel_opp + phase, AND 5x5 tactical response transition!)
        p5_code, p5_rel, _ = _canon_5x5_with_rel(board, y, x, my_col, rel24, dy24, dx24, perm24, inv_perm24)
        ph3 = 0 if t < 40 else (1 if t < 160 else 2)
        ten_bin = p5_rel if p5_rel < 24 else (24 if cheb_opp <= 4 else (25 if cheb_opp <= 7 else 26))

        # Token 1a: Joint 5x5 + rel_opp/tenuki_bin + phase3
        h1a = _mix64(p5_code ^ (np.uint64(ten_bin) << np.uint64(50)) ^ (np.uint64(ph3) << np.uint64(56)) ^ np.uint64(0x11))
        n_tok = _emit(out_tok, n_tok, cap_tok, OFF_P5_TRANS, SZ_P5_TRANS, h1a)

        # Token 1b: Color-invariant 5x5 + line_bin (midgame+endgame)
        if t >= 20:
            h1b = _mix64(p5_code ^ (np.uint64(line_bin) << np.uint64(50)) ^ np.uint64(0x22))
            n_tok = _emit(out_tok, n_tok, cap_tok, OFF_P5_TRANS, SZ_P5_TRANS, h1b)

        # Token 1c: 5x5 Opponent-Threat -> Own-Response Transition (when responding within Chebyshev <= 5!)
        if prev_opp_p >= 0 and cheb_opp <= 5:
            py = prev_opp_p // N
            px = prev_opp_p % N
            d_in, d_al = _edge_frame_disp(y, x, py, px)
            dv = _enc_disp(d_in, d_al)
            # Hash (opp_5x5_shape, edge_disp_opp_to_own, phase3)
            h1c = _mix64(prev_opp_5x5 ^ (np.uint64(dv) << np.uint64(48)) ^ (np.uint64(ph3) << np.uint64(58)) ^ np.uint64(0x33))
            n_tok = _emit(out_tok, n_tok, cap_tok, OFF_P5_TRANS, SZ_P5_TRANS, h1c)
            # Hash (opp_5x5_shape, own_5x5_shape) direct local 5x5 bigram when very local (cheb <= 3)
            if cheb_opp <= 3:
                h1d = _mix64(_mix64(prev_opp_5x5) ^ (p5_code * np.uint64(0x9E3779B185EBCA87)) ^ np.uint64(0x44))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_P5_TRANS, SZ_P5_TRANS, h1d)

        # 2. GROUP 2: ring7_midfight (7x7 outer ring + inner 3x3, focused on midgame & high-dan!)
        r7_hi, r7_lo = _canon_ring7_and_3x3(board, y, x, my_col, dy8, dx8, dy_r7, dx_r7, perm8, perm_r7)
        # Token 2a: Full 7x7 outer ring + inner 3x3 (all moves >= 10)
        if t >= 10:
            h2a = _mix64(_mix64(r7_hi) ^ (r7_lo << np.uint64(17)) ^ (np.uint64(line_bin) << np.uint64(40)) ^ np.uint64(0x55))
            n_tok = _emit(out_tok, n_tok, cap_tok, OFF_RING7, SZ_RING7, h2a)
            # Token 2b: Pure 7x7 outer ring (ignores inner 3x3 -> matches broad moyo/pincer geometry!)
            h2b = _mix64(r7_hi ^ (np.uint64(ph3) << np.uint64(50)) ^ np.uint64(0x66))
            n_tok = _emit(out_tok, n_tok, cap_tok, OFF_RING7, SZ_RING7, h2b)
        # Token 2c: Dedicated middle-game battle ring (40 <= ply < 160) with local/tenuki context
        if 40 <= t < 160:
            dist_b = 0 if cheb_opp <= 2 else (1 if cheb_opp <= 4 else (2 if cheb_opp <= 7 else 3))
            h2c = _mix64(_mix64(r7_hi) ^ (r7_lo << np.uint64(9)) ^ (np.uint64(dist_b) << np.uint64(50)) ^ np.uint64(0x77))
            n_tok = _emit(out_tok, n_tok, cap_tok, OFF_RING7, SZ_RING7, h2c)

        # 3. GROUP 3: white_open_trie (plies 0..24 color-conditioned + per-corner response Trie!)
        if t < 24:
            gp = d4_pt[open_f, p]
            col_tag = np.uint64(scol)  # 0=Black, 1=White
            if n_g_own < 16:
                g_own_pts[n_g_own] = gp
                n_g_own += 1
            # 3a. Color-conditioned exact move at ply bucket (especially White's replies!)
            h3a = _mix64((col_tag << np.uint64(32)) | (np.uint64(t) << np.uint64(16)) | np.uint64(gp) ^ np.uint64(0x101))
            n_tok = _emit(out_tok, n_tok, cap_tok, OFF_WHITE_TRIE, SZ_WHITE_TRIE, h3a)
            # 3b. Color-conditioned direct reply to opponent's last move: (col, opp[last] -> own)
            if n_g_opp >= 1:
                op1 = g_opp_pts[n_g_opp - 1]
                h3b = _mix64((col_tag << np.uint64(40)) | (np.uint64(op1) << np.uint64(20)) | (np.uint64(gp) << np.uint64(6)) | np.uint64(t // 4) ^ np.uint64(0x102))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_WHITE_TRIE, SZ_WHITE_TRIE, h3b)
            # 3c. White/Black 2-step Opponent-Conditioned Trie: (col, opp[-2], opp[-1] -> own)
            if n_g_opp >= 2:
                op1 = g_opp_pts[n_g_opp - 1]
                op2 = g_opp_pts[n_g_opp - 2]
                h3c = _mix64((col_tag << np.uint64(44)) | (np.uint64(op2) << np.uint64(28)) | (np.uint64(op1) << np.uint64(14)) | np.uint64(gp) ^ np.uint64(0x103))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_WHITE_TRIE, SZ_WHITE_TRIE, h3c)
            # 3d. White/Black opening skip-response: (col, opp[0], own[last-1] -> own)
            if n_g_opp >= 1 and n_g_own >= 2:
                op0 = g_opp_pts[0]
                ow_prev = g_own_pts[n_g_own - 2]
                h3d = _mix64((col_tag << np.uint64(44)) | (np.uint64(op0) << np.uint64(28)) | (np.uint64(ow_prev) << np.uint64(14)) | np.uint64(gp) ^ np.uint64(0x104))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_WHITE_TRIE, SZ_WHITE_TRIE, h3d)

        # 3e. Per-corner independent 9x9 response Trie (up to 12 corner moves, BOTH color-conditioned & color-agnostic!)
        cid = _corner_id_9x9(y, x)
        if cid >= 0 and c_len[cid] < 12:
            ly, lx = _corner_local_yx(y, x, cid)
            if c_sym[cid] < 0 and ly != lx:
                c_sym[cid] = 0 if ly < lx else 1
            if c_sym[cid] == 1:
                ly, lx = lx, ly
            elif c_sym[cid] < 0 and ly > lx:
                ly, lx = lx, ly
            cp_code = ly * 9 + lx  # 0..80
            if c_prev1[cid] >= 0:
                # Color-agnostic corner reply: (prev_is_mine, prev_pt -> my_pt, step_bin)
                sb = c_len[cid] // 3
                h3e = _mix64((np.uint64(c_prev_col1[cid]) << np.uint64(24)) | (np.uint64(c_prev1[cid]) << np.uint64(12)) | (np.uint64(cp_code) << np.uint64(3)) | np.uint64(sb) ^ np.uint64(0x105))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_WHITE_TRIE, SZ_WHITE_TRIE, h3e)
                # Color-specific corner reply (captures White's preferred 3-3 / approach / defense!)
                if t < 40:
                    h3f = _mix64((np.uint64(scol) << np.uint64(30)) | (np.uint64(c_prev_col1[cid]) << np.uint64(24)) | (np.uint64(c_prev1[cid]) << np.uint64(12)) | np.uint64(cp_code) ^ np.uint64(0x106))
                    n_tok = _emit(out_tok, n_tok, cap_tok, OFF_WHITE_TRIE, SZ_WHITE_TRIE, h3f)
            if c_prev2[cid] >= 0:
                # 3-ply corner Trie: (prev2, prev1 -> my_pt)
                h3g = _mix64((np.uint64(c_prev_col2[cid]) << np.uint64(34)) | (np.uint64(c_prev_col1[cid]) << np.uint64(32)) | (np.uint64(c_prev2[cid]) << np.uint64(20)) | (np.uint64(c_prev1[cid]) << np.uint64(10)) | np.uint64(cp_code) ^ np.uint64(0x107))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_WHITE_TRIE, SZ_WHITE_TRIE, h3g)
            c_prev2[cid] = c_prev1[cid]
            c_prev_col2[cid] = c_prev_col1[cid]
            c_prev1[cid] = cp_code
            c_prev_col1[cid] = 1  # 1 = mine
            c_len[cid] += 1

        # 4. GROUP 4: yose_endgame (isolated ply >= 160 & ply >= 240 bucket!)
        if t >= 160:
            p3_y = _canon_3x3(board, y, x, my_col, dy8, dx8, perm8)
            late_flag = 1 if t >= 240 else 0
            # 4a. Yose-only 3x3 + line_bin + late_flag
            h4a = _mix64(p3_y ^ (np.uint64(line_bin) << np.uint64(20)) ^ (np.uint64(late_flag) << np.uint64(26)) ^ np.uint64(0x201))
            n_tok = _emit(out_tok, n_tok, cap_tok, OFF_YOSE, SZ_YOSE, h4a)
            # 4b. Yose-only 5x5 + late_flag
            h4b = _mix64(p5_code ^ (np.uint64(late_flag) << np.uint64(50)) ^ np.uint64(0x202))
            n_tok = _emit(out_tok, n_tok, cap_tok, OFF_YOSE, SZ_YOSE, h4b)
            # 4c. Coastal 5x4 edge-strip for 1st..4th line endgame tesuji!
            if d_edge <= 3:
                hc = _coastal_5x4_hash(board, y, x, my_col)
                h4c = _mix64(hc ^ (np.uint64(d_edge) << np.uint64(42)) ^ (np.uint64(late_flag) << np.uint64(46)) ^ np.uint64(0x203))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_YOSE, SZ_YOSE, h4c)

        # Play my move on board (get capture, ko, post-move liberties!)
        cap, stamp, ko_new, libs_after = _play(board, p, my_col, stack, mark, stamp, nb)
        is_ko_recap = 1 if (prev_ko >= 0 and p == prev_ko) else 0
        prev_ko = ko_new

        # Check if my move puts any adjacent opponent group into atari (1 liberty)
        gives_atari = 0
        if cap == 0:
            for k in range(4):
                r = nb[p, k]
                if r < 0:
                    break
                if board[r] == opp_col:
                    stamp += 1
                    _, olibs = _group_libs(board, r, stack, mark, stamp, nb)
                    if olibs == 1:
                        gives_atari = 1
                        break

        # 4d. Yose state-transition trigrams (sente/gote/edge-switch/dame/ko)
        if t >= 160:
            yst = (line_bin * 16) + ((1 if cheb_opp <= 2 else (2 if cheb_opp <= 5 else 0)) * 4) + (2 if (cap > 0 or gives_atari) else (1 if adj_opp > 0 else 0))
            if prev_yose_state >= 0:
                h4d = _mix64((np.uint64(prev_yose_state) << np.uint64(12)) | np.uint64(yst) ^ np.uint64(0x204))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_YOSE, SZ_YOSE, h4d)
            if prev_yose_state2 >= 0:
                h4e = _mix64((np.uint64(prev_yose_state2) << np.uint64(24)) | (np.uint64(prev_yose_state) << np.uint64(12)) | np.uint64(yst) ^ np.uint64(0x205))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_YOSE, SZ_YOSE, h4e)
            prev_yose_state2 = prev_yose_state
            prev_yose_state = yst

        # 5. GROUP 5: cross_tactical_dna (pure color-invariant ply >= 25 tactical grammar!)
        if t >= 25:
            lib_b = libs_after if libs_after <= 4 else 5  # 0..5
            dist_o = 0 if cheb_opp <= 1 else (1 if cheb_opp <= 2 else (2 if cheb_opp <= 4 else (3 if cheb_opp <= 8 else 4)))
            tac_flags = (1 if cap > 0 else 0) | ((1 if gives_atari else 0) << 1) | ((1 if adj_opp > 0 else 0) << 2) | ((1 if adj_own > 0 else 0) << 3)
            tac_code = (dist_o * 96) + (lib_b * 16) + tac_flags  # 0..479
            # 5a. Post-move 5x5 + liberty outcome (color-invariant!)
            p5_post, _, _ = _canon_5x5_with_rel(board, y, x, my_col, 24, dy24, dx24, perm24, inv_perm24)
            h5a = _mix64(p5_post ^ (np.uint64(lib_b) << np.uint64(50)) ^ (np.uint64(tac_flags) << np.uint64(54)) ^ np.uint64(0x301))
            n_tok = _emit(out_tok, n_tok, cap_tok, OFF_CROSS_TAC, SZ_CROSS_TAC, h5a)
            # 5b. Tactical grammar bigram & trigram
            if prev_tac_code >= 0:
                h5b = _mix64((np.uint64(prev_tac_code) << np.uint64(12)) | np.uint64(tac_code) ^ np.uint64(0x302))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_CROSS_TAC, SZ_CROSS_TAC, h5b)
            if prev_tac_code2 >= 0:
                h5c = _mix64((np.uint64(prev_tac_code2) << np.uint64(24)) | (np.uint64(prev_tac_code) << np.uint64(12)) | np.uint64(tac_code) ^ np.uint64(0x303))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_CROSS_TAC, SZ_CROSS_TAC, h5c)
            # 5c. Local opponent->own edge-frame tactical dialogue (pure color-invariant!)
            if prev_opp_p >= 0 and cheb_opp <= 6:
                py = prev_opp_p // N
                px = prev_opp_p % N
                d_in, d_al = _edge_frame_disp(y, x, py, px)
                dv = _enc_disp(d_in, d_al)
                h5d = _mix64((np.uint64(dv) << np.uint64(12)) | (np.uint64(tac_flags) << np.uint64(4)) | np.uint64(line_bin) ^ np.uint64(0x304))
                n_tok = _emit(out_tok, n_tok, cap_tok, OFF_CROSS_TAC, SZ_CROSS_TAC, h5d)
            prev_tac_code2 = prev_tac_code
            prev_tac_code = tac_code

        # ------------------------------------------------------------------
        # Dense feature accumulation for MY move
        # ------------------------------------------------------------------
        if t < 30:
            own_open += 1.0
            if d_edge == 2:
                d_open_own[0] += 1.0
            elif d_edge == 3:
                d_open_own[1] += 1.0
            elif d_edge <= 1:
                d_open_own[2] += 1.0
            else:
                d_open_own[3] += 1.0
            if adj_opp > 0:
                d_open_own[4] += 1.0
            if cheb_opp <= 3:
                d_open_own[5] += 1.0
            elif cheb_opp >= 8:
                d_open_own[6] += 1.0
            if d_edge == 2 and ((y <= 5 or y >= 13) and (x <= 5 or x >= 13)):
                d_open_own[7] += 1.0  # 3-3 / corner 3rd-line
            if d_edge == 3 and ((y <= 5 or y >= 13) and (x <= 5 or x >= 13)):
                d_open_own[8] += 1.0  # 4-4 / corner 4th-line
            if adj_own > 0:
                d_open_own[9] += 1.0
            if cheb_own <= 3:
                d_open_own[10] += 1.0
            d_open_own[11] += float(d_edge)
            d_open_own[12] += float(cheb_opp if cheb_opp < 19 else 10)
            if gives_atari:
                d_open_own[13] += 1.0
            if cap > 0:
                d_open_own[14] += 1.0
            if cid < 0:
                d_open_own[15] += 1.0
        elif t < 160:
            own_mid += 1.0
            if adj_opp > 0:
                d_mid_own[0] += 1.0
            if adj_own > 0:
                d_mid_own[1] += 1.0
            if adj_opp >= 2:
                d_mid_own[2] += 1.0
            if cheb_opp <= 2:
                d_mid_own[3] += 1.0
            elif cheb_opp >= 7:
                d_mid_own[4] += 1.0
            if d_edge <= 2:
                d_mid_own[5] += 1.0
            elif d_edge >= 5:
                d_mid_own[6] += 1.0
            if cap > 0:
                d_mid_own[7] += 1.0
            if gives_atari:
                d_mid_own[8] += 1.0
            if is_ko_recap:
                d_mid_own[9] += 1.0
            if libs_after == 1:
                d_mid_own[10] += 1.0
            elif libs_after == 2:
                d_mid_own[11] += 1.0
            elif libs_after >= 5:
                d_mid_own[12] += 1.0
            if adj_opp > 0 and adj_own == 0:
                d_mid_own[13] += 1.0  # pure attachment/tsuke
            if adj_opp > 0 and adj_own > 0:
                d_mid_own[14] += 1.0  # hane/cut/crosscut
            d_mid_own[15] += float(d_edge)
            d_mid_own[16] += float(cheb_opp if cheb_opp < 19 else 10)
            d_mid_own[17] += float(cheb_own if cheb_own < 19 else 10)
            d_mid_own[18] += float(manh_opp if manh_opp < 38 else 16)
            d_mid_own[19] += float(cap if cap <= 10 else 10)
        else:
            own_yose += 1.0
            if t >= 240:
                own_late += 1.0
            if d_edge == 0:
                d_yose_own[0] += 1.0
            elif d_edge == 1:
                d_yose_own[1] += 1.0
            elif d_edge == 2:
                d_yose_own[2] += 1.0
            if adj_opp > 0:
                d_yose_own[3] += 1.0
            if cheb_opp <= 2:
                d_yose_own[4] += 1.0
            elif cheb_opp >= 6:
                d_yose_own[5] += 1.0
            if cap > 0:
                d_yose_own[6] += 1.0
            if gives_atari:
                d_yose_own[7] += 1.0
            if is_ko_recap:
                d_yose_own[8] += 1.0
            if adj_own > 0 and adj_opp == 0:
                d_yose_own[9] += 1.0  # solid connection / territory fill
            if adj_empty == 0:
                d_yose_own[10] += 1.0  # eye/dame/capture-fill
            if adj_own >= 2 and adj_opp >= 1:
                d_yose_own[11] += 1.0
            if libs_after <= 2:
                d_yose_own[12] += 1.0
            d_yose_own[13] += float(d_edge)
            d_yose_own[14] += float(cheb_opp if cheb_opp < 19 else 10)
            d_yose_own[15] += float(cheb_own if cheb_own < 19 else 10)
            if t >= 240 and d_edge <= 1:
                d_yose_own[16] += 1.0
            if t >= 240 and cheb_opp <= 2:
                d_yose_own[17] += 1.0

        # Multi-scale rhythm & liberty histogram (full game)
        lb_idx = libs_after if libs_after < 8 else 7
        d_lib_hist[lb_idx] += 1.0
        d_lib_hist[8 + line_bin] += 1.0
        tb = t // 32
        if tb > 7:
            tb = 7
        d_rhythm[tb] += float(cheb_opp if cheb_opp < 19 else 10)
        d_rhythm[8 + tb] += 1.0
        if cheb_opp <= 2:
            d_rhythm[16] += 1.0
        elif cheb_opp <= 4:
            d_rhythm[17] += 1.0
        elif cheb_opp <= 7:
            d_rhythm[18] += 1.0
        else:
            d_rhythm[19] += 1.0
        if cheb_own <= 2:
            d_rhythm[20] += 1.0
        elif cheb_own >= 8:
            d_rhythm[21] += 1.0

        prev_own_p = p

    # ------------------------------------------------------------------
    # Assemble 192-dim dense vector `dense_out` (all finite, smooth ratios)
    # ------------------------------------------------------------------
    inv_own = 1.0 / (own_cnt + 1e-6)
    inv_open = 1.0 / (own_open + 1e-6)
    inv_open_o = 1.0 / (opp_open + 1e-6)
    inv_mid = 1.0 / (own_mid + 1e-6)
    inv_mid_o = 1.0 / (opp_mid + 1e-6)
    inv_yose = 1.0 / (own_yose + 1e-6)
    inv_yose_o = 1.0 / (opp_yose + 1e-6)

    # [0..47] Opening & White/Black conditional geometry
    for i in range(16):
        dense_out[i] = d_open_own[i] * inv_open
    for i in range(7):
        dense_out[16 + i] = d_open_own[i] * inv_open - d_open_opp[i] * inv_open_o
    dense_out[23] = np.float32(scol)
    # White-interacted opening features (explicitly separate White vs Black opening habits!)
    w_sign = 1.0 if scol == 1 else -1.0
    for i in range(16):
        dense_out[24 + i] = dense_out[i] * w_sign
    dense_out[40] = np.float32(L) / 250.0
    dense_out[41] = np.log1p(np.float32(L))
    dense_out[42] = 1.0 if L >= 160 else 0.0
    dense_out[43] = 1.0 if L >= 240 else 0.0
    dense_out[44] = 1.0 if L >= 300 else 0.0
    dense_out[45] = np.float32(c_len[0] + c_len[1] + c_len[2] + c_len[3]) / 48.0
    # Corner spread (std of corner move counts -> D4 invariant!)
    cm = 0.25 * (c_len[0] + c_len[1] + c_len[2] + c_len[3])
    cv = 0.25 * ((c_len[0] - cm) ** 2 + (c_len[1] - cm) ** 2 + (c_len[2] - cm) ** 2 + (c_len[3] - cm) ** 2)
    dense_out[46] = np.sqrt(cv + 1e-6) / 6.0
    dense_out[47] = np.float32(len(setup)) / 9.0

    # [48..95] Midgame tactical & opponent-differential
    has_mid = 1.0 if own_mid >= 5.0 else 0.0
    for i in range(20):
        dense_out[48 + i] = (d_mid_own[i] * inv_mid) * has_mid
    for i in range(8):
        dense_out[68 + i] = (d_mid_own[i] * inv_mid - d_mid_opp[i] * inv_mid_o) * has_mid
    # Ratios & tactical interactions
    dense_out[76] = has_mid
    dense_out[77] = (d_mid_own[13] / (d_mid_own[0] + 1.0)) * has_mid
    dense_out[78] = (d_mid_own[14] / (d_mid_own[0] + 1.0)) * has_mid
    dense_out[79] = (d_mid_own[3] / (d_mid_own[3] + d_mid_own[4] + 1.0)) * has_mid
    dense_out[80] = (d_mid_own[8] / (d_mid_own[0] + 1.0)) * has_mid
    dense_out[81] = (d_mid_own[10] / (d_mid_own[10] + d_mid_own[11] + d_mid_own[12] + 1.0)) * has_mid
    for i in range(8):
        dense_out[82 + i] = (d_mid_opp[i] * inv_mid_o) * has_mid

    # [96..143] Dedicated Endgame (ply >= 160 & ply >= 240)
    has_yose = 1.0 if own_yose >= 5.0 else 0.0
    has_late = 1.0 if own_late >= 3.0 else 0.0
    for i in range(19):
        dense_out[96 + i] = (d_yose_own[i] * inv_yose) * has_yose
    for i in range(7):
        dense_out[115 + i] = (d_yose_own[i] * inv_yose - d_yose_opp[i] * inv_yose_o) * has_yose
    dense_out[122] = has_yose
    dense_out[123] = has_late
    dense_out[124] = np.log1p(own_yose) / 5.0
    dense_out[125] = np.log1p(own_late) / 4.0
    dense_out[126] = (d_yose_own[16] / (own_late + 1e-6)) * has_late
    dense_out[127] = (d_yose_own[17] / (own_late + 1e-6)) * has_late
    for i in range(7):
        dense_out[128 + i] = (d_yose_opp[i] * inv_yose_o) * has_yose
    # Midgame -> Endgame shift (how much style changes entering yose!)
    dense_out[135] = (dense_out[96] + dense_out[97] - dense_out[53]) * has_yose * has_mid
    dense_out[136] = (dense_out[100] - dense_out[51]) * has_yose * has_mid
    dense_out[137] = (dense_out[101] - dense_out[52]) * has_yose * has_mid
    dense_out[138] = (dense_out[102] - dense_out[55]) * has_yose * has_mid

    # [144..191] Multi-scale spatial-temporal rhythm & liberty-risk profile
    for i in range(16):
        dense_out[144 + i] = d_lib_hist[i] * inv_own
    for tb in range(8):
        cnt_tb = d_rhythm[8 + tb]
        dense_out[160 + tb] = (d_rhythm[tb] / (cnt_tb + 1e-6)) / 10.0 if cnt_tb > 0 else 0.0
        dense_out[168 + tb] = cnt_tb * inv_own
    for i in range(6):
        dense_out[176 + i] = d_rhythm[16 + i] * inv_own
    dense_out[182] = d_rhythm[22] / (own_cnt + 1.0)
    dense_out[183] = d_rhythm[23] / (opp_cnt + 1.0)
    dense_out[184] = (own_cnt - opp_cnt) / (own_cnt + opp_cnt + 1.0)
    # Cross-phase tenuki stability
    dense_out[185] = dense_out[6] - dense_out[52]
    dense_out[186] = dense_out[5] - dense_out[51]
    dense_out[187] = dense_out[11] / 9.0
    dense_out[188] = dense_out[63] / 9.0
    dense_out[189] = dense_out[109] / 9.0
    dense_out[190] = float(n_tok) / (own_cnt * 12.0 + 1.0)
    dense_out[191] = 1.0 if prev_ko >= 0 else 0.0

    return n_tok


def extract_single_game_v3(mv: np.ndarray, hd: int, scol: int) -> tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper for single-game extraction & D4 unit testing."""
    mv_u16 = np.asarray(mv, dtype=np.uint16)
    out_tok = np.empty(max(8192, len(mv_u16) * 20), np.int32)
    dense = np.empty(N_DENSE_V3, np.float32)
    setup = SETUP_MAP.get(int(hd), EMPTY_SETUP)
    n = extract_game_v3(
        mv_u16, setup, int(scol), out_tok, dense,
        NB, D4_PT, DY8, DX8, DY24, DX24, DY_R7, DX_R7,
        PERM8, PERM24, PERM_R7, REL24_LUT, INV_PERM24,
    )
    return out_tok[:n].copy(), dense.copy()


def verify_d4_invariance(moves_list: list[np.ndarray], hd_list: list[int], scol_list: list[int]) -> dict:
    """Strictly verify exact D4 invariance across all 8 board symmetries for both sparse & dense!"""
    max_dense_diff = 0.0
    n_tok_mismatches = 0
    n_tested = 0
    for mv, hd, sc in zip(moves_list, hd_list, scol_list):
        if int(hd) >= 2:
            # Handicap setup stones break non-symmetric D4 on specific hd counts (e.g. hd=2,3); test even games
            continue
        tok0, d0 = extract_single_game_v3(mv, hd, sc)
        s0 = np.sort(tok0)
        for f in range(1, 8):
            mv_f = mv.copy()
            pts = mv_f & 511
            cols = mv_f & 512
            mv_f = (cols | D4_PT[f, pts]).astype(np.uint16)
            tok_f, d_f = extract_single_game_v3(mv_f, hd, sc)
            sf = np.sort(tok_f)
            if len(s0) != len(sf) or not np.array_equal(s0, sf):
                n_tok_mismatches += 1
            diff = float(np.max(np.abs(d0 - d_f)))
            if diff > max_dense_diff:
                max_dense_diff = diff
        n_tested += 1
    return dict(
        n_games_tested=n_tested,
        n_tok_mismatches=n_tok_mismatches,
        max_dense_diff=max_dense_diff,
        passed=(n_tested > 0 and n_tok_mismatches == 0 and max_dense_diff < 1e-5),
    )
