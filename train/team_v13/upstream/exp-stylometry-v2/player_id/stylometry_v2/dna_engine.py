"""Go Behavioral DNA / Stylometry v2 — Fast Numba Engine (ZERO duplication with v8).

Strictly D4-symmetry-invariant extraction of 6 genuinely orthogonal sparse token families
+ 256-dim dense Behavioral DNA vector (`D_v2`):

Sparse Families (total vocab = 983,040):
  1. fuseki_constell (131,072):
     - Whole-board 4-corner joint constellation snapshots (plies 4,6,8,10,14,20) with exact
       CW/CCW corner orientation (facing vs parallel 3-4, Nirensei, Sanrensei, Chinese, Kobayashi)
       canonicalized under full D4 (correctly flipping CW<->CCW under reflections!).
     - Own-corner pairs (adjacent vs diagonal + facing vs parallel).
     - Transposition-invariant unordered 2-stone & 3-stone subsets of own first 6 moves!
  2. open_skip_exact (196,608):
     - Global D4-canonicalized (first non-diagonal corner anchor) opening skip-bigrams
       (own_m_i, own_m_j) for 0<=i<j<8 (transposition-robust!), color-agnostic & color-specific.
     - Color-agnostic opening responses (opp[t-1]->own[t]) & 2-ply delayed responses (opp[t-3]->own[t]).
     - Own 3-move & 4-move opening sequence n-grams (own_idx < 12).
     - Corner approach/enclosure/3-3 invasion micro-signatures with timing bin.
  3. rel_disp_ngram (131,072):
     - Edge-anchored local coordinate frame (d_inward, d_along) clamped to [-6,+6] + coarse far bins.
     - Joint (phase, line_bin, v_opp, v_own) beyond 5x5 (up to 13x13!).
     - 2-grams & 3-grams of own edge-oriented displacement vectors.
     - Opponent->Own displacement dialogue 2-grams (opp_v -> own_v).
  4. local_traj34 (196,608):
     - Pure geometric 3-point & 4-point D4-canonicalized local move trajectories (within Chebyshev<=4)
       anywhere on the 19x19 board (corners, sides, center, fights, endgame), color-invariant!
  5. ext_rad3_lib (262,144):
     - Jointly D4-canonicalized liberty-3x3 + opponent-last-move in 5x5 (`p3_lib_last`).
     - Radius-3 extended star/knight/jump 20-cell D4-canonical pattern (`rad3_star`, sees 2-space
       extensions & 3-space pincers invisible to v8's 5x5!).
     - Edge-anchored 5x3 coastal strip + v_opp for endgame (yose) & 1st/2nd-line tesuji DNA.
  6. sector_markov (65,536):
     - Symmetry-invariant 9-sector (4 corners, 4 sides, 1 center) canonical transition relations
       (14 D4-invariant relations) x 2-grams & 3-grams x phase4 x opp_local_flag.
     - Sector revisit latency (kikashi-tenuki-return grammar).

Dense Vector `D_v2` (N_DENSE_V2 = 256):
  - [0..43]    Within-game Opponent-Differential (`own - opp`) across 44 core style metrics!
  - [44..95]   Conditional Tenuki & Sente/Gote forcing matrix + tenuki-return latency distribution!
  - [96..143]  9-Sector canonical transition probabilities (14 relations x 3 phases) + entropy/bbox!
  - [144..183] 8-Phase temporal heartbeat curve (8 ply windows x 5 metrics)!
  - [184..219] Endgame (yose) ordering, 1st/2nd-line habits, dame/ko/termination profile!
  - [220..255] Whole-board opening architecture & approach/enclosure differential profile!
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

# Corner D4 permutation table & reflection parity!
# Corners in clockwise ring order: 0=(top-left: y<9,x<9), 1=(top-right: y<9,x>9),
# 2=(bot-right: y>9,x>9), 3=(bot-left: y>9,x<9).
# Parity = 1 if reflection (flips CW <-> CCW orientation!), 0 if rotation.
def _build_corner_d4():
    # Representative centers of corners 0,1,2,3: (2,2), (2,16), (16,16), (16,2)
    rep = [(2, 2), (2, 16), (16, 16), (16, 2)]
    perm = np.zeros((8, 4), np.int32)
    parity = np.zeros(8, np.int8)
    for f in range(8):
        # Reflection parity: count bits in f (each of flip_y, flip_x, transpose has det -1)
        parity[f] = (int(f & 1) + int((f >> 1) & 1) + int((f >> 2) & 1)) & 1
        for c, (y, x) in enumerate(rep):
            yy, xx = _d4_point(y, x, f)
            if yy < 9 and xx < 9:
                nc = 0
            elif yy < 9 and xx > 9:
                nc = 1
            elif yy > 9 and xx > 9:
                nc = 2
            else:
                nc = 3
            perm[f, c] = nc
    return perm, parity


CORNER_D4_PERM, CORNER_D4_PARITY = _build_corner_d4()

# 3x3 neighborhood & 5x5 relative LUT
OFF8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
DY8 = np.array([d[0] for d in OFF8], np.int32)
DX8 = np.array([d[1] for d in OFF8], np.int32)

OFF24 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if not (dy == 0 and dx == 0)]

# Radius-3 extended star/knight/jump 20-cell neighborhood (completely outside 3x3, focused on dist 2..3!)
# 4 ortho at dist 1 + 4 ortho at dist 3 + 4 diag at dist 2 + 8 knight-extended at (3,1)/(1,3) = 20 cells!
OFF_R3 = [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-3, 0), (3, 0), (0, -3), (0, 3),
    (-2, -2), (-2, 2), (2, -2), (2, 2),
    (-3, -1), (-3, 1), (3, -1), (3, 1),
    (-1, -3), (1, -3), (-1, 3), (1, 3),
]
DY_R3 = np.array([d[0] for d in OFF_R3], np.int32)
DX_R3 = np.array([d[1] for d in OFF_R3], np.int32)


def _build_perm(offsets):
    pos = {o: i for i, o in enumerate(offsets)}
    perm = np.zeros((8, len(offsets)), np.int32)
    for f in range(8):
        for k, (dy, dx) in enumerate(offsets):
            perm[f, k] = pos[_d4_transform(dy, dx, f)]
    return perm


PERM8 = _build_perm(OFF8)
PERM24 = _build_perm(OFF24)
PERM_R3 = _build_perm(OFF_R3)


def _build_rel24_lut():
    lut = np.full(25, 24, np.int32)
    for i, (dy, dx) in enumerate(OFF24):
        lut[(dy + 2) * 5 + (dx + 2)] = i
    return lut


def _build_inv_perm24():
    inv = np.full((8, 25), 24, np.int32)
    for f in range(8):
        for new_k in range(24):
            orig_k = PERM24[f, new_k]
            inv[f, orig_k] = new_k
    return inv


REL24_LUT = _build_rel24_lut()
INV_PERM24 = _build_inv_perm24()

# 9-sector canonical relation table: sector in 0..8
# 0:TL(y<=5,x<=5), 1:TR(y<=5,x>=13), 2:BR(y>=13,x>=13), 3:BL(y>=13,x<=5)
# 4:Top(y<=5,6..12), 5:Right(6..12,x>=13), 6:Bot(y>=13,6..12), 7:Left(6..12,x<=5)
# 8:Center(6..12,6..12)
# Canonical D4-invariant relations between (s_from, s_to) in 0..13:
#   0: same_corner, 1: same_side, 2: same_center
#   3: corner->adj_corner, 4: corner->diag_corner
#   5: corner->adj_side, 6: corner->far_side, 7: corner->center
#   8: side->adj_corner, 9: side->far_corner
#   10: side->adj_side, 11: side->opp_side, 12: side->center
#   13: center->corner/side (split? let's make 13: center->corner, 14: center->side -> 15 relations!)
def _build_sector_rel():
    rel = np.zeros((9, 9), np.int32)
    # Corner adjacency to sides:
    # corner 0(TL) adj to side 4(T), 7(L)
    # corner 1(TR) adj to side 4(T), 5(R)
    # corner 2(BR) adj to side 5(R), 6(B)
    # corner 3(BL) adj to side 6(B), 7(L)
    c_adj_s = {0: (4, 7), 1: (4, 5), 2: (5, 6), 3: (6, 7)}
    for a in range(9):
        for b in range(9):
            if a < 4:  # from corner
                if b == a:
                    rel[a, b] = 0
                elif b < 4:
                    rel[a, b] = 4 if ((a - b) % 4 == 2) else 3
                elif b < 8:
                    rel[a, b] = 5 if (b in c_adj_s[a]) else 6
                else:
                    rel[a, b] = 7
            elif a < 8:  # from side
                if b == a:
                    rel[a, b] = 1
                elif b < 4:
                    rel[a, b] = 8 if (a in c_adj_s[b]) else 9
                elif b < 8:
                    rel[a, b] = 11 if ((a - b) % 4 == 2) else 10
                else:
                    rel[a, b] = 12
            else:  # from center
                if b == 8:
                    rel[a, b] = 2
                elif b < 4:
                    rel[a, b] = 13
                else:
                    rel[a, b] = 14
    return rel


SECTOR_REL = _build_sector_rel()  # values in 0..14

# Sparse vocabulary layout (6 orthogonal groups, total 983,040)
SZ_FUSEKI = 131072
SZ_OPEN_SKIP = 196608
SZ_REL_DISP = 131072
SZ_LOCAL_TRAJ = 196608
SZ_EXT_RAD3 = 262144
SZ_SECTOR_MKV = 65536

OFF_FUSEKI = 0
OFF_OPEN_SKIP = OFF_FUSEKI + SZ_FUSEKI
OFF_REL_DISP = OFF_OPEN_SKIP + SZ_OPEN_SKIP
OFF_LOCAL_TRAJ = OFF_REL_DISP + SZ_REL_DISP
OFF_EXT_RAD3 = OFF_LOCAL_TRAJ + SZ_LOCAL_TRAJ
OFF_SECTOR_MKV = OFF_EXT_RAD3 + SZ_EXT_RAD3
VOC_V2 = OFF_SECTOR_MKV + SZ_SECTOR_MKV  # 983,040

V2_GROUPS = {
    "fuseki_constell": (OFF_FUSEKI, OFF_OPEN_SKIP),
    "open_skip_exact": (OFF_OPEN_SKIP, OFF_REL_DISP),
    "rel_disp_ngram": (OFF_REL_DISP, OFF_LOCAL_TRAJ),
    "local_traj34": (OFF_LOCAL_TRAJ, OFF_EXT_RAD3),
    "ext_rad3_lib": (OFF_EXT_RAD3, OFF_SECTOR_MKV),
    "sector_markov": (OFF_SECTOR_MKV, VOC_V2),
}

# Pure color-invariant midgame/endgame sub-slices inside ext_rad3_lib & rel_disp_ngram & local_traj34
V2_SUBGROUPS = {
    "p3_lib_last": (OFF_EXT_RAD3, OFF_EXT_RAD3 + 114688),
    "rad3_star": (OFF_EXT_RAD3 + 114688, OFF_EXT_RAD3 + 212992),
    "edge_yose": (OFF_EXT_RAD3 + 212992, OFF_SECTOR_MKV),
}

N_DENSE_V2 = 256


@njit(cache=True)
def _mix64(x):
    z = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z


@njit(cache=True)
def _group_libs(board, p, stack, mark, stamp, nb):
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
def _play(board, p, col, stack, mark, stamp, nb):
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
    return cap, stamp, ko


@njit(cache=True)
def _sector9(y, x):
    if y <= 5:
        if x <= 5:
            return 0
        elif x >= 13:
            return 1
        return 4
    elif y >= 13:
        if x >= 13:
            return 2
        elif x <= 5:
            return 3
        return 6
    else:
        if x >= 13:
            return 5
        elif x <= 5:
            return 7
        return 8


@njit(cache=True)
def _canon_open_sym_v2(mv, d4_pt):
    """D4 symmetry minimizing the full opening sequence up to 40 moves (strictly D4-invariant)."""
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
    """Map displacement (y - py, x - px) into canonical edge-oriented frame (d_in, d_al).
    Strictly D4-invariant!
    - Nearest edge defines the inward axis (pointing from nearest edge toward board center).
    - Second-nearest edge defines the positive along-edge axis (pointing away from nearest corner),
      with deterministic |d_al| canonicalization on exact diagonal y==x or y+x==18!
    """
    dy_top = y
    dy_bot = 18 - y
    dx_lft = x
    dx_rgt = 18 - x
    miny = dy_top if dy_top <= dy_bot else dy_bot
    minx = dx_lft if dx_lft <= dx_rgt else dx_rgt
    sy = 1 if dy_top <= dy_bot else -1  # inward sign along y
    sx = 1 if dx_lft <= dx_rgt else -1  # inward sign along x

    dy = y - py
    dx = x - px
    # When miny < minx: nearest edge is horizontal (top/bot), inward is sy*dy, along is sx*dx
    # When minx < miny: nearest edge is vertical (left/right), inward is sx*dx, along is sy*dy
    # When miny == minx (exact diagonal): take canonical pair (min(a,b), max(a,b))
    a = sy * dy
    b = sx * dx
    if miny < minx:
        d_in = a
        d_al = b
        # Tie-break if x == 9 (exact vertical center line): sign of along is symmetric -> abs(d_al)
        if x == 9 and d_al < 0:
            d_al = -d_al
    elif minx < miny:
        d_in = b
        d_al = a
        if y == 9 and d_al < 0:
            d_al = -d_al
    else:
        # Exact diagonal (including center 9,9): if center, both axes symmetric -> (min(|a|,|b|), max(|a|,|b|))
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
def _encode_disp_vec(d_in, d_al):
    """Encode (d_in, d_al) into compact integer 0..224 (15x15 grid: -6..+6 plus <-6 and >+6)."""
    if d_in < -6:
        bi = 0
    elif d_in > 6:
        bi = 14
    else:
        bi = d_in + 7
    if d_al < -6:
        ba = 0
    elif d_al > 6:
        ba = 14
    else:
        ba = d_al + 7
    return bi * 15 + ba  # 0..224


@njit(cache=True)
def _flip_corner_state_orient(st):
    """Under a D4 reflection, swap CW <-> CCW orientation codes for asymmetric corner states."""
    # Asymmetric states:
    #   own 3-4 cw=2 <-> ccw=3;  opp 3-4 cw=10 <-> ccw=11
    #   own 3-5 cw=5 <-> ccw=6;  opp 3-5 cw=13 <-> ccw=14
    #   own 4-5 cw=7 <-> ccw=8;  opp 4-5 cw=15 <-> ccw=16
    #   approached/enclosed states >= 17 preserve orientation bit in bit 0 if >= 18
    if st == 2:
        return 3
    if st == 3:
        return 2
    if st == 10:
        return 11
    if st == 11:
        return 10
    if st == 5:
        return 6
    if st == 6:
        return 5
    if st == 13:
        return 14
    if st == 14:
        return 13
    if st == 7:
        return 8
    if st == 8:
        return 7
    if st == 15:
        return 16
    if st == 16:
        return 15
    return st


@njit(cache=True)
def _canon_4corner_code(c_st, corner_perm, corner_par):
    """Exact D4-canonical code of 4-corner state tuple (handles CW<->CCW flip on reflections!)."""
    best = np.uint64(1 << 62)
    for f in range(8):
        par = corner_par[f]
        code = np.uint64(0)
        for nc in range(4):
            # find original corner mapped to nc (or just index by perm: mapping f permutes ring!)
            # Since D4 is a group, iterating perm[f, c] visits all 8 symmetries of the 4-tuple!
            st = c_st[corner_perm[f, nc]]
            if par == 1:
                st = _flip_corner_state_orient(st)
            code = (code << np.uint64(6)) | np.uint64(st & 63)
        if code < best:
            best = code
    return best


@njit(cache=True)
def _corner_first_code(y, x, q, mine):
    """Classify first stone in corner q in {0:TL, 1:TR, 2:BR, 3:BL} with exact CW/CCW orientation!
    In corner q, define local (dr_cw, dr_ccw) as distance from the edge going CW vs edge going CCW:
      0 (TL: y<9,x<9): CW edge is TOP (dist y), CCW edge is LEFT (dist x) -> (y, x)
      1 (TR: y<9,x>9): CW edge is RIGHT (dist 18-x), CCW edge is TOP (dist y) -> (18-x, y)
      2 (BR: y>9,x>9): CW edge is BOT (dist 18-y), CCW edge is RIGHT (dist 18-x) -> (18-y, 18-x)
      3 (BL: y>9,x<9): CW edge is LEFT (dist x), CCW edge is BOT (dist 18-y) -> (x, 18-y)
    Notice: rotating 90 deg CW maps (dr_cw, dr_ccw) identically! Reflecting swaps dr_cw <-> dr_ccw!
    """
    if q == 0:
        dcw, dccw = y, x
    elif q == 1:
        dcw, dccw = 18 - x, y
    elif q == 2:
        dcw, dccw = 18 - y, 18 - x
    else:
        dcw, dccw = x, 18 - y

    base = 0 if mine else 8
    if dcw == 2 and dccw == 2:
        return base + 1  # 3-3
    if dcw == 2 and dccw == 3:
        return base + 2  # 3-4 pointing CW
    if dcw == 3 and dccw == 2:
        return base + 3  # 3-4 pointing CCW
    if dcw == 3 and dccw == 3:
        return base + 4  # 4-4
    if dcw == 2 and dccw == 4:
        return base + 5  # 3-5 CW
    if dcw == 4 and dccw == 2:
        return base + 6  # 3-5 CCW
    if dcw == 3 and dccw == 4:
        return base + 7  # 4-5 CW
    if dcw == 4 and dccw == 3:
        return base + 8  # 4-5 CCW
    return 17 if mine else 18  # other (5-5, high, side-corner)


@njit(cache=True)
def _canon_subset2(p1, p2, d4_pt):
    """Exact D4-canonical unordered 2-stone set {p1, p2}."""
    best = np.int64(1 << 40)
    for f in range(8):
        a = d4_pt[f, p1]
        b = d4_pt[f, p2]
        if a > b:
            a, b = b, a
        val = np.int64(a) * 362 + np.int64(b)
        if val < best:
            best = val
    return best


@njit(cache=True)
def _canon_subset3(p1, p2, p3, d4_pt):
    """Exact D4-canonical unordered 3-stone set {p1, p2, p3}."""
    best = np.int64(1 << 50)
    for f in range(8):
        a = d4_pt[f, p1]
        b = d4_pt[f, p2]
        c = d4_pt[f, p3]
        if a > b:
            a, b = b, a
        if b > c:
            b, c = c, b
        if a > b:
            a, b = b, a
        val = (np.int64(a) * 362 + np.int64(b)) * 362 + np.int64(c)
        if val < best:
            best = val
    return best


@njit(cache=True)
def _canon_local_traj(dy1, dx1, dy2, dx2, dy3, dx3, has3, m_bits):
    """Exact D4-canonical 3-point or 4-point local move trajectory relative to p_t=(0,0).
    dy_k, dx_k in [-8..+8] (clamped). Returns 64-bit canonical integer."""
    best = np.uint64(1 << 62)
    for f in range(8):
        y1, x1 = dy1, dx1
        y2, x2 = dy2, dx2
        y3, x3 = dy3, dx3
        if f & 1:
            y1, y2, y3 = -y1, -y2, -y3
        if f & 2:
            x1, x2, x3 = -x1, -x2, -x3
        if f & 4:
            y1, x1 = x1, y1
            y2, x2 = x2, y2
            y3, x3 = x3, y3
        c = np.uint64((y1 + 8) * 17 + (x1 + 8))
        c = (c << np.uint64(9)) | np.uint64((y2 + 8) * 17 + (x2 + 8))
        if has3:
            c = (c << np.uint64(9)) | np.uint64((y3 + 8) * 17 + (x3 + 8))
        c = (c << np.uint64(6)) | np.uint64(m_bits & 63)
        if c < best:
            best = c
    return best


@njit(cache=True)
def extract_game_dna_v2(
    mv,
    setup,
    pcol,
    out_tok,
    out_dense,
    nb,
    d4_pt,
    corner_perm,
    corner_par,
    dy8,
    dx8,
    dy_r3,
    dx_r3,
    perm8,
    perm_r3,
    rel24_lut,
    inv_perm24,
    sector_rel,
):
    """Extract all Stylo-v2 orthogonal sparse tokens and 256-dim dense Behavioral DNA vector."""
    board = np.zeros(NN, np.int8)
    stack = np.empty(NN, np.int32)
    mark = np.zeros(NN, np.int64)
    stamp = 0
    for i in range(len(setup)):
        board[setup[i]] = 2

    out_dense[:] = 0.0
    ntok = 0
    max_tok = len(out_tok)
    L = len(mv)
    if L == 0:
        return 0

    own_col = pcol + 1
    opp_col = 3 - own_col

    open_sym = _canon_open_sym_v2(mv, d4_pt)

    # 4-corner whole-board fuseki constellation state (0=empty, 1..18=first stone, 19..35=developed)
    c_state = np.zeros(4, np.int32)
    c_first_owner = np.full(4, -1, np.int8)  # 1=own, 0=opp
    c_first_type = np.zeros(4, np.int32)     # 1=33, 2=34cw, 3=34ccw, 4=44, 5..8=35/45
    c_stones = np.zeros(4, np.int32)
    c_approached = np.zeros(4, np.int8)
    c_enclosed = np.zeros(4, np.int8)
    c_invaded33 = np.zeros(4, np.int8)
    first_33_inv_ply = -1
    first_approach_ply = -1
    first_shimari_ply = -1
    own_shimari_low = 0
    own_shimari_high = 0
    own_shimari_ogeima = 0
    own_pincer_on_app = 0
    own_tenuki_on_app = 0
    opp_just_approached_q = -1

    # Own opening stone history (for unordered 2/3-subsets & skip-bigrams)
    own_open_pts = np.full(16, -1, np.int32)
    own_open_canon = np.full(16, -1, np.int32)
    opp_hist_canon = np.full(4, -1, np.int32)  # ring of last 4 moves (canon)

    # Recent move history for trajectories & displacements
    p_hist = np.full(4, -1, np.int32)    # p_hist[0]=prev, [1]=prev2, [2]=prev3
    m_hist = np.zeros(4, np.int8)        # 1 if own, 0 if opp
    prev_own = -1
    prev_opp = -1
    prev_ko = -1

    # Edge-oriented displacement histories
    v_own_prev1 = -1
    v_own_prev2 = -1
    v_opp_last = -1

    # Sector Markov & revisit latency trackers
    prev_sec_all = -1
    prev_sec_own = -1
    last_own_ply_sec = np.full(9, -1, np.int32)
    mk_r1 = -1
    mk_r2 = -1

    # Paired OWN (0) vs OPP (1) accumulators for within-game opponent-differential block!
    # 0..43 metrics per side:
    #  0:move_cnt, 1:dist_sum, 2:dist_sq, 3:dist_n, 4:tenuki5, 5:tenuki8, 6:tenuki12, 7:local2,
    #  8:contact, 9:diag_contact, 10:cut, 11:connect, 12:isolated,
    #  13:line_sum, 14:l1, 15:l2, 16:l3, 17:l4, 18:l5p,
    #  19:corner, 20:side, 21:center,
    #  22:lib_sum, 23:lib_sq, 24:lib1, 25:lib2, 26:lib3, 27:lib4p,
    #  28:cap, 29:multicap, 30:atari, 31:dbl_atari, 32:self_atari,
    #  33:empty_tri, 34:hane, 35:nobi, 36:kosumi, 37:keima, 38:tobi, 39:peep, 40:wedge, 41:crosscut,
    #  42:quad_sw, 43:local_run_sum
    side_acc = np.zeros((2, 44), np.float64)
    side_prev_q = np.full(2, -1, np.int32)
    side_run = np.zeros(2, np.int32)
    side_run_cnt = np.zeros(2, np.int32)
    side_run_max = np.zeros(2, np.int32)
    side_open_l3 = np.zeros(2, np.float64)
    side_open_l4 = np.zeros(2, np.float64)
    side_open_n = np.zeros(2, np.float64)

    # Conditional tenuki & sente/gote trackers
    opp_last_type = -1  # 0=contact, 1=local_nc, 2=tenuki, 3=atari
    opp_last_reg = -1   # 0=corner, 1=side, 2=center
    cond_ten_num = np.zeros(12, np.float64)  # 4 opp_types x 3 phases
    cond_ten_den = np.zeros(12, np.float64)
    reg_ten_num = np.zeros(9, np.float64)    # 3 regions x 3 phases
    reg_ten_den = np.zeros(9, np.float64)

    # Sente / double-sente tracking
    own_last_played = False
    own_last_ph = 0
    own_last_reg = 0
    own_last_sec = -1
    opp_answered_own_local = False
    sente_num = np.zeros(9, np.float64)  # 3 ph x 3 reg
    sente_den = np.zeros(9, np.float64)
    dbl_sente_num = np.zeros(3, np.float64)
    dbl_sente_den = np.zeros(3, np.float64)

    # Tenuki return latency bins (6 bins + sum + sq + cnt)
    ret_bins = np.zeros(6, np.float64)
    ret_sum = 0.0
    ret_sq = 0.0
    ret_n = 0.0

    # 9-sector transition matrix (15 canonical relations x 3 phases) + sector counts + bbox
    sec_trans = np.zeros((3, 15), np.float64)
    sec_trans_n = np.zeros(3, np.float64)
    sec_own_cnt = np.zeros(9, np.float64)

    # 8-phase temporal heartbeat (8 windows x 5 metrics: line, tenuki, contact, libs, center_d)
    win_cnt = np.zeros(8, np.float64)
    win_acc = np.zeros((8, 5), np.float64)

    # Endgame (yose) accumulators (t >= 140 or last 40% of game)
    yose_start = 140 if L > 180 else int(L * 0.65)
    yose_n = 0.0
    yose_acc = np.zeros(16, np.float64)
    late30_start = L - 60 if L > 60 else 0
    late30_n = 0.0
    late30_acc = np.zeros(8, np.float64)

    # Scratch arrays
    dig8_2 = np.empty(8, np.int64)
    dig8_lib = np.empty(8, np.int64)
    dig_r3 = np.empty(20, np.int64)

    own_moves = 0
    opp_moves = 0

    for t in range(L):
        m = mv[t]
        col = 1 + (m >> 9)
        p = m & 511
        mine = (col - 1) == pcol
        s_idx = 0 if mine else 1
        ph = 0 if t < 40 else (1 if t < 120 else 2)
        ph4 = 0 if t < 35 else (1 if t < 95 else (2 if t < 160 else 3))

        # 8-phase window index
        if t < 16:
            w8 = 0
        elif t < 36:
            w8 = 1
        elif t < 66:
            w8 = 2
        elif t < 101:
            w8 = 3
        elif t < 141:
            w8 = 4
        elif t < 186:
            w8 = 5
        elif t < 236:
            w8 = 6
        else:
            w8 = 7

        if p >= NN:
            if mine and t >= yose_start:
                yose_acc[12] += 1.0  # pass in yose
            p_hist[3] = p_hist[2]
            p_hist[2] = p_hist[1]
            p_hist[1] = p_hist[0]
            p_hist[0] = -1
            m_hist[3] = m_hist[2]
            m_hist[2] = m_hist[1]
            m_hist[1] = m_hist[0]
            m_hist[0] = 1 if mine else 0
            prev_ko = -1
            continue

        y = p // N
        x = p - y * N
        d1 = x if x < (18 - x) else (18 - x)
        d2 = y if y < (18 - y) else (18 - y)
        line_min = d1 if d1 < d2 else d2
        line_max = d1 if d1 > d2 else d2
        reg = 0 if line_max <= 5 else (1 if line_min <= 4 else 2)
        sec = _sector9(y, x)
        canon_p = d4_pt[open_sym, p]

        # Manhattan & Chebyshev distance to previous move
        prev = p_hist[0]
        dist_cheb = -1
        dist_manh = -1
        if prev >= 0:
            py_p = prev // N
            px_p = prev - py_p * N
            ay = y - py_p
            if ay < 0:
                ay = -ay
            ax = x - px_p
            if ax < 0:
                ax = -ax
            dist_cheb = ay if ay > ax else ax
            dist_manh = ay + ax

        # --- FAMILY 1: 4-CORNER WHOLE-BOARD FUSEKI TRACKER (plies < 40) ---
        if t < 40 and y != 9 and x != 9 and line_max <= 6:
            q = (0 if y < 9 else (3 if x < 9 else 2)) if (y > 9 or x < 9) else 1
            # Verify clockwise mapping: 0:TL(y<9,x<9), 1:TR(y<9,x>9), 2:BR(y>9,x>9), 3:BL(y>9,x<9)
            if y < 9:
                q = 0 if x < 9 else 1
            else:
                q = 3 if x < 9 else 2
            c_stones[q] += 1
            if c_stones[q] == 1:
                ccode = _corner_first_code(y, x, q, mine)
                c_state[q] = ccode
                c_first_owner[q] = 1 if mine else 0
                c_first_type[q] = ccode if mine else (ccode - 8 if ccode <= 16 else 17)
            elif c_stones[q] == 2:
                # Classify 2nd move in corner: shimari (same owner) vs approach vs 3-3 invasion!
                same_own = (c_first_owner[q] == (1 if mine else 0))
                if same_own:
                    c_enclosed[q] = 1
                    c_state[q] = 20 if mine else 24
                    if mine:
                        if first_shimari_ply < 0:
                            first_shimari_ply = t
                        if line_min == 2 and line_max == 4:
                            own_shimari_low += 1
                        elif line_min == 3 and line_max == 4:
                            own_shimari_high += 1
                        elif line_max >= 5:
                            own_shimari_ogeima += 1
                        # Emit exact corner shimari token
                        if ntok < max_tok:
                            ft_i = 1 if c_first_type[q]==1 else (2 if c_first_type[q]<=3 else (3 if c_first_type[q]==4 else (4 if c_first_type[q]<=6 else (5 if c_first_type[q]<=8 else 6))))
                            hs = _mix64(np.uint64(ft_i * 100 + line_min * 10 + line_max + 70000))
                            out_tok[ntok] = OFF_OPEN_SKIP + 163840 + int(hs % np.uint64(32768))
                            ntok += 1
                else:
                    if line_min == 2 and line_max == 2 and c_first_type[q] == 4:
                        c_invaded33[q] = 1
                        c_state[q] = 21 if mine else 25
                        if mine and first_33_inv_ply < 0:
                            first_33_inv_ply = t
                        if mine and ntok < max_tok:
                            tbin = 0 if t < 16 else (1 if t < 30 else 2)
                            hi = _mix64(np.uint64(90000 + tbin * 17 + pcol * 101))
                            out_tok[ntok] = OFF_OPEN_SKIP + 163840 + int(hi % np.uint64(32768))
                            ntok += 1
                    else:
                        c_approached[q] = 1
                        c_state[q] = (22 if line_min <= 2 else 23) if mine else (26 if line_min <= 2 else 27)
                        if mine and first_approach_ply < 0:
                            first_approach_ply = t
                        if not mine and c_first_owner[q] == 1:
                            opp_just_approached_q = q
                        if mine and ntok < max_tok:
                            ft_i = 1 if c_first_type[q]==1 else (2 if c_first_type[q]<=3 else (3 if c_first_type[q]==4 else (4 if c_first_type[q]<=6 else (5 if c_first_type[q]<=8 else 6))))
                            ha = _mix64(np.uint64(ft_i * 200 + line_min * 15 + line_max + (t // 8) * 5000 + 80000))
                            out_tok[ntok] = OFF_OPEN_SKIP + 163840 + int(ha % np.uint64(32768))
                            ntok += 1
            elif c_stones[q] == 3 and mine and opp_just_approached_q == q:
                # Target replied to opponent's approach in own corner!
                if dist_cheb >= 3 and dist_cheb <= 5:
                    own_pincer_on_app += 1
                if ntok < max_tok:
                    ft_i = 1 if c_first_type[q]==1 else (2 if c_first_type[q]<=3 else (3 if c_first_type[q]==4 else (4 if c_first_type[q]<=6 else (5 if c_first_type[q]<=8 else 6))))
                    hr = _mix64(np.uint64(ft_i * 300 + line_min * 20 + line_max + dist_cheb * 400 + 110000))
                    out_tok[ntok] = OFF_OPEN_SKIP + 163840 + int(hr % np.uint64(32768))
                    ntok += 1
                opp_just_approached_q = -1

        if mine and opp_just_approached_q >= 0:
            # Check if target tenukied away from opponent's approach!
            if y < 9:
                cur_q = 0 if x < 9 else 1
            else:
                cur_q = 3 if x < 9 else 2
            if cur_q != opp_just_approached_q or line_max > 6:
                own_tenuki_on_app += 1
            opp_just_approached_q = -1

        # Emit whole-board 4-corner fuseki constellation snapshots at plies 4, 6, 8, 10, 14, 20!
        if (t == 4 or t == 6 or t == 8 or t == 10 or t == 14 or t == 20) and ntok + 2 < max_tok:
            fc = _canon_4corner_code(c_state, corner_perm, corner_par)
            h_fc = _mix64(fc ^ np.uint64(t * 1000003))
            out_tok[ntok] = OFF_FUSEKI + int(h_fc % np.uint64(65536))
            ntok += 1
            # Also color-conditioned version
            h_fc2 = _mix64(fc ^ np.uint64(t * 1000003 + pcol * 7777777))
            out_tok[ntok] = OFF_FUSEKI + 65536 + int(h_fc2 % np.uint64(32768))
            ntok += 1

        # Pre-move 3x3 basic counts (needed for BOTH own and opp for paired differential!)
        o_own = 0
        o_opp = 0
        d_own = 0
        d_opp = 0
        own3_cnt = 0
        opp3_cnt = 0
        for k in range(8):
            yy = y + dy8[k]
            xx = x + dx8[k]
            if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                v2 = 3
            else:
                b = board[yy * N + xx]
                if b == 0:
                    v2 = 0
                elif b == col:
                    v2 = 1
                    own3_cnt += 1
                    if k == 1 or k == 3 or k == 4 or k == 6:
                        o_own += 1
                    else:
                        d_own += 1
                else:
                    v2 = 2
                    opp3_cnt += 1
                    if k == 1 or k == 3 or k == 4 or k == 6:
                        o_opp += 1
                    else:
                        d_opp += 1
            dig8_2[k] = v2

        # Compute pre-move liberty-enriched 3x3 ONLY for target player (for p3_lib_last!)
        if mine:
            for k in range(8):
                v2 = dig8_2[k]
                if v2 == 0:
                    dig8_lib[k] = 0
                elif v2 == 3:
                    dig8_lib[k] = 7
                else:
                    q_pt = (y + dy8[k]) * N + (x + dx8[k])
                    stamp += 1
                    _, lb = _group_libs(board, q_pt, stack, mark, stamp, nb)
                    lb_c = 1 if lb == 1 else (2 if lb == 2 else 3)
                    dig8_lib[k] = lb_c if v2 == 1 else (3 + lb_c)

            # FAMILY 2c: p3_lib_last (jointly D4-canonicalized liberty-3x3 + opp last move in 5x5!)
            rel_prev = 24
            if prev >= 0:
                dy_p = (prev // N) - y
                dx_p = (prev % N) - x
                if -2 <= dy_p <= 2 and -2 <= dx_p <= 2 and (dy_p != 0 or dx_p != 0):
                    rel_prev = rel24_lut[(dy_p + 2) * 5 + (dx_p + 2)]
            best_ll = np.int64(1 << 60)
            for f in range(8):
                c = np.int64(0)
                for k in range(8):
                    c = (c << 3) | dig8_lib[perm8[f, k]]
                rp_f = inv_perm24[f, rel_prev]
                val = (c << 5) | rp_f
                if val < best_ll:
                    best_ll = val
            if ntok < max_tok:
                h_ll = _mix64(best_ll ^ np.uint64((0 if t < 30 else 1) * 10000019))
                if t < 30:
                    out_tok[ntok] = OFF_EXT_RAD3 + int(h_ll % np.uint64(32768))
                else:
                    out_tok[ntok] = OFF_EXT_RAD3 + 32768 + int(h_ll % np.uint64(81920))
                ntok += 1

            # FAMILY 2d: rad3_star (20-cell radius-3 extended star/knight/jump pattern!)
            for k in range(20):
                yy = y + dy_r3[k]
                xx = x + dx_r3[k]
                if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                    dig_r3[k] = 3
                else:
                    b = board[yy * N + xx]
                    dig_r3[k] = 0 if b == 0 else (1 if b == col else 2)
            best_r3 = np.int64(1 << 62)
            for f in range(8):
                c = np.int64(0)
                for k in range(20):
                    c = (c << 2) | dig_r3[perm_r3[f, k]]
                if c < best_r3:
                    best_r3 = c
            if ntok < max_tok:
                hr3 = _mix64(best_r3 ^ np.uint64(ph * 9999991))
                out_tok[ntok] = OFF_EXT_RAD3 + 114688 + int(hr3 % np.uint64(98304))
                ntok += 1

            # FAMILY 2e: edge_local_yose (edge-anchored 5x3 coastal strip for line_min <= 2!)
            if line_min <= 2 and ntok < max_tok:
                # Build canonical 5x3 coastal strip around (y, x):
                # inward axis: 0,1,2 lines from nearest edge; along axis: -2,-1,0,+1,+2 along edge
                dy_top = y
                dy_bot = 18 - y
                dx_lft = x
                dx_rgt = 18 - x
                miny = dy_top if dy_top <= dy_bot else dy_bot
                minx = dx_lft if dx_lft <= dx_rgt else dx_rgt
                sy = 1 if dy_top <= dy_bot else -1
                sx = 1 if dx_lft <= dx_rgt else -1
                # Two mirror orientations along edge (al = +1 or -1); take min for strict D4 invariance!
                best_ec = np.uint64(1 << 62)
                for axis_try in range(2):
                    if axis_try == 0 and miny > minx:
                        continue
                    if axis_try == 1 and minx > miny:
                        continue
                    for sgn in (-1, 1):
                        ec = np.uint64(line_min)
                        for il in range(3):
                            for al in range(-2, 3):
                                if axis_try == 0:
                                    yy = (0 if dy_top <= dy_bot else 18) + sy * il
                                    xx = x + sgn * sx * al
                                else:
                                    xx = (0 if dx_lft <= dx_rgt else 18) + sx * il
                                    yy = y + sgn * sy * al
                                if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                                    vv = 3
                                else:
                                    bb = board[yy * N + xx]
                                    vv = 0 if bb == 0 else (1 if bb == col else 2)
                                ec = (ec << np.uint64(2)) | np.uint64(vv)
                        if ec < best_ec:
                            best_ec = ec
                h_ec = _mix64(best_ec ^ np.uint64((1 if t >= 100 else 0) * 5555551))
                out_tok[ntok] = OFF_EXT_RAD3 + 212992 + int(h_ec % np.uint64(49152))
                ntok += 1

        # Count distinct ortho groups for cut/connect (fast check: only need flood fill if >=2 ortho neighbors!)
        is_contact = o_opp > 0
        is_diag_contact = (o_opp == 0) and (d_opp > 0)
        is_isolated = (own3_cnt == 0) and (opp3_cnt == 0)
        is_connect = False
        if o_own >= 2:
            # Quick check if adjacent own stones are in >=2 distinct groups
            r_first = -1
            for k in range(4):
                r = nb[p, k]
                if r >= 0 and board[r] == col:
                    if r_first < 0:
                        stamp += 1
                        _, _ = _group_libs(board, r, stack, mark, stamp, nb)
                        r_first = stamp
                    else:
                        if mark[r] != r_first:
                            is_connect = True
                            break
        is_cut = False
        if o_opp >= 2:
            opp_c = 3 - col
            r_first = -1
            for k in range(4):
                r = nb[p, k]
                if r >= 0 and board[r] == opp_c:
                    if r_first < 0:
                        stamp += 1
                        _, _ = _group_libs(board, r, stack, mark, stamp, nb)
                        r_first = stamp
                    else:
                        if mark[r] != r_first:
                            is_cut = True
                            break

        # Fast Go shape motif flags (computed symmetrically for BOTH own & opp for differential!)
        m_etri = (
            (dig8_2[1] == 1 and dig8_2[3] == 1 and dig8_2[0] == 0)
            or (dig8_2[1] == 1 and dig8_2[4] == 1 and dig8_2[2] == 0)
            or (dig8_2[6] == 1 and dig8_2[3] == 1 and dig8_2[5] == 0)
            or (dig8_2[6] == 1 and dig8_2[4] == 1 and dig8_2[7] == 0)
        )
        m_hane = (
            (dig8_2[1] == 2 and ((dig8_2[0] == 1 and dig8_2[3] == 0) or (dig8_2[2] == 1 and dig8_2[4] == 0)))
            or (dig8_2[6] == 2 and ((dig8_2[5] == 1 and dig8_2[3] == 0) or (dig8_2[7] == 1 and dig8_2[4] == 0)))
            or (dig8_2[3] == 2 and ((dig8_2[0] == 1 and dig8_2[1] == 0) or (dig8_2[5] == 1 and dig8_2[6] == 0)))
            or (dig8_2[4] == 2 and ((dig8_2[2] == 1 and dig8_2[1] == 0) or (dig8_2[7] == 1 and dig8_2[6] == 0)))
        )
        m_nobi = (o_own == 1 and d_own == 0)
        m_kosumi = (o_own == 0 and d_own >= 1)
        m_peep = (
            (dig8_2[1] == 0 and dig8_2[0] == 2 and dig8_2[2] == 2)
            or (dig8_2[6] == 0 and dig8_2[5] == 2 and dig8_2[7] == 2)
            or (dig8_2[3] == 0 and dig8_2[0] == 2 and dig8_2[5] == 2)
            or (dig8_2[4] == 0 and dig8_2[2] == 2 and dig8_2[7] == 2)
        )
        m_wedge = (dig8_2[1] == 2 and dig8_2[6] == 2) or (dig8_2[3] == 2 and dig8_2[4] == 2)
        m_xcut = (
            (dig8_2[1] == 2 and dig8_2[3] == 2 and dig8_2[0] == 1)
            or (dig8_2[1] == 2 and dig8_2[4] == 2 and dig8_2[2] == 1)
            or (dig8_2[6] == 2 and dig8_2[3] == 2 and dig8_2[5] == 1)
            or (dig8_2[6] == 2 and dig8_2[4] == 2 and dig8_2[7] == 1)
        )
        m_keima = False
        m_tobi = False
        if own3_cnt == 0:
            if (y >= 2 and x >= 1 and board[(y - 2) * N + (x - 1)] == col) or \
               (y >= 2 and x <= 17 and board[(y - 2) * N + (x + 1)] == col) or \
               (y <= 16 and x >= 1 and board[(y + 2) * N + (x - 1)] == col) or \
               (y <= 16 and x <= 17 and board[(y + 2) * N + (x + 1)] == col) or \
               (y >= 1 and x >= 2 and board[(y - 1) * N + (x - 2)] == col) or \
               (y >= 1 and x <= 16 and board[(y - 1) * N + (x + 2)] == col) or \
               (y <= 17 and x >= 2 and board[(y + 1) * N + (x - 2)] == col) or \
               (y <= 17 and x <= 16 and board[(y + 1) * N + (x + 2)] == col):
                m_keima = True
            if (y >= 2 and board[(y - 2) * N + x] == col and dig8_2[1] == 0) or \
               (y <= 16 and board[(y + 2) * N + x] == col and dig8_2[6] == 0) or \
               (x >= 2 and board[y * N + (x - 2)] == col and dig8_2[3] == 0) or \
               (x <= 16 and board[y * N + (x + 2)] == col and dig8_2[4] == 0):
                m_tobi = True

        # Play move on board
        cap, stamp, ko_new = _play(board, p, col, stack, mark, stamp, nb)

        # Post-move group libs & atari given
        my_libs = 0
        gave_at = 0
        if board[p] == col:
            stamp += 1
            _, my_libs = _group_libs(board, p, stack, mark, stamp, nb)
            opp_c = 3 - col
            seen0 = -1
            seen1 = -1
            seen2 = -1
            for k in range(4):
                r = nb[p, k]
                if r >= 0 and board[r] == opp_c:
                    stamp += 1
                    ns2, l2 = _group_libs(board, r, stack, mark, stamp, nb)
                    if l2 == 1:
                        mn = stack[0]
                        for ii in range(1, ns2):
                            if stack[ii] < mn:
                                mn = stack[ii]
                        if mn != seen0 and mn != seen1 and mn != seen2:
                            if seen0 < 0:
                                seen0 = mn
                            elif seen1 < 0:
                                seen1 = mn
                            else:
                                seen2 = mn
                            gave_at += 1

        # Accumulate paired OWN/OPP stats (for within-game opponent-differential!)
        side_acc[s_idx, 0] += 1.0
        if dist_cheb >= 0:
            side_acc[s_idx, 1] += dist_cheb
            side_acc[s_idx, 2] += dist_cheb * dist_cheb
            side_acc[s_idx, 3] += 1.0
            if dist_manh > 5:
                side_acc[s_idx, 4] += 1.0
            if dist_manh > 8:
                side_acc[s_idx, 5] += 1.0
            if dist_manh >= 12:
                side_acc[s_idx, 6] += 1.0
            if dist_cheb <= 2:
                side_acc[s_idx, 7] += 1.0
            if dist_cheb <= 4:
                side_run[s_idx] += 1
            else:
                if side_run[s_idx] > 0:
                    side_acc[s_idx, 43] += side_run[s_idx]
                    side_run_cnt[s_idx] += 1
                    if side_run[s_idx] > side_run_max[s_idx]:
                        side_run_max[s_idx] = side_run[s_idx]
                    side_run[s_idx] = 0
        if is_contact:
            side_acc[s_idx, 8] += 1.0
        if is_diag_contact:
            side_acc[s_idx, 9] += 1.0
        if is_cut:
            side_acc[s_idx, 10] += 1.0
        if is_connect:
            side_acc[s_idx, 11] += 1.0
        if is_isolated:
            side_acc[s_idx, 12] += 1.0
        side_acc[s_idx, 13] += line_min
        lb_m = line_min if line_min < 4 else 4
        side_acc[s_idx, 14 + lb_m] += 1.0
        side_acc[s_idx, 19 + reg] += 1.0
        lc = my_libs if my_libs < 12 else 12
        side_acc[s_idx, 22] += lc
        side_acc[s_idx, 23] += lc * lc
        if my_libs <= 1:
            side_acc[s_idx, 24] += 1.0
            side_acc[s_idx, 32] += 1.0
        elif my_libs == 2:
            side_acc[s_idx, 25] += 1.0
        elif my_libs == 3:
            side_acc[s_idx, 26] += 1.0
        else:
            side_acc[s_idx, 27] += 1.0
        if cap > 0:
            side_acc[s_idx, 28] += 1.0
            if cap >= 2:
                side_acc[s_idx, 29] += 1.0
        if gave_at > 0:
            side_acc[s_idx, 30] += 1.0
            if gave_at >= 2:
                side_acc[s_idx, 31] += 1.0
        if m_etri:
            side_acc[s_idx, 33] += 1.0
        if m_hane:
            side_acc[s_idx, 34] += 1.0
        if m_nobi:
            side_acc[s_idx, 35] += 1.0
        if m_kosumi:
            side_acc[s_idx, 36] += 1.0
        if m_keima:
            side_acc[s_idx, 37] += 1.0
        if m_tobi:
            side_acc[s_idx, 38] += 1.0
        if m_peep:
            side_acc[s_idx, 39] += 1.0
        if m_wedge:
            side_acc[s_idx, 40] += 1.0
        if m_xcut:
            side_acc[s_idx, 41] += 1.0
        if y != 9 and x != 9:
            qc = (0 if y < 9 else 2) + (0 if x < 9 else 1)
            if side_prev_q[s_idx] >= 0 and qc != side_prev_q[s_idx]:
                side_acc[s_idx, 42] += 1.0
            side_prev_q[s_idx] = qc
        if t < 30:
            side_open_n[s_idx] += 1.0
            if line_min == 2:
                side_open_l3[s_idx] += 1.0
            elif line_min == 3:
                side_open_l4[s_idx] += 1.0

        # Track opponent move properties & sente detection
        if not mine:
            opp_moves += 1
            if own_last_played:
                sente_den[own_last_ph * 3 + own_last_reg] += 1.0
                if dist_cheb >= 0 and dist_cheb <= 2:
                    sente_num[own_last_ph * 3 + own_last_reg] += 1.0
                    opp_answered_own_local = True
                else:
                    opp_answered_own_local = False
                own_last_played = False

            # Classify opponent's move type for target's conditional tenuki profile
            if gave_at > 0:
                opp_last_type = 3
            elif is_contact:
                opp_last_type = 0
            elif dist_cheb >= 0 and dist_cheb <= 4:
                opp_last_type = 1
            else:
                opp_last_type = 2
            opp_last_reg = reg

            # Compute opponent edge-oriented displacement relative to target's last move (for dialogue 2-gram!)
            if prev_own >= 0:
                di_o, da_o = _edge_frame_disp(y, x, prev_own // N, prev_own % N)
                v_opp_last = _encode_disp_vec(di_o, da_o)
            else:
                v_opp_last = -1

            opp_hist_canon[3] = opp_hist_canon[2]
            opp_hist_canon[2] = opp_hist_canon[1]
            opp_hist_canon[1] = opp_hist_canon[0]
            opp_hist_canon[0] = canon_p
            prev_opp = p
            prev_sec_all = sec
            p_hist[3] = p_hist[2]
            p_hist[2] = p_hist[1]
            p_hist[1] = p_hist[0]
            p_hist[0] = p
            m_hist[3] = m_hist[2]
            m_hist[2] = m_hist[1]
            m_hist[1] = m_hist[0]
            m_hist[0] = 0
            prev_ko = ko_new
            continue

        # ========= TARGET PLAYER'S MOVE =========
        own_moves += 1
        own_idx = own_moves - 1

        # --- FAMILY 1b: Transposition-invariant opening sets & skip-grams ---
        if own_idx < 12:
            own_open_pts[own_idx] = p
            own_open_canon[own_idx] = canon_p
            # Unordered 2-stone & 3-stone subsets for first 6 own moves!
            if own_idx < 6:
                for j in range(own_idx):
                    if ntok < max_tok:
                        s2 = _canon_subset2(own_open_pts[j], p, d4_pt)
                        h2 = _mix64(np.uint64(s2) ^ np.uint64(pcol * 1234567 + 11111))
                        out_tok[ntok] = OFF_FUSEKI + 98304 + int(h2 % np.uint64(16384))
                        ntok += 1
                    for k in range(j):
                        if ntok < max_tok:
                            s3 = _canon_subset3(own_open_pts[k], own_open_pts[j], p, d4_pt)
                            h3 = _mix64(np.uint64(s3) ^ np.uint64(pcol * 7654321 + 22222))
                            out_tok[ntok] = OFF_FUSEKI + 114688 + int(h3 % np.uint64(16384))
                            ntok += 1
            # Ordered skip-bigrams (own_i, own_j) for j < 8 (both color-agnostic & color-specific!)
            if own_idx < 8:
                for j in range(own_idx):
                    if ntok + 2 < max_tok:
                        pc_j = own_open_canon[j]
                        # Color-agnostic skip-bigram
                        h_sk = _mix64(np.uint64(pc_j * 362 + canon_p + 1000000))
                        out_tok[ntok] = OFF_OPEN_SKIP + int(h_sk % np.uint64(49152))
                        ntok += 1
                        # Color-conditioned skip-bigram
                        h_skc = _mix64(np.uint64(pc_j * 362 + canon_p + pcol * 500000 + 2000000))
                        out_tok[ntok] = OFF_OPEN_SKIP + 49152 + int(h_skc % np.uint64(32768))
                        ntok += 1
            # Own 3-move & 4-move sequence n-grams (own_idx < 12, color-agnostic!)
            if own_idx >= 2 and ntok < max_tok:
                h_o3 = _mix64(np.uint64((own_open_canon[own_idx - 2] * 362 + own_open_canon[own_idx - 1]) * 362 + canon_p))
                out_tok[ntok] = OFF_OPEN_SKIP + 81920 + int(h_o3 % np.uint64(32768))
                ntok += 1
            if own_idx >= 3 and ntok < max_tok:
                h_o4 = _mix64(
                    np.uint64(((own_open_canon[own_idx - 3] * 362 + own_open_canon[own_idx - 2]) * 362 + own_open_canon[own_idx - 1]) * 362 + canon_p)
                )
                out_tok[ntok] = OFF_OPEN_SKIP + 114688 + int(h_o4 % np.uint64(24576))
                ntok += 1

        # Color-agnostic opening responses (opp[t-1]->own[t] and delayed opp[t-3]->own[t]) for t < 26
        if t < 26 and ntok + 2 < max_tok:
            if opp_hist_canon[0] >= 0:
                hr1 = _mix64(np.uint64(opp_hist_canon[0] * 362 + canon_p + 3000000))
                out_tok[ntok] = OFF_OPEN_SKIP + 139264 + int(hr1 % np.uint64(12288))
                ntok += 1
            if opp_hist_canon[1] >= 0:
                hr2 = _mix64(np.uint64(opp_hist_canon[1] * 362 + canon_p + 4000000))
                out_tok[ntok] = OFF_OPEN_SKIP + 151552 + int(hr2 % np.uint64(12288))
                ntok += 1

        # --- FAMILY 2a: Edge-Oriented Relative Move-Displacement Micro-Grammar ---
        v_cur_opp = 225
        if prev_opp >= 0:
            di, da = _edge_frame_disp(y, x, prev_opp // N, prev_opp % N)
            v_cur_opp = _encode_disp_vec(di, da)
        v_cur_own = 225
        if prev_own >= 0:
            di2, da2 = _edge_frame_disp(y, x, prev_own // N, prev_own % N)
            v_cur_own = _encode_disp_vec(di2, da2)

        line_b = line_min if line_min < 5 else 5
        if ntok + 4 < max_tok:
            # 1) Joint (ph, line_b, v_opp, v_own)
            h_dj = _mix64(np.uint64(((ph * 6 + line_b) * 226 + v_cur_opp) * 226 + v_cur_own))
            out_tok[ntok] = OFF_REL_DISP + int(h_dj % np.uint64(32768))
            ntok += 1
            # 2) Own displacement 2-gram (v_own_prev1 -> v_cur_opp) x phase
            if v_own_prev1 >= 0:
                h_d2 = _mix64(np.uint64((ph * 226 + v_own_prev1) * 226 + v_cur_opp + 10000000))
                out_tok[ntok] = OFF_REL_DISP + 32768 + int(h_d2 % np.uint64(32768))
                ntok += 1
            # 3) Own displacement 3-gram (v_own_prev2 -> v_own_prev1 -> v_cur_opp)
            if v_own_prev2 >= 0:
                h_d3 = _mix64(np.uint64((v_own_prev2 * 226 + v_own_prev1) * 226 + v_cur_opp + 20000000))
                out_tok[ntok] = OFF_REL_DISP + 65536 + int(h_d3 % np.uint64(32768))
                ntok += 1
            # 4) Dialogue 2-gram: opp_v_last -> v_cur_opp x phase
            if v_opp_last >= 0:
                h_dg = _mix64(np.uint64((ph * 226 + v_opp_last) * 226 + v_cur_opp + 30000000))
                out_tok[ntok] = OFF_REL_DISP + 98304 + int(h_dg % np.uint64(32768))
                ntok += 1

        v_own_prev2 = v_own_prev1
        v_own_prev1 = v_cur_opp

        # --- FAMILY 2b: Pure Geometric 3-Point & 4-Point Local Move Trajectories ---
        if p_hist[0] >= 0 and p_hist[1] >= 0 and ntok + 2 < max_tok:
            p1 = p_hist[0]
            p2 = p_hist[1]
            y1, x1 = p1 // N, p1 % N
            y2, x2 = p2 // N, p2 % N
            dy1, dx1 = y1 - y, x1 - x
            dy2, dx2 = y2 - y, x2 - x
            if -5 <= dy1 <= 5 and -5 <= dx1 <= 5 and -6 <= dy2 <= 6 and -6 <= dx2 <= 6:
                mb3 = int(m_hist[0]) + 2 * int(m_hist[1]) + 4 * line_b
                c3 = _canon_local_traj(dy1, dx1, dy2, dx2, 0, 0, False, mb3)
                ht3 = _mix64(c3 ^ np.uint64(ph * 1313131))
                out_tok[ntok] = OFF_LOCAL_TRAJ + int(ht3 % np.uint64(98304))
                ntok += 1
                # 4-point trajectory if p_hist[2] is also local!
                if p_hist[2] >= 0:
                    p3 = p_hist[2]
                    dy3 = (p3 // N) - y
                    dx3 = (p3 % N) - x
                    if -7 <= dy3 <= 7 and -7 <= dx3 <= 7:
                        mb4 = int(m_hist[0]) + 2 * int(m_hist[1]) + 4 * int(m_hist[2]) + 8 * (line_b if line_b < 4 else 3)
                        c4 = _canon_local_traj(dy1, dx1, dy2, dx2, dy3, dx3, True, mb4)
                        ht4 = _mix64(c4 ^ np.uint64(ph * 2727271))
                        out_tok[ntok] = OFF_LOCAL_TRAJ + 98304 + int(ht4 % np.uint64(98304))
                        ntok += 1

        # --- FAMILY 3: 9-Sector Canonical Markov & Revisit Latency ---
        sec_own_cnt[sec] += 1.0
        rel_opp_sec = sector_rel[prev_sec_all, sec] if prev_sec_all >= 0 else 0
        rel_own_sec = sector_rel[prev_sec_own, sec] if prev_sec_own >= 0 else 0
        if prev_sec_all >= 0:
            sec_trans[ph, rel_opp_sec] += 1.0
            sec_trans_n[ph] += 1.0

        # Sector revisit latency
        lat_bin = 0  # 0=first_visit
        if last_own_ply_sec[sec] >= 0:
            gap = t - last_own_ply_sec[sec]
            if gap <= 2:
                lat_bin = 1
            elif gap <= 6:
                lat_bin = 2
            elif gap <= 16:
                lat_bin = 3
            elif gap <= 40:
                lat_bin = 4
            else:
                lat_bin = 5
            ret_bins[lat_bin] += 1.0
            if gap > 2:
                ret_sum += gap
                ret_sq += gap * gap
                ret_n += 1.0
        else:
            ret_bins[0] += 1.0
        last_own_ply_sec[sec] = t

        if ntok + 3 < max_tok:
            # 1) Joint (ph4, opp_last_type, rel_opp_sec, rel_own_sec, lat_bin)
            ot = opp_last_type if opp_last_type >= 0 else 0
            h_m1 = _mix64(np.uint64((((ph4 * 4 + ot) * 15 + rel_opp_sec) * 15 + rel_own_sec) * 6 + lat_bin))
            out_tok[ntok] = OFF_SECTOR_MKV + int(h_m1 % np.uint64(24576))
            ntok += 1
            # 2) Sector-relation 2-gram (mk_r1 -> rel_opp_sec) x ph4
            if mk_r1 >= 0:
                h_m2 = _mix64(np.uint64((ph4 * 15 + mk_r1) * 15 + rel_opp_sec + 500000))
                out_tok[ntok] = OFF_SECTOR_MKV + 24576 + int(h_m2 % np.uint64(16384))
                ntok += 1
            # 3) Sector-relation 3-gram (mk_r2 -> mk_r1 -> rel_opp_sec) x ph
            if mk_r2 >= 0:
                h_m3 = _mix64(np.uint64(((ph * 15 + mk_r2) * 15 + mk_r1) * 15 + rel_opp_sec + 900000))
                out_tok[ntok] = OFF_SECTOR_MKV + 40960 + int(h_m3 % np.uint64(24576))
                ntok += 1
        mk_r2 = mk_r1
        mk_r1 = rel_opp_sec

        # Conditional tenuki & double-sente tracking
        is_tenuki = (dist_manh > 5) if dist_manh >= 0 else False
        if opp_last_type >= 0:
            idx_ct = ph * 4 + opp_last_type
            cond_ten_den[idx_ct] += 1.0
            if is_tenuki:
                cond_ten_num[idx_ct] += 1.0
        if opp_last_reg >= 0:
            idx_rt = ph * 3 + opp_last_reg
            reg_ten_den[idx_rt] += 1.0
            if is_tenuki:
                reg_ten_num[idx_rt] += 1.0
        if opp_answered_own_local:
            dbl_sente_den[ph] += 1.0
            if sec != own_last_sec and is_tenuki:
                dbl_sente_num[ph] += 1.0
            opp_answered_own_local = False

        # 8-phase temporal heartbeat accumulation
        win_cnt[w8] += 1.0
        win_acc[w8, 0] += line_min
        if is_tenuki:
            win_acc[w8, 1] += 1.0
        if is_contact:
            win_acc[w8, 2] += 1.0
        win_acc[w8, 3] += lc
        cy_d = y - 9.0
        cx_d = x - 9.0
        win_acc[w8, 4] += np.sqrt(cy_d * cy_d + cx_d * cx_d)

        # Endgame (yose) & last-30 own moves profiling
        if t >= yose_start:
            yose_n += 1.0
            if line_min == 0:
                yose_acc[0] += 1.0
            elif line_min == 1:
                yose_acc[1] += 1.0
            elif line_min == 2:
                yose_acc[2] += 1.0
            else:
                yose_acc[3] += 1.0
            if line_min <= 1 and m_hane:
                yose_acc[4] += 1.0
            if line_min <= 1 and is_connect:
                yose_acc[5] += 1.0
            if line_min <= 1 and m_nobi:
                yose_acc[6] += 1.0
            if is_tenuki:
                yose_acc[7] += 1.0
            if sec != prev_sec_own and prev_sec_own >= 0:
                yose_acc[8] += 1.0
            if cap > 0:
                yose_acc[9] += 1.0
            if gave_at > 0:
                yose_acc[10] += 1.0
            if ko_new >= 0 or (prev_ko >= 0 and is_tenuki):
                yose_acc[11] += 1.0
            # Dame-like move (late, o_own>0 and o_opp>0 and cap==0 and gave_at==0 and my_libs>=1)
            if o_own > 0 and o_opp > 0 and cap == 0 and gave_at == 0:
                yose_acc[13] += 1.0
            if is_cut:
                yose_acc[14] += 1.0
            if dist_cheb >= 0 and dist_cheb <= 2:
                yose_acc[15] += 1.0

        if t >= late30_start:
            late30_n += 1.0
            late30_acc[0] += line_min
            if line_min == 0:
                late30_acc[1] += 1.0
            if line_min == 1:
                late30_acc[2] += 1.0
            if is_tenuki:
                late30_acc[3] += 1.0
            if is_contact:
                late30_acc[4] += 1.0
            if cap > 0:
                late30_acc[5] += 1.0
            late30_acc[6] += lc
            if dist_cheb >= 0:
                late30_acc[7] += dist_cheb

        own_last_played = True
        own_last_ph = ph
        own_last_reg = reg
        own_last_sec = sec
        prev_own = p
        prev_sec_own = sec
        prev_sec_all = sec
        p_hist[3] = p_hist[2]
        p_hist[2] = p_hist[1]
        p_hist[1] = p_hist[0]
        p_hist[0] = p
        m_hist[3] = m_hist[2]
        m_hist[2] = m_hist[1]
        m_hist[1] = m_hist[0]
        m_hist[0] = 1
        prev_ko = ko_new

    # Close trailing local runs for both sides
    for si in range(2):
        if side_run[si] > 0:
            side_acc[si, 43] += side_run[si]
            side_run_cnt[si] += 1
            if side_run[si] > side_run_max[si]:
                side_run_max[si] = side_run[si]

    # Emit own corner-pair tokens at end of opening (strictly D4-invariant!)
    if ntok + 6 < max_tok:
        for i in range(4):
            if c_first_owner[i] == 1:
                for j in range(i + 1, 4):
                    if c_first_owner[j] == 1:
                        # Adjacent vs diagonal pair + exact CW/CCW facing relation!
                        is_diag = 1 if ((j - i) == 2) else 0
                        # Canonicalize pair under reflection & swap
                        a1 = c_first_type[i]
                        b1 = c_first_type[j]
                        a2 = _flip_corner_state_orient(a1)
                        b2 = _flip_corner_state_orient(b1)
                        p1 = (a1 * 20 + b1) if a1 <= b1 else (b1 * 20 + a1)
                        p2 = (a2 * 20 + b2) if a2 <= b2 else (b2 * 20 + a2)
                        pc = p1 if p1 <= p2 else p2
                        h_cp = _mix64(np.uint64(pc * 4 + is_diag * 2 + pcol + 55555))
                        out_tok[ntok] = OFF_FUSEKI + 98304 + int(h_cp % np.uint64(16384))
                        ntok += 1

    # ========= FINALIZE 256-DIM DENSE VECTOR `D_v2` =========
    # Block A [0..43]: Within-game Opponent-Differential (`own_rate - opp_rate`)!
    n0 = side_acc[0, 0] if side_acc[0, 0] > 0.0 else 1.0
    n1 = side_acc[1, 0] if side_acc[1, 0] > 0.0 else 1.0
    dn0 = side_acc[0, 3] if side_acc[0, 3] > 0.0 else 1.0
    dn1 = side_acc[1, 3] if side_acc[1, 3] > 0.0 else 1.0

    # Dist mean & std differential
    dm0 = side_acc[0, 1] / dn0
    dm1 = side_acc[1, 1] / dn1
    dv0 = side_acc[0, 2] / dn0 - dm0 * dm0
    dv1 = side_acc[1, 2] / dn1 - dm1 * dm1
    out_dense[0] = dm0 - dm1
    out_dense[1] = np.sqrt(dv0 if dv0 > 0.0 else 0.0) - np.sqrt(dv1 if dv1 > 0.0 else 0.0)
    out_dense[2] = (dm0 - dm1) / (dm0 + dm1 + 1e-5)
    # Tenuki5/8/12, local2 differential
    for k in range(4):
        out_dense[3 + k] = side_acc[0, 4 + k] / dn0 - side_acc[1, 4 + k] / dn1
    # Contact, diag_contact, cut, connect, isolated, line_mean, l1..l5p, corner/side/center
    for k in range(14):
        out_dense[7 + k] = side_acc[0, 8 + k] / n0 - side_acc[1, 8 + k] / n1
    # Lib mean, lib std, lib1..4p differential
    lm0 = side_acc[0, 22] / n0
    lm1 = side_acc[1, 22] / n1
    lv0 = side_acc[0, 23] / n0 - lm0 * lm0
    lv1 = side_acc[1, 23] / n1 - lm1 * lm1
    out_dense[21] = lm0 - lm1
    out_dense[22] = np.sqrt(lv0 if lv0 > 0.0 else 0.0) - np.sqrt(lv1 if lv1 > 0.0 else 0.0)
    for k in range(4):
        out_dense[23 + k] = side_acc[0, 24 + k] / n0 - side_acc[1, 24 + k] / n1
    # Cap, multicap, atari, dbl_atari, self_atari, 9 shape motifs, quad_sw (15 metrics -> [27..41])
    for k in range(15):
        out_dense[27 + k] = side_acc[0, 28 + k] / n0 - side_acc[1, 28 + k] / n1
    # Local run mean & max differential [42..43]
    rm0 = side_acc[0, 43] / (side_run_cnt[0] if side_run_cnt[0] > 0 else 1)
    rm1 = side_acc[1, 43] / (side_run_cnt[1] if side_run_cnt[1] > 0 else 1)
    out_dense[42] = rm0 - rm1
    out_dense[43] = float(side_run_max[0] - side_run_max[1]) / 20.0

    # Block B [44..95]: Conditional Tenuki, Sente/Gote, & Revisit Latency (52 dims)
    for i in range(12):
        out_dense[44 + i] = cond_ten_num[i] / (cond_ten_den[i] + 1.0)
    for i in range(9):
        out_dense[56 + i] = reg_ten_num[i] / (reg_ten_den[i] + 1.0)
    for i in range(9):
        out_dense[65 + i] = sente_num[i] / (sente_den[i] + 1.0)
    for i in range(3):
        out_dense[74 + i] = dbl_sente_num[i] / (dbl_sente_den[i] + 1.0)
    rtot = 0.0
    for i in range(6):
        rtot += ret_bins[i]
    if rtot > 0.0:
        for i in range(6):
            out_dense[77 + i] = ret_bins[i] / rtot
    if ret_n > 0.0:
        rm = ret_sum / ret_n
        rv = ret_sq / ret_n - rm * rm
        out_dense[83] = rm / 50.0
        out_dense[84] = np.sqrt(rv if rv > 0.0 else 0.0) / 50.0
    # Contrast ratios & overall sente/tenuki summaries [85..95]
    out_dense[85] = (cond_ten_num[0] + cond_ten_num[4] + cond_ten_num[8]) / (cond_ten_den[0] + cond_ten_den[4] + cond_ten_den[8] + 1.0)
    out_dense[86] = (cond_ten_num[1] + cond_ten_num[5] + cond_ten_num[9]) / (cond_ten_den[1] + cond_ten_den[5] + cond_ten_den[9] + 1.0)
    out_dense[87] = (cond_ten_num[2] + cond_ten_num[6] + cond_ten_num[10]) / (cond_ten_den[2] + cond_ten_den[6] + cond_ten_den[10] + 1.0)
    out_dense[88] = (cond_ten_num[3] + cond_ten_num[7] + cond_ten_num[11]) / (cond_ten_den[3] + cond_ten_den[7] + cond_ten_den[11] + 1.0)
    out_dense[89] = out_dense[86] - out_dense[85]  # tenuki selectivity (non-contact vs contact)
    s_tot_num = 0.0
    s_tot_den = 0.0
    for i in range(9):
        s_tot_num += sente_num[i]
        s_tot_den += sente_den[i]
    out_dense[90] = s_tot_num / (s_tot_den + 1.0)
    out_dense[91] = (dbl_sente_num[0] + dbl_sente_num[1] + dbl_sente_num[2]) / (dbl_sente_den[0] + dbl_sente_den[1] + dbl_sente_den[2] + 1.0)
    out_dense[92] = side_acc[0, 4] / dn0  # own Manhattan tenuki > 5
    out_dense[93] = side_acc[0, 5] / dn0  # own Manhattan tenuki > 8
    out_dense[94] = side_acc[0, 6] / dn0  # own Manhattan tenuki >= 12
    out_dense[95] = side_acc[0, 4] / dn0 - side_acc[1, 4] / dn1

    # Block C [96..143]: 9-Sector Canonical Transition Distribution (45 dims + 3 entropy/summary)
    for ph in range(3):
        den = sec_trans_n[ph] if sec_trans_n[ph] > 0.0 else 1.0
        for r in range(15):
            out_dense[96 + ph * 15 + r] = sec_trans[ph, r] / den
    # Sector entropy, max-sector concentration, corner-vs-side balance
    stot = 0.0
    smax = 0.0
    for s in range(9):
        stot += sec_own_cnt[s]
        if sec_own_cnt[s] > smax:
            smax = sec_own_cnt[s]
    if stot > 0.0:
        sent = 0.0
        for s in range(9):
            pr = sec_own_cnt[s] / stot
            if pr > 1e-9:
                sent -= pr * np.log(pr)
        out_dense[141] = sent
        out_dense[142] = smax / stot
        out_dense[143] = (sec_own_cnt[0] + sec_own_cnt[1] + sec_own_cnt[2] + sec_own_cnt[3]) / stot

    # Block D [144..183]: 8-Phase Temporal Heartbeat (8 x 5 = 40 dims)
    for w in range(8):
        wc = win_cnt[w] if win_cnt[w] > 0.0 else 1.0
        out_dense[144 + w * 5 + 0] = win_acc[w, 0] / wc / 9.0
        out_dense[144 + w * 5 + 1] = win_acc[w, 1] / wc
        out_dense[144 + w * 5 + 2] = win_acc[w, 2] / wc
        out_dense[144 + w * 5 + 3] = win_acc[w, 3] / wc / 10.0
        out_dense[144 + w * 5 + 4] = win_acc[w, 4] / wc / 13.0

    # Block E [184..219]: Endgame (Yose) & Game Termination Profile (36 dims)
    yn = yose_n if yose_n > 0.0 else 1.0
    for i in range(16):
        out_dense[184 + i] = yose_acc[i] / yn
    l3n = late30_n if late30_n > 0.0 else 1.0
    out_dense[200] = late30_acc[0] / l3n / 9.0
    for i in range(1, 6):
        out_dense[200 + i] = late30_acc[i] / l3n
    out_dense[206] = late30_acc[6] / l3n / 10.0
    out_dense[207] = late30_acc[7] / l3n / 18.0
    # Game length bins (8 bins: <100, 100-149, 150-189, 190-229, 230-269, 270-309, 310+, exact log-len)
    if L < 100:
        out_dense[208] = 1.0
    elif L < 150:
        out_dense[209] = 1.0
    elif L < 190:
        out_dense[210] = 1.0
    elif L < 230:
        out_dense[211] = 1.0
    elif L < 270:
        out_dense[212] = 1.0
    elif L < 310:
        out_dense[213] = 1.0
    else:
        out_dense[214] = 1.0
    out_dense[215] = np.log(float(L) + 1.0) / 6.0
    # Final board stone balance (own - opp) / 361 & occupancy
    own_st = 0
    opp_st = 0
    for pt in range(NN):
        if board[pt] == own_col:
            own_st += 1
        elif board[pt] == opp_col:
            opp_st += 1
    out_dense[216] = float(own_st - opp_st) / 100.0
    out_dense[217] = float(own_st + opp_st) / 361.0
    # Slope of line & tenuki from opening to endgame
    out_dense[218] = out_dense[144 + 5 * 5 + 0] - out_dense[144 + 0 * 5 + 0]
    out_dense[219] = out_dense[144 + 5 * 5 + 1] - out_dense[144 + 0 * 5 + 1]

    # Block F [220..255]: Whole-Board Opening Architecture & Approach/Enclosure Profile (36 dims)
    n_c_own = 0
    n_c_44 = 0
    n_c_34 = 0
    n_c_33 = 0
    n_c_35 = 0
    n_c_45 = 0
    n_c_app = 0
    n_c_enc = 0
    n_c_inv33 = 0
    n_facing_34 = 0
    n_parallel_34 = 0
    for q in range(4):
        if c_first_owner[q] == 1:
            n_c_own += 1
            ft = c_first_type[q]
            if ft == 4:
                n_c_44 += 1
            elif ft == 2 or ft == 3:
                n_c_34 += 1
            elif ft == 1:
                n_c_33 += 1
            elif ft == 5 or ft == 6:
                n_c_35 += 1
            elif ft == 7 or ft == 8:
                n_c_45 += 1
            if c_enclosed[q] == 1:
                n_c_enc += 1
        elif c_first_owner[q] == 0:
            if c_approached[q] == 1:
                n_c_app += 1
            if c_invaded33[q] == 1:
                n_c_inv33 += 1
    # Check adjacent own 3-4 corners for facing vs parallel orientation!
    for q in range(4):
        qn = (q + 1) & 3
        if c_first_owner[q] == 1 and c_first_owner[qn] == 1:
            t1 = c_first_type[q]
            t2 = c_first_type[qn]
            if (t1 == 2 or t1 == 3) and (t2 == 2 or t2 == 3):
                if t1 != t2:
                    n_facing_34 += 1
                else:
                    n_parallel_34 += 1

    out_dense[220] = float(n_c_own) / 4.0
    out_dense[221] = float(n_c_44) / 4.0
    out_dense[222] = float(n_c_34) / 4.0
    out_dense[223] = float(n_c_33) / 4.0
    out_dense[224] = float(n_c_35) / 4.0
    out_dense[225] = float(n_c_45) / 4.0
    out_dense[226] = 1.0 if n_c_44 >= 2 else 0.0  # Nirensei
    out_dense[227] = 1.0 if (n_c_44 >= 1 and n_c_34 >= 1) else 0.0  # Hoshi + Komoku
    out_dense[228] = 1.0 if n_c_34 >= 2 else 0.0  # Double Komoku
    out_dense[229] = float(n_facing_34)
    out_dense[230] = float(n_parallel_34)
    out_dense[231] = float(n_c_app) / 4.0
    out_dense[232] = float(n_c_enc) / 4.0
    out_dense[233] = float(n_c_inv33) / 4.0
    out_dense[234] = (first_33_inv_ply if first_33_inv_ply >= 0 else 60) / 60.0
    out_dense[235] = (first_approach_ply if first_approach_ply >= 0 else 40) / 40.0
    out_dense[236] = (first_shimari_ply if first_shimari_ply >= 0 else 40) / 40.0
    out_dense[237] = float(own_shimari_low)
    out_dense[238] = float(own_shimari_high)
    out_dense[239] = float(own_shimari_ogeima)
    out_dense[240] = float(own_pincer_on_app)
    out_dense[241] = float(own_tenuki_on_app)
    # Opening line differential (own vs opp in first 30 plies!)
    on0 = side_open_n[0] if side_open_n[0] > 0.0 else 1.0
    on1 = side_open_n[1] if side_open_n[1] > 0.0 else 1.0
    out_dense[242] = side_open_l3[0] / on0 - side_open_l3[1] / on1
    out_dense[243] = side_open_l4[0] / on0 - side_open_l4[1] / on1
    out_dense[244] = side_open_l3[0] / on0
    out_dense[245] = side_open_l4[0] / on0
    # Cross-phase differentials (mid vs open, yose vs mid)
    out_dense[246] = out_dense[144 + 3 * 5 + 0] - out_dense[144 + 1 * 5 + 0]
    out_dense[247] = out_dense[144 + 3 * 5 + 1] - out_dense[144 + 1 * 5 + 1]
    out_dense[248] = out_dense[144 + 3 * 5 + 2] - out_dense[144 + 1 * 5 + 2]
    out_dense[249] = out_dense[144 + 3 * 5 + 3] - out_dense[144 + 1 * 5 + 3]
    out_dense[250] = out_dense[144 + 5 * 5 + 2] - out_dense[144 + 3 * 5 + 2]
    out_dense[251] = out_dense[144 + 5 * 5 + 3] - out_dense[144 + 3 * 5 + 3]
    # Own move count & handicap indicator (observable game metadata)
    out_dense[252] = float(own_moves) / 150.0
    out_dense[253] = float(len(setup)) / 9.0
    out_dense[254] = float(own_moves - opp_moves)
    out_dense[255] = float(side_run_max[0]) / 30.0

    return ntok


def extract_single_game_v2(mv, hd, scol):
    """Convenience wrapper for single-game extraction & unit tests."""
    setup = SETUP_MAP.get(int(hd), EMPTY_SETUP)
    out_tok = np.empty(max(16384, len(mv) * 24), np.int32)
    out_dense = np.empty(N_DENSE_V2, np.float32)
    n = extract_game_dna_v2(
        np.asarray(mv, np.uint16),
        setup,
        int(scol),
        out_tok,
        out_dense,
        NB,
        D4_PT,
        CORNER_D4_PERM,
        CORNER_D4_PARITY,
        DY8,
        DX8,
        DY_R3,
        DX_R3,
        PERM8,
        PERM_R3,
        REL24_LUT,
        INV_PERM24,
        SECTOR_REL,
    )
    return out_tok[:n].copy(), out_dense.copy()
