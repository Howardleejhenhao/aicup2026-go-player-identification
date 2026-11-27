"""Fast Numba Go board-state stylometry engine (genuinely orthogonal to D, A_large, and HumanSL).

Extracts:
  1. 10 sparse token groups (all strictly D4-symmetry-invariant):
     - p3_lib      : Liberty-enriched D4-canonical 3x3 (8 states/cell: empty, own 1/2/3+ lib, opp 1/2/3+ lib, offboard)
     - p3_last     : Jointly D4-canonicalized 3x3 + opponent-last-move relative offset in 5x5 (or tenuki flag)
     - p3_ph       : Phase-stratified (open/mid/end) exact D4-canonical 3x3
     - d12_canon   : TRUE D4-canonicalized Diamond-12 (global + phase-stratified; D's d12 was un-canonicalized!)
     - p5_canon    : TRUE D4-canonicalized 5x5 patch (48-bit exact min over 8 symmetries)
     - corner_seq  : Per-corner independent 9x9 D4-canonical joseki prefixes (len 1..10), corner replies & trigrams
     - canon_open  : Global D4-canonicalized opening moves, prefixes, reply bigrams, own bigrams & 3-move trigrams
     - shape_chain : Canonical 3x3 shape transition bigrams (own->own and local opp->own)
     - rhythm      : Phase-conditioned spatial-tactical move-type trigrams & joint distance/contact/topology tokens
     - p3_post     : Post-move (after captures) D4-canonical 3x3 + liberty/capture/atari outcome
  2. Rich dense Go-domain tactical/structural/shape/spatial-temporal style vector (N_DENSE float32 features/game),
     also strictly D4-symmetry-invariant.
"""
import numpy as np
from numba import njit

N = 19
NN = 361
PASS = 361

# Handicap setup stones (y, x) matching common.py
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
    """D4_PT[f, p] = transformed point index (0..360), PASS -> PASS."""
    lut = np.full((8, 362), PASS, np.int32)
    for f in range(8):
        for p in range(NN):
            y, x = divmod(p, N)
            yy, xx = _d4_point(y, x, f)
            lut[f, p] = yy * N + xx
    return lut


D4_PT = _build_d4_point_lut()

# Relative neighborhoods
OFF8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
DY8 = np.array([d[0] for d in OFF8], np.int32)
DX8 = np.array([d[1] for d in OFF8], np.int32)

OFF12 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if 0 < abs(dy) + abs(dx) <= 2]
DY12 = np.array([d[0] for d in OFF12], np.int32)
DX12 = np.array([d[1] for d in OFF12], np.int32)

OFF24 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if not (dy == 0 and dx == 0)]
DY24 = np.array([d[0] for d in OFF24], np.int32)
DX24 = np.array([d[1] for d in OFF24], np.int32)


def _build_perm(offsets):
    pos = {o: i for i, o in enumerate(offsets)}
    perm = np.zeros((8, len(offsets)), np.int32)
    for f in range(8):
        for k, (dy, dx) in enumerate(offsets):
            perm[f, k] = pos[_d4_transform(dy, dx, f)]
    return perm


PERM8 = _build_perm(OFF8)
PERM12 = _build_perm(OFF12)
PERM24 = _build_perm(OFF24)

# Map (dy+2)*5 + (dx+2) -> index in OFF24 (or 24 for center)
def _build_rel24_lut():
    lut = np.full(25, 24, np.int32)
    for i, (dy, dx) in enumerate(OFF24):
        lut[(dy + 2) * 5 + (dx + 2)] = i
    return lut


REL24_LUT = _build_rel24_lut()

# For p3_last: under symmetry f, if cell k in canonical frame came from PERM8[f, k] in original frame,
# then original prev offset index r (in 0..23) maps to INV_PERM24[f, r] in the transformed frame!
def _build_inv_perm24():
    inv = np.full((8, 25), 24, np.int32)
    for f in range(8):
        for new_k in range(24):
            orig_k = PERM24[f, new_k]
            inv[f, orig_k] = new_k
    return inv


INV_PERM24 = _build_inv_perm24()


def _build_p3_dense_lut():
    """Exact dense canonical ID (0..N_P3_CANON-1) for every 16-bit 3x3 code."""
    codes = np.arange(65536, dtype=np.int64)
    digs = np.stack([(codes >> (2 * (7 - k))) & 3 for k in range(8)], 1)
    best = codes.copy()
    for f in range(8):
        c = np.zeros(65536, np.int64)
        for k in range(8):
            c = c * 4 + digs[:, PERM8[f, k]]
        best = np.minimum(best, c)
    uniq, inv = np.unique(best, return_inverse=True)
    return inv.astype(np.int32), int(len(uniq))


P3_LUT, N_P3_CANON = _build_p3_dense_lut()  # N_P3_CANON == 8584

# Sparse vocabulary layout (10 clean groups; early t<30 vs mid/end t>=30 slices for color-invariant shapes!)
SZ_P3_LIB_EARLY = 65536
SZ_P3_LIB_MID = 131072
SZ_P3_LIB = SZ_P3_LIB_EARLY + SZ_P3_LIB_MID
SZ_P3_LAST_EARLY = 65536
SZ_P3_LAST_MID = 131072
SZ_P3_LAST = SZ_P3_LAST_EARLY + SZ_P3_LAST_MID
SZ_P3_PH = 3 * N_P3_CANON
SZ_D12_CANON = 131072 + 3 * 65536  # global + 3 phases
SZ_P5_EARLY = 65536
SZ_P5_MID = 262144
SZ_P5_CANON = SZ_P5_EARLY + SZ_P5_MID
SZ_CORNER_SEQ = 196608
SZ_CANON_OPEN = 196608
SZ_SHAPE_CHAIN = 131072
SZ_RHYTHM = 16384
SZ_P3_POST = 65536

OFF_P3_LIB = 0
OFF_P3_LAST = OFF_P3_LIB + SZ_P3_LIB
OFF_P3_PH = OFF_P3_LAST + SZ_P3_LAST
OFF_D12_CANON = OFF_P3_PH + SZ_P3_PH
OFF_P5_CANON = OFF_D12_CANON + SZ_D12_CANON
OFF_CORNER_SEQ = OFF_P5_CANON + SZ_P5_CANON
OFF_CANON_OPEN = OFF_CORNER_SEQ + SZ_CORNER_SEQ
OFF_SHAPE_CHAIN = OFF_CANON_OPEN + SZ_CANON_OPEN
OFF_RHYTHM = OFF_SHAPE_CHAIN + SZ_SHAPE_CHAIN
OFF_P3_POST = OFF_RHYTHM + SZ_RHYTHM
VOC_STYLO = OFF_P3_POST + SZ_P3_POST

STYLO_GROUPS = {
    "p3_lib": (OFF_P3_LIB, OFF_P3_LAST),
    "p3_last": (OFF_P3_LAST, OFF_P3_PH),
    "p3_ph": (OFF_P3_PH, OFF_D12_CANON),
    "d12_canon": (OFF_D12_CANON, OFF_P5_CANON),
    "p5_canon": (OFF_P5_CANON, OFF_CORNER_SEQ),
    "corner_seq": (OFF_CORNER_SEQ, OFF_CANON_OPEN),
    "canon_open": (OFF_CANON_OPEN, OFF_SHAPE_CHAIN),
    "shape_chain": (OFF_SHAPE_CHAIN, OFF_RHYTHM),
    "rhythm": (OFF_RHYTHM, OFF_P3_POST),
    "p3_post": (OFF_P3_POST, VOC_STYLO),
}

# Pure midgame+endgame (t >= 30/40) color-invariant slices (zero Black-vs-White opening bias!)
MID_SLICES = {
    "p3_lib_mid": (OFF_P3_LIB + SZ_P3_LIB_EARLY, OFF_P3_LAST),
    "p3_last_mid": (OFF_P3_LAST + SZ_P3_LAST_EARLY, OFF_P3_PH),
    "p3_ph_mid": (OFF_P3_PH + N_P3_CANON, OFF_D12_CANON),
    "d12_mid": (OFF_D12_CANON + 131072 + 65536, OFF_P5_CANON),
    "p5_mid": (OFF_P5_CANON + SZ_P5_EARLY, OFF_CORNER_SEQ),
}

# Dense feature vector dimension
# Breakdown:
#   [0..23]   Chebyshev dist to opp last move: 8 bins x 3 phases (24)
#   [24..38]  Chebyshev dist to own last move: 5 bins x 3 phases (15)
#   [39..56]  Edge line (1st..6th+) x 3 phases (18)
#   [57..65]  Region (corner/side/center) x 3 phases (9)
#   [66..74]  Tenuki (>6), super-tenuki (>=10), local (<=2) rates x 3 phases (9)
#   [75..89]  Tactical contact/attach/connect/cut/isolated rates (5) x 3 phases (15)
#   [90..107] Own placed group liberty bins (1,2,3,4-5,6+, mean_lib) x 3 phases (18)
#   [108..122] Capture/atari/double-atari/save-atari/ignore-atari (5) x 3 phases (15)
#   [123..134] Local density (own3, opp3, own5, opp5) x 3 phases (12)
#   [135..149] Classic Go shape motifs (15): empty_tri, hane, nobi, kosumi, keima, ogeima,
#              ikken_tobi, niken_tobi, tiger_mouth, bamboo, peep, wedge, clamp, crosscut, ponuki
#   [150..165] Spatial-temporal dynamics & timing (16):
#              first_contact_ply, first_cap_ply, first_tenuki_ply,
#              local_run_mean, local_run_std, local_run_max, quad_switch_rate, quad_entropy,
#              center_dist_mean, center_dist_std, dist_opp_mean, dist_opp_std,
#              dist_own_mean, dist_own_std, opp_cap_rate, multi_cap_rate
#   [166..179] Opening geometry (14) on first 10 own moves:
#              3-3, 3-4, 4-4, 3-5, 4-5, 5-5/center, 2nd_line, 3rd_line, 4th_line, 5th+_line,
#              open_contact, open_tenuki, ko_create_rate, ko_threat_rate
#   [180..195] Board-state risk & global game profile (16):
#              mean_own_grp_sz, std_own_grp_sz, opp_lib_delta_mean, self_atari_rate,
#              weak_own_grp_mean, weak_opp_grp_mean, total_own_grps_mean, total_opp_grps_mean,
#              game_len_norm, pass_rate, opp_atari_rate, cap_stones_per_move,
#              sac_rate, phase_shift_dist, phase_shift_line, phase_shift_contact
N_DENSE = 196


@njit(cache=True)
def _mix64(x):
    """SplitMix64 finalizer for clean, collision-free hashing of canonical integer codes."""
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
def _canonical_opening_sym(mv, d4_pt):
    """Find D4 symmetry f in 0..7 that lexicographically minimizes the opening sequence (up to first 40 moves).
    Strictly D4-invariant!"""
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
def _count_distinct_ortho_groups(board, p, target_col, stack, mark, stamp, nb):
    """Count how many DISTINCT connected groups of color `target_col` are orthogonally adjacent to empty point p.
    Also returns total liberties of those groups and how many of them are currently in atari (1 liberty)."""
    seen_roots = np.full(4, -1, np.int32)
    n_distinct = 0
    n_atari = 0
    tot_libs = 0
    for k in range(4):
        r = nb[p, k]
        if r < 0:
            break
        if board[r] == target_col:
            stamp += 1
            ns, libs = _group_libs(board, r, stack, mark, stamp, nb)
            # canonical root = minimum point index in group
            mn = stack[0]
            for i in range(1, ns):
                if stack[i] < mn:
                    mn = stack[i]
            dup = False
            for j in range(n_distinct):
                if seen_roots[j] == mn:
                    dup = True
                    break
            if not dup:
                seen_roots[n_distinct] = mn
                n_distinct += 1
                tot_libs += libs
                if libs == 1:
                    n_atari += 1
    return n_distinct, n_atari, tot_libs, stamp


@njit(cache=True)
def _sample_board_risk(board, own_col, stack, mark, stamp, nb):
    """Count total groups and weak groups (<=2 libs) for own_col and opponent on the current board."""
    done = np.zeros(NN, np.uint8)
    own_g = 0
    opp_g = 0
    own_w = 0
    opp_w = 0
    for p in range(NN):
        b = board[p]
        if b != 0 and done[p] == 0:
            stamp += 1
            ns, libs = _group_libs(board, p, stack, mark, stamp, nb)
            for i in range(ns):
                done[stack[i]] = 1
            if b == own_col:
                own_g += 1
                if libs <= 2:
                    own_w += 1
            else:
                opp_g += 1
                if libs <= 2:
                    opp_w += 1
    return own_g, opp_g, own_w, opp_w, stamp


@njit(cache=True)
def extract_game_stylometry(
    mv,
    setup,
    pcol,
    out_tok,
    out_dense,
    nb,
    d4_pt,
    dy8,
    dx8,
    dy12,
    dx12,
    dy24,
    dx24,
    perm8,
    perm12,
    perm24,
    rel24_lut,
    inv_perm24,
    p3_lut,
):
    """Extract all orthogonal sparse tokens (written into out_tok[:ntok]) and dense vector (out_dense[:N_DENSE]).
    Returns ntok."""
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

    own_col = pcol + 1  # 1 or 2
    opp_col = 3 - own_col

    # Canonical D4 symmetry for global opening
    open_sym = _canonical_opening_sym(mv, d4_pt)
    open_pref_h = np.uint64(0x517CC1B727220A95)

    # Per-corner independent joseki trackers (4 corners)
    c_len = np.zeros(4, np.int32)
    c_flip = np.full(4, -1, np.int8)
    c_first_mine = np.full(4, -1, np.int8)
    c_hash = np.full(4, np.uint64(0x2545F4914F6CDD1D), np.uint64)
    c_prev1 = np.full(4, -1, np.int32)
    c_prev2 = np.full(4, -1, np.int32)
    c_prev_mine = np.zeros(4, np.int8)

    # State trackers
    prev = -1
    prev2 = -1
    prev_own = -1
    prev_own_p3 = -1
    prev_opp_p3 = -1
    prev_ko = -1
    opp_put_own_in_atari = False
    rhythm_t1 = 0
    rhythm_t2 = 0

    # Dense accumulators
    ph_cnt = np.zeros(3, np.float64)
    own_moves = 0
    pass_cnt = 0
    opp_moves = 0
    opp_cap_moves = 0

    first_contact_ply = -1
    first_cap_ply = -1
    first_tenuki_ply = -1

    local_run = 0
    run_sum = 0.0
    run_sq = 0.0
    run_cnt = 0
    run_max = 0
    prev_quad = -1
    quad_switches = 0
    quad_cnt = np.zeros(4, np.float64)

    center_d_sum = 0.0
    center_d_sq = 0.0
    dist_opp_sum = 0.0
    dist_opp_sq = 0.0
    dist_opp_n = 0
    dist_own_sum = 0.0
    dist_own_sq = 0.0
    dist_own_n = 0

    open10_n = 0
    open10_acc = np.zeros(12, np.float64)
    ko_create = 0
    ko_threat = 0

    own_grp_sz_sum = 0.0
    own_grp_sz_sq = 0.0
    opp_lib_delta_sum = 0.0
    opp_lib_delta_n = 0
    self_atari_cnt = 0
    opp_atari_cnt = 0
    cap_stones_tot = 0
    multi_cap_cnt = 0
    sac_cnt = 0

    risk_samples = 0
    weak_own_sum = 0.0
    weak_opp_sum = 0.0
    tot_own_g_sum = 0.0
    tot_opp_g_sum = 0.0

    ph_dist_sum = np.zeros(3, np.float64)
    ph_dist_n = np.zeros(3, np.float64)
    ph_line_sum = np.zeros(3, np.float64)
    ph_contact_sum = np.zeros(3, np.float64)

    # Scratch arrays for neighborhood digits
    dig8_2 = np.empty(8, np.int64)
    dig8_lib = np.empty(8, np.int64)
    dig12 = np.empty(12, np.int64)
    dig24 = np.empty(24, np.int64)

    for t in range(L):
        m = mv[t]
        col = 1 + (m >> 9)
        p = m & 511
        mine = (col - 1) == pcol
        ph = 0 if t < 40 else (1 if t < 120 else 2)

        # Sample global board risk every 30 plies (at 30, 60, 90, 120, 150, 180, 210)
        if t > 0 and (t % 30) == 0 and t <= 240:
            og, pg, ow, pw, stamp = _sample_board_risk(board, own_col, stack, mark, stamp, nb)
            tot_own_g_sum += og
            tot_opp_g_sum += pg
            weak_own_sum += ow
            weak_opp_sum += pw
            risk_samples += 1

        if p >= NN:
            if mine:
                pass_cnt += 1
            prev2 = prev
            prev = -1
            prev_ko = -1
            opp_put_own_in_atari = False
            continue

        y = p // N
        x = p - y * N

        # Update global canonical opening prefix hash for first 20 plies
        canon_p = d4_pt[open_sym, p]
        if t < 20:
            open_pref_h = _mix64(open_pref_h ^ np.uint64(canon_p + 1 + 400 * t))

        # Per-corner independent joseki tracker (strictly inside 9x9 corners, excluding center lines y==9 or x==9)
        if y != 9 and x != 9:
            q = (0 if y < 9 else 2) + (0 if x < 9 else 1)
            if c_len[q] < 12:
                ly = y if y < 9 else (18 - y)
                lx = x if x < 9 else (18 - x)
                if c_flip[q] < 0 and ly != lx:
                    c_flip[q] = 1 if ly > lx else 0
                if c_flip[q] == 1:
                    cy, cx = lx, ly
                else:
                    cy, cx = ly, lx
                cp = cy * 9 + cx
                if c_len[q] == 0:
                    c_first_mine[q] = 1 if mine else 0
                c_step = c_len[q]
                c_hash[q] = _mix64(c_hash[q] ^ np.uint64((cp + 1) + 100 * (1 if mine else 0) + 300 * c_step))
                if mine and ntok + 4 < max_tok:
                    # 1) Corner joseki prefix token (conditioned on who started corner + step)
                    h1 = _mix64(c_hash[q] ^ np.uint64(c_first_mine[q] * 17 + c_step * 1009))
                    out_tok[ntok] = OFF_CORNER_SEQ + int(h1 % np.uint64(98304))
                    ntok += 1
                    # 2) Corner local reply bigram
                    if c_prev1[q] >= 0:
                        h2 = _mix64(np.uint64(c_prev1[q] * 81 + cp + 7000 * c_prev_mine[q] + 15000 * c_first_mine[q]))
                        out_tok[ntok] = OFF_CORNER_SEQ + 98304 + int(h2 % np.uint64(49152))
                        ntok += 1
                    # 3) Corner local trigram
                    if c_prev2[q] >= 0:
                        h3 = _mix64(np.uint64((c_prev2[q] * 81 + c_prev1[q]) * 81 + cp + 600000 * c_first_mine[q]))
                        out_tok[ntok] = OFF_CORNER_SEQ + 147456 + int(h3 % np.uint64(49152))
                        ntok += 1
                c_prev2[q] = c_prev1[q]
                c_prev1[q] = cp
                c_prev_mine[q] = 1 if mine else 0
                c_len[q] += 1

        # Compute opponent's 3x3 canonical pattern on opponent moves for shape_chain
        if not mine:
            code_opp = 0
            for k in range(8):
                yy = y + dy8[k]
                xx = x + dx8[k]
                if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                    v = 3
                else:
                    b = board[yy * N + xx]
                    v = 0 if b == 0 else (1 if b == col else 2)
                code_opp = code_opp * 4 + v
            prev_opp_p3 = p3_lut[code_opp]

            # Execute opponent move
            cap_o, stamp, ko_o = _play(board, p, col, stack, mark, stamp, nb)
            opp_moves += 1
            if cap_o > 0:
                opp_cap_moves += 1
            # Check if opponent put any adjacent own group in atari
            opp_put_own_in_atari = False
            for k in range(4):
                r = nb[p, k]
                if r < 0:
                    break
                if board[r] == own_col:
                    stamp += 1
                    _, l_own = _group_libs(board, r, stack, mark, stamp, nb)
                    if l_own == 1:
                        opp_put_own_in_atari = True
                        opp_atari_cnt += 1
                        break
            prev2 = prev
            prev = p
            prev_ko = ko_o
            continue

        # === TARGET PLAYER'S MOVE ===
        own_moves += 1
        ph_cnt[ph] += 1.0

        # 1) Pre-move board context around p
        code3 = 0
        own3_cnt = 0
        opp3_cnt = 0
        for k in range(8):
            yy = y + dy8[k]
            xx = x + dx8[k]
            if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                v2 = 3
                vl = 7
            else:
                q_pt = yy * N + xx
                b = board[q_pt]
                if b == 0:
                    v2 = 0
                    vl = 0
                else:
                    stamp += 1
                    _, lb = _group_libs(board, q_pt, stack, mark, stamp, nb)
                    lb_c = 1 if lb == 1 else (2 if lb == 2 else 3)
                    if b == col:
                        v2 = 1
                        vl = lb_c        # 1, 2, 3
                        own3_cnt += 1
                    else:
                        v2 = 2
                        vl = 3 + lb_c    # 4, 5, 6
                        opp3_cnt += 1
            dig8_2[k] = v2
            dig8_lib[k] = vl
            code3 = code3 * 4 + v2

        p3_canon = p3_lut[code3]

        # 1a) p3_ph (exact dense canonical 3x3 x 3 phases)
        if ntok < max_tok:
            out_tok[ntok] = OFF_P3_PH + ph * N_P3_CANON + p3_canon
            ntok += 1

        # 1b) p3_lib (exact D4-canonical 24-bit liberty-enriched 3x3)
        best_lib = np.int64(1 << 60)
        for f in range(8):
            c = np.int64(0)
            for k in range(8):
                c = (c << 3) | dig8_lib[perm8[f, k]]
            if c < best_lib:
                best_lib = c
        if ntok < max_tok:
            hl = _mix64(best_lib)
            if t < 30:
                out_tok[ntok] = OFF_P3_LIB + int(hl % np.uint64(SZ_P3_LIB_EARLY))
            else:
                out_tok[ntok] = OFF_P3_LIB + SZ_P3_LIB_EARLY + int(hl % np.uint64(SZ_P3_LIB_MID))
            ntok += 1

        # 1c) p3_last (jointly D4-canonicalized 3x3 + opponent last move relative offset in 5x5)
        rel_prev = 24  # tenuki / outside 5x5
        dist_opp = -1
        if prev >= 0:
            dy_p = (prev // N) - y
            dx_p = (prev % N) - x
            ay = dy_p if dy_p >= 0 else -dy_p
            ax = dx_p if dx_p >= 0 else -dx_p
            dist_opp = ay if ay > ax else ax
            if ay <= 2 and ax <= 2 and (ay + ax > 0):
                rel_prev = rel24_lut[(dy_p + 2) * 5 + (dx_p + 2)]

        best_last = np.int64(1 << 60)
        for f in range(8):
            c = np.int64(0)
            for k in range(8):
                c = (c << 2) | dig8_2[perm8[f, k]]
            rp_f = inv_perm24[f, rel_prev]
            val = (c << 5) | rp_f
            if val < best_last:
                best_last = val
        if ntok < max_tok:
            hla = _mix64(best_last)
            if t < 30:
                out_tok[ntok] = OFF_P3_LAST + int(hla % np.uint64(SZ_P3_LAST_EARLY))
            else:
                out_tok[ntok] = OFF_P3_LAST + SZ_P3_LAST_EARLY + int(hla % np.uint64(SZ_P3_LAST_MID))
            ntok += 1

        # 1d) d12_canon (TRUE D4-canonicalized Diamond-12: global + phase)
        for k in range(12):
            yy = y + dy12[k]
            xx = x + dx12[k]
            if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                dig12[k] = 3
            else:
                b = board[yy * N + xx]
                dig12[k] = 0 if b == 0 else (1 if b == col else 2)
        best_d12 = np.int64(1 << 60)
        for f in range(8):
            c = np.int64(0)
            for k in range(12):
                c = (c << 2) | dig12[perm12[f, k]]
            if c < best_d12:
                best_d12 = c
        if ntok + 2 <= max_tok:
            h12 = _mix64(best_d12)
            out_tok[ntok] = OFF_D12_CANON + int(h12 % np.uint64(131072))
            ntok += 1
            out_tok[ntok] = OFF_D12_CANON + 131072 + ph * 65536 + int((h12 >> np.uint64(17)) % np.uint64(65536))
            ntok += 1

        # 1e) p5_canon (TRUE D4-canonicalized 5x5 patch, 48-bit) + local 5x5 stone density
        own5_cnt = 0
        opp5_cnt = 0
        for k in range(24):
            yy = y + dy24[k]
            xx = x + dx24[k]
            if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                dig24[k] = 3
            else:
                b = board[yy * N + xx]
                if b == 0:
                    dig24[k] = 0
                elif b == col:
                    dig24[k] = 1
                    own5_cnt += 1
                else:
                    dig24[k] = 2
                    opp5_cnt += 1
        best_p5 = np.int64(1 << 62)
        for f in range(8):
            c = np.int64(0)
            for k in range(24):
                c = (c << 2) | dig24[perm24[f, k]]
            if c < best_p5:
                best_p5 = c
        if ntok < max_tok:
            hp5 = _mix64(best_p5)
            if t < 30:
                out_tok[ntok] = OFF_P5_CANON + int(hp5 % np.uint64(SZ_P5_EARLY))
            else:
                out_tok[ntok] = OFF_P5_CANON + SZ_P5_EARLY + int(hp5 % np.uint64(SZ_P5_MID))
            ntok += 1

        # 2) Global D4-canonicalized opening repertoire tokens
        if ntok + 5 < max_tok:
            own_idx = own_moves - 1
            if own_idx < 16:
                out_tok[ntok] = OFF_CANON_OPEN + (pcol * 16 + own_idx) * 361 + canon_p
                ntok += 1  # range: 0 .. 11551
            if t < 20:
                h_op = _mix64(open_pref_h ^ np.uint64(pcol * 1000003 + t * 97))
                out_tok[ntok] = OFF_CANON_OPEN + 12000 + int(h_op % np.uint64(61440))
                ntok += 1
            if t < 60 and prev >= 0:
                prev_c = d4_pt[open_sym, prev]
                h_resp = _mix64(np.uint64(pcol * 200000 + prev_c * 361 + canon_p))
                out_tok[ntok] = OFF_CANON_OPEN + 73440 + int(h_resp % np.uint64(49152))
                ntok += 1
            if own_idx < 30 and prev_own >= 0:
                po_c = d4_pt[open_sym, prev_own]
                h_bi = _mix64(np.uint64(pcol * 200000 + po_c * 361 + canon_p))
                out_tok[ntok] = OFF_CANON_OPEN + 122592 + int(h_bi % np.uint64(36864))
                ntok += 1
            if t < 40 and prev >= 0 and prev2 >= 0:
                p2_c = d4_pt[open_sym, prev2]
                p1_c = d4_pt[open_sym, prev]
                h_tri = _mix64(np.uint64((p2_c * 361 + p1_c) * 361 + canon_p + pcol * 50000000))
                out_tok[ntok] = OFF_CANON_OPEN + 159456 + int(h_tri % np.uint64(37152))
                ntok += 1

        # 3) Shape transition chains
        if ntok + 2 < max_tok:
            if prev_own_p3 >= 0:
                h_s1 = _mix64(np.uint64(prev_own_p3 * 9000 + p3_canon))
                out_tok[ntok] = OFF_SHAPE_CHAIN + int(h_s1 % np.uint64(65536))
                ntok += 1
            if prev_opp_p3 >= 0 and dist_opp >= 0 and dist_opp <= 3:
                h_s2 = _mix64(np.uint64(prev_opp_p3 * 9000 + p3_canon + 100000000))
                out_tok[ntok] = OFF_SHAPE_CHAIN + 65536 + int(h_s2 % np.uint64(65536))
                ntok += 1

        # 4) Pre-move topology & Go shape motifs
        n_own_g, n_own_at, _, stamp = _count_distinct_ortho_groups(board, p, own_col, stack, mark, stamp, nb)
        n_opp_g, n_opp_at, opp_libs_before, stamp = _count_distinct_ortho_groups(board, p, opp_col, stack, mark, stamp, nb)

        # Ortho & diagonal neighbor counts
        o_own = (1 if dig8_2[1] == 1 else 0) + (1 if dig8_2[3] == 1 else 0) + (1 if dig8_2[4] == 1 else 0) + (1 if dig8_2[6] == 1 else 0)
        o_opp = (1 if dig8_2[1] == 2 else 0) + (1 if dig8_2[3] == 2 else 0) + (1 if dig8_2[4] == 2 else 0) + (1 if dig8_2[6] == 2 else 0)
        d_own = (1 if dig8_2[0] == 1 else 0) + (1 if dig8_2[2] == 1 else 0) + (1 if dig8_2[5] == 1 else 0) + (1 if dig8_2[7] == 1 else 0)
        d_opp = (1 if dig8_2[0] == 2 else 0) + (1 if dig8_2[2] == 2 else 0) + (1 if dig8_2[5] == 2 else 0) + (1 if dig8_2[7] == 2 else 0)

        is_contact = o_opp > 0
        is_diag_contact = (o_opp == 0) and (d_opp > 0)
        is_connect = n_own_g >= 2
        is_cut = n_opp_g >= 2
        is_isolated = (own3_cnt == 0) and (opp3_cnt == 0)

        if is_contact and first_contact_ply < 0:
            first_contact_ply = t

        # Classic 15 Go shape motif detectors (using dig8_2 and dig24!)
        # dig8_2 indices: 0:(-1,-1) 1:(-1,0) 2:(-1,1) 3:(0,-1) 4:(0,1) 5:(1,-1) 6:(1,0) 7:(1,1)
        # 0: empty triangle (2 orthogonal own neighbors + empty shared diagonal corner)
        if (dig8_2[1] == 1 and dig8_2[3] == 1 and dig8_2[0] == 0) or \
           (dig8_2[1] == 1 and dig8_2[4] == 1 and dig8_2[2] == 0) or \
           (dig8_2[6] == 1 and dig8_2[3] == 1 and dig8_2[5] == 0) or \
           (dig8_2[6] == 1 and dig8_2[4] == 1 and dig8_2[7] == 0):
            out_dense[135] += 1.0
        # 1: hane (ortho next to opp AND diag next to own that is ortho to that opp)
        if (dig8_2[1] == 2 and ((dig8_2[0] == 1 and dig8_2[3] == 0) or (dig8_2[2] == 1 and dig8_2[4] == 0))) or \
           (dig8_2[6] == 2 and ((dig8_2[5] == 1 and dig8_2[3] == 0) or (dig8_2[7] == 1 and dig8_2[4] == 0))) or \
           (dig8_2[3] == 2 and ((dig8_2[0] == 1 and dig8_2[1] == 0) or (dig8_2[5] == 1 and dig8_2[6] == 0))) or \
           (dig8_2[4] == 2 and ((dig8_2[2] == 1 and dig8_2[1] == 0) or (dig8_2[7] == 1 and dig8_2[6] == 0))):
            out_dense[136] += 1.0
        # 2: nobi (solid single ortho extension from own, no opp ortho contact or 1 side contact)
        if o_own == 1 and d_own == 0:
            out_dense[137] += 1.0
        # 3: kosumi (diagonal from own with no ortho own)
        if o_own == 0 and d_own >= 1:
            out_dense[138] += 1.0
        # 4: keima (knight's move from own: |dy|+|dx|==3 in 5x5, no 3x3 own stone)
        # OFF24 indices for knight moves: (-2,-1)=1, (-2,1)=3, (-1,-2)=5, (-1,2)=9, (1,-2)=14, (1,2)=18, (2,-1)=20, (2,1)=22
        if own3_cnt == 0 and (
            dig24[1] == 1 or dig24[3] == 1 or dig24[5] == 1 or dig24[9] == 1 or
            dig24[14] == 1 or dig24[18] == 1 or dig24[20] == 1 or dig24[22] == 1
        ):
            out_dense[139] += 1.0
        # 5: ogeima / 2-step diagonal (corners of 5x5: 0, 4, 19, 23) with no closer own
        if own3_cnt == 0 and (dig24[0] == 1 or dig24[4] == 1 or dig24[19] == 1 or dig24[23] == 1):
            out_dense[140] += 1.0
        # 6: ikken-tobi (1-space jump: (-2,0)=2, (0,-2)=10, (0,2)=13, (2,0)=21 with empty between)
        if (dig24[2] == 1 and dig8_2[1] == 0) or (dig24[21] == 1 and dig8_2[6] == 0) or \
           (dig24[10] == 1 and dig8_2[3] == 0) or (dig24[13] == 1 and dig8_2[4] == 0):
            out_dense[141] += 1.0
        # 7: niken-tobi (2-space jump: check 3 steps orthogonally on board)
        if own3_cnt == 0:
            if (y >= 3 and board[(y - 3) * N + x] == own_col and dig8_2[1] == 0 and dig24[2] == 0) or \
               (y <= 15 and board[(y + 3) * N + x] == own_col and dig8_2[6] == 0 and dig24[21] == 0) or \
               (x >= 3 and board[y * N + (x - 3)] == own_col and dig8_2[3] == 0 and dig24[10] == 0) or \
               (x <= 15 and board[y * N + (x + 3)] == own_col and dig8_2[4] == 0 and dig24[13] == 0):
                out_dense[142] += 1.0
        # 8: tiger's mouth (forming a 3-stone own mouth around an empty point: 2 diagonal own + 1 ortho opp or empty)
        if o_own == 0 and d_own >= 2:
            out_dense[143] += 1.0
        # 9: bamboo joint (all 8 D4 orientations: own ortho + 2 parallel own stones 2 steps away)
        if (dig8_2[1] == 1 and dig24[10] == 1 and dig24[5] == 1 and dig8_2[3] == 0 and dig8_2[0] == 0) or \
           (dig8_2[1] == 1 and dig24[13] == 1 and dig24[9] == 1 and dig8_2[4] == 0 and dig8_2[2] == 0) or \
           (dig8_2[6] == 1 and dig24[10] == 1 and dig24[14] == 1 and dig8_2[3] == 0 and dig8_2[5] == 0) or \
           (dig8_2[6] == 1 and dig24[13] == 1 and dig24[18] == 1 and dig8_2[4] == 0 and dig8_2[7] == 0) or \
           (dig8_2[3] == 1 and dig24[2] == 1 and dig24[1] == 1 and dig8_2[1] == 0 and dig8_2[0] == 0) or \
           (dig8_2[3] == 1 and dig24[21] == 1 and dig24[20] == 1 and dig8_2[6] == 0 and dig8_2[5] == 0) or \
           (dig8_2[4] == 1 and dig24[2] == 1 and dig24[3] == 1 and dig8_2[1] == 0 and dig8_2[2] == 0) or \
           (dig8_2[4] == 1 and dig24[21] == 1 and dig24[22] == 1 and dig8_2[6] == 0 and dig8_2[7] == 0):
            out_dense[144] += 1.0
        # 10: peep (playing ortho next to empty cutting point between 2 opp stones)
        if (dig8_2[1] == 0 and dig8_2[0] == 2 and dig8_2[2] == 2) or \
           (dig8_2[6] == 0 and dig8_2[5] == 2 and dig8_2[7] == 2) or \
           (dig8_2[3] == 0 and dig8_2[0] == 2 and dig8_2[5] == 2) or \
           (dig8_2[4] == 0 and dig8_2[2] == 2 and dig8_2[7] == 2):
            out_dense[145] += 1.0
        # 11: wedge (playing directly between 2 opposite opp stones)
        if (dig8_2[1] == 2 and dig8_2[6] == 2) or (dig8_2[3] == 2 and dig8_2[4] == 2):
            out_dense[146] += 1.0
        # 12: clamp (playing 1-space jump from own with opp stone in between!)
        if (dig24[2] == 1 and dig8_2[1] == 2) or (dig24[21] == 1 and dig8_2[6] == 2) or \
           (dig24[10] == 1 and dig8_2[3] == 2) or (dig24[13] == 1 and dig8_2[4] == 2):
            out_dense[147] += 1.0
        # 13: crosscut (playing ortho to opp & ortho to own in 2x2 checkerboard)
        if (dig8_2[1] == 2 and dig8_2[3] == 2 and dig8_2[0] == 1) or \
           (dig8_2[1] == 2 and dig8_2[4] == 2 and dig8_2[2] == 1) or \
           (dig8_2[6] == 2 and dig8_2[3] == 2 and dig8_2[5] == 1) or \
           (dig8_2[6] == 2 and dig8_2[4] == 2 and dig8_2[7] == 1):
            out_dense[148] += 1.0

        # 5) Play the move on the board!
        cap, stamp, ko_new = _play(board, p, col, stack, mark, stamp, nb)

        # 14: ponuki (capturing 1 stone while surrounded by 4 own stones / empty after cap)
        if cap == 1 and o_own == 0 and d_own >= 3:
            out_dense[149] += 1.0

        if cap > 0:
            cap_stones_tot += cap
            if first_cap_ply < 0:
                first_cap_ply = t
            if cap >= 2:
                multi_cap_cnt += 1
        if ko_new >= 0:
            ko_create += 1
        if prev_ko >= 0 and dist_opp >= 6:
            ko_threat += 1

        # Post-move group & liberty analysis
        own_libs = 0
        own_gsz = 0
        gave_atari_cnt = 0
        opp_libs_after = 0
        if board[p] == col:
            stamp += 1
            own_gsz, own_libs = _group_libs(board, p, stack, mark, stamp, nb)
            own_grp_sz_sum += own_gsz
            own_grp_sz_sq += own_gsz * own_gsz
            if own_libs == 1:
                self_atari_cnt += 1
            # Check adjacent opponent groups after move
            seen_opp = np.full(4, -1, np.int32)
            n_so = 0
            for k in range(4):
                r = nb[p, k]
                if r < 0:
                    break
                if board[r] == opp_col:
                    stamp += 1
                    ns2, l2 = _group_libs(board, r, stack, mark, stamp, nb)
                    mn = stack[0]
                    for i in range(1, ns2):
                        if stack[i] < mn:
                            mn = stack[i]
                    dup = False
                    for j in range(n_so):
                        if seen_opp[j] == mn:
                            dup = True
                            break
                    if not dup:
                        seen_opp[n_so] = mn
                        n_so += 1
                        opp_libs_after += l2
                        if l2 == 1:
                            gave_atari_cnt += 1
        if n_opp_g > 0:
            opp_lib_delta_sum += (opp_libs_after - opp_libs_before)
            opp_lib_delta_n += 1

        # Did target save an own group that opponent just put in atari?
        saved_atari = False
        ignored_atari = False
        if opp_put_own_in_atari:
            if (n_own_at > 0 and own_libs >= 2) or (cap > 0 and dist_opp <= 2):
                saved_atari = True
            else:
                ignored_atari = True
                if dist_opp >= 6:
                    sac_cnt += 1

        # 6) Post-move canonical 3x3 + outcome (p3_post)
        if ntok < max_tok:
            code_post = 0
            for k in range(8):
                yy = y + dy8[k]
                xx = x + dx8[k]
                if yy < 0 or yy > 18 or xx < 0 or xx > 18:
                    v = 3
                else:
                    b = board[yy * N + xx]
                    v = 0 if b == 0 else (1 if b == col else 2)
                code_post = code_post * 4 + v
            p3_post_c = p3_lut[code_post]
            lib_b = 0 if own_libs <= 1 else (1 if own_libs == 2 else (2 if own_libs == 3 else 3))
            outcome = (1 if cap > 0 else 0) + 2 * (1 if gave_atari_cnt > 0 else 0) + 4 * lib_b
            h_post = _mix64(np.uint64(p3_post_c * 32 + outcome))
            out_tok[ntok] = OFF_P3_POST + int(h_post % np.uint64(SZ_P3_POST))
            ntok += 1

        # 7) Spatial-temporal & rhythm tokens
        d1 = x if x < (18 - x) else (18 - x)
        d2 = y if y < (18 - y) else (18 - y)
        line_min = d1 if d1 < d2 else d2
        line_max = d1 if d1 > d2 else d2
        line_b = line_min if line_min < 5 else 5
        region = 0 if line_max <= 5 else (1 if line_min <= 4 else 2)  # 0=corner, 1=side, 2=center

        dist_own = -1
        if prev_own >= 0:
            dy_o = (prev_own // N) - y
            dx_o = (prev_own % N) - x
            ay = dy_o if dy_o >= 0 else -dy_o
            ax = dx_o if dx_o >= 0 else -dx_o
            dist_own = ay if ay > ax else ax

        # Rhythm move type (0..15)
        if cap > 0:
            rtype = 0
        elif gave_atari_cnt >= 2:
            rtype = 1
        elif gave_atari_cnt == 1:
            rtype = 2
        elif saved_atari:
            rtype = 3
        elif is_cut:
            rtype = 4
        elif is_connect:
            rtype = 5
        elif dist_opp >= 7:
            rtype = 6 + region  # 6=tenuki_corner, 7=tenuki_side, 8=tenuki_center
        elif is_contact:
            rtype = 9 if own_libs <= 2 else 10
        elif is_diag_contact:
            rtype = 11
        elif dist_opp >= 0 and dist_opp <= 2:
            rtype = 12
        elif dist_opp >= 0 and dist_opp <= 4:
            rtype = 13
        elif is_isolated:
            rtype = 14
        else:
            rtype = 15

        if ntok + 3 < max_tok:
            # 3-step tactical rhythm trigram (0..4095)
            if own_moves >= 3:
                out_tok[ntok] = OFF_RHYTHM + ((rhythm_t2 * 16 + rhythm_t1) * 16 + rtype)
                ntok += 1
            # Phase x dist_opp_bin x dist_own_bin x contact (4096..12287)
            do_b = 7 if dist_opp < 0 else (0 if dist_opp == 1 else (1 if dist_opp == 2 else (2 if dist_opp == 3 else (3 if dist_opp == 4 else (4 if dist_opp <= 6 else (5 if dist_opp <= 9 else 6))))))
            dw_b = 4 if dist_own < 0 else (0 if dist_own <= 1 else (1 if dist_own == 2 else (2 if dist_own <= 4 else 3)))
            c_flag = 1 if is_contact else 0
            idx_j = ((ph * 8 + do_b) * 5 + dw_b) * 2 + c_flag  # 0..239
            out_tok[ntok] = OFF_RHYTHM + 4096 + idx_j * 16 + rtype  # 4096 .. 7935
            ntok += 1
            # Phase x region x line x topology (8192..16383)
            topo = (1 if is_contact else 0) + 2 * (1 if is_connect else 0) + 4 * (1 if is_cut else 0) + 8 * (1 if is_isolated else 0)
            out_tok[ntok] = OFF_RHYTHM + 8192 + (((ph * 3 + region) * 6 + line_b) * 16 + topo)
            ntok += 1

        rhythm_t2 = rhythm_t1
        rhythm_t1 = rtype

        # 8) Dense feature accumulators
        # Dist to opp (8 bins x 3 phases)
        if dist_opp >= 0:
            dist_opp_sum += dist_opp
            dist_opp_sq += dist_opp * dist_opp
            dist_opp_n += 1
            ph_dist_sum[ph] += dist_opp
            ph_dist_n[ph] += 1.0
            b_o = 0 if dist_opp == 1 else (1 if dist_opp == 2 else (2 if dist_opp == 3 else (3 if dist_opp == 4 else (4 if dist_opp <= 6 else (5 if dist_opp <= 9 else (6 if dist_opp <= 13 else 7))))))
            out_dense[ph * 8 + b_o] += 1.0
            if dist_opp > 6:
                out_dense[66 + ph * 3 + 0] += 1.0
                if first_tenuki_ply < 0:
                    first_tenuki_ply = t
            if dist_opp >= 10:
                out_dense[66 + ph * 3 + 1] += 1.0
            if dist_opp <= 2:
                out_dense[66 + ph * 3 + 2] += 1.0
            # Local fight run length
            if dist_opp <= 4:
                local_run += 1
            else:
                if local_run > 0:
                    run_sum += local_run
                    run_sq += local_run * local_run
                    run_cnt += 1
                    if local_run > run_max:
                        run_max = local_run
                    local_run = 0

        # Dist to own (5 bins x 3 phases)
        if dist_own >= 0:
            dist_own_sum += dist_own
            dist_own_sq += dist_own * dist_own
            dist_own_n += 1
            b_w = 0 if dist_own == 1 else (1 if dist_own == 2 else (2 if dist_own <= 4 else (3 if dist_own <= 8 else 4)))
            out_dense[24 + ph * 5 + b_w] += 1.0

        # Edge line & region
        out_dense[39 + ph * 6 + line_b] += 1.0
        out_dense[57 + ph * 3 + region] += 1.0
        ph_line_sum[ph] += line_min

        # Tactical rates x 3 phases
        if is_contact:
            out_dense[75 + ph * 5 + 0] += 1.0
            ph_contact_sum[ph] += 1.0
        if is_diag_contact:
            out_dense[75 + ph * 5 + 1] += 1.0
        if is_connect:
            out_dense[75 + ph * 5 + 2] += 1.0
        if is_cut:
            out_dense[75 + ph * 5 + 3] += 1.0
        if is_isolated:
            out_dense[75 + ph * 5 + 4] += 1.0

        # Placed group liberty bins x 3 phases
        lb_idx = 0 if own_libs <= 1 else (1 if own_libs == 2 else (2 if own_libs == 3 else (3 if own_libs <= 5 else 4)))
        out_dense[90 + ph * 6 + lb_idx] += 1.0
        out_dense[90 + ph * 6 + 5] += (own_libs if own_libs < 12 else 12)

        # Capture/atari/save/ignore x 3 phases
        if cap > 0:
            out_dense[108 + ph * 5 + 0] += 1.0
        if gave_atari_cnt > 0:
            out_dense[108 + ph * 5 + 1] += 1.0
        if gave_atari_cnt >= 2:
            out_dense[108 + ph * 5 + 2] += 1.0
        if saved_atari:
            out_dense[108 + ph * 5 + 3] += 1.0
        if ignored_atari:
            out_dense[108 + ph * 5 + 4] += 1.0

        # Local stone density x 3 phases
        out_dense[123 + ph * 4 + 0] += own3_cnt
        out_dense[123 + ph * 4 + 1] += opp3_cnt
        out_dense[123 + ph * 4 + 2] += own5_cnt
        out_dense[123 + ph * 4 + 3] += opp5_cnt

        # Spatial spread & quadrant switching
        cy_d = y - 9.0
        cx_d = x - 9.0
        cd = np.sqrt(cy_d * cy_d + cx_d * cx_d)
        center_d_sum += cd
        center_d_sq += cd * cd
        if y != 9 and x != 9:
            q_cur = (0 if y < 9 else 2) + (0 if x < 9 else 1)
            quad_cnt[q_cur] += 1.0
            if prev_quad >= 0 and q_cur != prev_quad:
                quad_switches += 1
            prev_quad = q_cur

        # Opening geometry on first 10 own moves
        if own_moves <= 10:
            open10_n += 1
            if line_min == 2 and line_max == 2:
                open10_acc[0] += 1.0  # 3-3
            elif line_min == 2 and line_max == 3:
                open10_acc[1] += 1.0  # 3-4
            elif line_min == 3 and line_max == 3:
                open10_acc[2] += 1.0  # 4-4
            elif line_min == 2 and line_max == 4:
                open10_acc[3] += 1.0  # 3-5
            elif line_min == 3 and line_max == 4:
                open10_acc[4] += 1.0  # 4-5
            elif line_min >= 4:
                open10_acc[5] += 1.0  # 5-5 / high / center
            if line_min == 1:
                open10_acc[6] += 1.0
            elif line_min == 2:
                open10_acc[7] += 1.0
            elif line_min == 3:
                open10_acc[8] += 1.0
            elif line_min >= 4:
                open10_acc[9] += 1.0
            if is_contact:
                open10_acc[10] += 1.0
            if dist_opp > 6:
                open10_acc[11] += 1.0

        prev_own_p3 = p3_canon
        prev_own = p
        prev2 = prev
        prev = p
        prev_ko = ko_new
        opp_put_own_in_atari = False

    # Close trailing local fight run
    if local_run > 0:
        run_sum += local_run
        run_sq += local_run * local_run
        run_cnt += 1
        if local_run > run_max:
            run_max = local_run

    # Normalize dense features cleanly
    om = float(own_moves) if own_moves > 0 else 1.0
    for ph in range(3):
        denom = ph_cnt[ph] if ph_cnt[ph] > 0.0 else 1.0
        for i in range(8):
            out_dense[ph * 8 + i] /= denom
        for i in range(5):
            out_dense[24 + ph * 5 + i] /= denom
        for i in range(6):
            out_dense[39 + ph * 6 + i] /= denom
        for i in range(3):
            out_dense[57 + ph * 3 + i] /= denom
        for i in range(3):
            out_dense[66 + ph * 3 + i] /= denom
        for i in range(5):
            out_dense[75 + ph * 5 + i] /= denom
        for i in range(6):
            out_dense[90 + ph * 6 + i] /= denom
        for i in range(5):
            out_dense[108 + ph * 5 + i] /= denom
        for i in range(4):
            out_dense[123 + ph * 4 + i] /= denom

    for i in range(15):
        out_dense[135 + i] /= om

    # [150..165] Spatial-temporal dynamics & timing
    out_dense[150] = (first_contact_ply if first_contact_ply >= 0 else L) / 100.0
    out_dense[151] = (first_cap_ply if first_cap_ply >= 0 else L) / 150.0
    out_dense[152] = (first_tenuki_ply if first_tenuki_ply >= 0 else L) / 60.0
    if run_cnt > 0:
        rm = run_sum / run_cnt
        rv = run_sq / run_cnt - rm * rm
        out_dense[153] = rm
        out_dense[154] = np.sqrt(rv if rv > 0.0 else 0.0)
        out_dense[155] = float(run_max)
    out_dense[156] = quad_switches / om
    qtot = quad_cnt[0] + quad_cnt[1] + quad_cnt[2] + quad_cnt[3]
    if qtot > 0:
        ent = 0.0
        for q in range(4):
            pr = quad_cnt[q] / qtot
            if pr > 1e-9:
                ent -= pr * np.log(pr)
        out_dense[157] = ent
    cm = center_d_sum / om
    cv = center_d_sq / om - cm * cm
    out_dense[158] = cm
    out_dense[159] = np.sqrt(cv if cv > 0.0 else 0.0)
    if dist_opp_n > 0:
        dm = dist_opp_sum / dist_opp_n
        dv = dist_opp_sq / dist_opp_n - dm * dm
        out_dense[160] = dm
        out_dense[161] = np.sqrt(dv if dv > 0.0 else 0.0)
    if dist_own_n > 0:
        dm = dist_own_sum / dist_own_n
        dv = dist_own_sq / dist_own_n - dm * dm
        out_dense[162] = dm
        out_dense[163] = np.sqrt(dv if dv > 0.0 else 0.0)
    out_dense[164] = opp_cap_moves / (float(opp_moves) if opp_moves > 0 else 1.0)
    out_dense[165] = multi_cap_cnt / om

    # [166..179] Opening geometry & ko
    o10 = float(open10_n) if open10_n > 0 else 1.0
    for i in range(12):
        out_dense[166 + i] = open10_acc[i] / o10
    out_dense[178] = ko_create / om
    out_dense[179] = ko_threat / om

    # [180..195] Board-state risk & global game profile
    gm = own_grp_sz_sum / om
    gv = own_grp_sz_sq / om - gm * gm
    out_dense[180] = gm
    out_dense[181] = np.sqrt(gv if gv > 0.0 else 0.0)
    out_dense[182] = opp_lib_delta_sum / (float(opp_lib_delta_n) if opp_lib_delta_n > 0 else 1.0)
    out_dense[183] = self_atari_cnt / om
    rs = float(risk_samples) if risk_samples > 0 else 1.0
    out_dense[184] = weak_own_sum / rs
    out_dense[185] = weak_opp_sum / rs
    out_dense[186] = tot_own_g_sum / rs
    out_dense[187] = tot_opp_g_sum / rs
    out_dense[188] = L / 250.0
    out_dense[189] = pass_cnt / om
    out_dense[190] = opp_atari_cnt / om
    out_dense[191] = cap_stones_tot / om
    out_dense[192] = sac_cnt / om
    # Phase shift (midgame - opening) for distance, line, contact
    d_open = ph_dist_sum[0] / (ph_dist_n[0] if ph_dist_n[0] > 0 else 1.0)
    d_mid = ph_dist_sum[1] / (ph_dist_n[1] if ph_dist_n[1] > 0 else 1.0)
    l_open = ph_line_sum[0] / (ph_cnt[0] if ph_cnt[0] > 0 else 1.0)
    l_mid = ph_line_sum[1] / (ph_cnt[1] if ph_cnt[1] > 0 else 1.0)
    c_open = ph_contact_sum[0] / (ph_cnt[0] if ph_cnt[0] > 0 else 1.0)
    c_mid = ph_contact_sum[1] / (ph_cnt[1] if ph_cnt[1] > 0 else 1.0)
    out_dense[193] = d_mid - d_open
    out_dense[194] = l_mid - l_open
    out_dense[195] = c_mid - c_open

    return ntok


def extract_single_game(mv, hd, scol):
    """Convenience wrapper for single-game extraction (tests & debugging)."""
    setup = SETUP_MAP.get(int(hd), EMPTY_SETUP)
    out_tok = np.empty(max(8192, len(mv) * 16), np.int32)
    out_dense = np.empty(N_DENSE, np.float32)
    n = extract_game_stylometry(
        np.asarray(mv, np.uint16),
        setup,
        int(scol),
        out_tok,
        out_dense,
        NB,
        D4_PT,
        DY8,
        DX8,
        DY12,
        DX12,
        DY24,
        DX24,
        PERM8,
        PERM12,
        PERM24,
        REL24_LUT,
        INV_PERM24,
        P3_LUT,
    )
    return out_tok[:n].copy(), out_dense.copy()
