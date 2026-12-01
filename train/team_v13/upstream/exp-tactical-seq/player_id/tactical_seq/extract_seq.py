#!/usr/bin/env python3
"""Fast Numba 19x19 Go Board-State Per-Move Sequence Extractor for TacticalSeqNet.

Replays exact 19x19 Go rules (with HANDI setup stones & sgf_color parity) and emits
strictly D4-symmetry-invariant per-own-move sequence tensors (L=144 own moves):
  - tok_u16 [N, L, 5] (uint16):
      0: p3_exact    (0=pad, 1..8584 exact D4-canonical 3x3 pre-move pattern)
      1: p3_lib      (0=pad, 1..8192 SplitMix64-hashed D4-canonical liberty-aware 3x3)
      2: p3_last     (0=pad, 1..4096 SplitMix64-hashed joint D4-canonical 3x3 + opp-last 5x5)
      3: p5_canon    (0=pad, 1..8192 SplitMix64-hashed exact D4-canonical 5x5 pre-move)
      4: coord_canon (0=pad, 1..361 D4-canonicalized board point via opening symmetry, 362=pass)
  - feat_u8 [N, L, 15] (uint8):
      0: tok_d_opp   (0=pad, 1..121 exact signed (dy,dx) in [-5..5]^2 in canonical frame,
                      122..145 tenuki dist bin x quad rel, 146=first/no-prev, 147=pass)
      1: tok_d_own   (same for own previous move)
      2: ply_norm    (min(ply, 300) * 255 // 300)
      3: edge_line   (0..9, 10=pass)
      4: dist_opp    (0..18 Chebyshev, 19=none/pass)
      5: dist_own    (0..18 Chebyshev, 19=none/pass)
      6: own_libs    (0..16 post-move liberties of placed group)
      7: own_grp_sz  (0..32 post-move size of placed group)
      8: cap_atari   (min(cap,15)*16 + min(opp_atari_cnt,15))
      9: adj_grps    (min(n_own_adj,4)*16 + min(n_opp_adj,4))
     10: local3      (own3*16 + opp3)
     11: local5_own  (0..24)
     12: local5_opp  (0..24)
     13: flags_a     (8-bit bitmask: cap, atari, self_atari, ko, save_atari, ignore_atari, tenuki, quad_sw)
     14: flags_b     (8-bit bitmask: hane, cut, connect, empty_tri, contact, kosumi_keima, opp_cap_prev, is_pass)
  - valid_len [N] (uint16): number of own moves extracted (<= L)

Total footprint: 25 bytes/move = 3,600 bytes/game -> ~1.0 GiB total for 250k train + 41.3k val + 14.2k test.
Strictly 0 overlap between non-val train players and the 800 validation players!
"""
import os
import sys
import gc
import time
import json
import pickle
import argparse
from multiprocessing import Pool
import numpy as np
from numba import njit

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))

for p in (
    os.path.join(WORKTREE, "player_id"),
    os.path.join(WORKTREE, "player_id", "stylometry"),
    THIS_DIR,
):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import sgf_color
import board_engine as BE

SEQ_LEN = 144
N_TOK_U16 = 5
N_FEAT_U8 = 15

VOC_P3_EXACT = BE.N_P3_CANON + 1  # 8741
VOC_P3_LIB = 8193
VOC_P3_LAST = 4097
VOC_P5 = 8193
VOC_COORD = 363
VOC_DELTA = 160


@njit(cache=True)
def _encode_delta(y, x, py, px):
    """Encode relative (dy, dx) in canonical D4 frame into [1..147]."""
    if py < 0:
        return 146
    dy = y - py
    dx = x - px
    ady = dy if dy >= 0 else -dy
    adx = dx if dx >= 0 else -dx
    if ady <= 5 and adx <= 5:
        return 1 + (dy + 5) * 11 + (dx + 5)  # 1..121
    d = ady if ady > adx else adx
    if d <= 7:
        db = 0
    elif d <= 9:
        db = 1
    elif d <= 12:
        db = 2
    else:
        db = 3
    q1 = (0 if y < 9 else 2) + (0 if x < 9 else 1)
    q0 = (0 if py < 9 else 2) + (0 if px < 9 else 1)
    if q1 == q0:
        qr = 0
    elif (q1 ^ q0) == 3:
        qr = 2  # diagonal quadrant
    else:
        qr = 1  # adjacent quadrant
    # sign sector: 2 bits
    return 122 + db * 6 + qr * 2 + (1 if dy >= 0 else 0)  # 122..145


@njit(cache=True)
def _check_empty_tri(board, y, x, own_col):
    """Check if playing own_col at (y, x) forms a 2x2 empty triangle (3 own stones + 1 empty)."""
    for sy in (-1, 0):
        y0 = y + sy
        if y0 < 0 or y0 + 1 >= 19:
            continue
        for sx in (-1, 0):
            x0 = x + sx
            if x0 < 0 or x0 + 1 >= 19:
                continue
            own_c = 0
            emp_c = 0
            for dy in range(2):
                for dx in range(2):
                    yy = y0 + dy
                    xx = x0 + dx
                    if yy == y and xx == x:
                        own_c += 1
                    else:
                        b = board[yy * 19 + xx]
                        if b == own_col:
                            own_c += 1
                        elif b == 0:
                            emp_c += 1
            if own_c == 3 and emp_c == 1:
                return True
    return False


@njit(cache=True)
def extract_game_sequence(
    mv,
    setup,
    pcol,
    out_u16,
    out_u8,
    nb,
    d4_pt,
    dy8,
    dx8,
    dy24,
    dx24,
    perm8,
    perm24,
    rel24_lut,
    inv_perm24,
    p3_lut,
):
    """Extract per-own-move board-state sequence into out_u16[:L, 5] & out_u8[:L, 15].
    Returns valid_len (int32 <= L).
    """
    L_out = out_u16.shape[0]
    out_u16[:, :] = 0
    out_u8[:, :] = 0

    L = len(mv)
    if L == 0:
        return 0

    board = np.zeros(361, np.int8)
    stack = np.empty(361, np.int32)
    mark = np.zeros(361, np.int64)
    stamp = 0
    for i in range(len(setup)):
        board[setup[i]] = 2

    own_col = pcol + 1  # 1 or 2
    opp_col = 3 - own_col

    open_sym = BE._canonical_opening_sym(mv, d4_pt)

    prev_opp = -1
    prev_own = -1
    prev_ko = -1
    opp_cap_prev = False
    opp_put_own_atari = False
    prev_own_quad = -1

    dig8_2 = np.empty(8, np.int64)
    dig8_lib = np.empty(8, np.int64)
    dig24 = np.empty(24, np.int64)

    own_idx = 0
    for t in range(L):
        if own_idx >= L_out:
            break
        m = mv[t]
        col = 1 + (m >> 9)
        p = m & 511
        mine = (col - 1) == pcol

        if not mine:
            if p < 361 and board[p] == 0:
                cap, stamp, ko = BE._play(board, p, col, stack, mark, stamp, nb)
                opp_cap_prev = cap > 0
                prev_ko = ko
                # Check if opponent move put an adjacent own group into atari
                opp_put_own_atari = False
                for k in range(4):
                    r = nb[p, k]
                    if r < 0:
                        break
                    if board[r] == own_col:
                        stamp += 1
                        _, libs = BE._group_libs(board, r, stack, mark, stamp, nb)
                        if libs == 1:
                            opp_put_own_atari = True
                            break
                prev_opp = p
            else:
                opp_cap_prev = False
                prev_ko = -1
                opp_put_own_atari = False
                prev_opp = -1
            continue

        # Own move -> emit sequence step own_idx
        ply_n = (t * 255) // 300 if t < 300 else 255

        if p >= 361 or board[p] != 0:
            # Pass (or rare illegal)
            out_u16[own_idx, 0] = 0
            out_u16[own_idx, 1] = 0
            out_u16[own_idx, 2] = 0
            out_u16[own_idx, 3] = 0
            out_u16[own_idx, 4] = 362
            out_u8[own_idx, 0] = 147
            out_u8[own_idx, 1] = 147
            out_u8[own_idx, 2] = ply_n
            out_u8[own_idx, 3] = 10
            out_u8[own_idx, 4] = 19
            out_u8[own_idx, 5] = 19
            out_u8[own_idx, 14] = (128 | (64 if opp_cap_prev else 0))
            own_idx += 1
            prev_own = -1
            opp_cap_prev = False
            opp_put_own_atari = False
            continue

        y = p // 19
        x = p - y * 19

        # Canonical point & deltas
        pc = d4_pt[open_sym, p]
        yc = pc // 19
        xc = pc - yc * 19

        if prev_opp >= 0:
            popp_c = d4_pt[open_sym, prev_opp]
            py_opp_c = popp_c // 19
            px_opp_c = popp_c - py_opp_c * 19
            tok_d_opp = _encode_delta(yc, xc, py_opp_c, px_opp_c)
            dy_o = y - (prev_opp // 19)
            dx_o = x - (prev_opp % 19)
            ady_o = dy_o if dy_o >= 0 else -dy_o
            adx_o = dx_o if dx_o >= 0 else -dx_o
            d_opp_cheb = ady_o if ady_o > adx_o else adx_o
        else:
            tok_d_opp = 146
            d_opp_cheb = 19

        if prev_own >= 0:
            pown_c = d4_pt[open_sym, prev_own]
            py_own_c = pown_c // 19
            px_own_c = pown_c - py_own_c * 19
            tok_d_own = _encode_delta(yc, xc, py_own_c, px_own_c)
            dy_w = y - (prev_own // 19)
            dx_w = x - (prev_own % 19)
            ady_w = dy_w if dy_w >= 0 else -dy_w
            adx_w = dx_w if dx_w >= 0 else -dx_w
            d_own_cheb = ady_w if ady_w > adx_w else adx_w
        else:
            tok_d_own = 146
            d_own_cheb = 19

        # Edge line (0..9)
        ey = y if y < 18 - y else 18 - y
        ex = x if x < 18 - x else 18 - x
        eline = ey if ey < ex else ex

        # 3x3 neighborhood (2-bit exact + 3-bit liberty-aware)
        code8 = 0
        own3 = 0
        opp3 = 0
        has_diag_own = False
        for k in range(8):
            yy = y + dy8[k]
            xx = x + dx8[k]
            if yy < 0 or yy >= 19 or xx < 0 or xx >= 19:
                d2 = 3
                dl = 7
            else:
                q = yy * 19 + xx
                b = board[q]
                if b == 0:
                    d2 = 0
                    dl = 0
                elif b == own_col:
                    d2 = 1
                    own3 += 1
                    if dy8[k] != 0 and dx8[k] != 0:
                        has_diag_own = True
                    stamp += 1
                    _, libs = BE._group_libs(board, q, stack, mark, stamp, nb)
                    dl = 1 if libs == 1 else (2 if libs == 2 else 3)
                else:
                    d2 = 2
                    opp3 += 1
                    stamp += 1
                    _, libs = BE._group_libs(board, q, stack, mark, stamp, nb)
                    dl = 4 if libs == 1 else (5 if libs == 2 else 6)
            dig8_2[k] = d2
            dig8_lib[k] = dl
            code8 = (code8 << 2) | d2

        p3_exact = p3_lut[code8] + 1  # 1..8584

        # D4-canonical liberty-aware 3x3
        best_lib = np.int64(1 << 60)
        for f in range(8):
            c = np.int64(0)
            for k in range(8):
                c = (c << 3) | dig8_lib[perm8[f, k]]
            if c < best_lib:
                best_lib = c
        p3_lib_tok = int(BE._mix64(best_lib) & np.uint64(8191)) + 1

        # Joint D4-canonical 3x3 + opponent last move in 5x5
        rel_last = 24  # tenuki / none
        if prev_opp >= 0:
            dy_l = (prev_opp // 19) - y
            dx_l = (prev_opp % 19) - x
            if -2 <= dy_l <= 2 and -2 <= dx_l <= 2:
                rel_last = rel24_lut[(dy_l + 2) * 5 + (dx_l + 2)]
        best_last = np.int64(1 << 60)
        for f in range(8):
            c = np.int64(0)
            for k in range(8):
                c = (c << 2) | dig8_2[perm8[f, k]]
            r_tr = inv_perm24[f, rel_last] if rel_last < 24 else 24
            c = (c << 5) | r_tr
            if c < best_last:
                best_last = c
        p3_last_tok = int(BE._mix64(best_last) & np.uint64(4095)) + 1

        # 5x5 neighborhood + D4-canonical 5x5
        own5 = 0
        opp5 = 0
        has_keima_own = False
        for k in range(24):
            yy = y + dy24[k]
            xx = x + dx24[k]
            if yy < 0 or yy >= 19 or xx < 0 or xx >= 19:
                d2 = 3
            else:
                b = board[yy * 19 + xx]
                if b == 0:
                    d2 = 0
                elif b == own_col:
                    d2 = 1
                    own5 += 1
                    ady_k = dy24[k] if dy24[k] >= 0 else -dy24[k]
                    adx_k = dx24[k] if dx24[k] >= 0 else -dx24[k]
                    if (ady_k == 2 and adx_k == 1) or (ady_k == 1 and adx_k == 2):
                        has_keima_own = True
                else:
                    d2 = 2
                    opp5 += 1
            dig24[k] = d2
        best5 = np.int64(1 << 60)
        for f in range(8):
            c = np.int64(0)
            for k in range(24):
                c = (c << 2) | dig24[perm24[f, k]]
            if c < best5:
                best5 = c
        p5_tok = int(BE._mix64(best5) & np.uint64(8191)) + 1

        # Pre-move orthogonal distinct group analysis
        n_own_adj, n_own_atari, _, stamp = BE._count_distinct_ortho_groups(
            board, p, own_col, stack, mark, stamp, nb
        )
        n_opp_adj, _, _, stamp = BE._count_distinct_ortho_groups(
            board, p, opp_col, stack, mark, stamp, nb
        )

        # Shape motifs before playing
        is_contact = n_opp_adj >= 1
        is_cut = n_opp_adj >= 2
        is_connect = n_own_adj >= 2
        is_hane = is_contact and has_diag_own and (n_own_adj == 0)
        is_kosumi_keima = (n_own_adj == 0) and (n_opp_adj == 0) and (has_diag_own or has_keima_own)
        is_empty_tri = _check_empty_tri(board, y, x, own_col)
        is_save_atari = n_own_atari > 0
        is_ignore_atari = opp_put_own_atari and (not is_save_atari) and (d_opp_cheb > 3)

        # Play move on 19x19 board
        cap, stamp, ko = BE._play(board, p, own_col, stack, mark, stamp, nb)

        # Post-move group libs & size
        if board[p] == own_col:
            stamp += 1
            grp_sz, libs_after = BE._group_libs(board, p, stack, mark, stamp, nb)
        else:
            grp_sz = 0
            libs_after = 0

        # Count adjacent opponent groups now in atari (1 liberty)
        opp_atari_cnt = 0
        seen_r = np.full(4, -1, np.int32)
        n_seen = 0
        for k in range(4):
            r = nb[p, k]
            if r < 0:
                break
            if board[r] == opp_col:
                stamp += 1
                ns_o, libs_o = BE._group_libs(board, r, stack, mark, stamp, nb)
                if libs_o == 1:
                    mn = stack[0]
                    for j in range(1, ns_o):
                        if stack[j] < mn:
                            mn = stack[j]
                    dup = False
                    for j in range(n_seen):
                        if seen_r[j] == mn:
                            dup = True
                            break
                    if not dup:
                        seen_r[n_seen] = mn
                        n_seen += 1
                        opp_atari_cnt += 1

        is_self_atari = (libs_after == 1) and (cap == 0)
        is_ko_move = (ko >= 0) or (prev_ko >= 0)
        is_tenuki = (prev_opp >= 0) and (d_opp_cheb > 6)
        quad = (0 if yc < 9 else 2) + (0 if xc < 9 else 1)
        is_quad_sw = (prev_own_quad >= 0) and (quad != prev_own_quad)

        flags_a = (
            (1 if cap > 0 else 0)
            | (2 if opp_atari_cnt > 0 else 0)
            | (4 if is_self_atari else 0)
            | (8 if is_ko_move else 0)
            | (16 if is_save_atari else 0)
            | (32 if is_ignore_atari else 0)
            | (64 if is_tenuki else 0)
            | (128 if is_quad_sw else 0)
        )
        flags_b = (
            (1 if is_hane else 0)
            | (2 if is_cut else 0)
            | (4 if is_connect else 0)
            | (8 if is_empty_tri else 0)
            | (16 if is_contact else 0)
            | (32 if is_kosumi_keima else 0)
            | (64 if opp_cap_prev else 0)
        )

        # Write compact tensors
        out_u16[own_idx, 0] = p3_exact
        out_u16[own_idx, 1] = p3_lib_tok
        out_u16[own_idx, 2] = p3_last_tok
        out_u16[own_idx, 3] = p5_tok
        out_u16[own_idx, 4] = pc + 1

        out_u8[own_idx, 0] = tok_d_opp
        out_u8[own_idx, 1] = tok_d_own
        out_u8[own_idx, 2] = ply_n
        out_u8[own_idx, 3] = eline
        out_u8[own_idx, 4] = d_opp_cheb if d_opp_cheb <= 19 else 19
        out_u8[own_idx, 5] = d_own_cheb if d_own_cheb <= 19 else 19
        out_u8[own_idx, 6] = libs_after if libs_after <= 16 else 16
        out_u8[own_idx, 7] = grp_sz if grp_sz <= 32 else 32
        out_u8[own_idx, 8] = (cap if cap <= 15 else 15) * 16 + (opp_atari_cnt if opp_atari_cnt <= 15 else 15)
        out_u8[own_idx, 9] = (n_own_adj if n_own_adj <= 4 else 4) * 16 + (n_opp_adj if n_opp_adj <= 4 else 4)
        out_u8[own_idx, 10] = own3 * 16 + opp3
        out_u8[own_idx, 11] = own5
        out_u8[own_idx, 12] = opp5
        out_u8[own_idx, 13] = flags_a
        out_u8[own_idx, 14] = flags_b

        own_idx += 1
        prev_own = p
        prev_own_quad = quad
        prev_ko = ko
        opp_cap_prev = False
        opp_put_own_atari = False

    return own_idx


_G = {}


def _init_worker(moves_path, offs_path, scol, hd):
    _G["moves"] = np.load(moves_path, mmap_mode="r")
    _G["offs"] = np.load(offs_path)
    _G["scol"] = scol
    _G["hd"] = hd


def _work_chunk(games):
    moves = _G["moves"]
    offs = _G["offs"]
    scol = _G["scol"]
    hd = _G["hd"]
    n = len(games)
    u16 = np.empty((n, SEQ_LEN, N_TOK_U16), np.uint16)
    u8 = np.empty((n, SEQ_LEN, N_FEAT_U8), np.uint8)
    vlen = np.empty(n, np.uint16)
    for i, g in enumerate(games):
        a, b = int(offs[g]), int(offs[g + 1])
        mv = np.asarray(moves[a:b], dtype=np.uint16)
        vlen[i] = extract_game_sequence(
            mv, BE.SETUP_MAP.get(int(hd[g]), BE.EMPTY_SETUP), int(scol[g]),
            u16[i], u8[i],
            BE.NB, BE.D4_PT, BE.DY8, BE.DX8, BE.DY24, BE.DX24,
            BE.PERM8, BE.PERM24, BE.REL24_LUT, BE.INV_PERM24, BE.P3_LUT,
        )
    return u16, u8, vlen


def extract_from_arrays(games, moves, offs, scol, hd):
    n = len(games)
    u16 = np.empty((n, SEQ_LEN, N_TOK_U16), np.uint16)
    u8 = np.empty((n, SEQ_LEN, N_FEAT_U8), np.uint8)
    vlen = np.empty(n, np.uint16)
    for i, g in enumerate(games):
        a, b = int(offs[g]), int(offs[g + 1])
        mv = np.asarray(moves[a:b], dtype=np.uint16)
        vlen[i] = extract_game_sequence(
            mv, BE.SETUP_MAP.get(int(hd[g]), BE.EMPTY_SETUP), int(scol[g]),
            u16[i], u8[i],
            BE.NB, BE.D4_PT, BE.DY8, BE.DX8, BE.DY24, BE.DX24,
            BE.PERM8, BE.PERM24, BE.REL24_LUT, BE.INV_PERM24, BE.P3_LUT,
        )
    return u16, u8, vlen


def select_color_balanced_nonval(player, scol, is_val_player, cap=46, seed=42):
    """Select up to `cap` games per non-val player, balancing Black and White games!
    Strictly verifies 0 overlap with val_players!
    """
    all_tr = np.flatnonzero(~is_val_player[player])
    assert not is_val_player[player[all_tr]].any(), "TRAIN/VAL LEAKAGE DETECTED!"

    rng = np.random.default_rng(seed)
    tr_pl = player[all_tr]
    o = np.argsort(tr_pl, kind="stable")
    all_tr_s = all_tr[o]
    pl_s = tr_pl[o]
    _, st, cnt = np.unique(pl_s, return_index=True, return_counts=True)

    half = cap // 2
    keep = []
    for s_i, c_i in zip(st, cnt):
        gs = all_tr_s[s_i:s_i + c_i]
        if c_i <= cap:
            keep.append(gs)
        else:
            cs = scol[gs]
            gb = gs[cs == 0]
            gw = gs[cs == 1]
            nb = min(len(gb), half)
            nw = min(len(gw), half)
            # Fill remaining up to cap from whichever color has surplus
            rem = cap - nb - nw
            if rem > 0:
                if len(gb) - nb > 0:
                    add_b = min(len(gb) - nb, rem)
                    nb += add_b
                    rem -= add_b
                if rem > 0 and len(gw) - nw > 0:
                    add_w = min(len(gw) - nw, rem)
                    nw += add_w
            sel = []
            if nb > 0:
                sel.append(rng.choice(gb, nb, replace=False))
            if nw > 0:
                sel.append(rng.choice(gw, nw, replace=False))
            keep.append(np.concatenate(sel))
    tr_games = np.sort(np.concatenate(keep))
    assert not is_val_player[player[tr_games]].any(), "TRAIN/VAL LEAKAGE AFTER SUBSAMPLE!"
    return tr_games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=46, help="Max games per non-val player (color-balanced)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out_dir", default=os.path.join(REPO_ROOT, "work/.cache/exp-tactical-seq"))
    ap.add_argument("--proc_dir", default=os.path.join(REPO_ROOT, "work/.cache/exp-stylometry/data/proc"))
    ap.add_argument("--val_meta", default=os.path.join(REPO_ROOT, "work/.cache/exp-stylometry/stylo_feats/dense_meta.npz"))
    ap.add_argument("--test_pkl", default=os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full/test_assets/test.pkl"))
    ap.add_argument("--skip_train", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

    # Warm up Numba JIT before spawning worker pool
    _d_u16 = np.empty((SEQ_LEN, N_TOK_U16), np.uint16)
    _d_u8 = np.empty((SEQ_LEN, N_FEAT_U8), np.uint8)
    extract_game_sequence(
        np.array([60, 512 + 300, 61, 512 + 299], np.uint16),
        BE.EMPTY_SETUP, 0, _d_u16, _d_u8,
        BE.NB, BE.D4_PT, BE.DY8, BE.DX8, BE.DY24, BE.DX24,
        BE.PERM8, BE.PERM24, BE.REL24_LUT, BE.INV_PERM24, BE.P3_LUT,
    )
    say("Numba JIT warmed up.")

    meta = np.load(os.path.join(args.proc_dir, "meta.npz"))
    player = meta["player"]
    color = meta["color"]
    hd = meta["hd"]
    scol = sgf_color(color, hd)
    val_pkl = pickle.load(open(os.path.join(args.proc_dir, "val.pkl"), "rb"))
    is_val_player = np.zeros(int(player.max()) + 1, bool)
    is_val_player[val_pkl["val_players"]] = True

    dm_val = np.load(args.val_meta)
    val_games = dm_val["val_games"]
    assert is_val_player[player[val_games]].all(), "val_games must be 100% val players!"

    # 1. Extract test (pub2 + priv2 = 14,200 games)
    T = pickle.load(open(args.test_pkl, "rb"))
    id2_pools = [p for p in T["pools"] if p["kind"] == "id2"]
    id2_games = np.unique(np.concatenate([np.concatenate(p["cand"] + [g for _, g in p["q"]]) for p in id2_pools]))
    say(f"Extracting {len(id2_games)} test (pub2/priv2) games...")
    t_u16, t_u8, t_vlen = extract_from_arrays(id2_games, T["moves"], T["offs"], T["scol"], T["hd"])
    np.save(os.path.join(args.out_dir, "test_u16.npy"), t_u16)
    np.save(os.path.join(args.out_dir, "test_u8.npy"), t_u8)
    np.savez(
        os.path.join(args.out_dir, "test_meta.npz"),
        id2_games=id2_games, vlen=t_vlen, scol=T["scol"][id2_games], hd=T["hd"][id2_games],
    )
    say(f"Test extracted: mean_vlen={t_vlen.mean():.2f}, p90={np.percentile(t_vlen, 90):.0f}")

    # 2. Extract val (41,347 games)
    moves_path = os.path.join(args.proc_dir, "moves.npy")
    offs_path = os.path.join(args.proc_dir, "offs.npy")
    say(f"Extracting {len(val_games)} val games with {args.workers} workers...")
    chunks_val = np.array_split(val_games, args.workers * 4)
    with Pool(args.workers, initializer=_init_worker, initargs=(moves_path, offs_path, scol, hd)) as pool:
        res_v = pool.map(_work_chunk, chunks_val)
    v_u16 = np.concatenate([r[0] for r in res_v], axis=0)
    v_u8 = np.concatenate([r[1] for r in res_v], axis=0)
    v_vlen = np.concatenate([r[2] for r in res_v], axis=0)
    del res_v
    np.save(os.path.join(args.out_dir, "val_u16.npy"), v_u16)
    np.save(os.path.join(args.out_dir, "val_u8.npy"), v_u8)
    np.savez(
        os.path.join(args.out_dir, "val_meta.npz"),
        val_games=val_games, vlen=v_vlen, player=player[val_games],
        scol=scol[val_games], hd=hd[val_games],
    )
    say(f"Val extracted: mean_vlen={v_vlen.mean():.2f} (val_hd0 mean={v_vlen[hd[val_games]==0].mean():.2f})")

    # Parity audit: test vs val_hd0
    m_hd0 = hd[val_games] == 0
    parity = dict(
        test_n=int(len(id2_games)),
        val_hd0_n=int(m_hd0.sum()),
        test_mean_vlen=float(t_vlen.mean()),
        val_hd0_mean_vlen=float(v_vlen[m_hd0].mean()),
        test_scol_white=float(T["scol"][id2_games].mean()),
        val_hd0_scol_white=float(scol[val_games][m_hd0].mean()),
        test_p3_nonzero=float((t_u16[:, :, 0] > 0).mean()),
        val_hd0_p3_nonzero=float((v_u16[m_hd0, :, 0] > 0).mean()),
        test_cap_rate=float(((t_u8[:, :, 13] & 1) > 0).sum() / max(int(t_vlen.sum()), 1)),
        val_hd0_cap_rate=float(((v_u8[m_hd0, :, 13] & 1) > 0).sum() / max(int(v_vlen[m_hd0].sum()), 1)),
        test_tenuki_rate=float(((t_u8[:, :, 13] & 64) > 0).sum() / max(int(t_vlen.sum()), 1)),
        val_hd0_tenuki_rate=float(((v_u8[m_hd0, :, 13] & 64) > 0).sum() / max(int(v_vlen[m_hd0].sum()), 1)),
        test_contact_rate=float(((t_u8[:, :, 14] & 16) > 0).sum() / max(int(t_vlen.sum()), 1)),
        val_hd0_contact_rate=float(((v_u8[m_hd0, :, 14] & 16) > 0).sum() / max(int(v_vlen[m_hd0].sum()), 1)),
    )
    say("Test vs val_hd0 parity:", json.dumps(parity, indent=2))
    del v_u16, v_u8, t_u16, t_u8
    gc.collect()

    # 3. Extract color-balanced non-val training set (~250k games across all 7,207 non-val players)
    if not args.skip_train:
        tr_games = select_color_balanced_nonval(player, scol, is_val_player, cap=args.cap, seed=42)
        tr_players = player[tr_games]
        n_overlap = int(len(set(tr_players.tolist()) & set(val_pkl["val_players"].tolist())))
        assert n_overlap == 0, f"OVERLAP={n_overlap}!"
        say(f"Extracting {len(tr_games)} color-balanced non-val train games ({len(np.unique(tr_players))} players, white={scol[tr_games].mean():.3f}, overlap={n_overlap})...")

        # Stream-write directly to memmap .npy files to keep peak RAM < 2 GB!
        N_tr = len(tr_games)
        mm_u16 = np.lib.format.open_memmap(
            os.path.join(args.out_dir, "tr_u16.npy"), mode="w+", dtype=np.uint16, shape=(N_tr, SEQ_LEN, N_TOK_U16)
        )
        mm_u8 = np.lib.format.open_memmap(
            os.path.join(args.out_dir, "tr_u8.npy"), mode="w+", dtype=np.uint8, shape=(N_tr, SEQ_LEN, N_FEAT_U8)
        )
        tr_vlen = np.empty(N_tr, np.uint16)

        batch_sz = 32768
        with Pool(args.workers, initializer=_init_worker, initargs=(moves_path, offs_path, scol, hd)) as pool:
            for start in range(0, N_tr, batch_sz):
                end = min(start + batch_sz, N_tr)
                sub_chunks = np.array_split(tr_games[start:end], args.workers * 2)
                res_b = pool.map(_work_chunk, sub_chunks)
                pos = start
                for r_u16, r_u8, r_vl in res_b:
                    m = len(r_vl)
                    mm_u16[pos:pos + m] = r_u16
                    mm_u8[pos:pos + m] = r_u8
                    tr_vlen[pos:pos + m] = r_vl
                    pos += m
                del res_b
                say(f"  train extracted {end}/{N_tr} ({100.0 * end / N_tr:.1f}%)")
        mm_u16.flush()
        mm_u8.flush()
        del mm_u16, mm_u8
        np.savez(
            os.path.join(args.out_dir, "tr_meta.npz"),
            tr_games=tr_games, vlen=tr_vlen, player=tr_players,
            scol=scol[tr_games], hd=hd[tr_games],
        )
        parity["train_n"] = int(N_tr)
        parity["train_n_players"] = int(len(np.unique(tr_players)))
        parity["train_val_player_overlap"] = n_overlap
        parity["train_mean_vlen"] = float(tr_vlen.mean())
        parity["train_scol_white"] = float(scol[tr_games].mean())

    with open(os.path.join(args.out_dir, "extract_audit.json"), "w") as f:
        json.dump(parity, f, indent=2)
    say(f"Extraction DONE! Saved audit -> {os.path.join(args.out_dir, 'extract_audit.json')}")


if __name__ == "__main__":
    main()
