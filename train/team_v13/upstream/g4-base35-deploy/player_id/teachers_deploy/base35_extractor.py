#!/usr/bin/env python3
"""Exact base35 (35 Leela Zero teachers) target + opponent 1610d feature extractor.

Reproduces strength_predict/annotate.py + strength_predict/aggregate.py bit-for-bit
on player_id/prep.py uint16 move arrays (converting y*19+x -> (18-y)*19+x for gofeat),
extracting BOTH target-player (805d) and opponent-player (805d) features in a single
GPU pass over all moves of each game.

Uses BN-folded sequential LZPolicy (groups=1 keeps cuDNN Winograd 3x3 kernels and
low <1.2 GiB VRAM footprint) with optional channels_last memory format.
"""
import gzip
import json
from pathlib import Path

import numba as nb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PHASES = [(0, 60), (61, 150), (151, 10 ** 6)]
STATS_CORE = [
    "a", "la", "las", "lr", "top1", "la_p1", "la_p2", "la_p3",
    "q", "lq", "lqs", "pn", "qn", "v", "vs", "v_p1", "v_p2", "v_p3",
    "dv", "adv", "vrel",
]
STATS_ALL = STATS_CORE + ["sm", "smq"]
PASS = 361

# Exact neighbor table from strength_predict/gofeat.py
_nb = np.full((361, 4), -1, np.int32)
for _p in range(361):
    _r, _c = divmod(_p, 19)
    _k = 0
    for _q in (
        (_p - 19) if _r > 0 else -1,
        (_p + 19) if _r < 18 else -1,
        (_p - 1) if _c > 0 else -1,
        (_p + 1) if _c < 18 else -1,
    ):
        if _q >= 0:
            _nb[_p, _k] = _q
            _k += 1
NEIGH = _nb


@nb.njit(cache=True)
def _flood(board, start, color, mark, stamp, stack, out):
    n = 0
    top = 0
    stack[top] = start
    top += 1
    mark[start] = stamp
    lib = False
    while top > 0:
        top -= 1
        p = stack[top]
        out[n] = p
        n += 1
        for j in range(4):
            q = NEIGH[p, j]
            if q < 0:
                break
            v = board[q]
            if v == 0:
                lib = True
            elif v == color and mark[q] != stamp:
                mark[q] = stamp
                stack[top] = q
                top += 1
    return n, lib


@nb.njit(cache=True)
def replay_gofeat(acts):
    """Replay alternating B(+1)/W(-1) gofeat acts (0..360=(18-y)*19+x, 361=pass)."""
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
        c = 1 if (i & 1) == 0 else -1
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
def build_all_move_planes(boards):
    """Build [n, 18, 361] uint8 Leela Zero input planes for every move 0..n-1."""
    n = boards.shape[0] - 1
    x = np.zeros((n, 18, 361), np.uint8)
    for k in range(n):
        turn = 1 if (k & 1) == 0 else -1
        for h in range(8):
            kk = k - h
            if kk < 0:
                break
            for p in range(361):
                v = boards[kk, p]
                if v == turn:
                    x[k, h, p] = 1
                elif v == -turn:
                    x[k, 8 + h, p] = 1
        if turn == 1:
            for p in range(361):
                x[k, 16, p] = 1
        else:
            for p in range(361):
                x[k, 17, p] = 1
    return x


def prep_moves_to_gofeat_acts(moves_u16):
    """Convert player_id/prep.py uint16 moves (color*512 + y*19 + x) -> gofeat acts ((18-y)*19 + x)."""
    pts = (moves_u16 & 511).astype(np.int32)
    y = pts // 19
    x = pts % 19
    return np.where(pts < 361, (18 - y) * 19 + x, PASS).astype(np.int16)


def prepare_games_all_moves(game_ids, moves, offs):
    """Build concatenated planes for ALL moves of game_ids."""
    xs, gids, plies, actions, is_black = [], [], [], [], []
    for g in game_ids:
        mv = moves[offs[g]:offs[g + 1]]
        acts = prep_moves_to_gofeat_acts(mv)
        boards, illegal = replay_gofeat(acts)
        if illegal:
            raise ValueError(f"illegal game {g}: {illegal}")
        x = build_all_move_planes(boards)
        n = len(acts)
        xs.append(x.reshape(n, 18, 19, 19))
        gids.append(np.full(n, g, np.int32))
        plies.append(np.arange(1, n + 1, dtype=np.int16))
        actions.append(acts)
        is_black.append((np.arange(n) % 2 == 0))
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(gids, axis=0),
        np.concatenate(plies, axis=0),
        np.concatenate(actions, axis=0),
        np.concatenate(is_black, axis=0),
    )


def _fold_conv_bn(arrays, inputs, outputs, kernel):
    """Fold (conv(x) - (mean - bias)) * (1/sqrt(var + 1e-5)) into (w_fused, b_fused)."""
    w, bias, mean, var = [a.astype(np.float64) for a in arrays]
    scale = 1.0 / np.sqrt(var + 1e-5)
    w_f = (w.reshape(outputs, inputs, kernel, kernel) * scale[:, None, None, None]).astype(np.float32)
    b_f = (-(mean - bias) * scale).astype(np.float32)
    return w_f, b_f


class FusedLZPolicy(nn.Module):
    """BN-folded Leela Zero policy+value network (exact FP32 parity, Winograd 3x3 enabled)."""

    def __init__(self, path, device="cuda:0", channels_last=True):
        super().__init__()
        with gzip.open(path, "rt") as f:
            version = f.readline().strip()
            if version not in ("1", "2"):
                raise ValueError(f"{path}: unsupported LZ version {version!r}")
            lines = f.readlines()
        blocks, remainder = divmod(len(lines) - 18, 8)
        if remainder or blocks < 0:
            raise ValueError(f"{path}: invalid LZ weights")
        self.version = int(version)
        self.blocks = blocks
        arrays = [np.array(line.split(), dtype=np.float32) for line in lines]
        channels = len(arrays[1])
        self.channels = channels

        def _reg_conv(name, arrs, ci, co, k):
            w, b = _fold_conv_bn(arrs, ci, co, k)
            wt = torch.from_numpy(w)
            if channels_last:
                wt = wt.to(memory_format=torch.channels_last)
            self.register_buffer(f"{name}_w", wt)
            self.register_buffer(f"{name}_b", torch.from_numpy(b))

        _reg_conv("in", arrays[:4], 18, channels, 3)
        head = 4 + blocks * 8
        for li, off in enumerate(range(4, head, 4)):
            _reg_conv(f"l{li}", arrays[off:off + 4], channels, channels, 3)
        _reg_conv("pc", arrays[head:head + 4], channels, 2, 1)
        self.register_buffer("pw", torch.from_numpy(arrays[head + 4].reshape(362, 722).copy()))
        self.register_buffer("pb", torch.from_numpy(arrays[head + 5].copy()))
        v = head + 6
        _reg_conv("vc", arrays[v:v + 4], channels, 1, 1)
        self.register_buffer("vw1", torch.from_numpy(arrays[v + 4].reshape(256, 361).copy()))
        self.register_buffer("vb1", torch.from_numpy(arrays[v + 5].copy()))
        self.register_buffer("vw2", torch.from_numpy(arrays[v + 6].reshape(1, 256).copy()))
        self.register_buffer("vb2", torch.from_numpy(arrays[v + 7].copy()))
        self.to(device).eval()

    @torch.inference_mode()
    def policy_and_value(self, features, fp16=False):
        def _body(feat):
            x = F.relu(F.conv2d(feat, self.in_w, self.in_b, padding=1), inplace=True)
            for bi in range(self.blocks):
                li = 2 * bi
                h = F.relu(F.conv2d(x, getattr(self, f"l{li}_w"), getattr(self, f"l{li}_b"), padding=1), inplace=True)
                h = F.conv2d(h, getattr(self, f"l{li + 1}_w"), getattr(self, f"l{li + 1}_b"), padding=1)
                x = F.relu(h + x, inplace=True)
            p = F.relu(F.conv2d(x, self.pc_w, self.pc_b), inplace=True).contiguous().flatten(1)
            logits = F.linear(p, self.pw, self.pb)
            v = F.relu(F.conv2d(x, self.vc_w, self.vc_b), inplace=True).contiguous().flatten(1)
            v = F.relu(F.linear(v, self.vw1, self.vb1), inplace=True)
            v = F.linear(v, self.vw2, self.vb2).squeeze(1)
            return logits, v

        if fp16:
            with torch.autocast("cuda", dtype=torch.float16):
                logits, v = _body(features)
            logits = logits.float()
            v = v.float()
        else:
            logits, v = _body(features)

        pol = F.softmax(logits, dim=1)
        val = (1.0 + torch.tanh(v)) * 0.5
        if self.version == 2:
            val = torch.where(features[:, 17, 0, 0] > 0.5, 1.0 - val, val)
        return pol, val


def load_base35_models(registry_path, models_dir, device="cuda:0", channels_last=True):
    reg = json.loads(Path(registry_path).read_text())
    by_id = {t["id"]: t for t in reg["teachers"]}
    ids = list(reg["feature_sets"]["f35"])
    models = []
    for tid in ids:
        p = Path(models_dir) / by_id[tid]["file"]
        if not p.is_file():
            raise FileNotFoundError(f"missing teacher weight {tid}: {p}")
        models.append(FusedLZPolicy(p, device=device, channels_last=channels_last))
    return ids, models


def base35_feature_names(teacher_ids):
    cols = []
    for k in STATS_ALL:
        for tid in teacher_ids:
            cols.append(f"{k}_{tid}")
    return cols


def _segmean(x, st, cnt):
    return np.add.reduceat(x, st, axis=0) / cnt[:, None]


def _phase_mean(x, mv, st):
    out = []
    for lo, hi in PHASES:
        w = ((mv >= lo) & (mv <= hi)).astype(np.float64)
        c = np.add.reduceat(w, st)
        s = np.add.reduceat(x * w[:, None], st, axis=0)
        out.append(np.where(c[:, None] > 0, s / np.maximum(c, 1)[:, None], np.nan))
    return out


def aggregate_side(g, mv, actual, maximum, value, expected_gids):
    """Exact replica of strength_predict/aggregate.py stats() + sm/smq -> [len(expected_gids), 23*35] float32."""
    o = np.lexsort((mv, g))
    g, mv = g[o], mv[o]
    p = np.clip(actual[o].astype(np.float64), 1e-6, 1.0)
    q = np.clip(maximum[o].astype(np.float64), 1e-6, 1.0)
    v = value[o].astype(np.float64)
    ug, st, cnt = np.unique(g, return_index=True, return_counts=True)
    lp, lq = np.log(p), np.log(q)
    R = {}
    R["a"] = _segmean(p, st, cnt)
    R["la"] = _segmean(lp, st, cnt)
    R["las"] = np.sqrt(np.maximum(_segmean(lp ** 2, st, cnt) - R["la"] ** 2, 0.0))
    R["lr"] = _segmean(lp - lq, st, cnt)
    R["top1"] = _segmean((p >= q - 1e-7).astype(np.float64), st, cnt)
    R["la_p1"], R["la_p2"], R["la_p3"] = _phase_mean(lp, mv, st)
    R["q"] = _segmean(q, st, cnt)
    R["lq"] = _segmean(lq, st, cnt)
    R["lqs"] = np.sqrt(np.maximum(_segmean(lq ** 2, st, cnt) - R["lq"] ** 2, 0.0))
    R["pn"] = _segmean(p / p.sum(1, keepdims=True), st, cnt)
    R["qn"] = _segmean(q / q.sum(1, keepdims=True), st, cnt)
    R["v"] = _segmean(v, st, cnt)
    R["vs"] = np.sqrt(np.maximum(_segmean(v ** 2, st, cnt) - R["v"] ** 2, 0.0))
    R["v_p1"], R["v_p2"], R["v_p3"] = _phase_mean(v, mv, st)
    dvv = np.diff(v, axis=0, prepend=v[:1])
    first = np.zeros(len(v), dtype=bool)
    first[st] = True
    dvv[first] = 0.0
    n1 = np.maximum(cnt - 1, 1)[:, None]
    R["dv"] = np.add.reduceat(dvv, st, axis=0) / n1
    R["adv"] = np.add.reduceat(np.abs(dvv), st, axis=0) / n1
    R["vrel"] = _segmean(v - v.mean(1, keepdims=True), st, cnt)

    blocks = [R[k].astype(np.float32) for k in STATS_CORE]
    for src in ("la", "lq"):
        L = R[src].astype(np.float32)
        z = np.exp(L - L.max(1, keepdims=True))
        z /= z.sum(1, keepdims=True)
        blocks.append(z.astype(np.float32))
    Fmat = np.concatenate(blocks, axis=1)

    pos = {int(gg): i for i, gg in enumerate(ug)}
    out = np.full((len(expected_gids), Fmat.shape[1]), np.nan, dtype=np.float32)
    nply = np.zeros(len(expected_gids), dtype=np.int32)
    for i, gg in enumerate(expected_gids):
        gi = pos.get(int(gg))
        if gi is not None:
            out[i] = Fmat[gi]
            nply[i] = int(cnt[gi])
    return out, nply


@torch.inference_mode()
def annotate_and_aggregate_chunk(
    game_ids, moves, offs, colors_01, models, device="cuda:0", batch=512, fp16=False, channels_last=True
):
    """Run all 35 BN-folded teachers on ALL moves of game_ids and return (F_target, F_opp, nply_t, nply_o, n_pos)."""
    x, gids, plies, actions, is_black = prepare_games_all_moves(game_ids, moves, offs)
    n_pos = len(x)
    n_t = len(models)
    actual = np.empty((n_pos, n_t), dtype=np.float32)
    maximum = np.empty((n_pos, n_t), dtype=np.float32)
    value = np.empty((n_pos, n_t), dtype=np.float32)

    for s in range(0, n_pos, batch):
        e = min(n_pos, s + batch)
        feat = torch.from_numpy(x[s:e]).to(device=device, dtype=torch.float32, non_blocking=True)
        if channels_last:
            feat = feat.to(memory_format=torch.channels_last)
        ix = torch.as_tensor(actions[s:e].astype(np.int64), device=device).unsqueeze(1)
        aa, mm, vv = [], [], []
        for m in models:
            pol, val = m.policy_and_value(feat, fp16=fp16)
            aa.append(pol.gather(1, ix))
            mm.append(pol.max(1, keepdim=True).values)
            vv.append(val[:, None])
        actual[s:e] = torch.cat(aa, dim=1).cpu().numpy()
        maximum[s:e] = torch.cat(mm, dim=1).cpu().numpy()
        value[s:e] = torch.cat(vv, dim=1).cpu().numpy()

    if (
        not (np.isfinite(actual).all() and np.isfinite(maximum).all() and np.isfinite(value).all())
        or np.any(actual > maximum + 1e-6)
        or np.any((value < -1e-6) | (value > 1.0 + 1e-6))
    ):
        raise ValueError("Non-finite or out-of-range teacher outputs detected!")

    target_is_black = (colors_01[gids] == 0)
    m_tgt = (is_black == target_is_black)
    m_opp = ~m_tgt

    F_tgt, nply_t = aggregate_side(gids[m_tgt], plies[m_tgt], actual[m_tgt], maximum[m_tgt], value[m_tgt], game_ids)
    F_opp, nply_o = aggregate_side(gids[m_opp], plies[m_opp], actual[m_opp], maximum[m_opp], value[m_opp], game_ids)
    return F_tgt, F_opp, nply_t, nply_o, n_pos
