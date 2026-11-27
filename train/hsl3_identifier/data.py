"""HSL3 input rows: compact caches -> per-row feature arrays -> padded batches.

Compact cache PREFIX (one side of a set of games; built by external/humansl/build_cache.py or aicup_go.prepare.move_caches):
  PREFIX_g.npy int64 [G] game ids, PREFIX_off.npy [G + 1] row offsets, PREFIX_t.npy int16 [R] turn of each row,
  PREFIX_x.npy float16 [R, 30] HumanSL numbers (absent for move-only caches).
Shape codes: runs/HSL3/extra_{train,test}.npz (aicup_go.prepare.shape_codes), indexed by moves offset + turn.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from aicup_go.games import N_TRAIN_GAMES, game_fold
from aicup_go.paths import path

SHAPE_KEYS = ("pat3", "pat12", "tact")
NO_POINT = 361        # "no previous move" point id
NO_DELTA = 1369       # "no displacement" id
NO_TACT = 64          # "no opponent move" tact id


def load_shape_codes(src: str):
    """-> (dict pat3 / pat12 / tact flat arrays, npat3) of runs/HSL3/extra_<src>.npz."""
    EX = np.load(path("shape_codes", src=src))
    return {k: EX[k] for k in SHAPE_KEYS}, int(EX["npat3"])


def row_feats(gid, cnt, T, moves, moffs, EX):
    """Integer features of every cache row -> (I int16 [R, 8], mover int8 [R]).

    Rows are the cnt[i] moves (turns T) of game gid[i], in order.  Columns: point (361 = pass), turn (clipped to 400), pat3, pat12, tact of
    the move, tact of the opponent's previous move, displacement from the opponent's previous move, displacement from the own previous
    move (37 x 37 grid, 1369 = none).  mover = colour that played the row (from moves.npy)."""
    grow = np.repeat(gid, cnt); t = T.astype(np.int64); base = moffs[grow] + t; mv = np.asarray(moves[base]) if len(base) < 5_000_000 else np.take(moves, base)
    I = np.zeros((len(t), 8), np.int16); pt = (mv & 511).astype(np.int64); I[:, 0] = np.minimum(pt, NO_POINT); I[:, 1] = np.minimum(t, 400)
    p1 = np.where(t >= 1, np.take(moves, np.maximum(base - 1, 0)) & 511, NO_POINT).astype(np.int64); p2 = np.where(t >= 2, np.take(moves, np.maximum(base - 2, 0)) & 511, NO_POINT).astype(np.int64)
    def delta(p, q): return np.where((q < 361) & (p < 361), (p // 19 - q // 19 + 18) * 37 + (p % 19 - q % 19 + 18), NO_DELTA)
    I[:, 2] = np.take(EX["pat3"], base); I[:, 3] = np.take(EX["pat12"], base); I[:, 4] = np.take(EX["tact"], base)
    I[:, 5] = np.where(t >= 1, np.take(EX["tact"], np.maximum(base - 1, 0)), NO_TACT); I[:, 6] = delta(pt, p1); I[:, 7] = delta(pt, p2)
    return I, (mv >> 9).astype(np.int8)


def load_training_cache(cache_names, nohsl: bool):
    """Concatenate several caches (runs/HSL3/cache/<name>) of training games; a game already seen in an earlier cache and test-range ids
    (>= 1,000,000) are dropped.  -> gid int64 [G], cnt int64 [G], T int16 [R], X float16 [R, 30] (or a [R, 1] zero placeholder)."""
    G, CNT, T, X = [], [], [], []; seen = np.zeros(0, np.int64)
    for nm in cache_names:
        pre = path("hsl3_cache", name=nm)
        g = np.load(pre + "_g.npy"); off = np.load(pre + "_off.npy"); cnt = np.diff(off); new = (g < N_TRAIN_GAMES) & ~np.isin(g, seen); rm = np.repeat(new, cnt)
        t = np.load(pre + "_t.npy", mmap_mode="r"); hasx = os.path.exists(pre + "_x.npy") and not nohsl
        x = np.load(pre + "_x.npy", mmap_mode="r") if hasx else np.zeros((len(t), 1), np.float16)
        if new.all(): T.append(np.load(pre + "_t.npy")); X.append(np.load(pre + "_x.npy") if hasx else x)
        else: T.append(np.asarray(t)[rm]); X.append(np.asarray(x)[rm])
        G.append(g[new]); CNT.append(cnt[new]); seen = np.concatenate([seen, g[new]]); print(nm, "games", int(new.sum()), "rows", int(rm.sum()), flush=True)
    gid = np.concatenate(G).astype(np.int64); cnt = np.concatenate(CNT).astype(np.int64); T = np.concatenate(T); X = np.concatenate(X) if len(X) > 1 else X[0]
    return gid, cnt, T, X


def load_embed_cache(prefix: str, nohsl: bool, src: str, gamefold=None):
    """One cache for embedding.  gamefold = (k, K) keeps the games of game fold k; for src 'train' ids >= 1,000,000 are dropped.
    -> gid int64 [G], off int64 [G + 1], T int16 [R], X float16 [R, 30] or [R, 1] zeros."""
    gid = np.load(prefix + "_g.npy").astype(np.int64); off = np.load(prefix + "_off.npy"); T = np.load(prefix + "_t.npy")
    X = np.load(prefix + "_x.npy") if (os.path.exists(prefix + "_x.npy") and not nohsl) else np.zeros((len(T), 1), np.float16)

    def keep(k):
        rm = np.repeat(k, np.diff(off)); return gid[k], T[rm], X[rm], np.r_[0, np.cumsum(np.diff(off)[k])]
    if gamefold is not None:
        gid, T, X, off = keep(game_fold(gid, gamefold[1]) == gamefold[0])
    if src == "train":
        k = gid < N_TRAIN_GAMES
        if not k.all(): gid, T, X, off = keep(k)
    return gid, off, T, X


class GameRows:
    """Row tensors of a set of games with a padded-batch gather.
    X [R, F] float16, I [R, 8] int16, off [G] start row, lens [G] = min(rows, L), col / hd [G] int64 per-game inputs, gf [G, gdim] or None."""

    def __init__(s, X, I, off, lens, col, hd, L, gf=None):
        s.Xt = torch.from_numpy(X); s.It = torch.from_numpy(I); s.off_t = torch.from_numpy(off); s.len_t = torch.from_numpy(lens)
        s.ar = torch.arange(L); s.R = len(I); s.col_g = torch.from_numpy(col); s.hd_g = torch.from_numpy(hd); s.gf = gf

    def fetch(s, gi):
        """gi: LongTensor of game positions -> (x [B, Lb, F], I [B, Lb, 8], n [B], col [B], hd [B], gf [B, gdim] or None) on the CPU,
        Lb = the longest game of the batch."""
        n = s.len_t[gi]; rows = (s.off_t[gi][:, None] + s.ar[None]).clamp_(max=s.R - 1); Lb = int(n.max())
        rows = rows[:, :Lb]; return s.Xt[rows], s.It[rows], n, s.col_g[gi], s.hd_g[gi], (s.gf[gi] if s.gf is not None else None)


def autocast(dev: str):
    """bfloat16 autocast on the device type of dev ('cuda', 'cuda:1', 'cpu')."""
    return torch.autocast(torch.device(dev).type, dtype=torch.bfloat16)


def embed_rows(net, rows: GameRows, idx, dev: str, emb_dim: int, bs: int = 512):
    """Embeddings of the games idx (int array of positions in rows), batches of games sorted by length.
    -> (E float16 [len(idx), emb_dim], RL float16 [len(idx), 10] rank log-probabilities)."""
    net.eval(); E = np.zeros((len(idx), emb_dim), np.float16); RL = np.zeros((len(idx), 10), np.float16)
    o = np.argsort(rows.len_t.numpy()[idx], kind="stable"); it = torch.from_numpy(np.asarray(idx))
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = o[i:i + bs]; x, I_, n, c, h, gf = rows.fetch(it[j])
            x, I_, n, c, h = x.to(dev), I_.to(dev), n.to(dev), c.to(dev), h.to(dev); valid = torch.arange(x.shape[1], device=dev)[None] < n[:, None]
            with autocast(dev): e, r = net(x, I_, valid, c, h, gf.to(dev) if gf is not None else None)
            E[j] = e.cpu().numpy(); RL[j] = F.log_softmax(r, -1).cpu().numpy()
    return E, RL


def cap_vram(dev: str, gb: float):
    """Per-process CUDA memory cap (fraction of the device, at most 95 %); no-op on the CPU."""
    if torch.device(dev).type == "cuda":
        k = torch.device(dev).index or 0
        torch.cuda.set_per_process_memory_fraction(min(0.95, gb * 2**30 / torch.cuda.get_device_properties(k).total_memory), k)
