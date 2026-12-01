#!/usr/bin/env python3
"""SGF CSVs -> compact arrays.

moves.npy   uint16, all games concatenated; value = color*512 + point (point 0..360 = y*19+x, 361 = pass)
offs.npy    int64, len = n_games+1
meta.npz    player (int32 index), rank (int8 0..9), color (int8 0=B 1=W), hd (int8), plus player id strings
Also usable as a library: parse_sgf(s) -> (uint16 moves, hd, setup stones)
"""
import os, re, sys, json, collections
import numpy as np
import pandas as pd
from multiprocessing import Pool

ROOT = os.path.abspath(os.environ.get("AICUP_GO_ROOT", "."))
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
MOVE_RE = re.compile(r";\s*([BW])\[([a-z]{0,2})\]")
HD_RE = re.compile(r"HD\[(\d+)\]")
SZ_RE = re.compile(r"SZ\[(\d+)")
AB_RE = re.compile(r"A([BW])((?:\[[a-s]{2}\])+)")
KEY_RE = re.compile(r"([A-Z]{1,2})\[")
PASS = 361


def parse_sgf(s):
    mv = MOVE_RE.findall(s)
    out = np.empty(len(mv), np.uint16)
    for i, (c, p) in enumerate(mv):
        if len(p) == 2 and p != "tt":
            pt = (ord(p[1]) - 97) * 19 + (ord(p[0]) - 97)
        else:
            pt = PASS
        out[i] = (512 if c == "W" else 0) + pt
    m = HD_RE.search(s)
    hd = int(m.group(1)) if m else 0
    setup = []
    for c, pts in AB_RE.findall(s):
        for p in re.findall(r"\[([a-s]{2})\]", pts):
            setup.append((512 if c == "W" else 0) + (ord(p[1]) - 97) * 19 + (ord(p[0]) - 97))
    return out, hd, np.array(setup, np.uint16)


def _work(chunk):
    res = []
    keys = collections.Counter()
    sz = collections.Counter()
    for s in chunk:
        mv, hd, setup = parse_sgf(s)
        res.append((mv, hd, setup))
        keys.update(set(KEY_RE.findall(s)))
        m = SZ_RE.search(s)
        sz[m.group(1) if m else "none"] += 1
    return res, keys, sz


def parse_many(sgfs, nproc=20, chunk=5000):
    chunks = [sgfs[i:i + chunk] for i in range(0, len(sgfs), chunk)]
    keys = collections.Counter(); sz = collections.Counter(); out = []
    with Pool(nproc) as p:
        for res, k, z in p.imap(_work, chunks):
            out.extend(res); keys.update(k); sz.update(z)
    return out, keys, sz


def pack(parsed):
    lens = np.array([len(m) for m, _, _ in parsed], np.int64)
    offs = np.zeros(len(parsed) + 1, np.int64)
    np.cumsum(lens, out=offs[1:])
    moves = np.concatenate([m for m, _, _ in parsed]) if parsed else np.zeros(0, np.uint16)
    hd = np.array([h for _, h, _ in parsed], np.int8)
    return moves, offs, hd


def main():
    src = os.path.join(ROOT, "data/raw/training")
    dst = os.path.join(ROOT, "data/proc")
    os.makedirs(dst, exist_ok=True)
    dfs = []
    for r in RANKS:
        df = pd.read_csv(os.path.join(src, f"train_{r}.csv"))
        assert (df["rank"] == r).all(), r
        dfs.append(df)
        print(r, len(df), df.player_id.nunique(), flush=True)
    df = pd.concat(dfs, ignore_index=True)
    parsed, keys, sz = parse_many(df.sgf_content.tolist())
    moves, offs, hd = pack(parsed)
    nsetup = sum(len(s) > 0 for _, _, s in parsed)
    pid, players = pd.factorize(df.player_id)
    rank = df["rank"].map({r: i for i, r in enumerate(RANKS)}).to_numpy(np.int8)
    color = (df.color == "W").to_numpy(np.int8)
    np.save(os.path.join(dst, "moves.npy"), moves)
    np.save(os.path.join(dst, "offs.npy"), offs)
    np.savez(os.path.join(dst, "meta.npz"), player=pid.astype(np.int32), rank=rank, color=color, hd=hd,
             players=np.array(players, dtype=str), game_id=df.game_id.to_numpy(str))
    lens = np.diff(offs)
    g = df.assign(pid=pid, r=rank, n=lens, hd=hd)
    per = g.groupby("pid").agg(n=("r", "size"), nr=("r", "nunique"), r=("r", "first"))
    st = {
        "games": int(len(df)), "players": int(len(players)), "sgf_keys": dict(keys), "sz": dict(sz),
        "games_with_setup_stones": int(nsetup),
        "len_quantiles": {str(q): float(np.quantile(lens, q)) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)},
        "hd_counts": {str(k): int(v) for k, v in g.hd.value_counts().sort_index().items()},
        "hd_by_rank_nonzero_frac": {RANKS[k]: float(v) for k, v in g.groupby("r").hd.apply(lambda x: (x > 0).mean()).items()},
        "players_per_rank": {RANKS[k]: int(v) for k, v in per.groupby("r").size().items()},
        "players_in_multiple_ranks": int((per.nr > 1).sum()),
        "games_per_player_quantiles": {str(q): float(np.quantile(per.n, q)) for q in (0, .05, .25, .5, .75, .95, 1)},
        "color_W_frac": float(color.mean()),
        "pass_frac": float(((moves & 511) == PASS).mean()),
        "dup_sgf": int(df.sgf_content.duplicated().sum()),
    }
    json.dump(st, open(os.path.join(dst, "stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
