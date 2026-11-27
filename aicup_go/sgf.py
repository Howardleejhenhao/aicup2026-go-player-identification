"""SGF text -> compact move arrays.

``parse_sgf(s) -> (moves uint16 [n], hd int, setup uint16 [k])``: move value = colour * 512 + point (point = y * 19 + x from the SGF
coordinates ``[xy]``, 361 = pass or empty / ``tt``), hd = the HD[] property (0 if absent), setup = AB/AW stones in the same encoding.
``parse_many`` parses a list in a process Pool and also counts SGF property keys and board sizes; ``pack`` concatenates parsed games
into (moves, offs, hd).
"""
import collections
import re
from multiprocessing import Pool

import numpy as np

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
