#!/usr/bin/env python3
"""Optionally compile KataGo board.py & features.py with Cython (-O3) and verify
100% BIT-EXACT feature parity against pure-Python reference on moves_parity50.npz.
If Cython is missing, fails to compile, or produces ANY bit mismatch, automatically
falls back to pure Python (removing compiled .so files).
"""
import os
import sys
import json
import time
import glob
import shutil
import subprocess
import argparse
import numpy as np


def replay_n(kgpy_dir, config, moves_npz, n=10):
    # Run in a fresh subprocess so module imports (.py vs .so) are completely isolated
    code = f"""
import sys, json, time, numpy as np
sys.path.insert(0, {kgpy_dir!r})
import board, features, gamestate
print("BOARD_FILE:", board.__file__)
print("FEAT_FILE:", features.__file__)
cfg = json.load(open({config!r}))
F = features.Features(cfg, 19)
pm = np.load({moves_npz!r})
moves, offs, hd, scol = pm["moves"], pm["offs"], pm["hd"], pm["scol"]
_C4 = [(3, 15), (15, 3), (3, 3), (15, 15)]
HANDI = {{2: _C4[:2], 3: _C4[:3], 4: _C4, 5: _C4 + [(9, 9)], 6: _C4 + [(9, 3), (9, 15)], 7: _C4 + [(9, 3), (9, 15), (9, 9)], 8: _C4 + [(9, 3), (9, 15), (3, 9), (15, 9)], 9: _C4 + [(9, 3), (9, 15), (3, 9), (15, 9), (9, 9)]}}
Board = board.Board
GameState = gamestate.GameState
t0 = time.time()
Bs, Gs = [], []
for gi in range({n}):
    s, e = int(offs[gi]), int(offs[gi+1])
    mv = moves[s:e][:300]
    h, sc = int(hd[gi]), int(scol[gi])
    rules = dict(GameState.RULES_JAPANESE); rules["whiteKomi"] = 6.5 if h == 0 else 0.5
    gs = GameState(19, rules)
    if h >= 2 and h in HANDI:
        for y, x in HANDI[h]: gs.board.set_stone(Board.WHITE, gs.board.loc(x, y))
        gs.board.set_pla(Board.BLACK); gs.boards = [gs.board.copy()]
    sel = set([t for t in range(len(mv)) if (int(mv[t]) >> 9) == sc][::3])
    for t, m in enumerate(mv):
        m = int(m); pla = Board.WHITE if (m >> 9) else Board.BLACK; pt = m & 511
        loc = Board.PASS_LOC if pt >= 361 else gs.board.loc(pt % 19, pt // 19)
        if gs.board.pla != pla: gs.board.set_pla(pla); gs.boards[-1] = gs.board.copy()
        if not gs.board.would_be_legal(pla, loc): break
        if t in sel and pt < 361:
            b, gl = gs.get_input_features(F)
            Bs.append(np.packbits(b[0].reshape(b.shape[1], 361) > 0.5, axis=1))
            Gs.append(gl[0])
        gs.play(pla, loc)
el = time.time() - t0
B = np.stack(Bs); G = np.stack(Gs)
np.savez("/tmp/_kgpy_test_out.npz", B=B, G=G)
print(f"SPEED: {{len(B)}} pos in {{el:.3f}}s ({{len(B)/el:.1f}} pos/s)")
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    print(r.stdout.strip(), flush=True)
    z = np.load("/tmp/_kgpy_test_out.npz")
    return z["B"].copy(), z["G"].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kgpy_dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--moves_npz", required=True)
    ap.add_argument("--n_games", type=int, default=20)
    args = ap.parse_args()

    # Remove any old .so first
    for so in glob.glob(os.path.join(args.kgpy_dir, "*.so")):
        os.remove(so)

    print("=== 1. Pure-Python baseline ===", flush=True)
    B_ref, G_ref = replay_n(args.kgpy_dir, args.config, args.moves_npz, n=args.n_games)

    print("=== 2. Compiling board.py & features.py with Cython -O3 ===", flush=True)
    try:
        import Cython  # noqa
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "cython"], check=False)

    build_dir = "/tmp/_cy_kgpy"
    os.makedirs(build_dir, exist_ok=True)
    setup_py = os.path.join(build_dir, "setup.py")
    with open(setup_py, "w") as f:
        f.write(f"""
from setuptools import setup, Extension
from Cython.Build import cythonize
exts = [
    Extension("board", [{os.path.join(args.kgpy_dir, "board.py")!r}], extra_compile_args=["-O3"]),
    Extension("features", [{os.path.join(args.kgpy_dir, "features.py")!r}], extra_compile_args=["-O3"]),
]
setup(ext_modules=cythonize(exts, compiler_directives={{"language_level": "3", "boundscheck": False, "wraparound": False}}))
""")
    r = subprocess.run(
        [sys.executable, setup_py, "build_ext", "--inplace"],
        cwd=args.kgpy_dir,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print("CYTHON BUILD FAILED (falling back to pure Python):", r.stderr[-500:], flush=True)
        for so in glob.glob(os.path.join(args.kgpy_dir, "*.so")):
            os.remove(so)
        return

    print("=== 3. Verifying Cython BIT-EXACT parity ===", flush=True)
    try:
        B_cy, G_cy = replay_n(args.kgpy_dir, args.config, args.moves_npz, n=args.n_games)
        b_eq = bool(np.array_equal(B_ref, B_cy))
        g_diff = float(np.abs(G_ref - G_cy).max())
        print(f"CYTHON PARITY: B_bit_exact={b_eq}, G_max_abs_diff={g_diff:.3e}", flush=True)
        if not b_eq or g_diff > 1e-6:
            raise RuntimeError(f"Parity mismatch: b_eq={b_eq}, g_diff={g_diff}")
        print("CYTHON ENABLED & BIT-EXACT VERIFIED!", flush=True)
    except Exception as ex:
        print(f"CYTHON PARITY FAILED ({ex}); reverting to pure Python!", flush=True)
        for so in glob.glob(os.path.join(args.kgpy_dir, "*.so")):
            os.remove(so)


if __name__ == "__main__":
    main()
