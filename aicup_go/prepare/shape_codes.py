"""Per-move shape / tactical codes of every training or test game (aicup_go.shapes) -> runs/HSL3/extra_<src>.npz.

Output keys: pat3, pat12, pat24 (uint16), tact (uint8), all [total moves of the source]; npat3 (number of dense 3x3 ids).
usage: python -m aicup_go.prepare.shape_codes train|test [--nproc 20]
"""
import argparse
import time

import numpy as np

from ..games import load_test_bundle
from ..paths import ensure_parent, path
from ..shapes import NPAT3, compute_shape_codes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", choices=["train", "test"]); ap.add_argument("--nproc", type=int, default=20)
    a = ap.parse_args(); t0 = time.time()
    if a.src == "train":
        moves = np.load(path("moves"), mmap_mode="r"); offs = np.load(path("offs")); hd = np.load(path("meta"))["hd"]
    else:
        T = load_test_bundle(); moves, offs, hd = np.asarray(T["moves"]), np.asarray(T["offs"]), np.asarray(T["hd"])
    p3, p12, p24, tc = compute_shape_codes(moves, offs, hd, a.nproc)
    assert len(p3) == int(offs[-1])
    out = ensure_parent(path("shape_codes", src=a.src))
    np.savez(out, pat3=p3, pat12=p12, pat24=p24, tact=tc, npat3=NPAT3)
    print(a.src, "moves", len(p3), "npat3", NPAT3, "pat3 max", int(p3.max()), "pat12 max", int(p12.max()), "pat24 max", int(p24.max()),
          "tact max", int(tc.max()), round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
