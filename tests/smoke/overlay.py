"""Writable copy of a data root as a symlink farm: directories are real, files and symlinked directories point to their real targets.
Steps that write outputs then never touch the source root (or what its links point to).
usage: python tests/smoke/overlay.py SRC DST        (DST must not exist)
"""
import os
import sys


def overlay(src, dst):
    assert not os.path.exists(dst), f"{dst} exists"
    for d, dirs, files in os.walk(src, followlinks=False):
        rel = os.path.relpath(d, src); os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in files + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
            os.symlink(os.path.realpath(os.path.join(d, f)), os.path.join(dst, rel, f))


if __name__ == "__main__":
    overlay(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]))
