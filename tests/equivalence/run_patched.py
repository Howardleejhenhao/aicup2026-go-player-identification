"""Run an ORIGINAL competition script (from the reference repositories) on the CPU, unchanged except for the device.

  python tests/equivalence/run_patched.py ORIGINAL_SCRIPT.py [args ...]

The original GPU scripts hard-code CUDA.  This launcher reads the script text, replaces only the device-specific calls, and executes it
with __file__ = the original path (so its own imports and path handling work as in the reference repository):
  dev = "cuda" / f"cuda:{a.gpu}"           -> "cpu"
  torch.autocast("cuda", ...)              -> torch.autocast("cpu", ...)          (bf16 autocast, as the refactored --device cpu)
  torch.cuda.set_per_process_memory_fraction(...), .pin_memory(), torch.cuda.max_memory_allocated(...)  -> no-ops
Nothing that touches the numerics is changed.  The list of applied replacements is printed to stderr.
"""
import re
import sys

PATCHES = [
    (re.escape('dev = "cuda"'), 'dev = "cpu"'),
    (re.escape('dev = f"cuda:{a.gpu}"'), 'dev = "cpu"'),
    (re.escape('torch.autocast("cuda"'), 'torch.autocast("cpu"'),
    (re.escape(".pin_memory()"), ""),
    (r"torch\.cuda\.max_memory_allocated\([^)]*\)", "0"),
]


def drop_calls(src, name):
    """Replace every call name(...) (balanced parentheses) by None; -> (text, count)."""
    out, n, i = [], 0, 0
    while True:
        j = src.find(name + "(", i)
        if j < 0: out.append(src[i:]); return "".join(out), n
        k, depth = j + len(name), 0
        while True:
            depth += {"(": 1, ")": -1}.get(src[k], 0); k += 1
            if depth == 0: break
        out.append(src[i:j] + "None"); i = k; n += 1


def main():
    script, args = sys.argv[1], sys.argv[2:]
    src = open(script).read(); applied = []
    src, n = drop_calls(src, "torch.cuda.set_per_process_memory_fraction")
    if n: applied.append(f"set_per_process_memory_fraction -> None x{n}")
    for pat, rep in PATCHES:
        src, n = re.subn(pat, rep, src)
        if n: applied.append(f"{rep!r} x{n}")
    print("[run_patched]", script.split("/")[-1], "|", "; ".join(applied) or "no patch", file=sys.stderr, flush=True)
    sys.argv = [script] + args
    g = {"__name__": "__main__", "__file__": script}
    exec(compile(src, script, "exec"), g)


if __name__ == "__main__":
    main()
