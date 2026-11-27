"""Shared helpers of the old-vs-new equivalence tests.

Environment (all required; nothing machine-specific is stored in the repository):
  AICUP_REF_T1   reference repository (the competition code of player identification the refactoring started from)
  AICUP_EQ_DATA  directory with the test data roots (make_micro_roots.py output: t1/; plus the roots named by each test)
  AICUP_EQ_WORK  scratch directory for the outputs of both versions (created)
Optional: EQ_THREADS (default 6) CPU threads of every run.

Every test runs the ORIGINAL program (unchanged; GPU scripts through run_patched.py, which only swaps the device) and the REFACTORED
program on the same inputs with the same seeds on the CPU, then compares the outputs exactly (np.array_equal / torch.equal / bytes).
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
THREADS = os.environ.get("EQ_THREADS", "6")


def env_dir(name):
    v = os.environ.get(name)
    if not v: pytest.skip(f"{name} not set")
    return v


def ref(task):
    assert task == 1, "this repository has only the player-identification reference (AICUP_REF_T1)"
    return env_dir("AICUP_REF_T1")


def data(*p):
    return os.path.join(env_dir("AICUP_EQ_DATA"), *p)


def work(*p):
    """Path below AICUP_EQ_WORK; its parent directory is created."""
    d = os.path.join(env_dir("AICUP_EQ_WORK"), *p); os.makedirs(os.path.dirname(d), exist_ok=True); return d


def fresh_root(name, base):
    """A writable data root for one test at work(name): directories are real, files and symlinked directories of `base` are linked to
    their real targets, so nothing a test writes can land in `base` or in the files it links to."""
    dst = work(name)
    if os.path.exists(dst): shutil.rmtree(dst)
    for d, dirs, files in os.walk(base, followlinks=False):
        rel = os.path.relpath(d, base); os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in files + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
            os.symlink(os.path.realpath(os.path.join(d, f)), os.path.join(dst, rel, f))
    return dst


def run(cmd, cwd, root, log, extra_env=None):
    """Run cmd (list) with AICUP_GO_ROOT=root, CPU only, fixed threads; stdout+stderr to log; returns the log text (raises on failure)."""
    env = dict(os.environ, AICUP_GO_ROOT=root, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
               PYTHONPATH=REPO, PYTHONHASHSEED="0", **(extra_env or {}))
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    txt = open(log).read()
    assert rc == 0, f"{cmd[:3]} failed (rc {rc}), see {log}:\n{txt[-3000:]}"
    return txt


def original(task, rel_script, args, root, log, extra_env=None, patched=False):
    """Run a script of the reference repository (cwd = root, as the competition runs)."""
    script = os.path.join(ref(task), rel_script)
    cmd = [sys.executable, os.path.join(HERE, "run_patched.py"), script] + args if patched else [sys.executable, script] + args
    return run(cmd, root, root, log, extra_env)


def refactored(module, args, root, log, extra_env=None):
    """Run a module of this repository (python -m), cwd = root."""
    return run([sys.executable, "-m", module] + args, root, root, log, extra_env)


def same_npz(a, b, keys=None):
    """-> list of differing keys of two .npz files (exact comparison, dtypes included)."""
    A, B = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True); ks = keys or sorted(set(A.files) | set(B.files)); bad = []
    for k in ks:
        if k not in A.files or k not in B.files: bad.append(f"{k} (missing)"); continue
        x, y = A[k], B[k]
        if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"): bad.append(k)
    return bad


def max_abs_diff_npz(a, b):
    A, B = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    return {k: float(np.max(np.abs(A[k].astype(np.float64) - B[k].astype(np.float64)))) for k in A.files if k in B.files and A[k].dtype.kind == "f" and A[k].shape == B[k].shape}


def same_bytes(a, b):
    return open(a, "rb").read() == open(b, "rb").read()


def record(name, **kw):
    """Append one result line to AICUP_EQ_WORK/results.jsonl (collected into the refactoring report)."""
    with open(work("results.jsonl"), "a") as fh:
        fh.write(json.dumps(dict(test=name, **kw)) + "\n")
