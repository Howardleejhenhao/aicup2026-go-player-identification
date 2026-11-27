"""Data preparation (aicup_go.prepare.*): original src/*.py and runs/HSL3/hsl3_extra.py / hsl3_build_nh.py vs the refactored CLIs.

Inputs (environment):
  EQ_TESTS_CSV_DIR  the official test CSVs of both tasks (data/tests)               -> test bundle on the FULL test data
  EQ_PROC_DIR       a data/proc with the competition meta.npz / moves.npy / offs.npy -> validation split, move caches on the FULL data
  EQ_TINY_TRAIN     a root with data/raw/training/train_*.csv cut to the first 300 games per rank -> training arrays
Every output is compared byte for byte between the two versions, and where the full data are used also with the sha256 of the file
the competition used (configs/sha256/task1_inputs.tsv).
"""
import hashlib
import os
import pickle

import numpy as np

from _common import REPO, env_dir, original, record, refactored, same_bytes, work


def saved_sha(rel):
    for f in ("configs/sha256/task1_inputs.tsv",):
        for line in open(os.path.join(REPO, f)):
            parts = line.split()
            if rel in parts:
                return parts[2] if f.endswith(".tsv") else parts[0]
    return None


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def make_root(name, links):
    """Fresh root work(name)/{old,new} with the given {relative path: target} symlinks."""
    roots = []
    for v in ("old", "new"):
        r = work(f"prep/{name}/{v}/x")[:-2]
        for rel, tgt in links.items():
            p = os.path.join(r, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
            if os.path.lexists(p): os.remove(p)
            os.symlink(tgt, p)
        roots.append(r)
    return roots


def proc_links(*names):
    d = env_dir("EQ_PROC_DIR"); return {f"data/proc/{n}": os.path.realpath(os.path.join(d, n)) for n in names}


def same_content(x, y):
    """Deep equality of unpickled objects (dicts / lists / tuples / arrays with dtype)."""
    if isinstance(x, dict): return x.keys() == y.keys() and all(same_content(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return len(x) == len(y) and all(same_content(u, v) for u, v in zip(x, y))
    if isinstance(x, np.ndarray): return isinstance(y, np.ndarray) and x.dtype == y.dtype and np.array_equal(x, y)
    return x == y


def compare(name, rel_outputs, ro, rn, full_data):
    """Byte equality old vs new; with full data also the competition file: sha256, or for pickles (numpy 2 writes numpy._core where
    the competition's numpy 1.26 wrote numpy.core) the unpickled content compared with EQ_PROC_DIR/<file>."""
    res = {}
    for rel in rel_outputs:
        a, b = os.path.join(ro, rel), os.path.join(rn, rel); eq = same_bytes(a, b); comp = None
        if full_data and saved_sha(rel):
            comp = sha(b) == saved_sha(rel)
            if not comp and rel.endswith(".pkl"):
                saved = os.path.join(env_dir("EQ_PROC_DIR"), os.path.basename(rel))
                comp = "content equal (pickle bytes differ only in the numpy module path)" if same_content(pickle.load(open(b, "rb")), pickle.load(open(saved, "rb"))) else False
        res[rel] = dict(bytes_equal=eq, equals_competition_file=comp)
    record(f"prepare:{name}", **res); assert all(v["bytes_equal"] for v in res.values()), res
    return res


def test_test_bundle():
    d = env_dir("EQ_TESTS_CSV_DIR"); ro, rn = make_root("test_bundle", {f"data/tests/{f}": os.path.join(d, f) for f in os.listdir(d) if f.endswith(".csv")})
    os.makedirs(os.path.join(ro, "data/proc"), exist_ok=True)      # the original testdata.py expects the directory
    original(1, "src/testdata.py", [], ro, work("prep/test_bundle/old.log"))
    refactored("aicup_go.prepare.test_bundle", [], rn, work("prep/test_bundle/new.log"))
    res = compare("test_bundle", ["data/proc/test.pkl"], ro, rn, True); assert res["data/proc/test.pkl"]["equals_competition_file"]


def test_val_split():
    ro, rn = make_root("val_split", proc_links("meta.npz", "moves.npy", "offs.npy"))
    original(1, "src/make_val.py", [], ro, work("prep/val_split/old.log"))
    refactored("aicup_go.prepare.val_split", [], rn, work("prep/val_split/new.log"))
    res = compare("val_split", ["data/proc/val.pkl"], ro, rn, True); assert res["data/proc/val.pkl"]["equals_competition_file"]


def test_train_arrays():
    d = os.path.join(env_dir("EQ_TINY_TRAIN"), "data/raw/training")
    ro, rn = make_root("train_arrays", {f"data/raw/training/{f}": os.path.join(d, f) for f in os.listdir(d)})
    original(1, "src/prep.py", [], ro, work("prep/train_arrays/old.log"))
    refactored("aicup_go.prepare.train_arrays", ["--nproc", "6"], rn, work("prep/train_arrays/new.log"))
    compare("train_arrays (tiny CSVs)", ["data/proc/moves.npy", "data/proc/offs.npy", "data/proc/meta.npz", "data/proc/stats.json"], ro, rn, False)


def test_shape_codes_test():
    links = {"data/proc/test.pkl": os.path.realpath(os.path.join(env_dir("EQ_PROC_DIR"), "test.pkl"))}
    ro, rn = make_root("shape_codes", links)
    original(1, "runs/HSL3/hsl3_extra.py", ["test", "6"], ro, work("prep/shape_codes/old.log"))
    refactored("aicup_go.prepare.shape_codes", ["test", "--nproc", "6"], rn, work("prep/shape_codes/new.log"))
    res = compare("shape_codes(test bundle)", ["runs/HSL3/extra_test.npz"], ro, rn, True); assert res["runs/HSL3/extra_test.npz"]["equals_competition_file"]


def test_move_caches():
    links = proc_links("meta.npz", "moves.npy", "offs.npy")
    ro, rn = make_root("move_caches", links); outs = []
    for src, side, name in (("train", "own", "nh_own"), ("train", "opp", "nh_opp")):     # the two caches of retrain.sh S6
        original(1, "runs/HSL3/hsl3_build_nh.py", [src, side, f"runs/HSL3/cache/{name}"], ro, work(f"prep/move_caches/old_{name}.log"))
        refactored("aicup_go.prepare.move_caches", [src, side, f"runs/HSL3/cache/{name}"], rn, work(f"prep/move_caches/new_{name}.log"))
        outs += [f"runs/HSL3/cache/{name}_{x}.npy" for x in ("g", "off", "t")]
    res = compare("move_caches", outs, ro, rn, True); assert all(v["equals_competition_file"] for v in res.values()), res
