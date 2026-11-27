"""HSL3 trainer and embedder: original runs/HSL3/hsl3_train*.py / hsl3_embed*.py vs train.hsl3_identifier.{train,embed} on the CPU.

Training cases (tiny model d 32, 2 layers, L 48, bs 16, 2 epochs on the micro roots; same seeds):
  t1_muon_val    Task 1 Muon family, HumanSL inputs, 4 shards (dedup across shards), validated     (orig hsl3_train_mu.py)
  t1_lz_allp     Task 1 LZ family, --gfeat lz, all players                                        (orig hsl3_train_lz.py)
Compared exactly: every tensor of the checkpoint (model, class vectors W, optimizer and scheduler state), mu / sd, cls_players, the
per-epoch loss / accuracy lines, and the output embeddings.
Embedding cases: the two trained checkpoints (test bundle) and two COMPETITION checkpoints (m10_rw05: AdamW + HumanSL, mz12_s612:
Muon + LZ) given by EQ_CKPT_DIR.
"""
import os
import re

import numpy as np
import pytest
import torch

from _common import data, env_dir, fresh_root, original, record, refactored, same_npz, work

TINY = ["--d", "32", "--layers", "2", "--heads", "4", "--emb", "32", "--L", "48", "--epochs", "2", "--bs", "16", "--threads", os.environ.get("EQ_THREADS", "6")]
CASES = {
    "t1_muon_val": (1, "t1", "runs/HSL3/hsl3_train_mu.py", ["--shards", "shard0,shard1,shard2,shard3", "--optim", "muon", "--muon_lr", "0.02", "--seed", "410"]),
    "t1_lz_allp": (1, "t1", "runs/HSL3/hsl3_train_lz.py", ["--shards", "shard0,shard1,shard2,shard3", "--optim", "muon", "--muon_lr", "0.005", "--seed", "702",
                                                           "--all_players", "1", "--gfeat", "runs/HSL3/cache/lz"]),
}


# The refactored trainer always stores cls_players as int64; the original hsl3_train.py / hsl3_train_mu.py stored player[gid] (int32),
# hsl3_train_lz.py int64.  Same values.
KNOWN_DTYPE = "cls_players int32 (orig AdamW / Muon scripts) vs int64 (refactored, = orig LZ script); values identical"


def tensors(o, pre=""):
    """Flatten nested dict / list / tensor / ndarray structures into {path: value}."""
    out = {}
    if isinstance(o, dict):
        for k, v in o.items(): out.update(tensors(v, f"{pre}/{k}"))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o): out.update(tensors(v, f"{pre}/{i}"))
    else:
        out[pre] = o
    return out


def compare_ckpt(a, b):
    A = torch.load(a, map_location="cpu", weights_only=False); B = torch.load(b, map_location="cpu", weights_only=False); bad = []
    for key in ("model", "W", "opt", "sch", "mu", "sd", "cls_players", "ncls", "npat3", "epoch"):
        ta, tb = tensors(A[key], key), tensors(B[key], key)
        if set(ta) != set(tb): bad.append(f"{key}: keys differ"); continue
        for k in ta:
            x, y = ta[k], tb[k]
            if isinstance(x, torch.Tensor): ok = isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
            elif isinstance(x, np.ndarray): ok = np.array_equal(x, y) and (x.dtype == y.dtype or k == "cls_players")   # see KNOWN_DTYPE
            else: ok = x == y
            if not ok: bad.append(k)
    n = sum(1 for k in ("model", "W", "opt", "sch") for v in tensors(A[k]).values() if isinstance(v, torch.Tensor))
    return bad, n


def epoch_lines(txt):
    return [re.sub(r" \d+s$", "", l) for l in txt.splitlines() if l.startswith("epoch ") or l.startswith("  step ")]


@pytest.mark.parametrize("case", list(CASES))
def test_train(case):
    task, sub, script, args = CASES[case]
    root = fresh_root(f"hsl3/{case}/data", data(sub)); O = os.path.join(root, "runs/HSL3/out"); os.makedirs(O, exist_ok=True)
    lo = original(task, script, [f"{O}/old.npz"] + TINY + args + ["--extras", "1", "--save", f"{O}/old.pt"], root, work(f"hsl3/{case}/old.log"), patched=True)
    ln = refactored("train.hsl3_identifier.train", [f"{O}/new.npz"] + TINY + args + ["--save", f"{O}/new.pt", "--device", "cpu"], root, work(f"hsl3/{case}/new.log"))
    bad, n = compare_ckpt(f"{O}/old.pt", f"{O}/new.pt"); bad_out = same_npz(f"{O}/old.npz", f"{O}/new.npz"); el_o, el_n = epoch_lines(lo), epoch_lines(ln)
    record(f"hsl3_train:{case}", tensors_compared=n, ckpt_diff=bad, out_diff=bad_out, epoch_lines_equal=el_o == el_n, epoch_lines=el_n)
    assert not bad and not bad_out and el_o == el_n and el_o, (bad, bad_out, el_o, el_n)


EMBED_CASES = {   # name -> (task, root, train case or competition ckpt, src, prefix, side, classes, gamefold, original script)
    "t1_muon_test": (1, "t1", "case:t1_muon_val", "test", "runs/HSL3/cache/test_id2", "own", 0, "", "runs/HSL3/hsl3_embed.py"),
    "t1_lz_test": (1, "t1", "case:t1_lz_allp", "test", "runs/HSL3/cache/test_id2", "own", 0, "", "runs/HSL3/hsl3_embed_lz.py"),
    "comp_m10_rw05_test": (1, "t1", "ckpt:m10_rw05.pt", "test", "runs/HSL3/cache/test_id2", "own", 0, "", "runs/HSL3/hsl3_embed.py"),
    "comp_mz12_s612_test": (1, "t1", "ckpt:mz12_s612.pt", "test", "runs/HSL3/cache/test_id2", "own", 0, "", "runs/HSL3/hsl3_embed_lz.py"),
}


@pytest.mark.parametrize("case", list(EMBED_CASES))
def test_embed(case):
    task, sub, ck, src, pre, side, ncls, gfold, script = EMBED_CASES[case]
    if ck.startswith("case:"):
        ckpt = work(f"hsl3/{ck[5:]}/data/runs/HSL3/out/new.pt")
        if not os.path.exists(ckpt): pytest.skip(f"train case {ck[5:]} not run")
    else:
        ckpt = os.path.join(env_dir("EQ_CKPT_DIR"), ck[5:])
    root = fresh_root(f"hsl3_embed/{case}/data", data(sub)); O = os.path.join(root, "runs/HSL3/out"); os.makedirs(O, exist_ok=True)
    old_args = [ckpt, src, pre, f"{O}/old.npz"] + (["flip" if side == "opp" else "x", "cls"] if ncls else [])
    env = {"HSL3_TOPK": str(ncls)} if ncls else {}
    if gfold: env["HSL3_GAMEFOLD"] = gfold
    original(task, script, old_args, root, work(f"hsl3_embed/{case}/old.log"), extra_env=env, patched=True)
    new_args = [ckpt, src, pre, f"{O}/new.npz", "--side", side, "--device", "cpu"] + (["--classes", str(ncls)] if ncls else []) + (["--gamefold", gfold] if gfold else [])
    refactored("train.hsl3_identifier.embed", new_args, root, work(f"hsl3_embed/{case}/new.log"))
    bad = same_npz(f"{O}/old.npz", f"{O}/new.npz"); z = np.load(f"{O}/new.npz")
    record(f"hsl3_embed:{case}", games=int(len(z["games"])), keys=sorted(z.files), diff=bad)
    assert not bad, bad
