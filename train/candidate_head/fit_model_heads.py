"""Candidate-head score matrices of VALIDATED HSL3 models (Task 1 step S9) -> runs/HSL3/scores/hdm/NAME.npz.

Inputs per model NAME: runs/HSL3/out/NAME.npz (validation-player embeddings) and NAME_test.npz (test-bundle embeddings);
runs/HSL3/val_pools_s31_s32.pkl (the two validation pool sets), data/proc/meta.npz, data/proc/test.pkl.
Embeddings are centred on the validation-player mean.  Each pool gets 400 background players (10 games each) as extra classes:
validation pool (s, i): players outside the pool, rng seed 1000 * s + i; test pools: validation players, rng seed 7.
Output keys: s31_head [4000, 400], s32_head, pub2_head [400, 600], priv2_head (float32 row-z-scored cosines).
usage: python -m train.candidate_head.fit_model_heads NAME [NAME ...] [--threads 6]     (an existing output is kept)
"""
import argparse
import os
import pickle
import time

import numpy as np
import torch

from aicup_go.games import load_meta, load_test_bundle
from aicup_go.official import id_points
from aicup_go.paths import ensure_parent, path

from .heads import centred_unit, scores_with_background

N_BACKGROUND = 400
BACKGROUND_GAMES = 10
VAL_SPLITS = (31, 32)


def load_val_pools():
    with open(path("t1_val_pools"), "rb") as f:
        return pickle.load(f)


def model_heads(name, player, VP, TP, n_test_games):
    """-> dict of the four score matrices of one model."""
    O = path("hsl3_out")
    z = np.load(f"{O}/{name}.npz"); g = z["games"].astype(np.int64); E, mu = centred_unit(z["emb"]); pos = np.full(len(player), -1, np.int64); pos[g] = np.arange(len(g)); pl = player[g]
    zt = np.load(f"{O}/{name}_test.npz"); gt = zt["games"].astype(np.int64); Et, _ = centred_unit(zt["emb"], mu)
    post = np.full(n_test_games, -1, np.int64); post[gt] = np.arange(len(gt))
    allp = np.unique(pl); byp = {int(p): np.flatnonzero(pl == p) for p in allp}; Ed = torch.from_numpy(E); Etd = torch.from_numpy(np.concatenate([Et, E]))
    need = np.concatenate([np.concatenate(pool["cand"] + pool["q"]) for s in VAL_SPLITS for pool in VP[s]]); assert (pos[need] >= 0).all(), f"{name}: val pools not covered"
    out = {}
    for s in VAL_SPLITS:
        parts = []
        for pi, pool in enumerate(VP[s]):
            cr = [pos[c] for c in pool["cand"]]; qr = [pos[q] for q in pool["q"]]
            rng = np.random.default_rng(1000 * s + pi); bgp = np.setdiff1d(allp, pool["players"]); bgp = rng.permutation(bgp)[:N_BACKGROUND]
            br = [rng.choice(byp[int(p)], BACKGROUND_GAMES, replace=False) for p in bgp]
            parts.append(scores_with_background(Ed, cr, qr, br))
        out[f"s{s}_head"] = np.concatenate(parts)
    rng = np.random.default_rng(7); bgp = rng.permutation(allp)[:N_BACKGROUND]; br = [len(Et) + rng.choice(byp[int(p)], BACKGROUND_GAMES, replace=False) for p in bgp]
    for P in TP:
        cr = [post[np.asarray(c)] for c in P["cand"]]; qr = [post[np.asarray(q[1])] for q in P["q"]]; assert min(r.min() for r in cr + qr) >= 0
        out[f"{P['name']}_head"] = scores_with_background(Etd, cr, qr, br)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+"); ap.add_argument("--threads", type=int, default=6, help="torch CPU threads (final runs: 6)")
    a = ap.parse_args(); torch.set_num_threads(a.threads); t0 = time.time()
    player = load_meta()["player"].astype(np.int64); VP = load_val_pools(); T = load_test_bundle(); TP = [P for P in T["pools"] if P["kind"] == "id2"]
    ans = {s: np.concatenate([p["ans"] for p in VP[s]]) for s in VAL_SPLITS}
    for n in a.names:
        dst = path("model_heads", name=n)
        if os.path.exists(dst): print(n, "exists, skipped"); continue
        out = model_heads(n, player, VP, TP, len(T["hd"]))
        np.savez_compressed(ensure_parent(dst), **out)
        print(n.ljust(11), "s31 h20 %.4f s32 %.4f" % (id_points(out["s31_head"], ans[31]).mean(), id_points(out["s32_head"], ans[32]).mean()), f"| {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
