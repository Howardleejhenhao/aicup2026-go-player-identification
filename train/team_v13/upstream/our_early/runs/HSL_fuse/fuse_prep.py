#!/usr/bin/env python3
"""HSL_fuse step 1: cache candidate-level score matrices of the v4 pseudo-test (seed 31, 8 pools x 500 questions x 400 candidates, player-disjoint) so that the
fusion experiments (fuse_stack.py, fuse_agg.py) need no GPU and no re-embedding.  Read-only on everything it reads; writes only OUT.npz.
Rebuilds the questions with seqx_eval.build_pools and asserts that they equal the protocol2 dump (same questions / pools / folds as the v4 and ens3v4 evaluations).
Usage (AICUP_GO_ROOT, PLAYER_ID_SRC set; SEQX_DIR = dir of seqx_eval.py): fuse_prep.py OUT.npz [SEED=31 [DUMP=runs/HSL_res/p2_fin.pkl]]
(SEED 32: dump made with protocol2.py --seed 32 and the same arguments; pools are rebuilt with the same seed and asserted equal)"""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.environ["PLAYER_ID_SRC"]); sys.path.insert(0, os.environ["SEQX_DIR"])
from common import ROOT
import seqx_eval as X

out = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 31; dump_path = sys.argv[3] if len(sys.argv) > 3 else "runs/HSL_res/p2_fin.pkl"
meta = np.load(os.path.join(ROOT, "data/proc/meta.npz")); player = meta["player"]; n_all = len(meta["rank"])
dump = pickle.load(open(os.path.join(ROOT, dump_path), "rb")); base = np.load(os.path.join(ROOT, "runs/HSL_final/seqH_big_v2.npz")); vg = np.asarray(base["games"])
pools, ne = X.build_pools(vg, player, seed, 8, 500, 10, [1, 2, 3, 5], 400)
for p, r in zip(pools, dump["reps"]): assert (r["ans"] == p["ans"]).all() and (r["sizes"] == p["sizes"]).all() and (r["players"] == p["players"]).all()
cat = lambda f: np.concatenate([f(i) for i in range(8)])
F = {}
for k in ("D", "A", "plda_f2", "mlp_g2g", "mlp_mean", "big_g2g", "big_mean"): F[k] = cat(lambda i: dump["reps"][i]["S"][k]).astype(np.float32)
embs = {"s0": "runs/HSL_v5/final/f_s0.npz", "s1": "runs/HSL_v5/final/f_s1.npz", "s2": "runs/HSL_v5/final/f_s2.npz", "v4": "runs/HSL_final/seqH_big_v2.npz"}
E = {k: np.load(os.path.join(ROOT, f)) for k, f in embs.items()}
for k, e in E.items(): F["seq_" + k] = np.concatenate(X.seq_scores([dict(games=e["games"], emb=e["emb"])], n_all, pools, 10.0)).astype(np.float32)
F["seq_ens3v4"] = np.concatenate(X.seq_scores([dict(games=e["games"], emb=e["emb"]) for e in E.values()], n_all, pools, 10.0)).astype(np.float32)   # ens3v4 exactly as seqx_eval.py val f_s0 f_s1 f_s2 v4
F["seq_ens3"] = np.concatenate(X.seq_scores([dict(games=E[k]["games"], emb=E[k]["emb"]) for k in ("s0", "s1", "s2")], n_all, pools, 10.0)).astype(np.float32)
ap_ = cat(lambda i: pools[i]["players"][pools[i]["ans"]])
up = np.unique(ap_); fold_of = dict(zip(np.random.default_rng(0).permutation(up), np.arange(len(up)) % 5))     # identical to seqx_eval.main
meta_q = dict(ans=cat(lambda i: pools[i]["ans"]), sizes=cat(lambda i: pools[i]["sizes"]), pool=cat(lambda i: np.full(500, i)), ans_player=ap_, fold=np.array([fold_of[x] for x in ap_]))
np.savez(out, **{"F_" + k: v for k, v in F.items()}, seed=seed, **meta_q)
print("saved", out, {k: v.shape for k, v in F.items()}, "answer players", len(up))
