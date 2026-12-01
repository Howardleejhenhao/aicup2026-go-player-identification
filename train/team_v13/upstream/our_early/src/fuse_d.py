#!/usr/bin/env python3
"""Learn fusion weights for the D similarities on pseudo-tests built from TRAIN players, evaluate on validation."""
import os, sys, time, json, pickle, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(__file__))
from common import P, load_val, id_score, ROOT
from idkit import group_sims, background, make_pool
from sklearn.linear_model import LogisticRegression

t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
X = sp.load_npz(os.path.join(P, "feat_d.npz")).tocsr()
m = np.load(os.path.join(P, "meta.npz")); player = m["player"]
V = load_val(); tr = V["train_games"]; idf, bg = background(X[tr])
is_tr = np.zeros(len(player), bool); is_tr[tr] = True
order = np.argsort(player, kind="stable"); cnt = np.bincount(player); start = np.concatenate([[0], np.cumsum(cnt)])
games_of = lambda p: order[start[p]:start[p + 1]]
trp = np.unique(player[tr]); rng = np.random.default_rng(7)
FORM = {"id1": dict(cand_games=100, q_sizes=np.arange(5, 21), min_games=125), "id2": dict(cand_games=10, q_sizes=[1, 2, 3, 5], min_games=15)}
res = {}; W = {}
for k, f in FORM.items():
    elig = trp[cnt[trp] >= f["min_games"]]
    feats, labels = [], []
    for it in range(4):
        cand, q, ans = make_pool(rng, games_of, elig, 400, f["cand_games"], f["q_sizes"], 400)
        S = group_sims(X, cand, q, idf, bg); names = sorted(S)
        F = np.stack([S[n] for n in names], -1)                    # [q, c, feat]
        pos = F[np.arange(len(ans)), ans]                           # the true candidate
        negi = rng.integers(0, 400, (len(ans), 30)); neg = F[np.arange(len(ans))[:, None], negi].reshape(-1, F.shape[-1])
        hard = np.argsort(-F.mean(-1), 1)[:, :10]; negh = F[np.arange(len(ans))[:, None], hard].reshape(-1, F.shape[-1])
        keep = (hard != ans[:, None]).reshape(-1)
        feats += [pos, neg, negh[keep]]; labels += [np.ones(len(pos)), np.zeros(len(neg)), np.zeros(int(keep.sum()))]
        say(k, "train pool", it, "equal-weight score", round(id_score(F.mean(-1), ans)[0], 4))
    Ftr = np.concatenate(feats); ytr = np.concatenate(labels)
    S = group_sims(X, V[k + "_cand"], V[k + "_q"], idf, bg); Fv = np.stack([S[n] for n in names], -1); ans = V[k + "_ans"]
    res[k + "_equal"] = id_score(Fv.mean(-1), ans)[0]
    for C in (0.01, 0.1, 1.0):
        lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Ftr, ytr)
        sc = id_score(Fv @ lr.coef_[0], ans); res[f"{k}_lr_C{C}"] = sc[0]
        say(k, f"learned fusion C={C}: val score {sc[0]:.4f} top1 {sc[1]:.4f}")
        W[(k, C)] = dict(zip(names, lr.coef_[0].tolist()))
    top = sorted(W[(k, 0.1)].items(), key=lambda kv: -abs(kv[1]))[:8]
    say(k, "largest weights:", [(n, round(w, 2)) for n, w in top])
    np.save(os.path.join(ROOT, "runs", f"D_{k}_val_feats.npy"), Fv.astype(np.float16))
pickle.dump(dict(W=W, names=names), open(os.path.join(ROOT, "runs", "D_fuse_weights.pkl"), "wb"))
json.dump(res, open(os.path.join(ROOT, "runs", "D_fuse.json"), "w"), indent=1); say("DONE", res)
