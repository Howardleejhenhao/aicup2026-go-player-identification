#!/usr/bin/env python3
"""D rank model v2: out-of-fold linear game scores + compact style histograms + game meta -> question-level LightGBM."""
import os, sys, time, json, numpy as np, scipy.sparse as sp, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from common import P, load_val, rank_score, decode_rank, sgf_color, ROOT
from feat_d import GROUPS
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction.text import TfidfTransformer

t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
X = sp.load_npz(os.path.join(P, "feat_d.npz")).tocsr()
m = np.load(os.path.join(P, "meta.npz")); rank, player, hd = m["rank"], m["player"], m["hd"]; scol = sgf_color(m["color"], hd)
offs = np.load(os.path.join(P, "offs.npy")); glen = np.diff(offs)
V = load_val(); tr = V["train_games"]; va = V["val_games"]
T = TfidfTransformer(sublinear_tf=True).fit(X[tr]); Xt = T.transform(X).tocsr()
# out-of-fold linear scores for train games (folds by player), full-train model for validation games
lin = np.zeros((X.shape[0], 10), np.float32)
pf = np.random.default_rng(0).integers(0, 5, player.max() + 1); fold = pf[player[tr]]
mk = lambda: SGDClassifier(loss="log_loss", alpha=3e-6, max_iter=8, tol=None, n_jobs=10, random_state=0)
for k in range(5):
    c = mk().fit(Xt[tr[fold != k]], rank[tr[fold != k]]); lin[tr[fold == k]] = c.decision_function(Xt[tr[fold == k]])
clf_full = mk().fit(Xt[tr], rank[tr]); lin[va] = clf_full.decision_function(Xt[va]); say("linear scores done")
cols = np.concatenate([np.arange(*GROUPS[g]) for g in ("rel", "line", "misc")])
Xc = X[:, cols].tocsr(); dn = np.asarray(Xc.sum(1)).ravel() + 1e-6
meta = np.stack([glen, hd == 0, hd == 1, hd >= 2, scol, (hd == 1) & (scol == 0), (hd >= 2) & (scol == 0), np.minimum(hd, 9)], 1).astype(np.float32)


def qfeat(gs):
    l = lin[gs]; h = np.asarray(Xc[gs].sum(0)).ravel() / dn[gs].sum()
    return np.concatenate([l.mean(0), l.std(0), np.sort(l, 0)[len(gs) // 2], h, meta[gs].mean(0), [meta[gs, 0].std(), len(gs)]])


rng = np.random.default_rng(1); order = np.argsort(player, kind="stable"); cnt = np.bincount(player); st = np.concatenate([[0], np.cumsum(cnt)])
is_tr = np.zeros(len(player), bool); is_tr[tr] = True; trp = np.unique(player[tr]); trp = trp[cnt[trp] >= 5]; pr = np.zeros(player.max() + 1, np.int8); pr[player] = rank
Q, y = [], []
for r in range(10):
    ps = trp[pr[trp] == r]
    for _ in range(2500):
        p = rng.choice(ps); g = order[st[p]:st[p + 1]]; n = min(int(rng.integers(5, 21)), len(g))
        Q.append(qfeat(rng.choice(g, n, replace=False))); y.append(r)
Q = np.array(Q, np.float32); y = np.array(y); Qv = np.array([qfeat(g) for g in V["rank_q"]], np.float32); yv = V["rank_y"]; say("question features", Q.shape)
base = Qv[:, :10]; say("linear only:", round(rank_score(decode_rank(np.exp(base - base.max(1, keepdims=True)) / np.exp(base - base.max(1, keepdims=True)).sum(1, keepdims=True)), yv), 4))
for nl, ne in ((31, 600), (15, 400)):
    mdl = lgb.LGBMClassifier(n_estimators=ne, learning_rate=0.05, num_leaves=nl, min_child_samples=30, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.3, reg_lambda=3, verbose=-1, n_jobs=24).fit(Q, y)
    pv = mdl.predict_proba(Qv); say(f"lgbm leaves={nl} trees={ne}: official {rank_score(decode_rank(pv), yv):.4f} argmax {rank_score(pv.argmax(1), yv):.4f} acc {(pv.argmax(1)==yv).mean():.4f}")
np.save(os.path.join(ROOT, "runs", "D_rank_q_prob.npy"), pv)
import pickle
pickle.dump(dict(tfidf=T, clf=clf_full, lgbm=mdl, cols=cols), open(os.path.join(ROOT, "runs", "D_rank_model.pkl"), "wb"))
conf = np.zeros((10, 10), int); np.add.at(conf, (yv, pv.argmax(1)), 1); print(conf)
