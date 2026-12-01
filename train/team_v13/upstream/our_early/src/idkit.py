"""Player-identification toolkit on top of the D fingerprint features: per-group similarities + learned fusion."""
import os, sys, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(__file__))
from feat_d import GROUPS
from sklearn.preprocessing import normalize

MUS = (30, 300, 3000)


def agg(X, sets):
    rows = np.concatenate([np.full(len(g), i) for i, g in enumerate(sets)]); cols = np.concatenate(sets)
    A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(sets), X.shape[0]))
    return (A @ X).tocsr()


def zrow(s):
    return ((s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)).astype(np.float32)


def background(Xtr):
    df = np.asarray((Xtr > 0).sum(0)).ravel()
    idf = (np.log((Xtr.shape[0] + 1) / (df + 1)) + 1).astype(np.float32)
    bg = np.asarray(Xtr.sum(0)).ravel().astype(np.float64) + 1e-3
    return idf, bg


def group_sims(X, cand, q, idf, bg):
    """dict feature-name -> row-z-scored similarity matrix [n_q, n_cand]. Features: cosine TF-IDF and naive-Bayes
    log-likelihood ratio (three smoothing strengths) for every token group."""
    C = agg(X, cand); Q = agg(X, q); out = {}
    for g, (a, b) in GROUPS.items():
        c = normalize(normalize(C[:, a:b], "l1").multiply(idf[a:b]).tocsr()); qq = normalize(normalize(Q[:, a:b], "l1").multiply(idf[a:b]).tocsr())
        out["c_" + g] = zrow((qq @ c.T).toarray())
        cd = np.asarray(C[:, a:b].todense(), np.float64); n = cd.sum(1, keepdims=True); bgg = bg[a:b] / bg[a:b].sum()
        ql = normalize(Q[:, a:b], "l1").tocsr()
        for mu in MUS:
            lp = np.log((cd + mu * bgg) / (n + mu)) - np.log(bgg)
            out[f"n{mu}_" + g] = zrow(np.asarray(ql @ lp.T))
    return out


def make_pool(rng, games_of, players, n_cand, cand_games, q_sizes, n_q):
    """Random pseudo-test from `players` (each needs >= cand_games + max(q_sizes) games)."""
    ps = rng.choice(players, n_cand, replace=False); cand, rest = [], []
    for p in ps:
        g = rng.permutation(games_of(p)); cand.append(g[:cand_games]); rest.append(g[cand_games:])
    q, ans = [], []
    for _ in range(n_q):
        k = int(rng.integers(n_cand)); n = int(rng.choice(q_sizes))
        q.append(rng.choice(rest[k], n, replace=False)); ans.append(k)
    return cand, q, np.array(ans)
