"""Shared data access and official-metric evaluation for all architectures."""
import os, pickle, math, json, time
import numpy as np

ROOT = os.path.abspath(os.environ.get("AICUP_GO_ROOT", "."))
P = os.path.join(ROOT, "data/proc")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
INV_E = math.exp(-1)
# handicap stones (y, x); they are on the board but not written in the SGF
_C4 = [(3, 15), (15, 3), (3, 3), (15, 15)]
HANDI = {2: _C4[:2], 3: _C4[:3], 4: _C4, 5: _C4 + [(9, 9)], 6: _C4 + [(9, 3), (9, 15)],
         7: _C4 + [(9, 3), (9, 15), (9, 9)], 8: _C4 + [(9, 3), (9, 15), (3, 9), (15, 9)],
         9: _C4 + [(9, 3), (9, 15), (3, 9), (15, 9), (9, 9)]}


def load_train():
    m = np.load(os.path.join(P, "meta.npz"))
    d = dict(moves=np.load(os.path.join(P, "moves.npy")), offs=np.load(os.path.join(P, "offs.npy")),
             player=m["player"], rank=m["rank"], color=m["color"], hd=m["hd"])
    d["scol"] = sgf_color(d["color"], d["hd"])
    return d


def sgf_color(color, hd):
    """Colour of the labelled player in the SGF move list (0=B, 1=W).

    In handicap games (HD>=2) the SGF writes the first mover as B although the handicap stones sit on the board as
    the other colour, i.e. SGF colours are swapped relative to the `color` column. Verified two ways on 11/16:
    replay legality (handicap stones must be SGF-white) and fingerprint retrieval (HD>=2 games match the same
    player only with the colour flipped; HD=1 games match as given).
    """
    return (np.asarray(color) ^ (np.asarray(hd) >= 2)).astype(np.int8)


def load_val():
    return pickle.load(open(os.path.join(P, "val.pkl"), "rb"))


def padded(moves, offs, games, L, pad=1023):
    """uint16 [len(games), L] of color*512+point, padded."""
    out = np.full((len(games), L), pad, np.uint16)
    for i, g in enumerate(games):
        a, b = offs[g], offs[g + 1]
        n = min(L, b - a)
        out[i, :n] = moves[a:a + n]
    return out


def decode_rank(prob):
    """Pick the level with the highest expected official score. prob: [n, 10]."""
    e = prob.copy()
    e[:, 1:] += INV_E * prob[:, :-1]
    e[:, :-1] += INV_E * prob[:, 1:]
    return e.argmax(1)


def rank_score(pred, y):
    d = np.abs(np.asarray(pred) - np.asarray(y))
    return float(np.where(d == 0, 1.0, np.where(d == 1, INV_E, 0.0)).mean())


def id_score(sim, ans):
    """sim: [n_q, n_cand]; ans: correct candidate index. Official top-5 exponential score, plus top-1 accuracy."""
    top = np.argsort(-sim, axis=1)[:, :5]
    s = 0.0
    for i, a in enumerate(ans):
        w = np.where(top[i] == a)[0]
        if len(w):
            s += math.exp(-int(w[0]))
    return s / len(ans), float((top[:, 0] == ans).mean())


def _l2(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def evaluate(val, gidx, logp=None, emb=None):
    """gidx: dict global game index -> row in logp/emb (per-game outputs). Returns dict of official scores.

    Rank: mean of per-game log-probabilities over the question's games, then expected-score decoding.
    ID: mean of L2-normalised game embeddings for each candidate / question, cosine similarity.
    """
    res = {}
    if logp is not None:
        q = np.stack([logp[[gidx[g] for g in gs]].mean(0) for gs in val["rank_q"]])
        pr = np.exp(q - q.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
        res["rank"] = rank_score(decode_rank(pr), val["rank_y"])
        res["rank_argmax"] = rank_score(q.argmax(1), val["rank_y"])
        res["rank_acc"] = float((q.argmax(1) == val["rank_y"]).mean())
        g1 = np.array([gidx[g] for gs in val["rank_q"] for g in gs])
        y1 = np.array([y for gs, y in zip(val["rank_q"], val["rank_y"]) for _ in gs])
        res["rank_1game"] = rank_score(logp[g1].argmax(1), y1)
    if emb is not None:
        e = _l2(emb)
        for k in ("id1", "id2"):
            c = _l2(np.stack([e[[gidx[g] for g in gs]].mean(0) for gs in val[k + "_cand"]]))
            q = _l2(np.stack([e[[gidx[g] for g in gs]].mean(0) for gs in val[k + "_q"]]))
            res[k], res[k + "_top1"] = id_score(q @ c.T, val[k + "_ans"])
            res[k + "_g2g"] = id_score(g2g_sim(e, [np.array([gidx[g] for g in gs]) for gs in val[k + "_cand"]],
                                               [np.array([gidx[g] for g in gs]) for gs in val[k + "_q"]]), val[k + "_ans"])[0]
    return res


def g2g_sim(e, cand, q, beta=10.0):
    """Game-to-game matching: every query game is compared with every game of a candidate; a soft maximum over the
    candidate's games (log-mean-exp, sharpness beta) is averaged over the query games.  e: L2-normalised game embeddings."""
    ce = np.concatenate([e[c] for c in cand]); bounds = np.cumsum([0] + [len(c) for c in cand])
    out = np.zeros((len(q), len(cand)), np.float32)
    for i, g in enumerate(q):
        x = np.exp(beta * (e[g] @ ce.T).astype(np.float64)); cs = np.concatenate([np.zeros((len(g), 1)), np.cumsum(x, 1)], 1)
        m = (cs[:, bounds[1:]] - cs[:, bounds[:-1]]) / np.diff(bounds)
        out[i] = (np.log(m) / beta).mean(0)
    return out


class Logger:
    def __init__(self, run):
        self.dir = os.path.join(ROOT, "runs", run); os.makedirs(self.dir, exist_ok=True)
        self.f = open(os.path.join(self.dir, "log.jsonl"), "a"); self.t0 = time.time()

    def log(self, **kw):
        kw["min"] = round((time.time() - self.t0) / 60, 2)
        self.f.write(json.dumps(kw) + "\n"); self.f.flush()
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)
