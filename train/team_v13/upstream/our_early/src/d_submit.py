#!/usr/bin/env python3
"""Build both submission files from the D (fingerprint) models.  Needs data/tests/*.csv, runs/D_fuse_weights.pkl,
runs/D_rank_model.pkl and data/proc/feat_d.npz.   Usage: d_submit.py [tag]
"""
import os, sys, pickle, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(__file__))
from common import P, ROOT, RANKS, load_val, decode_rank, sgf_color
from prep import parse_sgf
from feat_d import tokens_for, GROUPS
from idkit import group_sims, background

tag = sys.argv[1] if len(sys.argv) > 1 else "d1"
TD = os.path.join(ROOT, "data/tests"); OUT = os.path.join(ROOT, "submissions"); os.makedirs(OUT, exist_ok=True)
sgfs, cols_ = [], []                      # every test game once; sets below index into this list


def add(sgf, color):
    sgfs.append(sgf); cols_.append(1 if color == "W" else 0); return len(sgfs) - 1


def read_q(path):
    df = pd.read_csv(path); qs = []
    for r in df.itertuples(index=False):
        d = r._asdict(); n = int(d["num_games"])
        qs.append((d["question_id"], [add(d[f"sgf_{i}"], d[f"color_{i}"]) for i in range(1, n + 1)]))
    return qs


def read_c(path):
    df = pd.read_csv(path); df["gi"] = [add(s, c) for s, c in zip(df.sgf_content, df.color)]
    g = df.groupby("player_id", sort=True).gi.apply(list)
    return list(g.index), [np.array(v) for v in g.values]


rank_q = read_q(f"{TD}/rank_prediction_test_public.csv") + read_q(f"{TD}/rank_prediction_test_private.csv")
pools = []
for q, c, kind in (("test_public", "candidates_public", "id1"), ("test2_public", "candidates2_public", "id2"),
                   ("test_private", "candidates_private", "id1"), ("test2_private", "candidates2_private", "id2")):
    pools.append((read_q(f"{TD}/player_identification_{q}.csv"), read_c(f"{TD}/player_identification_{c}.csv"), kind))
parsed = [parse_sgf(s) for s in sgfs]
lens = np.array([len(m) for m, _, _ in parsed]); offs = np.concatenate([[0], np.cumsum(lens)]); moves = np.concatenate([m for m, _, _ in parsed])
hd = np.array([h for _, h, _ in parsed], np.int8); scol = sgf_color(np.array(cols_, np.int8), hd)
print("test games", len(sgfs), "length min/median/max", lens.min(), int(np.median(lens)), lens.max(), "HD>=2 share", round(float((hd >= 2).mean()), 3),
      "games with setup stones in SGF", sum(len(s) > 0 for _, _, s in parsed))
Xt = tokens_for(moves, offs, scol, hd, np.arange(len(sgfs)), nproc=24)
X = sp.load_npz(os.path.join(P, "feat_d.npz")).tocsr(); idf, bg = background(X)

# ---------------- player identification ----------------
fw = pickle.load(open(os.path.join(ROOT, "runs", "D_fuse_weights.pkl"), "rb")); names = fw["names"]; CSEL = {"id1": 0.1, "id2": 0.01}
rows = []
for qs, (cids, csets), kind in pools:
    S = group_sims(Xt, csets, [np.array(g) for _, g in qs], idf, bg)
    w = fw["W"][(kind, CSEL[kind])]; score = sum(w[n] * S[n] for n in names)
    top = np.argsort(-score, 1)[:, :5]
    for (qid, _), t in zip(qs, top):
        assert all(cids[j].split("_p_")[0] == qid.split("_q_")[0] for j in t), (qid, [cids[j] for j in t])
        rows.append([qid] + [cids[j] for j in t])
    np.save(os.path.join(ROOT, "runs", f"sub_{tag}_{qs[0][0].split('_q_')[0]}_score.npy"), score.astype(np.float32))
sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
assert len(sub) == 1600 and sub.question_id.is_unique and all(len(set(r[1:])) == 5 for r in rows)
sub.to_csv(f"{OUT}/submission_player_{tag}.csv", index=False); print("wrote", f"{OUT}/submission_player_{tag}.csv", sub.shape)

# ---------------- rank ----------------
M = pickle.load(open(os.path.join(ROOT, "runs", "D_rank_model.pkl"), "rb"))
lin = M["clf"].decision_function(M["tfidf"].transform(Xt)); Xc = Xt[:, M["cols"]].tocsr(); dn = np.asarray(Xc.sum(1)).ravel() + 1e-6
meta = np.stack([lens, hd == 0, hd == 1, hd >= 2, scol, (hd == 1) & (scol == 0), (hd >= 2) & (scol == 0), np.minimum(hd, 9)], 1).astype(np.float32)


def qfeat(gs):
    gs = np.array(gs); l = lin[gs]; h = np.asarray(Xc[gs].sum(0)).ravel() / dn[gs].sum()
    return np.concatenate([l.mean(0), l.std(0), np.sort(l, 0)[len(gs) // 2], h, meta[gs].mean(0), [meta[gs, 0].std(), len(gs)]])


pr = M["lgbm"].predict_proba(np.array([qfeat(g) for _, g in rank_q], np.float32)); pred = decode_rank(pr)
subr = pd.DataFrame({"question_id": [q for q, _ in rank_q], "pred_rank": [RANKS[i] for i in pred]})
assert len(subr) == 800 and subr.question_id.is_unique
subr.to_csv(f"{OUT}/submission_rank_{tag}.csv", index=False); np.save(os.path.join(ROOT, "runs", f"sub_{tag}_rank_prob.npy"), pr)
print("wrote", f"{OUT}/submission_rank_{tag}.csv", subr.shape, "predicted distribution", subr.pred_rank.value_counts().reindex(RANKS).fillna(0).astype(int).to_dict())
