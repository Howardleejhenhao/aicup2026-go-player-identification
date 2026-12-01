#!/usr/bin/env python3
"""Player-ID submission from D fingerprint scores + A embeddings (game-to-game matching).
Usage: make_sub_id.py TAG A_RUN [w_id1 w_id2] [--sinkhorn]"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, g2g_sim
from testdata import load_test
tag, run = sys.argv[1], sys.argv[2]; w = {"id1": float(sys.argv[3]) if len(sys.argv) > 3 else 1.0, "id2": float(sys.argv[4]) if len(sys.argv) > 4 else 1.0}
z = lambda s: (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
T = load_test(); e = np.load(os.path.join(ROOT, "runs", run, "test_out.npz"))["emb"].astype(np.float32); e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
rows = []
for p in T["pools"]:
    name = p["name"]; D = z(np.load(os.path.join(ROOT, "runs", "sub_d1_" + name + "_score.npy")))
    A = z(g2g_sim(e, p["cand"], [g for _, g in p["q"]])); S = D + w[p["kind"]] * A
    top = np.argsort(-S, 1)[:, :5]
    for (qid, _), t in zip(p["q"], top):
        assert all(p["cand_ids"][j].split("_p_")[0] == qid.split("_q_")[0] for j in t)
        rows.append([qid] + [p["cand_ids"][j] for j in t])
    print(name, "questions", len(p["q"]), "candidates", len(p["cand"]), "distinct top-1", len(set(top[:, 0])), "| top-1 same as D alone", round(float(np.mean(top[:, 0] == D.argmax(1))), 3))
    np.save(os.path.join(ROOT, "runs", "sub_" + tag + "_" + name + "_score.npy"), S.astype(np.float32))
sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
ref = pd.read_csv(os.path.join(ROOT, "data/tests/sample_submission_player_v2.csv"))
assert len(sub) == 1600 and set(sub.question_id) == set(ref.question_id) and all(len(set(r[1:])) == 5 for r in rows) and not sub.isna().any().any()
out = os.path.join(ROOT, "submissions", "submission_player_" + tag + ".csv"); sub.to_csv(out, index=False); print("wrote", out)
