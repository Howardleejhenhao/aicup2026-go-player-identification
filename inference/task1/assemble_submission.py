"""Task 1 final submission from the saved intermediates (CPU, seconds; numpy / pandas / scipy only).

Per pool-2 pool (pub2, priv2; 400 questions x 600 candidates):
  H = zrow(mean of zrow(column)) of the HSL3 head column hd_lz12_test.npz (one column -> zrow(zrow(H)))
  S = S_pre_stage3 (v13 scores just before its Stage 3, float32) + w_abs * H                       (late fusion, float32)
  Z = soft_exclusivity(g * S / tau[question size])        (belief propagation: a candidate already taken by another question
                                                          keeps relative odds eps; 60 damped iterations)
  answer = the 5 best candidates of Z (stable mergesort order)
Pool-1 rows (pub_q_ / priv_q_, old format) and the row order are copied from the base CSV (the lz12x export of the v13 chain).
All constants: configs/task1_fusion.json (copied from the lock files of the competition run, which are checked when present).

Inputs (below AICUP_GO_ROOT): runs/HSL3/scores/hd_lz12_{test,val}.npz, the v13 test scores
(runs/T1FUSE/art/.bot/artifacts/exp-stylov3-846k/stylo_v3_fused_k50a_test_scores.npz), the base CSV, data/proc/test.pkl.
usage: python -m inference.task1.assemble_submission [--out CSV]
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from aicup_go.games import load_test_bundle
from aicup_go.paths import ensure_parent, load_config, path, resolve
from aicup_go.scoring import zrow_f32


def sha256(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def soft_exclusivity(L, eps, kappa=1.0, iters=60, damp=0.5):
    """L [questions, candidates] log-odds -> L + adj, where adj[q, c] ~ kappa * log P(no OTHER question takes c, or it does with
    relative odds eps), iterated with damping.  eps = 0 is strict one-to-one, eps = 1 no constraint."""
    lp = L - logsumexp(L, axis=1, keepdims=True); adj = np.zeros_like(L)
    for _ in range(iters):
        l1m = np.log1p(-np.clip(np.exp(lp), 0.0, 1.0 - 1e-9)); lP0 = l1m.sum(0, keepdims=True) - l1m
        new = kappa * (np.logaddexp(lP0, np.log(eps) + np.log1p(-np.exp(np.minimum(lP0, -1e-12)))) if eps > 0 else lP0)
        adj = damp * adj + (1.0 - damp) * new; Z = L + adj; lp = Z - logsumexp(Z, axis=1, keepdims=True)
    return L + adj


def fused_scores(S_pre, H, w_abs):
    """float32 S_pre + w * H (one HSL3 column), returned as float64 for the exclusivity stage."""
    S = np.asarray(S_pre, dtype=np.float32).copy(); S += np.float32(w_abs) * H
    return S.astype(np.float64)


def check_provenance(C):
    """The configured constants must equal the competition lock files when those are present; the head column's val file must be the
    locked val column byte for byte (it is the only link between the locked w and the larger test column)."""
    lf, tf = resolve(C["lock_file"]), resolve(C["tau_file"])
    if os.path.exists(lf):
        lock = json.load(open(lf)); assert lock["locked_w_abs"] == C["w_abs"] and lock["hsl3"]["prims"] == ["bal_blend"] and lock["hsl3"]["combine"] == "mean"
    if os.path.exists(tf):
        assert json.load(open(tf))["tau"] == C["tau"]
    assert sha256(path("head_column", tag=C["head_tag"], part="val")) == C["locked_val_sha256"], "head column val file is not the locked one"


def assemble(C, out_csv):
    check_provenance(C)
    tau = {int(k): float(v) for k, v in C["tau"].items()}; sx = C["softex"]; assert len(C["w_abs"]) == 1
    ht = np.load(path("head_column", tag=C["head_tag"], part="test")); tz = np.load(path("t1_team_test_scores")); T = load_test_bundle()
    base = pd.read_csv(resolve(C["base_csv"])); cols = list(base.columns); new = base.set_index("question_id").copy()
    for p in T["pools"]:
        if p["kind"] != "id2": continue
        pn = p["name"]; qids = [q[0] for q in p["q"]]; cids = list(p["cand_ids"]); n = np.array([len(q[1]) for q in p["q"]])
        assert list(np.asarray(tz[f"{pn}_qids"]).tolist()) == qids and list(np.asarray(ht[f"{pn}_qids"]).tolist()) == qids
        assert list(np.asarray(tz[f"{pn}_cand_ids"]).tolist()) == cids and list(np.asarray(ht[f"{pn}_cand_ids"]).tolist()) == cids
        H = zrow_f32(np.mean([zrow_f32(ht[f"{pn}_bal_blend"])], axis=0))
        S = fused_scores(tz[f"{pn}_pre_stage3"], H, C["w_abs"][0])
        Z = soft_exclusivity(sx["g"] * S / np.array([tau[int(j)] for j in n])[:, None], sx["eps"], sx["kappa"], sx["iters"], sx["damp"])
        top5 = np.argsort(-Z, axis=1, kind="mergesort")[:, :5]
        for i, qid in enumerate(qids):
            assert all(cids[j].split("_p_")[0] == qid.split("_q_")[0] for j in top5[i]); new.loc[qid, cols[1:]] = [cids[j] for j in top5[i]]
    out = new.loc[base.question_id.values].reset_index()[cols]
    id1 = (out.question_id.str.startswith("pub_q_") | out.question_id.str.startswith("priv_q_")).values
    assert len(out) == 1600 and int(id1.sum()) == 800 and (out.values[id1] == base.values[id1]).all() and not out.isna().any().any() and out.question_id.is_unique
    out.to_csv(ensure_parent(out_csv), index=False)
    return sha256(out_csv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="", help="output CSV (default: configs/task1_fusion.json 'output')")
    ap.add_argument("--head-tag", default="", help="HSL3 head column tag (default: configs/task1_fusion.json 'head_tag')")
    ap.add_argument("--from-lock", default="", help="after a retrain: take w_abs and the locked val sha from runs/T1FUSE/routeA/TAG/lock_s31.json "
                    "(and the base CSV of that TAG) instead of the competition values")
    a = ap.parse_args(); C = load_config("task1_fusion.json"); out = resolve(a.out or C["output"]); C["head_tag"] = a.head_tag or C["head_tag"]
    if a.from_lock:
        lf = path("t1fuse_route", tag=a.from_lock) + "/lock_s31.json"; lock = json.load(open(lf))
        C.update(w_abs=lock["locked_w_abs"], locked_val_sha256=lock["hsl3"]["sha256"][os.path.basename(lock["hsl3"]["files"]["val"][0])], lock_file=lf,
                 base_csv=path("t1fuse_route", tag=a.from_lock) + f"/sub_t1fuse_routeA_{a.from_lock}.csv")
    h = assemble(C, out); ok = h == C["expected_sha256"]
    print("sha256", h, out, "| expected", C["expected_sha256"], "OK" if ok else "DIFFERENT")


if __name__ == "__main__":
    main()
