"""The HSL3 fusion column of Task 1 (step S10): one question x candidate score matrix per pool, mode "twofam":
    column = zrow(0.5 * zrow(mean of the Muon-family heads) + 0.5 * zrow(mean of the LZ-family heads))

Validated models (MUV, LZV) read their heads from runs/HSL3/scores/hdm/NAME.npz (val s31 / s32 and test pub2 / priv2).  All-player models
(MUT, LZT) have no validation embeddings; their test heads are fitted here on runs/HSL3/out/NAME_test.npz (candidates only) and they are
added only if their top-1 agrees with the 19-model reference ensemble (hd_a19) at least as well as its 4th-worst member minus 0.05.
Model lists and order: configs/task1_head_column.json (the order changes the float mean).

  python -m train.candidate_head.build_column lz12x --validated-only        -> hd_lz12x_{val,test}.npz, hd_lz12x_summary.json
  python -m train.candidate_head.build_column lz12 --val-from lz12x          -> hd_lz12_test.npz; hd_lz12_val.npz = byte copy of hd_lz12x_val.npz
Options --muv/--lzv/--mut/--lzt (comma lists, "-" = empty) replace the configured lists (smoke test).  Output keys:
  val:  s31_bal_blend [4000, 400], s32_bal_blend;   test: {pub2,priv2}_bal_blend [400, 600], {pool}_qids, {pool}_cand_ids
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch

from aicup_go.games import load_test_bundle
from aicup_go.official import id_points
from aicup_go.paths import ensure_parent, load_config, path
from aicup_go.scoring import zrow

from .fit_model_heads import VAL_SPLITS, load_val_pools
from .heads import SCALE, centred_unit, scores_candidates_only


def twofam(mu, lz):
    """mu, lz: lists of per-model (questions x candidates) matrices -> the twofam column."""
    return zrow(0.5 * zrow(np.mean(mu, 0)) + 0.5 * zrow(np.mean(lz, 0)))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag"); ap.add_argument("--validated-only", action="store_true", help="ignore the all-player models")
    ap.add_argument("--val-from", default="", help="copy the val column of this tag (after checking that it equals the recomputed one)")
    for k in ("muv", "lzv", "mut", "lzt"): ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads (final run: 4)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv); torch.set_num_threads(a.threads); C = load_config("task1_head_column.json"); assert C["mode"] == "twofam"
    lists = {k: ([x for x in getattr(a, k.lower()).split(",") if x and x != "-"] if getattr(a, k.lower()) is not None else C[k]) for k in ("MUV", "LZV", "MUT", "LZT")}
    MUV, LZV = lists["MUV"], lists["LZV"]; MUT, LZT = ([], []) if a.validated_only else (lists["MUT"], lists["LZT"])
    assert all(n.startswith("mu") for n in MUV) and all(n.startswith("mz") for n in LZV) and all(n.startswith("u") and not n.startswith("uz") for n in MUT) and all(n.startswith("uz") for n in LZT)
    ref = C["reference_ensemble"]; base = json.load(open(path("head_column_summary", tag=ref)))["models"]
    H = {n: np.load(path("model_heads", name=n)) for n in sorted(set(base + MUV + LZV))}
    VP = load_val_pools(); ANS = {s: np.concatenate([p["ans"] for p in VP[s]]) for s in VAL_SPLITS}
    print(f"mode twofam | Muon validated: {len(MUV)} | LZ validated: {len(LZV)} {LZV}", flush=True)

    # ---- all-player (test-only) models: heads fitted here, kept if they agree with the reference ensemble
    Ht = np.load(path("head_column", tag=ref, part="test")); T = load_test_bundle()
    TP = [P for P in T["pools"] if P["kind"] == "id2"]; NT = len(T["hd"]); pns = [P["name"] for P in TP]
    ens0 = {pn: zrow(np.mean([H[n][f"{pn}_head"] for n in base], 0)) for pn in pns}
    for pn in pns: assert np.abs(ens0[pn] - zrow(Ht[f"{pn}_bal_blend"].astype(np.float64))).max() < 1e-3, f"hdm files do not reproduce hd_{ref}"
    agree = lambda M, pn: float((M.argmax(1) == ens0[pn].argmax(1)).mean())
    thr = sorted(np.mean([agree(H[n][f"{pn}_head"], pn) for pn in pns]) for n in base)[C["agreement_rank"]] - C["agreement_margin"]
    print(f"agreement threshold {thr:.3f}", flush=True)

    def testonly(n):
        f = os.path.join(path("hsl3_out"), f"{n}_test.npz")
        if not os.path.exists(f): print(f"{n:14s} no test embeddings -> skipped", flush=True); return None
        z = np.load(f); g = z["games"].astype(np.int64); E, _ = centred_unit(z["emb"]); pos = np.full(NT, -1, np.int64); pos[g] = np.arange(len(g)); cur = {}
        for P in TP:
            cr = [pos[np.asarray(c)] for c in P["cand"]]; qr = [pos[np.asarray(q[1])] for q in P["q"]]; assert min(r.min() for r in cr + qr) >= 0
            cur[P["name"]] = scores_candidates_only(E, cr, qr)
        ag = np.mean([agree(cur[pn], pn) for pn in pns]); ok = ag >= thr; print(f"{n:14s} agreement {ag:.3f} ->", "added" if ok else f"DROPPED (below {thr:.3f})", flush=True)
        return cur if ok else None
    TM = {n: c for n in MUT for c in [testonly(n)] if c is not None}; TZ = {n: c for n in LZT for c in [testonly(n)] if c is not None}

    # ---- columns
    val = {f"s{s}_bal_blend": twofam([H[n][f"s{s}_head"] for n in MUV], [H[n][f"s{s}_head"] for n in LZV]) for s in VAL_SPLITS}
    for s in VAL_SPLITS: print(f"val s{s} head-only {id_points(val[f's{s}_bal_blend'], ANS[s]).mean():.4f}", flush=True)
    test = {}
    for pn in pns:
        mu = [H[n][f"{pn}_head"] for n in MUV] + [TM[n][pn] for n in TM]; lz = [H[n][f"{pn}_head"] for n in LZV] + [TZ[n][pn] for n in TZ]
        M = twofam(mu, lz); assert M.shape == (400, 600) and np.isfinite(M).all()
        test[f"{pn}_bal_blend"] = M; test[f"{pn}_qids"] = Ht[f"{pn}_qids"]; test[f"{pn}_cand_ids"] = Ht[f"{pn}_cand_ids"]
        print(f"test {pn}: Muon {len(MUV)}+{len(TM)}, LZ {len(LZV)}+{len(TZ)} | top-1 changed vs hd_{ref}: {int((M.argmax(1) != ens0[pn].argmax(1)).sum())} of 400", flush=True)
    np.savez_compressed(ensure_parent(path("head_column", tag=a.tag, part="test")), **test)
    if a.val_from:
        old = np.load(path("head_column", tag=a.val_from, part="val"))
        for k in val: assert np.abs(old[k] - val[k]).max() < 1e-5, f"val column differs from hd_{a.val_from}_val ({k})"
        shutil.copyfile(path("head_column", tag=a.val_from, part="val"), ensure_parent(path("head_column", tag=a.tag, part="val"))); print(f"val column = byte copy of hd_{a.val_from}_val.npz")
    else:
        np.savez_compressed(ensure_parent(path("head_column", tag=a.tag, part="val")), **val)
    json.dump(dict(mode="twofam", muon_val=MUV, lz_val=LZV, muon_testonly=sorted(TM), lz_testonly=sorted(TZ), val_from=a.val_from, scale=SCALE),
              open(ensure_parent(path("head_column_summary", tag=a.tag)), "w"), indent=1)
    print("HEAD_COLUMN_DONE", a.tag)


if __name__ == "__main__":
    main()
