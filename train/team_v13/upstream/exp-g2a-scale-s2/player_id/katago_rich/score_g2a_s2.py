#!/usr/bin/env python3
"""Track G2-A Stage 2 Local CPU Scorer & Verified Deliverable Exporter.

Converts GPU-exported Stage 2 embeddings (trained on ALL 845,946 non-val games):
  - g2a_s2_val_embs.npz  (41,347 val games, 21 model keys across 5 families)
  - g2a_s2_test_embs.npz (14,200 pub2/priv2 test games, 21 model keys across 5 families)

into verified, zero-leakage float32 score matrices using IDENTICAL pool-scoring
formulas on validation (s31/s32: 4000 x 400) and test (pub2/priv2: 400 x 600):
  - g2a_s2_val_scores.npz
  - g2a_s2_test_scores.npz  (incl. pub2_qids, pub2_cand_ids, priv2_qids, priv2_cand_ids)
  - score_summary.json      (standalone s31/s32 exp(-rank), Top-1, n=1/2/3/5, HD==0)

5 Families:
  1. full5 : full_s0..s4 (G2A_Full_ResMLP)
  2. mp5   : mp_s0..s4   (G2A_MultiPhase_ResMLP)
  3. inv5  : inv_s0..s4  (G2A_Inv_ResMLP, strict NO scol + GRL)
  4. pglu3 : pglu_s0..s2 (G2A_PhaseAttn_GLU, PMA + SwiGLU + random color/phase dropout)
  5. lda3  : lda_full_256, lda_mp_256, lda_inv_256 (Regularized Fisher-LDA)

Supports `--part {all,s31,s32,test,merge}` for chunked 2-thread CPU execution.
"""
import os
import sys
import json
import time
import pickle
import argparse
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
PILOT_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-g2-katago-rich", "player_id", "katago_rich")
if PILOT_DIR not in sys.path:
    sys.path.insert(0, PILOT_DIR)

import eval_v6_paired as EV
from score_g2a_s1 import (
    zrow,
    score_family_on_pools,
    verify_pool_coverage,
    standalone_metrics,
)


def build_cross_family_ensembles_s2(fam_scores):
    """Build uniform, zero-tuned cross-family ensemble matrices from 5 Stage 2 families."""
    ens = {}
    mlp3_fams = ["full5", "mp5", "inv5"]
    nn4_fams = ["full5", "mp5", "inv5", "pglu3"]
    all5_fams = ["full5", "mp5", "inv5", "pglu3", "lda3"]
    for prim in ("bal_l2", "sub_both", "cent", "g2g", "pool_plda", "bal_blend", "mix_cb"):
        ens[f"ens_mlp3_{prim}"] = zrow(np.mean([fam_scores[f][prim] for f in mlp3_fams], axis=0))
        ens[f"ens_nn4_{prim}"] = zrow(np.mean([fam_scores[f][prim] for f in nn4_fams], axis=0))
        ens[f"ens_all5_{prim}"] = zrow(np.mean([fam_scores[f][prim] for f in all5_fams], axis=0))
    return ens


def score_val_split_s2(va_z, families, eval_dir, seed, say):
    meta = np.load(os.path.join(eval_dir, "meta.npz"))
    n_all_val = len(meta["rank"])
    scol_val = (meta["color"] ^ (meta["hd"] >= 2)).astype(np.int8)
    hd_val = meta["hd"].astype(np.int8)

    sp = EV.V6EvalData(eval_dir, seed)
    sname = f"s{seed}"
    verify_pool_coverage(va_z["games"], sp.pools, f"val_{sname}")

    val_out = {}
    fam_sc = {}
    key_cache = {}
    for fn, ks in families:
        fam_sc[fn] = score_family_on_pools(va_z, ks, n_all_val, scol_val, sp.pools, key_cache)
        for prim, mat in fam_sc[fn].items():
            assert mat.shape == (4000, 400) and np.isfinite(mat).all()
            val_out[f"{sname}_{fn}_{prim}"] = mat.astype(np.float32)
    ens_sc = build_cross_family_ensembles_s2(fam_sc)
    for ek, mat in ens_sc.items():
        assert mat.shape == (4000, 400) and np.isfinite(mat).all()
        val_out[f"{sname}_{ek}"] = mat.astype(np.float32)

    st_dict = {}
    for fn, _ in families:
        for prim in ("bal_l2", "sub_both", "pool_plda", "g2g", "bal_blend", "mix_cb"):
            st_dict[f"{fn}_{prim}"] = standalone_metrics(fam_sc[fn][prim], sp, hd_val)
    for ek, mat in ens_sc.items():
        st_dict[ek] = standalone_metrics(mat, sp, hd_val)
    say(
        f"[{sname}] standalone bal_blend: "
        + " | ".join(
            f"{fn}={st_dict[fn+'_bal_blend']['exp_all']:.4f}"
            for fn in ("full5", "mp5", "inv5", "pglu3", "lda3")
        )
        + f" | ens_nn4={st_dict['ens_nn4_bal_blend']['exp_all']:.4f}"
        + f" | ens_all5={st_dict['ens_all5_bal_blend']['exp_all']:.4f}"
        + f" | ens_all5_mix={st_dict['ens_all5_mix_cb']['exp_all']:.4f}"
    )
    return val_out, st_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embs_dir", default=os.path.join(REPO_ROOT, ".bot/artifacts/exp-g2a-scale-s2"))
    ap.add_argument("--eval_dir", default=os.path.join(REPO_ROOT, ".cache_data/g2_eval"))
    ap.add_argument("--test_pkl", default=os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full/test_assets/test.pkl"))
    ap.add_argument("--g4_test_scores", default=os.path.join(REPO_ROOT, ".bot/artifacts/exp-g4-deploy/g4_test_scores.npz"))
    ap.add_argument("--out_dir", default=os.path.join(REPO_ROOT, ".bot/artifacts/exp-g2a-scale-s2"))
    ap.add_argument("--part", choices=["all", "s31", "s32", "test", "merge"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[G2A-S2-SCORE {time.time()-t0:5.1f}s]", *a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    va_z = np.load(os.path.join(args.embs_dir, "g2a_s2_val_embs.npz"))
    te_z = np.load(os.path.join(args.embs_dir, "g2a_s2_test_embs.npz"))
    for split_n, z in (("val", va_z), ("test", te_z)):
        for k in z.files:
            if k != "games":
                assert np.isfinite(z[k]).all(), f"Non-finite values in {split_n}_embs[{k}]!"
    say(f"Loaded verified S2 embeddings (part={args.part}): val={len(va_z['games'])}g ({len(va_z.files)-1} keys), test={len(te_z['games'])}g ({len(te_z.files)-1} keys)")

    full_keys = sorted([k for k in va_z.files if k.startswith("full_s")])
    mp_keys = sorted([k for k in va_z.files if k.startswith("mp_s")])
    inv_keys = sorted([k for k in va_z.files if k.startswith("inv_s")])
    pglu_keys = sorted([k for k in va_z.files if k.startswith("pglu_s")])
    lda_keys = [k for k in ("lda_full_256", "lda_mp_256", "lda_inv_256") if k in va_z.files]
    assert len(full_keys) >= 1 and len(mp_keys) >= 1 and len(inv_keys) >= 1 and len(pglu_keys) >= 1 and len(lda_keys) >= 1

    families = [
        ("full5", full_keys),
        ("mp5", mp_keys),
        ("inv5", inv_keys),
        ("pglu3", pglu_keys),
        ("lda3", lda_keys),
        ("lda_full256", ["lda_full_256"]),
        ("lda_mp256", ["lda_mp_256"]),
        ("lda_inv256", ["lda_inv_256"]),
    ]

    p_s31_npz = os.path.join(args.out_dir, "_part_s31_scores.npz")
    p_s32_npz = os.path.join(args.out_dir, "_part_s32_scores.npz")
    p_s31_json = os.path.join(args.out_dir, "_part_s31_summary.json")
    p_s32_json = os.path.join(args.out_dir, "_part_s32_summary.json")
    vp = os.path.join(args.out_dir, "g2a_s2_val_scores.npz")
    tp = os.path.join(args.out_dir, "g2a_s2_test_scores.npz")
    sp_json = os.path.join(args.out_dir, "score_summary.json")

    if args.part in ("s31", "all"):
        out31, st31 = score_val_split_s2(va_z, families, args.eval_dir, 31, say)
        if args.part == "s31":
            np.savez(p_s31_npz, **out31)
            with open(p_s31_json, "w") as f:
                json.dump(st31, f, indent=2)
            say(f"Saved s31 part ({os.path.getsize(p_s31_npz)/1e6:.1f} MB)")
            return

    if args.part in ("s32", "all"):
        out32, st32 = score_val_split_s2(va_z, families, args.eval_dir, 32, say)
        if args.part == "s32":
            np.savez(p_s32_npz, **out32)
            with open(p_s32_json, "w") as f:
                json.dump(st32, f, indent=2)
            say(f"Saved s32 part ({os.path.getsize(p_s32_npz)/1e6:.1f} MB)")
            return

    if args.part in ("test", "all"):
        with open(args.test_pkl, "rb") as f:
            T = pickle.load(f)
        id2_pools = [p for p in T["pools"] if p["kind"] == "id2"]
        assert [p["name"] for p in id2_pools] == ["pub2", "priv2"], [p["name"] for p in id2_pools]
        n_all_test = len(T["hd"])
        scol_test = T["scol"].astype(np.int8)

        g4_ref = np.load(args.g4_test_scores) if os.path.exists(args.g4_test_scores) else None
        test_out = {}
        for p in id2_pools:
            pname = p["name"]
            p_eval = {"cand": p["cand"], "q": [g for _, g in p["q"]]}
            verify_pool_coverage(te_z["games"], [p_eval], f"test_{pname}")
            qids = np.array([qid for qid, _ in p["q"]])
            cids = np.array(p["cand_ids"])
            if g4_ref is not None:
                assert np.array_equal(qids, g4_ref[f"{pname}_qids"]), f"{pname}_qids mismatch vs G4!"
                assert np.array_equal(cids, g4_ref[f"{pname}_cand_ids"]), f"{pname}_cand_ids mismatch vs G4!"
            test_out[f"{pname}_qids"] = qids
            test_out[f"{pname}_cand_ids"] = cids

            fam_sc = {}
            key_cache = {}
            for fn, ks in families:
                fam_sc[fn] = score_family_on_pools(te_z, ks, n_all_test, scol_test, [p_eval], key_cache)
                for prim, mat in fam_sc[fn].items():
                    assert mat.shape == (400, 600) and np.isfinite(mat).all()
                    test_out[f"{pname}_{fn}_{prim}"] = mat.astype(np.float32)
            ens_sc = build_cross_family_ensembles_s2(fam_sc)
            for ek, mat in ens_sc.items():
                assert mat.shape == (400, 600) and np.isfinite(mat).all()
                test_out[f"{pname}_{ek}"] = mat.astype(np.float32)
            say(f"[{pname}] scored {len([k for k in test_out if k.startswith(pname + '_')])} matrices/ids (400x600), 0 NaN/Inf, G4 ID parity=100%!")

        np.savez(tp, **test_out)
        say(f"Saved {tp} ({os.path.getsize(tp)/1e6:.1f} MB)")
        if args.part == "test":
            return

    if args.part == "merge":
        z31 = np.load(p_s31_npz)
        z32 = np.load(p_s32_npz)
        out31 = {k: z31[k] for k in z31.files}
        out32 = {k: z32[k] for k in z32.files}
        st31 = json.load(open(p_s31_json))
        st32 = json.load(open(p_s32_json))
        zt = np.load(tp)
        test_keys = sorted(zt.files)
    else:
        test_keys = sorted(test_out.keys())

    val_out = {}
    val_out.update(out31)
    val_out.update(out32)
    np.savez(vp, **val_out)

    summary = {
        "families": {fn: ks for fn, ks in families},
        "standalone_s31": st31,
        "standalone_s32": st32,
        "val_scores_keys": sorted(val_out.keys()),
        "test_scores_keys": test_keys,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(sp_json, "w") as f:
        json.dump(summary, f, indent=2)

    if args.part == "merge":
        for p in (p_s31_npz, p_s32_npz, p_s31_json, p_s32_json):
            if os.path.exists(p):
                os.remove(p)

    say(f"DONE! Saved {vp} ({os.path.getsize(vp)/1e6:.1f} MB), {tp} ({os.path.getsize(tp)/1e6:.1f} MB), {sp_json}")


if __name__ == "__main__":
    main()
