#!/usr/bin/env python3
"""Step 1A: Train 5 Orthogonal Smooth Neural Stage-2 Families (5-fold x 3 seeds, pure s31 OOF).

Supports --only <model_names>, --folds <0,1,2>, and --max-seeds <N> with seed-level checkpointing
so Set-Transformer runs cleanly within short wall-clock chunks on 2-thread CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TORCH_NUM_THREADS"] = "2"

import numpy as np
import torch

torch.set_num_threads(2)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
for _p in (WORKTREE, THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common_str import OUT_DIR, update_state
from player_id.set_transformer_rerank.trainer import top30_mrr, train_rerank_family


def _load_existing_npz(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated subset of model names to run")
    ap.add_argument("--folds", default="", help="Optional comma-separated fold indices e.g. 0,1,2")
    ap.add_argument("--max-seeds", type=int, default=0, help="Max seeds to run in this invocation (0=all)")
    args = ap.parse_args()
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    run_folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()] if args.folds else None
    max_seeds = args.max_seeds if args.max_seeds > 0 else None

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    pack = np.load(os.path.join(OUT_DIR, "_tmp_top30_263_pack.npz"), allow_pickle=False)
    names = [str(x) for x in pack["names"]]
    groups = [str(x) for x in pack["groups"]]
    F = len(names)
    assert F == 263, f"Expected 263 clean features, got {F}"

    fidx = np.arange(F, dtype=np.int32)
    sig_idx = np.array(
        [i for i in range(F) if groups[i] in ("pillars", "g3", "agree", "joint_bc", "stylo_v2", "new_agree_ix", "seq3")],
        dtype=np.int32,
    )
    ctx_idx = np.array(
        [i for i in range(F) if groups[i] in ("context", "anchor") and ("row_" in names[i] or "ctx_" in names[i] or "rank30" in names[i])],
        dtype=np.int32,
    )

    X31 = pack["s31_X"].astype(np.float32)
    s2_31 = pack["s31_s2_k"].astype(np.float32)
    y31 = pack["s31_y_pos"].astype(np.int32)
    fold31 = pack["s31_fold"].astype(np.int32)

    extra_X = {k: pack[f"{k}_X"].astype(np.float32) for k in ("s32", "pub2", "priv2")}
    extra_s2 = {k: pack[f"{k}_s2_k"].astype(np.float32) for k in ("s32", "pub2", "priv2")}

    base_mrr = top30_mrr(s2_31, y31)
    say(f"Training smooth neural families on 263 parity-clean features (sig={len(sig_idx)}, ctx={len(ctx_idx)}), base s31 Top30_MRR={base_mrr:.5f}")

    specs = [
        (
            "set_transformer_2L",
            "set_transformer",
            dict(d_model=64, n_heads=4, n_layers=2, ff_dim=128, dropout=0.25, lr=1.2e-3, wd=2.5e-2, epochs=35, batch_size=256, patience=6, clip_val=5.0, margin_weight=0.0),
        ),
        (
            "set_transformer_pairbias",
            "set_transformer_pairbias",
            dict(d_model=64, n_heads=4, n_layers=2, ff_dim=128, dropout=0.25, lr=1.2e-3, wd=2.5e-2, epochs=35, batch_size=256, patience=6, clip_val=5.0, margin_weight=0.10, margin_val=0.5),
        ),
        (
            "torch_gated_bilinear_r4",
            "gated_bilinear",
            dict(hidden=4, dropout=0.25, lr=3.0e-3, wd=5.0e-2, epochs=35, batch_size=256, patience=6, clip_val=5.0, margin_weight=0.0),
        ),
        (
            "torch_resid_listnet_lin",
            "linear_listnet",
            dict(hidden=0, dropout=0.25, lr=5.0e-3, wd=1.5e-1, epochs=35, batch_size=256, patience=6, clip_val=5.0, margin_weight=0.0),
        ),
        (
            "torch_resid_ctxmlp_sm",
            "ctx_mlp",
            dict(hidden=32, dropout=0.35, lr=1.2e-3, wd=8.0e-2, epochs=35, batch_size=256, patience=6, clip_val=5.0, margin_weight=0.0),
        ),
    ]

    npz_p = os.path.join(OUT_DIR, "_tmp_smooth_preds.npz")
    meta_p = os.path.join(OUT_DIR, "step1_families_meta.json")
    save_d = _load_existing_npz(npz_p)
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else dict(n_feats=F, base_s31_top30_mrr=round(base_mrr, 6), models={})

    for mname, arch, kw in specs:
        if only_set and mname not in only_set:
            continue
        ts = time.time()
        ckpt_p = os.path.join(OUT_DIR, f"_tmp_ckpt_{mname}.npz")
        r = train_rerank_family(
            X31, s2_31, y31, fold31, fidx, arch,
            sig_idx=sig_idx, ctx_idx=ctx_idx,
            seeds=(42, 102, 202),
            extra_X=extra_X, extra_s_base=extra_s2,
            check_determinism_key="pub2",
            ckpt_path=ckpt_p,
            run_folds=run_folds,
            max_seeds_per_call=max_seeds,
            verbose=True,
            **kw,
        )
        if not r["completed"]:
            say(f"  [{mname:26s}] partial folds done={r['done_folds']} in {time.time()-ts:.1f}s (checkpoint saved)")
            continue

        assert r["det_diff"] == 0.0, f"Determinism check failed for {mname}: {r['det_diff']}"
        save_d[f"{mname}_s31_delta"] = r["oof_delta"]
        for ek in ("s32", "pub2", "priv2"):
            save_d[f"{mname}_{ek}_delta"] = r["ex_delta"][ek]

        meta["models"][mname] = dict(
            arch=arch,
            params=kw,
            mean_ep=round(r["mean_ep"], 1),
            mean_val_nll=round(r["mean_val_nll"], 5),
            s31_oof_mrr=round(r["oof_mrr"], 6),
            s31_oof_delta_std=round(float(r["oof_delta"].std()), 5),
            det_diff=r["det_diff"],
            sec=round(time.time() - ts, 1),
        )
        np.savez_compressed(npz_p, **save_d)
        with open(meta_p, "w") as f:
            json.dump(meta, f, indent=2)
        if os.path.exists(ckpt_p):
            os.remove(ckpt_p)
        say(
            f"  [{mname:26s}] ep={r['mean_ep']:4.1f} nll={r['mean_val_nll']:.4f} "
            f"s31_Top30_MRR={r['oof_mrr']:.5f} ({r['oof_mrr']-base_mrr:+.5f}) "
            f"std={r['oof_delta'].std():.4f} det={r['det_diff']:.1e} in {time.time()-ts:.1f}s"
        )

    update_state("step1a_families_trained", "in_progress", dict(trained_models=list(meta["models"].keys())))
    say(f"Done Step 1A in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
