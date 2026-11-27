#!/usr/bin/env python3
"""Step 3: Train 5 Smooth Neural Reranker Families (0% GBDT) & Lock Pure-s31 Simplex Ensemble.

Directly reuses `set_transformer_rerank` smooth permutation-equivariant neural engines:
  1. `set_transformer_2L`        (2-layer Pre-LN Set-Transformer)
  2. `set_transformer_pairbias`  (2-layer Set-Transformer + pairwise score-gap bias + margin aux)
  3. `torch_gated_bilinear_r4`   (low-rank context-gated bilinear listwise ranker)
  4. `torch_resid_listnet_lin`   (linear residual ListNet)
  5. `torch_resid_ctxmlp_sm`     (context MLP residual ranker)

Supports chunked 2-thread CPU execution (`--only <name>`, `--max-seeds <int>`, `--lock-simplex`,
`--fast-smoke`) so every invocation stays well below 100s with seed-level checkpoint resume.
All ensemble weights & alpha are locked STRICTLY on pure s31 OOF (zero s32 contact).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import common_v12 as V12  # noqa: E402
from common_v12 import (  # noqa: E402
    C11,
    CV,
    CQA,
    compute_residual_corr_matrix,
    fit_simplex_nll_weights,
    say,
    top30_mrr,
    train_rerank_family,
)


def get_family_specs(fast_smoke: bool = False) -> list[tuple[str, str, dict]]:
    ep = 8 if fast_smoke else 35
    pat = 3 if fast_smoke else 6
    return [
        (
            "set_transformer_2L",
            "set_transformer",
            dict(d_model=64, n_heads=4, n_layers=2, ff_dim=128, dropout=0.25, lr=1.2e-3, wd=2.5e-2,
                 epochs=ep, batch_size=256, patience=pat, clip_val=5.0, margin_weight=0.0),
        ),
        (
            "set_transformer_pairbias",
            "set_transformer_pairbias",
            dict(d_model=64, n_heads=4, n_layers=2, ff_dim=128, dropout=0.25, lr=1.2e-3, wd=2.5e-2,
                 epochs=ep, batch_size=256, patience=pat, clip_val=5.0, margin_weight=0.10, margin_val=0.5),
        ),
        (
            "torch_gated_bilinear_r4",
            "gated_bilinear",
            dict(hidden=4, dropout=0.25, lr=3.0e-3, wd=5.0e-2,
                 epochs=ep, batch_size=256, patience=pat, clip_val=5.0, margin_weight=0.0),
        ),
        (
            "torch_resid_listnet_lin",
            "linear_listnet",
            dict(hidden=0, dropout=0.25, lr=5.0e-3, wd=1.5e-1,
                 epochs=ep, batch_size=256, patience=pat, clip_val=5.0, margin_weight=0.0),
        ),
        (
            "torch_resid_ctxmlp_sm",
            "ctx_mlp",
            dict(hidden=32, dropout=0.35, lr=1.2e-3, wd=8.0e-2,
                 epochs=ep, batch_size=256, patience=pat, clip_val=5.0, margin_weight=0.0),
        ),
    ]


def _inject_delta(S_base: np.ndarray, topK: np.ndarray, delta: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    S_out = np.asarray(S_base, dtype=np.float32).copy()
    d = np.asarray(delta, dtype=np.float32)
    d = d - d.mean(axis=1, keepdims=True)
    S_out[np.arange(len(S_out))[:, None], topK] += np.float32(alpha) * d
    return S_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dryrun_s1", "live_s2"], default="live_s2")
    ap.add_argument("--g2a-s2-dir", default=V12.DEFAULT_G2A_S2_DIR)
    ap.add_argument("--g3-t3-npz", default=None)
    ap.add_argument("--out-dir", default=V12.DEFAULT_OUT_DIR)
    ap.add_argument("--only", default=None, help="Train a single family name (chunked execution)")
    ap.add_argument("--max-seeds", type=int, default=None, help="Cap number of fold-seeds per call")
    ap.add_argument("--seeds", default="42,102,202")
    ap.add_argument("--fast-smoke", action="store_true", help="1 seed x 8 epochs for fast smoke verification")
    ap.add_argument("--skip-lock", action="store_true", help="Skip Simplex locking (when training chunks)")
    ap.add_argument("--lock-only", action="store_true", help="Skip training and lock Simplex from completed ckpts")
    args = ap.parse_args()

    t0 = time.time()
    say(
        f"Step 3 starting | mode={args.mode} only={args.only} max_seeds={args.max_seeds} "
        f"fast_smoke={args.fast_smoke} lock_only={args.lock_only}",
        t0,
    )
    V12.update_state(args.out_dir, "step3_started", "in_progress")

    pack = np.load(os.path.join(args.out_dir, "_tmp_step2_top30_pack.npz"))
    names = [str(x) for x in pack["names"]]
    groups = [str(x) for x in pack["groups"]]
    F = len(names)
    fidx = np.arange(F, dtype=np.int32)

    sig_groups = ("pillars", "g3", "agree", "joint_bc", "stylo_v2", "new_agree_ix", "seq3", "g2a_s2", "g3_t3")
    sig_idx = np.array([i for i in range(F) if groups[i] in sig_groups], dtype=np.int32)
    ctx_idx = np.array(
        [i for i in range(F) if groups[i] in ("context", "anchor") and ("row_" in names[i] or "ctx_" in names[i] or "rank30" in names[i])],
        dtype=np.int32,
    )
    assert len(sig_idx) > 0 and len(ctx_idx) > 0, f"Empty sig/ctx split: sig={len(sig_idx)} ctx={len(ctx_idx)}"

    X31 = pack["s31_X"].astype(np.float32)
    s2_31 = pack["s31_s2_k"].astype(np.float32)
    y31 = pack["s31_y_pos"].astype(np.int32)
    fold31 = pack["s31_fold"].astype(np.int32)

    extra_X = {
        "s32": pack["s32_X"].astype(np.float32),
        "pub2": pack["pub2_X"].astype(np.float32),
        "priv2": pack["priv2_X"].astype(np.float32),
    }
    extra_s_base = {
        "s32": pack["s32_s2_k"].astype(np.float32),
        "pub2": pack["pub2_s2_k"].astype(np.float32),
        "priv2": pack["priv2_s2_k"].astype(np.float32),
    }

    seeds = (42,) if args.fast_smoke else tuple(int(x) for x in args.seeds.split(",") if x.strip())
    specs = get_family_specs(fast_smoke=args.fast_smoke)
    all_names = [m for m, _, _ in specs]

    meta_path = os.path.join(args.out_dir, "step3_families_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else dict(models={})

    base_mrr = top30_mrr(s2_31, y31)
    say(f"Features={F} (sig={len(sig_idx)}, ctx={len(ctx_idx)}) | seeds={seeds} | base s31 Top30_MRR={base_mrr:.5f}", t0)

    if not args.lock_only:
        run_specs = [s for s in specs if args.only is None or s[0] == args.only]
        assert len(run_specs) > 0, f"Unknown --only family '{args.only}'; valid={all_names}"
        for mname, arch, kw in run_specs:
            ckpt = os.path.join(args.out_dir, f"_tmp_step3_ckpt_{mname}.npz")
            say(f"  Training {mname} (arch={arch})...", t0)
            res = train_rerank_family(
                X31, s2_31, y31, fold31, fidx, arch,
                sig_idx=sig_idx if arch == "gated_bilinear" else None,
                ctx_idx=ctx_idx if arch == "gated_bilinear" else None,
                seeds=seeds,
                extra_X=extra_X,
                extra_s_base=extra_s_base,
                check_determinism_key="pub2",
                ckpt_path=ckpt,
                max_seeds_per_call=args.max_seeds,
                verbose=False,
                **kw,
            )
            assert res["det_diff"] == 0.0, f"Non-zero determinism diff on {mname}: {res['det_diff']}"
            meta["models"][mname] = dict(
                arch=arch,
                completed=bool(res["completed"]),
                mean_ep=round(float(res["mean_ep"]), 2),
                mean_val_nll=round(float(res["mean_val_nll"]), 5),
                oof_mrr=round(float(res["oof_mrr"]), 6),
                det_diff=float(res["det_diff"]),
                seeds=list(seeds),
            )
            say(
                f"  [{mname}] completed={res['completed']} mean_ep={res['mean_ep']:.1f} "
                f"nll={res['mean_val_nll']:.4f} s31_mrr={res['oof_mrr']:.5f} det_diff={res['det_diff']:.1e}",
                t0,
            )
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

    if args.skip_lock:
        say("Skipping Simplex lock (--skip-lock set).", t0)
        return

    # Verify all 5 families completed before locking Simplex on pure s31 OOF
    completed_deltas_31 = {}
    completed_deltas_ex = {k: {} for k in ("s32", "pub2", "priv2")}
    for mname in all_names:
        ckpt = os.path.join(args.out_dir, f"_tmp_step3_ckpt_{mname}.npz")
        if not os.path.exists(ckpt):
            say(f"Family {mname} not yet trained ({ckpt} missing); run remaining chunks then --lock-only.", t0)
            return
        z = np.load(ckpt)
        if not bool(z["done_folds"].all()):
            say(f"Family {mname} partially complete ({int(z['done_folds'].sum())}/5 folds); resume before locking.", t0)
            return
        d31 = z["oof_delta"].astype(np.float32)
        d31 = d31 - d31.mean(axis=1, keepdims=True)
        completed_deltas_31[mname] = d31
        for ek in ("s32", "pub2", "priv2"):
            dex = z[f"ex_{ek}"].astype(np.float32).mean(axis=0)
            dex = dex - dex.mean(axis=1, keepdims=True)
            completed_deltas_ex[ek][mname] = dex

    say("All 5 smooth neural families complete! Locking regularized Simplex strictly on pure s31 OOF...", t0)
    corr_mat = compute_residual_corr_matrix(completed_deltas_31, all_names)
    d_list_31 = [completed_deltas_31[m] for m in all_names]

    # Pure-s31 regularization sweep (reg_l2_uniform in [0.02, 0.05, 0.10] + uniform equal baseline)
    ev = C11.ValClean600Evaluator()
    sqq_s31, _, _ = V12.load_sqq_npz(os.path.join(args.out_dir, "_tmp_step1_sqq.npz"))
    qa_cfg = V12.load_locked_qa_ebbp_cfg()
    S31_base = pack["s31_S_s2"].astype(np.float32)
    top31 = pack["s31_topK"].astype(np.int32)

    candidates = []
    # 1. Equal-weight 5-family average (alpha tuned on pure s31 NLL via 1D or fixed 1.0)
    w_eq = np.full(len(all_names), 1.0 / len(all_names), dtype=np.float64)
    candidates.append(("equal_5fam_a1", w_eq, 1.0, 0.0))

    for reg_l2 in (0.02, 0.05, 0.10):
        w, alpha, tau, nll = fit_simplex_nll_weights(
            s2_31, y31, d_list_31, reg_l2_uniform=reg_l2, reg_entropy=0.01, min_weight=0.05
        )
        candidates.append((f"simplex_l2_{reg_l2:.2f}", w, float(alpha), float(nll)))

    best_cand = None
    best_s31_obj = -1.0
    cand_results = []
    for cname, w, alpha, nll in candidates:
        d31_ens = np.tensordot(w, np.stack(d_list_31, axis=0), axes=(0, 0)).astype(np.float32)
        S31_cand = _inject_delta(S31_base, top31, d31_ens, alpha=alpha)
        res_qa = CQA.eval_clean_split_with_fn(
            ev, "s31", S31_cand,
            lambda S, ctx: V12.QAE.apply_qa_ebbp(S, cfg=qa_cfg, S_qq_emb=ctx["S_qq_dict"]),
            S_qq_by_base_pool=sqq_s31,
        )
        s31_sum = CQA.summarize_eval(res_qa)
        mrr30 = top30_mrr(s2_31 + alpha * d31_ens, y31)
        row = dict(
            name=cname,
            weights={m: round(float(wi), 5) for m, wi in zip(all_names, w)},
            alpha=round(float(alpha), 5),
            pure_nll=round(float(nll), 5),
            s31_top30_mrr=round(float(mrr30), 6),
            s31_qa_ebbp=s31_sum,
        )
        cand_results.append(row)
        say(
            f"  [s31 Simplex] {cname:16s} alpha={alpha:.3f} mrr30={mrr30:.5f} "
            f"s31_qa_s83={s31_sum['sing83']:.6f} m3={s31_sum['mean3']:.6f}",
            t0,
        )
        obj = s31_sum["sing83"] + 0.25 * s31_sum["mean3"]
        if obj > best_s31_obj:
            best_s31_obj = obj
            best_cand = (row, w, alpha)

    assert best_cand is not None
    win_row, w_win, alpha_win = best_cand
    say(f"LOCKED Smooth Ensemble on pure s31: {win_row['name']} | weights={win_row['weights']} | alpha={alpha_win:.4f}", t0)

    # Apply locked blend to s31, s32 (FROZEN), pub2, priv2
    d31_win = np.tensordot(w_win, np.stack(d_list_31, axis=0), axes=(0, 0)).astype(np.float32)
    S31_v12_s2 = _inject_delta(S31_base, top31, d31_win, alpha=alpha_win)

    out_mats = dict(
        s31_S_v12_s2=S31_v12_s2,
        s31_ens_delta=(alpha_win * d31_win).astype(np.float32),
        s31_top30=top31,
    )
    for ek in ("s32", "pub2", "priv2"):
        d_ex = np.tensordot(
            w_win, np.stack([completed_deltas_ex[ek][m] for m in all_names], axis=0), axes=(0, 0)
        ).astype(np.float32)
        S_b = pack[f"{ek}_S_s2"].astype(np.float32)
        tk = pack[f"{ek}_topK"].astype(np.int32)
        S_out = _inject_delta(S_b, tk, d_ex, alpha=alpha_win)
        assert np.isfinite(S_out).all(), f"Non-finite S_v12_s2 on {ek}!"
        out_mats[f"{ek}_S_v12_s2"] = S_out
        out_mats[f"{ek}_ens_delta"] = (alpha_win * d_ex).astype(np.float32)
        out_mats[f"{ek}_top30"] = tk
    for pn in ("pub2", "priv2"):
        out_mats[f"{pn}_qids"] = pack[f"{pn}_qids"]
        out_mats[f"{pn}_cand_ids"] = pack[f"{pn}_cand_ids"]

    out_npz = os.path.join(args.out_dir, "_tmp_step3_rerank_scores.npz")
    np.savez_compressed(out_npz, **out_mats)

    lock_json = dict(
        mode=args.mode,
        fast_smoke=args.fast_smoke,
        seeds=list(seeds),
        n_features=F,
        model_names=all_names,
        families_meta=meta["models"],
        residual_corr_matrix=corr_mat,
        s31_candidates=cand_results,
        locked_ensemble=win_row,
        elapsed_sec=round(time.time() - t0, 2),
    )
    with open(os.path.join(args.out_dir, "step3_s31_locked_ensemble.json"), "w") as f:
        json.dump(lock_json, f, indent=2)

    V12.update_state(
        args.out_dir,
        "step3_done",
        "in_progress",
        dict(locked_ensemble=win_row["name"], s31_qa_sing83=win_row["s31_qa_ebbp"]["sing83"]),
    )
    say(f"Saved _tmp_step3_rerank_scores.npz ({os.path.getsize(out_npz)/1e6:.2f} MB) & step3_s31_locked_ensemble.json", t0)


if __name__ == "__main__":
    main()
