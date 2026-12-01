#!/usr/bin/env python3
"""Pure LightGBM runner (ZERO torch import -> zero macOS libomp conflict).

Optimized for fast 2-thread CPU (~35-55s per 5-fold x 3-seed model):
  - Pre-slices & flattens extra_X (s32/pub2/priv2) once outside fold/seed loops.
  - Builds LightGBM Dataset (histograms) once per fold and reuses across seeds.
  - Incremental checkpointing per model to lgbm_models_preds.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import lightgbm as lgb

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-gbdt-rerank")


def fit_base_temp(s_base: np.ndarray, y_pos: np.ndarray) -> float:
    m = y_pos >= 0
    S = s_base[m].astype(np.float64)
    y = y_pos[m].astype(np.int64)
    rows = np.arange(len(y))
    return float(minimize_scalar(lambda t: float(np.mean(logsumexp(t * S, axis=1) - (t * S)[rows, y])), bounds=(0.1, 10.0), method="bounded").x)


def top30_mrr(scores: np.ndarray, y_pos: np.ndarray) -> float:
    m = y_pos >= 0
    S = scores[m]
    y = y_pos[m]
    s_true = S[np.arange(len(y)), y][:, None]
    ranks = (S > s_true).sum(axis=1) + 1
    out = np.zeros(len(y_pos), dtype=np.float64)
    out[m] = 1.0 / ranks
    return float(out.mean())


def _make_listce_obj(K: int = 30):
    def fobj(preds: np.ndarray, train_data: lgb.Dataset):
        y = train_data.get_label().astype(np.float64).reshape(-1, K)
        s = preds.astype(np.float64).reshape(-1, K)
        s = s - s.max(axis=1, keepdims=True)
        ex = np.exp(s)
        p = ex / (ex.sum(axis=1, keepdims=True) + 1e-12)
        grad = (p - y).reshape(-1)
        hess = np.maximum(p * (1.0 - p), 1e-4).reshape(-1)
        return grad, hess
    return fobj


def _make_listce_eval(K: int = 30):
    def feval(preds: np.ndarray, eval_data: lgb.Dataset):
        y = eval_data.get_label().reshape(-1, K)
        y_pos = y.argmax(axis=1)
        s = preds.astype(np.float64).reshape(-1, K)
        ce = float(np.mean(logsumexp(s, axis=1) - s[np.arange(len(y_pos)), y_pos]))
        return "list_ce", ce, False
    return feval


def train_lgbm_listce(
    X31, s2_31, y31, fold31, fidx, params, seeds=(42, 102, 202),
    num_boost_round=350, early_stopping_rounds=30,
    extra_X=None, extra_s2=None,
):
    N, K, _ = X31.shape
    F = len(fidx)
    X_sel = np.ascontiguousarray(X31[:, :, fidx], dtype=np.float32)
    ex_2d = {k: np.ascontiguousarray(v[:, :, fidx].reshape(-1, F), dtype=np.float32) for k, v in (extra_X or {}).items()}
    oof_delta = np.zeros((N, K), dtype=np.float64)
    ex_delta = {k: np.zeros((v.shape[0], K), dtype=np.float64) for k, v in (extra_X or {}).items()}
    feat_imp = np.zeros(F, dtype=np.float64)
    best_iters = []

    valid = y31 >= 0
    y_oh = np.zeros((N, K), dtype=np.float32)
    y_oh[valid, y31[valid]] = 1.0
    fobj = _make_listce_obj(K)
    feval = _make_listce_eval(K)

    for fk in range(5):
        tr_q = np.flatnonzero((fold31 != fk) & valid)
        va_q = np.flatnonzero((fold31 == fk) & valid)
        te_all = np.flatnonzero(fold31 == fk)
        tau = fit_base_temp(s2_31[tr_q], y31[tr_q])

        X_tr = X_sel[tr_q].reshape(-1, F)
        y_tr = y_oh[tr_q].reshape(-1)
        init_tr = (tau * s2_31[tr_q]).reshape(-1)

        X_va = X_sel[va_q].reshape(-1, F)
        y_va = y_oh[va_q].reshape(-1)
        init_va = (tau * s2_31[va_q]).reshape(-1)

        X_te = X_sel[te_all].reshape(-1, F)
        fold_d = np.zeros((len(te_all), K), dtype=np.float64)

        ds_params = dict(max_bin=127, force_row_wise=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, init_score=init_tr, params=ds_params, free_raw_data=False).construct()
        dva = lgb.Dataset(X_va, label=y_va, init_score=init_va, reference=dtr, params=ds_params, free_raw_data=False).construct()

        for sd in seeds:
            p = dict(
                boosting_type="gbdt",
                max_bin=127,
                n_jobs=2,
                verbosity=-1,
                seed=sd + fk * 1000,
                feature_fraction_seed=sd + fk * 1000 + 7,
                bagging_seed=sd + fk * 1000 + 13,
                deterministic=True,
                force_row_wise=True,
                objective=fobj,
            )
            p.update(params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bst = lgb.train(
                    p, dtr, num_boost_round=num_boost_round, valid_sets=[dva], feval=feval,
                    callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
                )
            bi = bst.best_iteration if bst.best_iteration and bst.best_iteration > 0 else num_boost_round
            best_iters.append(int(bi))
            feat_imp += bst.feature_importance(importance_type="gain") / (5.0 * len(seeds))

            d_te = bst.predict(X_te, num_iteration=bi).reshape(-1, K)
            fold_d += (d_te / tau) / len(seeds)

            for ek, Xe2 in ex_2d.items():
                d_ex = bst.predict(Xe2, num_iteration=bi).reshape(-1, K)
                ex_delta[ek] += (d_ex / tau) / (5.0 * len(seeds))

        oof_delta[te_all] = fold_d

    oof_logits = (s2_31 + oof_delta).astype(np.float32)
    ex_logits = {k: (extra_s2[k] + ex_delta[k]).astype(np.float32) for k in ex_delta}
    return dict(
        oof_delta=oof_delta.astype(np.float32),
        oof_logits=oof_logits,
        ex_delta={k: v.astype(np.float32) for k, v in ex_delta.items()},
        ex_logits=ex_logits,
        feat_imp=feat_imp,
        mean_iter=float(np.mean(best_iters)),
        oof_mrr=top30_mrr(oof_logits, y31),
    )


def train_lgbm_lambdarank(
    X31, s2_31, y31, fold31, fidx, params, use_init_score=False, seeds=(42, 102, 202),
    num_boost_round=350, early_stopping_rounds=30,
    extra_X=None, extra_s2=None,
):
    N, K, _ = X31.shape
    F = len(fidx)
    X_sel = np.ascontiguousarray(X31[:, :, fidx], dtype=np.float32)
    ex_2d = {k: np.ascontiguousarray(v[:, :, fidx].reshape(-1, F), dtype=np.float32) for k, v in (extra_X or {}).items()}
    oof_raw = np.zeros((N, K), dtype=np.float64)
    ex_raw = {k: np.zeros((v.shape[0], K), dtype=np.float64) for k, v in (extra_X or {}).items()}
    feat_imp = np.zeros(F, dtype=np.float64)
    best_iters = []

    valid = y31 >= 0
    y_bin = np.zeros((N, K), dtype=np.int32)
    y_bin[valid, y31[valid]] = 1

    for fk in range(5):
        tr_q = np.flatnonzero((fold31 != fk) & valid)
        va_q = np.flatnonzero((fold31 == fk) & valid)
        te_all = np.flatnonzero(fold31 == fk)
        tau = fit_base_temp(s2_31[tr_q], y31[tr_q]) if use_init_score else 1.0

        X_tr = X_sel[tr_q].reshape(-1, F)
        y_tr = y_bin[tr_q].reshape(-1)
        g_tr = np.full(len(tr_q), K, dtype=np.int32)
        init_tr = (tau * s2_31[tr_q]).reshape(-1) if use_init_score else None

        X_va = X_sel[va_q].reshape(-1, F)
        y_va = y_bin[va_q].reshape(-1)
        g_va = np.full(len(va_q), K, dtype=np.int32)
        init_va = (tau * s2_31[va_q]).reshape(-1) if use_init_score else None

        X_te = X_sel[te_all].reshape(-1, F)
        fold_p = np.zeros((len(te_all), K), dtype=np.float64)

        ds_params = dict(max_bin=127, force_row_wise=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, group=g_tr, init_score=init_tr, params=ds_params, free_raw_data=False).construct()
        dva = lgb.Dataset(X_va, label=y_va, group=g_va, init_score=init_va, reference=dtr, params=ds_params, free_raw_data=False).construct()

        for sd in seeds:
            p = dict(
                objective="lambdarank",
                metric="ndcg",
                ndcg_eval_at=[1, 3, 5],
                lambdarank_truncation_level=10,
                max_bin=127,
                n_jobs=2,
                verbosity=-1,
                seed=sd + fk * 1000,
                feature_fraction_seed=sd + fk * 1000 + 7,
                bagging_seed=sd + fk * 1000 + 13,
                deterministic=True,
                force_row_wise=True,
            )
            p.update(params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bst = lgb.train(
                    p, dtr, num_boost_round=num_boost_round, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
                )
            bi = bst.best_iteration if bst.best_iteration and bst.best_iteration > 0 else num_boost_round
            best_iters.append(int(bi))
            feat_imp += bst.feature_importance(importance_type="gain") / (5.0 * len(seeds))

            raw_te = bst.predict(X_te, num_iteration=bi).reshape(-1, K)
            fold_p += (raw_te / tau) / len(seeds)

            for ek, Xe2 in ex_2d.items():
                raw_ex = bst.predict(Xe2, num_iteration=bi).reshape(-1, K)
                ex_raw[ek] += (raw_ex / tau) / (5.0 * len(seeds))

        oof_raw[te_all] = fold_p

    if use_init_score:
        oof_delta = oof_raw.astype(np.float32)
        oof_logits = (s2_31 + oof_raw).astype(np.float32)
        ex_delta = {k: v.astype(np.float32) for k, v in ex_raw.items()}
        ex_logits = {k: (extra_s2[k] + v).astype(np.float32) for k, v in ex_raw.items()}
    else:
        oof_delta = oof_raw.astype(np.float32)
        oof_logits = oof_raw.astype(np.float32)
        ex_delta = {k: v.astype(np.float32) for k, v in ex_raw.items()}
        ex_logits = {k: v.astype(np.float32) for k, v in ex_raw.items()}

    return dict(
        oof_delta=oof_delta,
        oof_logits=oof_logits,
        ex_delta=ex_delta,
        ex_logits=ex_logits,
        feat_imp=feat_imp,
        mean_iter=float(np.mean(best_iters)),
        oof_mrr=top30_mrr(oof_logits, y31),
    )


def get_fsets(names, groups, flagged_names):
    def idx(gs):
        return np.array(
            [i for i, (nm, g) in enumerate(zip(names, groups)) if g in gs and nm not in flagged_names],
            dtype=np.int32,
        )
    return {
        "F0_local": idx(("anchor", "pillars", "g3", "agree", "context")),
        "F1_bgcol": idx(("anchor", "pillars", "g3", "agree", "context", "col_bg")),
        "F2_tailcol": idx(("anchor", "pillars", "g3", "agree", "context", "col_bg", "col_tail")),
        "F0_seq3": idx(("anchor", "pillars", "g3", "agree", "context", "seq3")),
        "F1_seq3": idx(("anchor", "pillars", "g3", "agree", "context", "col_bg", "seq3")),
    }


def _load_existing_npz(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ablation", "models"], required=True)
    ap.add_argument("--fset", default="F0_local")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    only_set = set(x.strip() for x in args.only.split(",") if x.strip())

    pack = np.load(os.path.join(OUT_DIR, "top30_feature_pack.npz"), allow_pickle=False)
    parity = json.load(open(os.path.join(OUT_DIR, "feature_parity_audit.json")))
    flagged = set(r["name"] for r in parity["flagged"])
    names = [str(x) for x in pack["names"]]
    groups = [str(x) for x in pack["groups"]]
    fsets = get_fsets(names, groups, flagged)

    X31 = pack["s31_X"].astype(np.float32)
    s2_31 = pack["s31_s2_k"].astype(np.float32)
    y31 = pack["s31_y_pos"].astype(np.int32)
    fold31 = pack["s31_fold"].astype(np.int32)
    base_mrr = top30_mrr(s2_31, y31)
    say(f"Loaded feature pack. Baseline s31 Top30_MRR={base_mrr:.5f}")

    if args.mode == "models":
        fidx = fsets[args.fset]
        extra_X = {k: pack[f"{k}_X"].astype(np.float32) for k in ("s32", "pub2", "priv2")}
        extra_s2 = {k: pack[f"{k}_s2_k"].astype(np.float32) for k in ("s32", "pub2", "priv2")}

        specs = [
            ("lgbm_listce_d3", "listce", dict(learning_rate=0.05, max_depth=3, num_leaves=7, min_child_samples=160, colsample_bytree=0.50, subsample=0.80, subsample_freq=1, reg_alpha=2.0, reg_lambda=12.0)),
            ("lgbm_listce_d4_et", "listce", dict(learning_rate=0.05, max_depth=4, num_leaves=12, min_child_samples=140, colsample_bytree=0.55, subsample=0.80, subsample_freq=1, reg_alpha=1.5, reg_lambda=12.0, extra_trees=True)),
            ("lgbm_listce_d2_ultra", "listce", dict(learning_rate=0.05, max_depth=2, num_leaves=4, min_child_samples=200, colsample_bytree=0.50, subsample=0.80, subsample_freq=1, reg_alpha=3.0, reg_lambda=15.0)),
            ("lgbm_lambdarank_resid", "lr_resid", dict(learning_rate=0.05, max_depth=3, num_leaves=7, min_child_samples=160, colsample_bytree=0.50, subsample=0.80, subsample_freq=1, reg_alpha=2.0, reg_lambda=12.0, extra_trees=True)),
            ("lgbm_lambdarank_standalone", "lr_stand", dict(learning_rate=0.05, max_depth=4, num_leaves=12, min_child_samples=140, colsample_bytree=0.50, subsample=0.80, subsample_freq=1, reg_alpha=1.5, reg_lambda=10.0, extra_trees=True)),
        ]
        npz_p = os.path.join(OUT_DIR, "lgbm_models_preds.npz")
        meta_p = os.path.join(OUT_DIR, "lgbm_models_meta.json")
        save_d = _load_existing_npz(npz_p)
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else dict(fset=args.fset, n_feats=int(len(fidx)), models={})
        meta["fset"] = args.fset
        meta["n_feats"] = int(len(fidx))

        for mname, mkind, mp in specs:
            if only_set and mname not in only_set:
                continue
            ts = time.time()
            if mkind == "listce":
                r = train_lgbm_listce(X31, s2_31, y31, fold31, fidx, mp, seeds=(42, 102, 202), extra_X=extra_X, extra_s2=extra_s2)
            elif mkind == "lr_resid":
                r = train_lgbm_lambdarank(X31, s2_31, y31, fold31, fidx, mp, use_init_score=True, seeds=(42, 102, 202), extra_X=extra_X, extra_s2=extra_s2)
            else:
                r = train_lgbm_lambdarank(X31, s2_31, y31, fold31, fidx, mp, use_init_score=False, seeds=(42, 102, 202), extra_X=extra_X, extra_s2=extra_s2)

            save_d[f"{mname}_s31_delta"] = r["oof_delta"]
            save_d[f"{mname}_s31_logits"] = r["oof_logits"]
            for ek in ("s32", "pub2", "priv2"):
                save_d[f"{mname}_{ek}_delta"] = r["ex_delta"][ek]
                save_d[f"{mname}_{ek}_logits"] = r["ex_logits"][ek]

            imp_ord = np.argsort(-r["feat_imp"])[:15]
            top_f = [(names[fidx[j]], round(float(r["feat_imp"][j]), 2)) for j in imp_ord]
            meta["models"][mname] = dict(
                kind=mkind, params=mp, mean_iter=round(r["mean_iter"], 1),
                s31_oof_mrr=round(r["oof_mrr"], 6), sec=round(time.time() - ts, 1),
                top_features=top_f,
            )
            np.savez_compressed(npz_p, **save_d)
            with open(meta_p, "w") as f:
                json.dump(meta, f, indent=2)
            say(f"  [{mname:26s}] it={r['mean_iter']:5.1f} s31_Top30_MRR={r['oof_mrr']:.5f} ({r['oof_mrr']-base_mrr:+.5f}) in {time.time()-ts:.1f}s")
            if mname in ("lgbm_listce_d3", "lgbm_listce_d4_et"):
                say("    Top-10 gain features:", top_f[:10])


if __name__ == "__main__":
    main()
