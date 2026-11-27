#!/usr/bin/env python3
"""Track 1: Speaker-Verification Score Calibration (AS-Norm / Trimmed Cohort / Log-Softmax / Pre-Hub)
and Quality Measure Functions (QMF: per-size CL, pairwise color-debiasing, length/consistency/margin).

Fast vectorized implementation (<35s for all experiments across 5 splits).
Strict leakage-free protocol: fit/select ONLY on seed-31; evaluate FROZEN on s32, s33, s34_tm, s35_subp.
"""
import os
import sys
import json
import time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from player_id.rerank.harness import (
    DEFAULT_CACHE, SZ, ValAssets, load_or_build_split,
    zrow, l2norm, rr, paired_summary,
)

torch.set_num_threads(8)


def fit_cl_torch(X, y, lam=1e-2, max_iter=30):
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))
    w = torch.zeros(X.shape[-1], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
    def clo():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ w, yt) + lam * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(clo)
    return w.detach().numpy()


def fit_cl_persize_torch(X, sizes, y, lam=1e-2, lam_diff=0.5, max_iter=35):
    D = X.shape[-1]
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))
    sz_idx = torch.tensor([SZ.index(int(s)) for s in sizes], dtype=torch.long)
    w0 = torch.zeros(D, dtype=torch.float32, requires_grad=True)
    dw = torch.zeros((len(SZ), D), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w0, dw], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
    def clo():
        opt.zero_grad()
        W = w0[None, :] + dw
        logits = torch.einsum("ncd,nd->nc", Xt, W[sz_idx])
        loss = torch.nn.functional.cross_entropy(logits, yt) + lam * (w0 ** 2).sum() + lam_diff * (dw ** 2).sum()
        loss.backward()
        return loss
    opt.step(clo)
    return (w0[None, :] + dw).detach().numpy()


def score_persize(X, sizes, W):
    sz_idx = np.array([SZ.index(int(s)) for s in sizes])
    out = np.empty((X.shape[0], X.shape[1]), np.float32)
    for k in range(len(SZ)):
        m = sz_idx == k
        if m.any():
            out[m] = X[m] @ W[k]
    return out


def compute_observable_meta(assets, split):
    N, nC = split.N, split.n_cand
    q_bfrac = np.zeros(N, np.float32)
    q_len = np.zeros(N, np.float32)
    q_has_hd = np.zeros(N, bool)
    q_intra = np.zeros(N, np.float32)
    c_bfrac = np.zeros((N, nC), np.float32)
    c_len = np.zeros((N, nC), np.float32)
    c_intra = np.zeros((N, nC), np.float32)
    same_col = np.zeros((N, nC), np.float32)

    E_avg = l2norm(np.concatenate([assets.E_seq[m] for m in ("f_s0", "f_s1", "f_s2", "f_s3mn")], axis=1))
    nq_pool = N // len(split.pools)
    for pi, p in enumerate(split.pools):
        sl = slice(pi * nq_pool, (pi + 1) * nq_pool)
        cidx = assets.loc(np.stack(p["cand"]))
        cb = (assets.g_scol[cidx] == 0).mean(1).astype(np.float32)
        cl = np.log1p(assets.g_len[cidx].mean(1)).astype(np.float32)
        Ec = E_avg[cidx]
        gram = np.einsum("cid,cjd->cij", Ec, Ec)
        ci = ((gram.sum((1, 2)) - 10.0) / 90.0).astype(np.float32)

        q_list = [assets.loc(g) for g in p["q"]]
        qb = np.array([(assets.g_scol[g] == 0).mean() for g in q_list], np.float32)
        ql = np.array([np.log1p(assets.g_len[g].mean()) for g in q_list], np.float32)
        qhd = np.array([(assets.g_hd[g] >= 2).any() for g in q_list], bool)
        qi = np.zeros(len(q_list), np.float32)
        for i, g in enumerate(q_list):
            if len(g) > 1:
                eg = E_avg[g]
                gr = eg @ eg.T
                qi[i] = (gr.sum() - len(g)) / (len(g) * (len(g) - 1))
        q_bfrac[sl] = qb; q_len[sl] = ql; q_has_hd[sl] = qhd; q_intra[sl] = qi
        c_bfrac[sl] = cb[None, :]; c_len[sl] = cl[None, :]; c_intra[sl] = ci[None, :]
        same_col[sl] = qb[:, None] * cb[None, :] + (1.0 - qb[:, None]) * (1.0 - cb[None, :])

    return dict(q_bfrac=q_bfrac, q_len=q_len, q_has_hd=q_has_hd, q_intra=q_intra,
                c_bfrac=c_bfrac, c_len=c_len, c_intra=c_intra, same_col=same_col)


def apply_hub_fast(S, n_pools, al, kf, scale=1.0):
    Sn = (S / scale).astype(np.float32).reshape(n_pools, -1, S.shape[1])
    nq = Sn.shape[1]
    k = max(1, int(round(kf * nq)))
    col = np.partition(Sn, nq - k, axis=1)[:, -k:, :].mean(axis=1, keepdims=True)
    return (Sn - al * col).reshape(S.shape).astype(np.float32)


def sweep_hub_fast(S, n_pools, idx, y, scale):
    Sn = (S / scale).astype(np.float32).reshape(n_pools, -1, S.shape[1])
    nq = Sn.shape[1]
    col_sorted = np.sort(Sn, axis=1)
    best_g, best_r = (0.4, 0.02), -1.0
    for kf in (0.1, 0.05, 0.02, 0.01, 0.005):
        k = max(1, int(round(kf * nq)))
        col = col_sorted[:, -k:, :].mean(axis=1, keepdims=True)
        for al in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
            cand_S = (Sn - al * col).reshape(S.shape)
            v = rr(cand_S[idx], y).mean()
            if v > best_r:
                best_r, best_g = v, (al, kf)
    return best_g


def apply_trimmed_asnorm(S, n_pools, mode, g, scale):
    kh, ks, lam = g
    Sn = (S / scale).astype(np.float32).reshape(n_pools, -1, S.shape[1])
    nq, nc = Sn.shape[1], Sn.shape[2]
    col_sorted = np.sort(Sn, axis=1)
    if mode == "full_snorm":
        imp_c = col_sorted[:, :-3, :]
        cz = (Sn - imp_c.mean(axis=1, keepdims=True)) / (imp_c.std(axis=1, keepdims=True) + 1e-6)
        rz = (Sn - Sn.mean(axis=2, keepdims=True)) / (Sn.std(axis=2, keepdims=True) + 1e-6)
        return ((1.0 - lam) * rz + lam * cz).reshape(S.shape).astype(np.float32)
    k_hi = max(ks + 3, int(round(kh * nq)))
    imp_c = col_sorted[:, -k_hi:-ks, :]
    mu_c = imp_c.mean(axis=1, keepdims=True)
    sd_c = imp_c.std(axis=1, keepdims=True) + 1e-6
    if mode == "trim_mean":
        return (Sn - lam * mu_c).reshape(S.shape).astype(np.float32)
    cz = (Sn - mu_c) / sd_c
    if mode == "trim_zblend":
        rz = (Sn - Sn.mean(axis=2, keepdims=True)) / (Sn.std(axis=2, keepdims=True) + 1e-6)
        return ((1.0 - lam) * rz + lam * cz).reshape(S.shape).astype(np.float32)
    kr = max(5, int(round(0.15 * nc)))
    row_sorted = np.sort(Sn, axis=2)
    imp_r = row_sorted[:, :, -kr:-1]
    rz = (Sn - imp_r.mean(axis=2, keepdims=True)) / (imp_r.std(axis=2, keepdims=True) + 1e-6)
    return ((1.0 - lam) * rz + lam * cz).reshape(S.shape).astype(np.float32)


def log_softmax_np(S, beta=1.0):
    x = S.astype(np.float32) * beta
    m = x.max(axis=-1, keepdims=True)
    return (x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))).astype(np.float32)


def build_feature_set(split, meta, name):
    X5 = split.X_v6
    n_pools = len(split.pools)
    if name == "v6_base":
        return X5
    elif name == "v6_plus_seq5":
        return np.concatenate([X5, split.seq5[..., None]], axis=-1)
    elif name == "v6_plus_G_P":
        return np.concatenate([X5, zrow(split.G.mean(0))[..., None], zrow(split.P.mean(0))[..., None]], axis=-1)
    elif name == "v6_plus_color":
        sc = meta["same_col"]; sc_c = sc - sc.mean(1, keepdims=True)
        return np.concatenate([X5, sc_c[..., None]], axis=-1)
    elif name == "v6_plus_color_inter":
        sc = meta["same_col"]; sc_c = sc - sc.mean(1, keepdims=True)
        return np.concatenate([X5, sc_c[..., None], X5 * sc_c[..., None]], axis=-1)
    elif name == "v6_seq5_color":
        X6 = np.concatenate([X5, split.seq5[..., None]], axis=-1)
        sc = meta["same_col"]; sc_c = sc - sc.mean(1, keepdims=True)
        return np.concatenate([X6, sc_c[..., None], X6 * sc_c[..., None]], axis=-1)
    elif name == "v6_seq5_color_qmf":
        X6 = np.concatenate([X5, split.seq5[..., None]], axis=-1)
        sc = meta["same_col"]; sc_c = sc - sc.mean(1, keepdims=True)
        ci = meta["c_intra"]; ci_c = ci - ci.mean(1, keepdims=True)
        ql_c = (meta["q_len"] - 5.4)[:, None, None]
        sh = []
        for j in range(X6.shape[-1]):
            s2 = np.partition(X6[..., j], -2, axis=1)[:, -2:]
            mg = np.clip(s2[:, 1] - s2[:, 0], 0.0, 4.0) - 1.0
            sh.append(X6[..., j] * mg[:, None])
        return np.concatenate([X6, sc_c[..., None], ci_c[..., None], X6 * sc_c[..., None], X6 * ql_c, np.stack(sh, -1)], axis=-1).astype(np.float32)
    elif name == "v6_seq5_logsm":
        X6 = np.concatenate([X5, split.seq5[..., None]], axis=-1)
        lsm = np.stack([log_softmax_np(X6[..., j], beta=1.5) for j in range(X6.shape[-1])], axis=-1)
        return np.concatenate([X6, lsm], axis=-1).astype(np.float32)
    elif name == "v6_seq5_pre_hub":
        X6 = np.concatenate([X5, split.seq5[..., None]], axis=-1)
        X6_dh = np.stack([apply_hub_fast(X6[..., j], n_pools, 0.4, 0.02, 1.0) for j in range(X6.shape[-1])], axis=-1)
        return np.concatenate([X6, X6_dh], axis=-1).astype(np.float32)
    elif name == "v6_seq5_pre_trim":
        X6 = np.concatenate([X5, split.seq5[..., None]], axis=-1)
        X6_tr = np.stack([apply_trimmed_asnorm(X6[..., j], n_pools, "trim_mean", (0.05, 2, 0.5), 1.0) for j in range(X6.shape[-1])], axis=-1)
        return np.concatenate([X6, X6_tr], axis=-1).astype(np.float32)
    raise ValueError(name)


def run_track1():
    t0 = time.time()
    assets = ValAssets(DEFAULT_CACHE)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(DEFAULT_CACHE, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(DEFAULT_CACHE, "cache32.npz")),
        "s33": load_or_build_split(assets, "seed33", 33, reps=8, nq=500, maxcand=400, max_mult=0),
        "s34": load_or_build_split(assets, "seed34_tm", 34, reps=8, nq=333, maxcand=500, max_mult=0),
        "s35": load_or_build_split(assets, "seed35_subp", 35, reps=8, nq=333, maxcand=500, max_mult=2),
    }
    metas = {k: compute_observable_meta(assets, sp) for k, sp in splits.items()}
    s31 = splits["s31"]

    # Exact v6 baseline
    v6_w_all = fit_cl_torch(s31.X_v6, s31.ans)
    S_v6_oof31 = np.zeros((s31.N, s31.n_cand), np.float32)
    for k in range(5):
        tr = np.flatnonzero(s31.fold != k); te = np.flatnonzero(s31.fold == k)
        wk = fit_cl_torch(s31.X_v6[tr], s31.ans[tr])
        Sr = s31.X_v6 @ wk; sc = float(Sr[tr].std(1).mean())
        hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc)
        S_v6_oof31[te] = apply_hub_fast(Sr, 8, hb[0], hb[1], sc)[te]
    Sr31 = s31.X_v6 @ v6_w_all; sc31 = float(Sr31.std(1).mean()); hb31 = (0.4, 0.02)
    base_rr = {"s31": rr(S_v6_oof31, s31.ans)}
    for k in ("s32", "s33", "s34", "s35"):
        base_rr[k] = rr(apply_hub_fast(splits[k].X_v6 @ v6_w_all, 8, hb31[0], hb31[1], sc31), splits[k].ans)
    print(f"BASE v6 (t={time.time()-t0:.1f}s): " + " | ".join(f"{k}={base_rr[k].mean():.4f}" for k in ("s31", "s32", "s33", "s34", "s35")), flush=True)

    results = {}

    def eval_frozen_and_oof(label, fit_all_fn, score_fn, do_oof=True):
        par_all = fit_all_fn(s31, metas["s31"], np.arange(s31.N))
        row = {}
        if do_oof:
            S_oof = np.zeros((s31.N, s31.n_cand), np.float32)
            for k in range(5):
                tr = np.flatnonzero(s31.fold != k); te = np.flatnonzero(s31.fold == k)
                pk = fit_all_fn(s31, metas["s31"], tr)
                S_oof[te] = score_fn(s31, metas["s31"], pk)[te]
            r31 = rr(S_oof, s31.ans)
        else:
            r31 = rr(score_fn(s31, metas["s31"], par_all), s31.ans)
        row["s31"] = paired_summary(r31, base_rr["s31"], s31.sizes, s31.ans_player)
        for k in ("s32", "s33", "s34", "s35"):
            rk = rr(score_fn(splits[k], metas[k], par_all), splits[k].ans)
            row[k] = paired_summary(rk, base_rr[k], splits[k].sizes, splits[k].ans_player)
            if k == "s32":
                m1 = splits[k].sizes == 1
                sc_ans = metas[k]["same_col"][np.arange(splits[k].N), splits[k].ans]
                row["s32_col_lo"] = float(rk[m1 & (sc_ans <= 0.4)].mean())
                row["s32_nohd"] = float(rk[~metas[k]["q_has_hd"]].mean())
        results[label] = row
        s_str = " | ".join(f"{k}:{row[k]['all']:.4f}({row[k]['d']:+.4f},cz={row[k]['cz']:+.1f})" for k in ("s31", "s32", "s33", "s34", "s35"))
        print(f"{label:28s} | {s_str} | lo={row['s32_col_lo']:.4f}", flush=True)
        return par_all

    # --- PART A: Post-fusion AS-Norm / S-Norm on v6 CL scores (fast grid on all s31, plus OOF) ---
    for mode, g_grid in [
        ("trim_mean", [(kh, ks, l_) for kh in (0.03, 0.05, 0.10) for ks in (1, 2) for l_ in (0.3, 0.4, 0.5, 0.6)]),
        ("trim_asnorm", [(kh, ks, l_) for kh in (0.05, 0.10, 0.20) for ks in (1, 2) for l_ in (0.2, 0.3, 0.5)]),
        ("full_snorm", [(1.0, 3, l_) for l_ in (0.15, 0.25, 0.35, 0.45)]),
    ]:
        def make_as(mode=mode, g_grid=g_grid):
            def _fit(sp, mt, idx):
                w = v6_w_all if len(idx) == sp.N else fit_cl_torch(sp.X_v6[idx], sp.ans[idx])
                S = sp.X_v6 @ w; sc = float(S[idx].std(1).mean())
                best = max(g_grid, key=lambda g: rr(apply_trimmed_asnorm(S, 8, mode, g, sc)[idx], sp.ans[idx]).mean())
                return dict(w=w, sc=sc, best=best)
            def _score(sp, mt, par):
                return apply_trimmed_asnorm(sp.X_v6 @ par["w"], len(sp.pools), mode, par["best"], par["sc"])
            return _fit, _score
        f1, f2 = make_as()
        p_ = eval_frozen_and_oof(f"post/{mode}", f1, f2, do_oof=True)
        print(f"   best={p_['best']}", flush=True)

    # --- PART B: Feature sets + CL + Hubness ---
    for fname, lam in [
        ("v6_plus_seq5", 1e-2),
        ("v6_plus_G_P", 1e-2),
        ("v6_plus_color", 1e-2),
        ("v6_plus_color_inter", 5e-2),
        ("v6_seq5_color", 5e-2),
        ("v6_seq5_color_qmf", 1e-1),
        ("v6_seq5_logsm", 5e-2),
        ("v6_seq5_pre_hub", 5e-2),
        ("v6_seq5_pre_trim", 5e-2),
    ]:
        Xmap = {k: build_feature_set(splits[k], metas[k], fname) for k in splits}
        def make_f(Xmap=Xmap, lam=lam):
            def _fit(sp, mt, idx):
                key = sp.name.replace("seed", "s").split("_")[0]
                X = Xmap[key]
                w = fit_cl_torch(X[idx], sp.ans[idx], lam=lam)
                S = X @ w; sc = float(S[idx].std(1).mean())
                hb = sweep_hub_fast(S, len(sp.pools), idx, sp.ans[idx], sc)
                return dict(w=w, sc=sc, hb=hb)
            def _score(sp, mt, par):
                key = sp.name.replace("seed", "s").split("_")[0]
                S = Xmap[key] @ par["w"]
                return apply_hub_fast(S, len(sp.pools), par["hb"][0], par["hb"][1], par["sc"])
            return _fit, _score
        f1, f2 = make_f()
        p_ = eval_frozen_and_oof(f"cl+hub/{fname}", f1, f2, do_oof=True)
        if fname in ("v6_plus_color", "v6_plus_color_inter", "v6_seq5_color"):
            print(f"   w={np.round(p_['w'], 3).tolist()} hb={p_['hb']}", flush=True)

    # --- PART C: Per-Size CL (n=1,2,3,5) + Hubness ---
    for fname, lam, ld in [
        ("v6_base", 1e-2, 0.5),
        ("v6_plus_seq5", 1e-2, 0.5),
        ("v6_seq5_color", 5e-2, 1.0),
    ]:
        Xmap = {k: build_feature_set(splits[k], metas[k], fname) for k in splits}
        def make_ps(Xmap=Xmap, lam=lam, ld=ld):
            def _fit(sp, mt, idx):
                key = sp.name.replace("seed", "s").split("_")[0]
                X = Xmap[key]
                W = fit_cl_persize_torch(X[idx], sp.sizes[idx], sp.ans[idx], lam=lam, lam_diff=ld)
                S = score_persize(X, sp.sizes, W); sc = float(S[idx].std(1).mean())
                hb = sweep_hub_fast(S, len(sp.pools), idx, sp.ans[idx], sc)
                return dict(W=W, sc=sc, hb=hb)
            def _score(sp, mt, par):
                key = sp.name.replace("seed", "s").split("_")[0]
                S = score_persize(Xmap[key], sp.sizes, par["W"])
                return apply_hub_fast(S, len(sp.pools), par["hb"][0], par["hb"][1], par["sc"])
            return _fit, _score
        f1, f2 = make_ps()
        p_ = eval_frozen_and_oof(f"psCL/{fname}", f1, f2, do_oof=True)
        if fname == "v6_plus_seq5":
            print(f"   W_persize={np.round(p_['W'], 3).tolist()} hb={p_['hb']}", flush=True)

    out_path = os.path.join(DEFAULT_CACHE, "exp1_calib_qmf.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"DONE Track 1 in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    run_track1()
