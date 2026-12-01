#!/usr/bin/env python3
"""Track G4 Color-Demeaned, Color-Mismatch Diagnostic & CosFace MLP Pilot:
Tests whether color-conditioned and (color x hd>0)-conditioned standardization of
v2_f35 (805d) and joint1610 = [v2_f35, v2_f35_opponent] (1610d):
  1. Improves standalone accuracy and paired gain over exact v6 on seed-31 (OOF)
     and FROZEN seed-32;
  2. Mitigates the -0.2773 color-mismatch cliff on n=1 id2 queries identified in AUDIT.md
     (comparing raw vs color-demeaned vs colhd-demeaned side by side);
  3. Gains further from a CosFace MLP trained on Fisher-LDA 256d representations.

Zero large disk writes on the RTX 5060 workstation; OMP_NUM_THREADS=2; pure CPU.
"""
import os
import sys
import gc
import json
import math
import time
import numpy as np

TH = int(os.environ.get("G4_THREADS", "2"))
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(TH)

if os.environ.get("PYLIB"):
    sys.path.insert(0, os.environ["PYLIB"])
sys.path.insert(0, os.environ["PLAYER_ID_SRC"])
sys.path.insert(0, os.environ["HSL_CODE"])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(TH)

from common import ROOT, load_val
import seqx_eval as sx
import run_pilot as rp

T0 = time.time()


def log(msg):
    print(f"[CLR {time.time() - T0:6.1f}s] {msg}", file=sys.stderr, flush=True)


def load_grouped_standardized_parquet(path, cols, tg, group_arr, n_all):
    """Standardize each feature within each stratum of group_arr (strictly fitted
    on non-val training games tg). Clip to [-8, 8], NaN -> 0.
    """
    t = pq.read_table(path, columns=["gidx"] + cols)
    g = t["gidx"].to_numpy()
    assert len(g) >= n_all and (g[:n_all] == np.arange(n_all)).all()
    d = len(cols)
    Z = np.empty((n_all, d), dtype=np.float32)

    tr_mask = np.zeros(n_all, dtype=bool)
    tr_mask[tg] = True
    uniq_g = np.unique(group_arr)
    g_all_idx = {gv: np.flatnonzero(group_arr == gv) for gv in uniq_g}
    g_tr_idx = {gv: np.flatnonzero((group_arr == gv) & tr_mask) for gv in uniq_g}

    for j, c in enumerate(cols):
        arr = t[c].to_numpy(zero_copy_only=False).astype(np.float32)[:n_all]
        out = np.empty(n_all, dtype=np.float32)
        for gv in uniq_g:
            idx_tr = g_tr_idx[gv]
            idx_all = g_all_idx[gv]
            trv = arr[idx_tr]
            mu = float(np.nanmean(trv))
            sd = float(np.nanstd(trv)) + 1e-6
            v = np.clip((arr[idx_all] - mu) / sd, -8.0, 8.0)
            v[np.isnan(v)] = 0.0
            out[idx_all] = v
        Z[:, j] = out
    del t
    return Z


def color_diagnostics(S, split, color_arr, base_r=None):
    """Quantify n=1 Black vs White and matched (>=6/10) vs mismatched (<=4/10) color cliff."""
    r = rp.rr(S, split.ans)
    t1 = rp.top1(S, split.ans)
    q_is_n1 = split.sizes == 1
    q_col = np.full(split.N, -1, dtype=np.int32)
    cand_match_cnt = np.full(split.N, -1, dtype=np.int32)
    qi = 0
    for p in split.pools:
        for li, g in enumerate(p["q"]):
            if len(g) == 1:
                c = int(color_arr[g[0]])
                q_col[qi] = c
                ans_games = p["cand"][int(p["ans"][li])]
                cand_match_cnt[qi] = int((color_arr[ans_games] == c).sum())
            qi += 1
    assert qi == split.N

    def sl_stats(mask):
        res = {
            "n": int(mask.sum()),
            "rr": round(float(r[mask].mean()), 6),
            "top1": round(float(t1[mask].mean()), 6),
        }
        if base_r is not None:
            d = (r - base_r)[mask]
            res["d_rr"] = round(float(d.mean()), 6)
            res["se"] = round(float(d.std() / math.sqrt(len(d))), 6)
        return res

    m_black = q_is_n1 & (q_col == 0)
    m_white = q_is_n1 & (q_col == 1)
    m_match = q_is_n1 & (cand_match_cnt >= 6)
    m_mid = q_is_n1 & (cand_match_cnt == 5)
    m_mismatch = q_is_n1 & (cand_match_cnt <= 4)

    out = {
        "n1_black": sl_stats(m_black),
        "n1_white": sl_stats(m_white),
        "n1_match_ge6": sl_stats(m_match),
        "n1_eq5": sl_stats(m_mid),
        "n1_mismatch_le4": sl_stats(m_mismatch),
    }
    out["cliff_mismatch_minus_match_rr"] = round(
        out["n1_mismatch_le4"]["rr"] - out["n1_match_ge6"]["rr"], 6
    )
    return out


def eval_with_color_fast(name, S31, S32, A, B, v6_base, color_arr):
    """Single-pass strict paired v6 evaluation + n=1 color-mismatch diagnostics."""
    is_multi = (S31.ndim == 3)
    if not is_multi:
        S31_z = rp.zscore(S31)
        S32_z = rp.zscore(S32)
        e31, e32 = S31_z[..., None], S32_z[..., None]
        st31 = rp.metric_summary(rp.rr(S31_z, A.ans), rp.top1(S31_z, A.ans), A.sizes)
        st32 = rp.metric_summary(rp.rr(S32_z, B.ans), rp.top1(S32_z, B.ans), B.sizes)
    else:
        e31 = np.stack([rp.zscore(S31[..., j]) for j in range(S31.shape[-1])], axis=-1)
        e32 = np.stack([rp.zscore(S32[..., j]) for j in range(S32.shape[-1])], axis=-1)
        S31_z, S32_z = rp.zscore(e31.mean(-1)), rp.zscore(e32.mean(-1))
        st31 = rp.metric_summary(rp.rr(S31_z, A.ans), rp.top1(S31_z, A.ans), A.sizes)
        st32 = rp.metric_summary(rp.rr(S32_z, B.ans), rp.top1(S32_z, B.ans), B.sizes)

    X31 = np.concatenate([A.X_v6, e31], axis=-1).astype(np.float32)
    X32 = np.concatenate([B.X_v6, e32], axis=-1).astype(np.float32)
    m_extra = e31.shape[-1]
    w_warm = np.concatenate([v6_base["w_v6"], np.zeros(m_extra, dtype=np.float32)])

    S_oof31 = np.zeros((A.N, 400), np.float32)
    S_oof31_cl = np.zeros((A.N, 400), np.float32)
    hub_folds = []
    for k in range(5):
        tr = np.flatnonzero(A.fold != k)
        te = np.flatnonzero(A.fold == k)
        P_cl, P_ch = rp.fit_v6_both(X31, A.ans, A.pool, tr, w_init=w_warm)
        S_oof31_cl[te] = rp.apply_v6_pipeline(X31, A.pool, te, P_cl)
        S_oof31[te] = rp.apply_v6_pipeline(X31, A.pool, te, P_ch)
        hub_folds.append(list(P_ch["hub"]))

    P_all_cl, P_all_ch = rp.fit_v6_both(X31, A.ans, A.pool, np.arange(A.N), w_init=w_warm)
    S_frz32_cl = rp.apply_v6_pipeline(X32, B.pool, np.arange(B.N), P_all_cl)
    S_frz32 = rp.apply_v6_pipeline(X32, B.pool, np.arange(B.N), P_all_ch)

    S_oof32 = np.zeros((B.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(B.fold != k)
        te = np.flatnonzero(B.fold == k)
        _, P_ch = rp.fit_v6_both(X32, B.ans, B.pool, tr, w_init=w_warm)
        S_oof32[te] = rp.apply_v6_pipeline(X32, B.pool, te, P_ch)

    r31, t31 = rp.rr(S_oof31, A.ans), rp.top1(S_oof31, A.ans)
    r32, t32 = rp.rr(S_frz32, B.ans), rp.top1(S_frz32, B.ans)
    r32o, t32o = rp.rr(S_oof32, B.ans), rp.top1(S_oof32, B.ans)

    w_t = np.round(P_all_ch["w"][5:], 4).tolist()
    res = {
        "standalone_s31": st31,
        "standalone_s32": st32,
        "v6_clhub_s31_oof": rp.paired_summary(r31, t31, v6_base["r31"], v6_base["t31"], A.sizes, A.apl),
        "v6_clhub_s32_frozen": rp.paired_summary(r32, t32, v6_base["r32"], v6_base["t32"], B.sizes, B.apl),
        "v6_clhub_s32_oof": rp.paired_summary(r32o, t32o, v6_base["r32o"], v6_base["t32o"], B.sizes, B.apl),
        "v6_cl_only_s31_oof": rp.paired_summary(rp.rr(S_oof31_cl, A.ans), rp.top1(S_oof31_cl, A.ans), v6_base["r31_cl"], v6_base["t31_cl"], A.sizes, A.apl),
        "v6_cl_only_s32_frozen": rp.paired_summary(rp.rr(S_frz32_cl, B.ans), rp.top1(S_frz32_cl, B.ans), v6_base["r32_cl"], v6_base["t32_cl"], B.sizes, B.apl),
        "params31": {"w": np.round(P_all_ch["w"], 4).tolist(), "w_teacher": w_t[0] if m_extra == 1 else w_t, "hub": list(P_all_ch["hub"]), "hub_folds": hub_folds},
        "color_standalone_s31": color_diagnostics(S31_z, A, color_arr),
        "color_v6_plus_T_s31": color_diagnostics(S_oof31, A, color_arr, base_r=v6_base["r31"]),
        "color_v6_plus_T_s32": color_diagnostics(S_frz32, B, color_arr, base_r=v6_base["r32"]),
    }
    s31 = res["v6_clhub_s31_oof"]
    s32 = res["v6_clhub_s32_frozen"]
    c31 = res["color_v6_plus_T_s31"]
    c32 = res["color_v6_plus_T_s32"]
    cs = res["color_standalone_s31"]
    log(
        f"  [{name:28s}] alone rr={st31['rr']:.4f} (cliff {cs['cliff_mismatch_minus_match_rr']:+.4f}) | "
        f"s31 {s31['rr']:.4f} ({s31['d_rr']:+.4f}±{s31['se_rr']:.4f}, {s31['z_rr']:+.1f}SE, mis {c31['n1_mismatch_le4']['d_rr']:+.4f}) | "
        f"s32 {s32['rr']:.4f} ({s32['d_rr']:+.4f}±{s32['se_rr']:.4f}, {s32['z_rr']:+.1f}SE, mis {c32['n1_mismatch_le4']['d_rr']:+.4f})"
    )
    return res


def train_fast_mlp(X_tr, pl_tr, X_val, epochs=6, hidden=384, emb_dim=128, batch_size=512, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    _, inv, cnt = np.unique(pl_tr, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 3
    Xt = torch.from_numpy(X_tr[ok].astype(np.float32))
    yt = torch.from_numpy(np.unique(inv[ok], return_inverse=True)[1].astype(np.int64))
    ncls = int(yt.max()) + 1
    d_in = Xt.shape[1]
    log(f"CosFace MLP: N={len(yt)}, classes={ncls}, d_in={d_in}, epochs={epochs}")
    net = nn.Sequential(
        nn.Linear(d_in, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(hidden, emb_dim),
    )
    W = nn.Parameter(torch.randn(ncls, emb_dim) * 0.05)
    opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=2.5e-3, weight_decay=1e-2)
    spe = len(yt) // batch_size
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=epochs * spe)
    for ep in range(epochs):
        perm = torch.randperm(len(yt))
        tot = 0.0
        for i in range(0, len(yt) - batch_size + 1, batch_size):
            idx = perm[i:i + batch_size]
            x = Xt[idx] + 0.1 * torch.randn(batch_size, d_in)
            e = F.normalize(net(x), dim=-1)
            cos = e @ F.normalize(W, dim=-1).T
            logits = cos.clone()
            logits[torch.arange(batch_size), yt[idx]] -= 0.15
            loss = F.cross_entropy(24.0 * logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            tot += float(loss.item())
        log(f"  MLP ep {ep + 1}/{epochs}: loss={tot / spe:.4f}")
    net.eval()
    with torch.no_grad():
        ev = [F.normalize(net(torch.from_numpy(X_val[i:i + 4096].astype(np.float32))), dim=-1).numpy() for i in range(0, len(X_val), 4096)]
    return np.concatenate(ev, axis=0).astype(np.float32)


def project_in_chunks(get_batch_fn, idxs, mu0, W_proj, chunk=65536):
    k = W_proj.shape[1]
    out = np.empty((len(idxs), k), dtype=np.float32)
    W32 = W_proj.astype(np.float32)
    mu32 = mu0.astype(np.float32)
    for s in range(0, len(idxs), chunk):
        e = min(len(idxs), s + chunk)
        out[s:e] = (get_batch_fn(idxs[s:e]).astype(np.float32) - mu32[None, :]) @ W32
    return out


def main():
    log(f"Starting Color-Demeaned + MLP Track G4 pilot (threads={TH})")
    meta = np.load(os.path.join(ROOT, "data/proc/meta.npz"))
    player = meta["player"]
    color = meta["color"].astype(np.int32)
    hd_bin = (meta["hd"] > 0).astype(np.int32)
    col_hd = color * 2 + hd_bin
    n_all = len(player)
    V = load_val()
    isv = np.zeros(player.max() + 1, dtype=bool)
    isv[V["val_players"]] = True
    tg = np.flatnonzero(~isv[player])

    vg = np.asarray(np.load(os.path.join(ROOT, "runs/HSL_final/seqH_big_v2.npz"))["games"])
    v5_embs = [sx.l2tab(n_all, e["games"], e["emb"]) for e in (np.load(os.path.join(ROOT, f"runs/HSL_v5/final/{m}.npz")) for m in ("f_s0", "f_s1", "f_s2", "f_s3mn"))]
    A = rp.ValSplit(31, os.path.join(ROOT, "runs/HSL_fuse/cache31.npz"), vg, player, n_all, v5_embs)
    B = rp.ValSplit(32, os.path.join(ROOT, "runs/HSL_fuse/cache32.npz"), vg, player, n_all, v5_embs)
    del v5_embs
    gc.collect()

    S_v6_oof31 = np.zeros((A.N, 400), np.float32)
    S_v6_oof31_cl = np.zeros((A.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(A.fold != k)
        te = np.flatnonzero(A.fold == k)
        P_cl, P_ch = rp.fit_v6_both(A.X_v6, A.ans, A.pool, tr)
        S_v6_oof31_cl[te] = rp.apply_v6_pipeline(A.X_v6, A.pool, te, P_cl)
        S_v6_oof31[te] = rp.apply_v6_pipeline(A.X_v6, A.pool, te, P_ch)
    P_v6_31_cl, P_v6_31_ch = rp.fit_v6_both(A.X_v6, A.ans, A.pool, np.arange(A.N))
    S_v6_frz32_cl = rp.apply_v6_pipeline(B.X_v6, B.pool, np.arange(B.N), P_v6_31_cl)
    S_v6_frz32 = rp.apply_v6_pipeline(B.X_v6, B.pool, np.arange(B.N), P_v6_31_ch)
    S_v6_oof32 = np.zeros((B.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(B.fold != k)
        te = np.flatnonzero(B.fold == k)
        _, P_ch = rp.fit_v6_both(B.X_v6, B.ans, B.pool, tr)
        S_v6_oof32[te] = rp.apply_v6_pipeline(B.X_v6, B.pool, te, P_ch)

    v6_base = {
        "r31": rp.rr(S_v6_oof31, A.ans),
        "t31": rp.top1(S_v6_oof31, A.ans),
        "r32": rp.rr(S_v6_frz32, B.ans),
        "t32": rp.top1(S_v6_frz32, B.ans),
        "r32o": rp.rr(S_v6_oof32, B.ans),
        "t32o": rp.top1(S_v6_oof32, B.ans),
        "r31_cl": rp.rr(S_v6_oof31_cl, A.ans),
        "t31_cl": rp.top1(S_v6_oof31_cl, A.ans),
        "r32_cl": rp.rr(S_v6_frz32_cl, B.ans),
        "t32_cl": rp.top1(S_v6_frz32_cl, B.ans),
        "w_v6": P_v6_31_ch["w"].astype(np.float32),
    }
    assert abs(v6_base["r31"].mean() - 0.66665) < 0.0002
    assert abs(v6_base["r32"].mean() - 0.65175) < 0.0002

    out = {
        "v6_color_baseline_s31": color_diagnostics(S_v6_oof31, A, color),
        "v6_color_baseline_s32": color_diagnostics(S_v6_frz32, B, color),
        "models": {},
    }
    log(
        f"v6 color baseline s31: match={out['v6_color_baseline_s31']['n1_match_ge6']['rr']:.4f}, "
        f"mismatch={out['v6_color_baseline_s31']['n1_mismatch_le4']['rr']:.4f} "
        f"(cliff={out['v6_color_baseline_s31']['cliff_mismatch_minus_match_rr']:+.4f}) | "
        f"s32 cliff={out['v6_color_baseline_s32']['cliff_mismatch_minus_match_rr']:+.4f}"
    )

    vgs_all = np.unique(np.concatenate([np.concatenate(list(p["cand"]) + list(p["q"])) for p in A.pools + B.pools]))
    g_to_row = np.full(n_all, -1, dtype=np.int32)
    g_to_row[vgs_all] = np.arange(len(vgs_all), dtype=np.int32)

    fdir = os.path.join(ROOT, "ext/strength_predict-artifacts/features")
    cols35 = [c for c in pq.ParquetFile(os.path.join(fdir, "v2_f35.parquet")).schema_arrow.names if c not in ("gidx", "nply")]

    # Compare: (0) global (baseline for color cliff), (1) color-demeaned, (2) (color x hd>0)-demeaned
    global_grp = np.zeros(n_all, dtype=np.int32)
    for strat_name, grp in [("global", global_grp), ("color", color), ("colhd", col_hd)]:
        log(f"=== Standardization strategy: {strat_name} ===")
        Zf = load_grouped_standardized_parquet(os.path.join(fdir, "v2_f35.parquet"), cols35, tg, grp, n_all)
        Zo = load_grouped_standardized_parquet(os.path.join(fdir, "v2_f35_opponent.parquet"), cols35, tg, grp, n_all)
        Zvf = Zf[vgs_all].copy()
        Zvo = Zo[vgs_all].copy()
        Zvj = np.concatenate([Zvf, Zvo], axis=1)

        if strat_name != "global":
            Sw, Sb, mu0 = rp.fit_sw_sb_chunked(lambda idx: Zf[idx], tg, player, len(cols35), reg=1e-2, sb_floor=1e-6)
            W_lda, lam = rp.compute_fisher_lda(Sw, Sb, mu0)
            S31_p = rp.plda_scores_dense(Zvf, g_to_row, Sw, Sb, mu0, A.pools)
            S32_p = rp.plda_scores_dense(Zvf, g_to_row, Sw, Sb, mu0, B.pools)
            Ev = ((Zvf.astype(np.float64) - mu0[None, :]) @ W_lda[:, :128]).astype(np.float32)
            c31 = rp.cent_g2g_pool_scores(Ev, g_to_row, A.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)
            c32 = rp.cent_g2g_pool_scores(Ev, g_to_row, B.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)
            S31_m = rp.zscore((S31_p + c31["pool"] + c31["cent"]) / 3.0)
            S32_m = rp.zscore((S32_p + c32["pool"] + c32["cent"]) / 3.0)
            out["models"][f"f35_{strat_name}_plda"] = eval_with_color_fast(f"f35_{strat_name}_plda", S31_p, S32_p, A, B, v6_base, color)
            out["models"][f"f35_{strat_name}_mix"] = eval_with_color_fast(f"f35_{strat_name}_mix", S31_m, S32_m, A, B, v6_base, color)

        get_j = lambda idx: np.concatenate([Zf[idx], Zo[idx]], axis=1)
        Swj, Sbj, mu0j = rp.fit_sw_sb_chunked(get_j, tg, player, 2 * len(cols35), reg=1e-2, sb_floor=1e-6)
        W_ldaj, lamj = rp.compute_fisher_lda(Swj, Sbj, mu0j)
        S31_jp = rp.plda_scores_dense(Zvj, g_to_row, Swj, Sbj, mu0j, A.pools)
        S32_jp = rp.plda_scores_dense(Zvj, g_to_row, Swj, Sbj, mu0j, B.pools)
        Evj = ((Zvj.astype(np.float64) - mu0j[None, :]) @ W_ldaj[:, :128]).astype(np.float32)
        cj31 = rp.cent_g2g_pool_scores(Evj, g_to_row, A.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)
        cj32 = rp.cent_g2g_pool_scores(Evj, g_to_row, B.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)
        S31_jm = rp.zscore((S31_jp + cj31["pool"] + cj31["cent"]) / 3.0)
        S32_jm = rp.zscore((S32_jp + cj32["pool"] + cj32["cent"]) / 3.0)
        out["models"][f"joint1610_{strat_name}_plda"] = eval_with_color_fast(f"joint1610_{strat_name}_plda", S31_jp, S32_jp, A, B, v6_base, color)
        out["models"][f"joint1610_{strat_name}_mix"] = eval_with_color_fast(f"joint1610_{strat_name}_mix", S31_jm, S32_jm, A, B, v6_base, color)
        out["models"][f"joint1610_{strat_name}_2feat"] = eval_with_color_fast(
            f"joint1610_{strat_name}_2feat",
            np.stack([S31_jp, cj31["pool"]], axis=-1),
            np.stack([S32_jp, cj32["pool"]], axis=-1),
            A, B, v6_base, color,
        )

        if strat_name == "colhd":
            k_mlp = 256
            X_tr_l = project_in_chunks(get_j, tg, mu0j, W_ldaj[:, :k_mlp])
            X_va_l = project_in_chunks(get_j, vgs_all, mu0j, W_ldaj[:, :k_mlp])
            sd = X_tr_l.std(0) + 1e-6
            X_tr_l /= sd[None, :]
            X_va_l /= sd[None, :]
            Ev_mlp = train_fast_mlp(X_tr_l, player[tg], X_va_l, epochs=6, hidden=384, emb_dim=128)
            del X_tr_l, X_va_l
            gc.collect()
            cm31 = rp.cent_g2g_pool_scores(Ev_mlp, g_to_row, A.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=True)
            cm32 = rp.cent_g2g_pool_scores(Ev_mlp, g_to_row, B.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=True)
            for mn in ("cent", "pool"):
                out["models"][f"joint1610_colhd_mlp_{mn}"] = eval_with_color_fast(f"joint1610_colhd_mlp_{mn}", cm31[mn], cm32[mn], A, B, v6_base, color)
            S31_all = rp.zscore((S31_jp + cj31["pool"] + cm31["cent"] + cm31["pool"]) / 4.0)
            S32_all = rp.zscore((S32_jp + cj32["pool"] + cm32["cent"] + cm32["pool"]) / 4.0)
            out["models"]["joint1610_colhd_plda_mlp_mix"] = eval_with_color_fast("joint1610_colhd_plda_mlp_mix", S31_all, S32_all, A, B, v6_base, color)
            out["models"]["joint1610_colhd_2feat_plda_mlp"] = eval_with_color_fast(
                "joint1610_colhd_2feat_plda_mlp",
                np.stack([S31_jm, rp.zscore((cm31["cent"] + cm31["pool"]) / 2.0)], axis=-1),
                np.stack([S32_jm, rp.zscore((cm32["cent"] + cm32["pool"]) / 2.0)], axis=-1),
                A, B, v6_base, color,
            )

        del Zf, Zo, Zvf, Zvo, Zvj
        gc.collect()

    out["total_elapsed_s"] = round(time.time() - T0, 1)
    log(f"Color + MLP pilot DONE in {out['total_elapsed_s']}s")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
