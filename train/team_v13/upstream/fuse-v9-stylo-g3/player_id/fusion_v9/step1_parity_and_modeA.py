#!/usr/bin/env python3
"""Step 1: Exact baseline parity (v6, v8_stylo, G3 Tier-1) + Mode A & Mode C(A) fusion on s31 OOF / frozen s32.
100% Mac local, 0 CCU, zero remote GPU access.
"""
import os
import sys
import json
import math
import time
import numpy as np
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")

for p in (
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(WORKTREE, "player_id", "stylometry"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from player_id.rerank.harness import (
    SZ,
    SEQ_MODELS,
    ValAssets,
    load_or_build_split,
    zrow,
    l2norm,
    rr,
    paired_summary,
)
from player_id.rerank.exp1_calib_qmf import (
    fit_cl_torch,
    sweep_hub_fast,
    apply_hub_fast,
    compute_observable_meta,
)
from player_id.rerank.exp4_id1_and_stack import apply_loo_soft_em_safe
from fuse_v8_stylo import (
    load_all_stylo_scores,
    build_stylo_composites,
    precompute_pool_graphs_with_stylo,
)

STYLO_6_STD = [
    "COMP_shape_resid",
    "COMP_mid_inv",
    "COMP_joseki_open",
    "COMP_tactical",
    "COMP_svd_plda",
    "COMP_ccmlp",
]


def z20(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)


def rr_top20(S_20, ans_20):
    top5 = np.argpartition(-S_20, 5, axis=1)[:, :5]
    v = np.take_along_axis(S_20, top5, axis=1)
    top5 = np.take_along_axis(top5, np.argsort(-v, axis=1), axis=1)
    hit = (top5 == ans_20[:, None]) & (ans_20[:, None] >= 0)
    return np.where(hit.any(1), np.exp(-hit.argmax(1).astype(np.float64)), 0.0).astype(np.float32)


def se_cluster(d, apl):
    m = float(d.mean())
    _, inv = np.unique(apl, return_inverse=True)
    s = np.bincount(inv, weights=d - m)
    return float(math.sqrt((s ** 2).sum()) / len(d))


def full_metrics(rk, ref_v8, ref_v6, split, meta, mult_mask):
    ps_v8 = paired_summary(rk, ref_v8, split.sizes, split.ans_player)
    ps_v6 = paired_summary(rk, ref_v6, split.sizes, split.ans_player)
    m1 = split.sizes == 1
    sc_ans = meta["same_col"][np.arange(split.N), split.ans]
    no_hd = ~meta["q_has_hd"]
    m_sing, m_rep = mult_mask
    return dict(
        all=float(rk.mean()),
        d_v8=float(ps_v8["d"]),
        se_v8=float(ps_v8["cse"]),
        cz_v8=float(ps_v8["cz"]),
        d_v6=float(ps_v6["d"]),
        cz_v6=float(ps_v6["cz"]),
        nohd=float(rk[no_hd].mean()),
        d_nohd_v8=float((rk[no_hd] - ref_v8[no_hd]).mean()),
        n1=float(ps_v8["n1"]),
        dn1_v8=float(ps_v8["dn1"]),
        n2=float(ps_v8["n2"]),
        dn2_v8=float(ps_v8["dn2"]),
        n3=float(ps_v8["n3"]),
        dn3_v8=float(ps_v8["dn3"]),
        n5=float(ps_v8["n5"]),
        dn5_v8=float(ps_v8["dn5"]),
        n1_lo=float(rk[m1 & (sc_ans <= 0.4)].mean()),
        dn1_lo_v8=float((rk[m1 & (sc_ans <= 0.4)] - ref_v8[m1 & (sc_ans <= 0.4)]).mean()),
        n1_hi=float(rk[m1 & (sc_ans >= 0.6)].mean()),
        dn1_hi_v8=float((rk[m1 & (sc_ans >= 0.6)] - ref_v8[m1 & (sc_ans >= 0.6)]).mean()),
        d_sing_v8=float((rk[m_sing] - ref_v8[m_sing]).mean()),
        d_rep_v8=float((rk[m_rep] - ref_v8[m_rep]).mean()),
    )


def blend_into_full(S_base, top20, L_g3, Sv6_20, mode, alpha, beta=0.0, temp=1.0):
    """Apply Top-20 G3 signal into a full [N, nC] score matrix without distorting out-of-Top-20 boundary."""
    N, K = top20.shape
    rows = np.arange(N)[:, None]
    S_out = S_base.copy()
    S_sub = S_base[rows, top20]  # [N, K]
    g_z = z20(L_g3)
    v6_z = z20(Sv6_20)

    if mode == "anchored_z":
        # Preserves exact mean & std of S_base inside top20!
        mu = S_sub.mean(axis=1, keepdims=True)
        sd = S_sub.std(axis=1, keepdims=True) + 1e-6
        S_g3_mapped = mu + sd * g_z
        S_out[rows, top20] = (1.0 - alpha) * S_sub + alpha * S_g3_mapped
    elif mode == "resid_v6":
        # Pure G3 residual over v6 (zero-mean inside top20), scaled by alpha
        delta = g_z - beta * v6_z
        S_out[rows, top20] = S_sub + alpha * delta
    elif mode == "resid_v6_sd":
        # Pure G3 residual over v6 scaled by local std of S_base inside top20
        sd = S_sub.std(axis=1, keepdims=True) + 1e-6
        delta = g_z - beta * v6_z
        S_out[rows, top20] = S_sub + alpha * sd * delta
    elif mode == "add_raw_c":
        # Centered raw G3 logit (preserves G3's native confidence/sharpness!)
        g_c = L_g3 - L_g3.mean(axis=1, keepdims=True)
        S_out[rows, top20] = S_sub + alpha * g_c
    elif mode == "add_resid_raw":
        # Raw G3 logit minus beta * z20(Sv6) centered
        g_c = L_g3 - L_g3.mean(axis=1, keepdims=True)
        S_out[rows, top20] = S_sub + alpha * (g_c - beta * v6_z)
    elif mode == "anchored_raw":
        # Anchored using global-std-normalized centered raw G3 logit (keeps per-query sharpness!)
        g_c = L_g3 - L_g3.mean(axis=1, keepdims=True)
        g_scale = g_c / (np.sqrt((g_c ** 2).mean()) + 1e-6)
        mu = S_sub.mean(axis=1, keepdims=True)
        sd_glob = float(S_sub.std(axis=1).mean())
        S_out[rows, top20] = S_sub + alpha * sd_glob * g_scale
    elif mode == "logp_delta":
        # Calibrated log-softmax residual delta (zero-mean inside top20)
        def lsm(x, t):
            u = x / t
            u = u - u.max(axis=1, keepdims=True)
            lp = u - np.log(np.exp(u).sum(axis=1, keepdims=True) + 1e-12)
            return lp - lp.mean(axis=1, keepdims=True)
        delta = lsm(L_g3, temp) - beta * lsm(Sv6_20, 1.0)
        S_out[rows, top20] = S_sub + alpha * delta
    else:
        raise ValueError(mode)
    return S_out.astype(np.float32)


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    g3_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g3-cross-rerank")
    v8_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-stylometry-full")

    assets = ValAssets(rerank_cache)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(rerank_cache, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(rerank_cache, "cache32.npz")),
    }
    metas = {k: compute_observable_meta(assets, sp) for k, sp in splits.items()}
    t2 = np.load(os.path.join(rerank_cache, "track2_feats.npz"))

    mult_masks = {}
    for k, sp in splits.items():
        mult = np.zeros(sp.N, np.int32)
        nq = sp.N // 8
        for pi in range(8):
            sl = slice(pi * nq, (pi + 1) * nq)
            vc = np.bincount(sp.ans[sl], minlength=sp.n_cand)
            mult[sl] = vc[sp.ans[sl]]
        mult_masks[k] = (mult == 1, mult >= 2)

    S_raw = load_all_stylo_scores(stylo_work)
    for sn in ("s31", "s32"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))

    embs_z = np.load(os.path.join(stylo_work, "stylo_embs_full.npz"))
    E_st_full_val = embs_z["E_full_val"].astype(np.float32)
    E_st_inv_val = embs_z["E_inv_val"].astype(np.float32)
    graphs_v8 = {
        k: precompute_pool_graphs_with_stylo(assets, splits[k], [E_st_full_val, E_st_inv_val], stylo_weight=1.0)
        for k in ("s31", "s32")
    }

    # --- 1. Exact v6 Baseline ---
    s31, s32 = splits["s31"], splits["s32"]
    S_v6_31 = np.zeros((s31.N, s31.n_cand), np.float32)
    for f in range(5):
        tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
        wf = fit_cl_torch(s31.X_v6[tr], s31.ans[tr], max_iter=30)
        Sr = s31.X_v6 @ wf; sc = float(Sr[tr].std(1).mean())
        hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc)
        S_v6_31[te] = apply_hub_fast(Sr, 8, hb[0], hb[1], sc)[te]
    w_v6 = fit_cl_torch(s31.X_v6, s31.ans, max_iter=30)
    sc_v6 = float((s31.X_v6 @ w_v6).std(1).mean())
    S_v6_32 = apply_hub_fast(s32.X_v6 @ w_v6, 8, 0.4, 0.02, sc_v6)
    r_v6 = {"s31": rr(S_v6_31, s31.ans), "s32": rr(S_v6_32, s32.ans)}
    say(f"[PARITY v6]       s31={r_v6['s31'].mean():.6f} (exp 0.6667) | s32={r_v6['s32'].mean():.6f} (exp 0.6517)")
    assert abs(r_v6["s31"].mean() - 0.6667) < 0.0005
    assert abs(r_v6["s32"].mean() - 0.6517) < 0.0005

    # --- 2. Exact v8_stylo Baseline (both pre-EM hub and post-EM) ---
    def get_v8_X(k):
        Xb = np.stack([
            splits[k].F["D"], splits[k].F["A"],
            t2[f"{k}_A_bal_l2"].astype(np.float32), t2[f"{k}_A_both"].astype(np.float32), t2[f"{k}_A_pplda_bal"].astype(np.float32),
            zrow(splits[k].F["plda_f2"]),
            t2[f"{k}_M_cent"].astype(np.float32), t2[f"{k}_M_pplda_bal"].astype(np.float32),
            t2[f"{k}_seq_bal_l2"].astype(np.float32), t2[f"{k}_seq_both"].astype(np.float32), t2[f"{k}_seq_pplda_bal"].astype(np.float32),
            splits[k].seq5,
        ], -1).astype(np.float32)
        Xs = np.stack([S_raw[k][f] for f in STYLO_6_STD], -1).astype(np.float32)
        return np.concatenate([Xb, Xs], -1)

    X31_v8 = get_v8_X("s31")
    X32_v8 = get_v8_X("s32")
    S_v8hub_31 = np.zeros((s31.N, s31.n_cand), np.float32)
    S_v8em_31 = np.zeros((s31.N, s31.n_cand), np.float32)
    for f in range(5):
        tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
        wf = fit_cl_torch(X31_v8[tr], s31.ans[tr], lam=5e-2, max_iter=50)
        Sr = X31_v8 @ wf; sc = float(Sr[tr].std(1).mean())
        hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc)
        Sh = apply_hub_fast(Sr, 8, hb[0], hb[1], sc)
        S_v8hub_31[te] = Sh[te]
        S_v8em_31[te] = apply_loo_soft_em_safe(Sh, graphs_v8["s31"], tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5)[te]

    v8_res = json.load(open(os.path.join(v8_art, "v8_stylo_results.json")))
    wp = v8_res["winner_params"]
    w31_v8 = np.array(wp["w31"], np.float32)
    sc31_v8 = float(wp["scale31"])
    hb31_v8 = tuple(wp["hub31"])
    S_v8hub_32 = apply_hub_fast(X32_v8 @ w31_v8, 8, hb31_v8[0], hb31_v8[1], sc31_v8)
    S_v8em_32 = apply_loo_soft_em_safe(S_v8hub_32, graphs_v8["s32"], tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5)

    r_v8em = {"s31": rr(S_v8em_31, s31.ans), "s32": rr(S_v8em_32, s32.ans)}
    r_v8hub = {"s31": rr(S_v8hub_31, s31.ans), "s32": rr(S_v8hub_32, s32.ans)}
    nohd32 = ~metas["s32"]["q_has_hd"]
    say(f"[PARITY v8_hub]   s31={r_v8hub['s31'].mean():.6f} | s32={r_v8hub['s32'].mean():.6f}")
    say(f"[PARITY v8_stylo] s31={r_v8em['s31'].mean():.6f} (exp 0.7325) | s32={r_v8em['s32'].mean():.6f} (exp 0.7256) | HD0={r_v8em['s32'][nohd32].mean():.4f} (exp 0.7209)")
    assert abs(r_v8em["s31"].mean() - 0.7325) < 0.0005
    assert abs(r_v8em["s32"].mean() - 0.7256) < 0.0002

    # --- 3. Exact G3 Tier-1 Baseline Parity ---
    g3z = np.load(os.path.join(g3_art, "tier1_val_logits.npz"))
    top20_31, L_g3_31, Sv6_20_31 = g3z["s31_top20"], g3z["s31_logits"], g3z["s31_Sv6_20"]
    top20_32, L_g3_32, Sv6_20_32 = g3z["s32_top20"], g3z["s32_logits"], g3z["s32_Sv6_20"]

    def ans_in_top20(top20, ans):
        hit = top20 == ans[:, None]
        out = np.full(len(ans), -1, np.int64)
        m = hit.any(1)
        out[m] = hit[m].argmax(1)
        return out

    ans20_31 = ans_in_top20(top20_31, s31.ans)
    ans20_32 = ans_in_top20(top20_32, s32.ans)
    r_g3_31 = rr_top20(L_g3_31, ans20_31)
    r_g3_32 = rr_top20(L_g3_32, ans20_32)
    r_g3v6_31 = rr_top20(Sv6_20_31, ans20_31)
    r_g3v6_32 = rr_top20(Sv6_20_32, ans20_32)
    say(f"[PARITY G3_v6]    s31={r_g3v6_31.mean():.6f} | s32={r_g3v6_32.mean():.6f}")
    r_g3b_31 = rr_top20(0.075 * z20(Sv6_20_31) + 0.925 * z20(L_g3_31), ans20_31)
    r_g3b_32 = rr_top20(0.075 * z20(Sv6_20_32) + 0.925 * z20(L_g3_32), ans20_32)
    say(f"[PARITY G3_solo]  s31={r_g3_31.mean():.6f} | s32={r_g3_32.mean():.6f}")
    say(f"[PARITY G3+v6]    s31={r_g3b_31.mean():.6f} (exp 0.7057) | s32={r_g3b_32.mean():.6f} (exp 0.6965)")
    assert abs(r_g3_31.mean() - 0.70525) < 0.0005
    assert abs(r_g3b_32.mean() - 0.6965) < 0.0005

    # --- 4. Top-20 Recall & Overlap Diagnostics (motivates Mode B!) ---
    for tag, S_v8h, S_v8e, t20_v6, sp in [
        ("s31", S_v8hub_31, S_v8em_31, top20_31, s31),
        ("s32", S_v8hub_32, S_v8em_32, top20_32, s32),
    ]:
        t20_v8h = np.argsort(-S_v8h, axis=1)[:, :20]
        t20_v8e = np.argsort(-S_v8e, axis=1)[:, :20]
        r20_v6 = (t20_v6 == sp.ans[:, None]).any(1).mean()
        r20_v8h = (t20_v8h == sp.ans[:, None]).any(1).mean()
        r20_v8e = (t20_v8e == sp.ans[:, None]).any(1).mean()
        r20_uni = ((t20_v6 == sp.ans[:, None]).any(1) | (t20_v8e == sp.ans[:, None]).any(1)).mean()
        # Overlap between v6 top20 and v8 top20
        ov = np.mean([len(set(a).intersection(b)) for a, b in zip(t20_v6, t20_v8e)])
        # How often is v8 top1 OUTSIDE v6 top20?
        v8_top1_in_v6 = (t20_v6 == t20_v8e[:, :1]).any(1).mean()
        say(
            f"[RECALL {tag}] R@20: v6={r20_v6*100:.2f}%, v8_hub={r20_v8h*100:.2f}%, v8_em={r20_v8e*100:.2f}%, "
            f"union={r20_uni*100:.2f}% | mean_overlap={ov:.2f}/20 | v8_top1_in_v6_top20={v8_top1_in_v6*100:.2f}%"
        )

    # --- 5. Mode A (Post-EM blend on v6 Top-20) & Mode C(A) (Pre-EM blend on v6 Top-20 -> Safe LOO-Soft-EM) ---
    say("\n=== MODE A (v8_em + G3 on v6 Top-20) & MODE C(A) (v8_hub + G3 -> Safe LOO-Soft-EM) ===")
    say("Selection strictly via 5-fold player-disjoint OOF on s31; s32 strictly FROZEN!")

    def eval_modeA_family(label, base_kind, mode, param_grid, apply_em=False, em_cfg=(0.25, 0.65, 2.5)):
        Sb31 = S_v8em_31 if base_kind == "v8_em" else S_v8hub_31
        Sb32 = S_v8em_32 if base_kind == "v8_em" else S_v8hub_32

        # Precompute candidate score matrices on s31 for fast 5-fold OOF selection
        S31_cands = []
        for params in param_grid:
            Sc = blend_into_full(Sb31, top20_31, L_g3_31, Sv6_20_31, mode, **params)
            if apply_em:
                Sc = apply_loo_soft_em_safe(Sc, graphs_v8["s31"], tau=em_cfg[0], conf_thr=em_cfg[1], weight=1.0, gamma=em_cfg[2])
            S31_cands.append((params, rr(Sc, s31.ans)))

        # 5-fold OOF on s31
        r31_oof = np.zeros(s31.N, np.float32)
        fold_picks = []
        for f in range(5):
            tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
            best_i = max(range(len(S31_cands)), key=lambda i: float(S31_cands[i][1][tr].mean()))
            r31_oof[te] = S31_cands[best_i][1][te]
            fold_picks.append(S31_cands[best_i][0])

        # Fit once on ALL s31 -> FROZEN s32
        best_all_i = max(range(len(S31_cands)), key=lambda i: float(S31_cands[i][1].mean()))
        best_p = S31_cands[best_all_i][0]
        S32_frz = blend_into_full(Sb32, top20_32, L_g3_32, Sv6_20_32, mode, **best_p)
        if apply_em:
            S32_frz = apply_loo_soft_em_safe(S32_frz, graphs_v8["s32"], tau=em_cfg[0], conf_thr=em_cfg[1], weight=1.0, gamma=em_cfg[2])
        r32_frz = rr(S32_frz, s32.ans)

        m31 = full_metrics(r31_oof, r_v8em["s31"], r_v6["s31"], s31, metas["s31"], mult_masks["s31"])
        m32 = full_metrics(r32_frz, r_v8em["s32"], r_v6["s32"], s32, metas["s32"], mult_masks["s32"])
        say(
            f"{label:36s} | p={best_p} | "
            f"s31-OOF={m31['all']:.4f}({m31['d_v8']:+.4f},cz={m31['cz_v8']:+.2f}) | "
            f"s32-FRZ={m32['all']:.4f}({m32['d_v8']:+.4f}±{m32['se_v8']:.4f},cz={m32['cz_v8']:+.2f}) | "
            f"HD0={m32['nohd']:.4f}({m32['d_nohd_v8']:+.4f}) | "
            f"n1={m32['n1']:.4f}({m32['dn1_v8']:+.4f}) lo={m32['n1_lo']:.4f}({m32['dn1_lo_v8']:+.4f})"
        )
        return dict(label=label, best_p=best_p, fold_picks=fold_picks, s31=m31, s32=m32)

    grid_anch = [dict(alpha=a) for a in np.round(np.linspace(0.05, 0.55, 21), 3)]
    grid_raw = [dict(alpha=a) for a in np.round(np.linspace(0.05, 1.00, 20), 3)]
    grid_resid = [dict(alpha=a, beta=b) for a in (0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.0) for b in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0)]
    grid_resid_raw = [dict(alpha=a, beta=b) for a in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50) for b in (0.0, 0.5, 1.0, 1.5, 2.0)]

    eval_modeA_family("A1: v8_em + anchored_z", "v8_em", "anchored_z", grid_anch, apply_em=False)
    eval_modeA_family("A2: v8_em + add_raw_c", "v8_em", "add_raw_c", grid_raw, apply_em=False)
    eval_modeA_family("A3: v8_em + anchored_raw", "v8_em", "anchored_raw", grid_anch, apply_em=False)
    eval_modeA_family("A4: v8_em + resid_v6", "v8_em", "resid_v6", grid_resid, apply_em=False)
    eval_modeA_family("A5: v8_em + resid_v6_sd", "v8_em", "resid_v6_sd", grid_resid, apply_em=False)
    eval_modeA_family("A6: v8_em + add_resid_raw", "v8_em", "add_resid_raw", grid_resid_raw, apply_em=False)

    # Now Mode C(A): blend BEFORE Safe LOO-Soft-EM!
    eval_modeA_family("CA1: (v8_hub + anchored_z) -> EM", "v8_hub", "anchored_z", grid_anch, apply_em=True)
    eval_modeA_family("CA2: (v8_hub + add_raw_c) -> EM", "v8_hub", "add_raw_c", grid_raw, apply_em=True)
    eval_modeA_family("CA3: (v8_hub + anchored_raw) -> EM", "v8_hub", "anchored_raw", grid_anch, apply_em=True)
    eval_modeA_family("CA4: (v8_hub + resid_v6) -> EM", "v8_hub", "resid_v6", grid_resid, apply_em=True)
    eval_modeA_family("CA5: (v8_hub + add_resid_raw) -> EM", "v8_hub", "add_resid_raw", grid_resid_raw, apply_em=True)


if __name__ == "__main__":
    main()
