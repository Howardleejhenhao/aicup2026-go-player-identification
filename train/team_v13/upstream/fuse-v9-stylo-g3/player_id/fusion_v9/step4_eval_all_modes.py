#!/usr/bin/env python3
"""Comprehensive strictly-paired comparison of ALL v9 fusion regimes:
  - Mode A:   v8_em  + G3(v6 Top-20) residual
  - Mode C(A):(v8_hub + G3(v6 Top-20) residual) -> Safe LOO-Soft-EM(v8 graph)
  - Mode B:   v8_em  + G3(v8_hub Top-20) residual (and standalone G3 on v8_hub Top-20!)
  - Mode C(B):(v8_hub + G3(v8_hub Top-20) residual) -> Safe LOO-Soft-EM(v8 graph)
  - Mode AB:  v8_em  + Dual-Pass Union (G3 on v6 Top-20 + G3 on v8_hub Top-20)
  - Mode C(AB):(v8_hub + Dual-Pass Union) -> Safe LOO-Soft-EM(v8 graph)

Strict anti-leakage protocol:
  - ALL hyperparameters and the FINAL WINNER are selected EXCLUSIVELY by s31 5-fold player-disjoint OOF.
  - s32 is evaluated STRICTLY FROZEN (fitted once on all s31).
  - Full slice breakdown: overall, HD==0, n=1/2/3/5, n=1 color-mismatch (n1_lo) & match (n1_hi),
    singletons vs repeats, paired cluster SE & cluster z vs BOTH v8_stylo and v6.
"""
import os
import sys
import json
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
    THIS_DIR,
):
    if p not in sys.path:
        sys.path.insert(0, p)

from player_id.rerank.harness import ValAssets, load_or_build_split, zrow, rr
from player_id.rerank.exp1_calib_qmf import fit_cl_torch, sweep_hub_fast, apply_hub_fast, compute_observable_meta
from player_id.rerank.exp4_id1_and_stack import apply_loo_soft_em_safe
from fuse_v8_stylo import load_all_stylo_scores, build_stylo_composites, precompute_pool_graphs_with_stylo
from step1_parity_and_modeA import z20, rr_top20, full_metrics


def add_top20_delta(S_base, top20, L_g3, Sv6_20, kind, alpha, beta):
    N = S_base.shape[0]
    rows = np.arange(N)[:, None]
    S_out = S_base.copy()
    S_sub = S_base[rows, top20]
    g_z = z20(L_g3)
    v6_z = z20(Sv6_20)
    if kind == "resid_z":
        delta = g_z - beta * v6_z
    elif kind == "resid_z_sd":
        sd = S_sub.std(axis=1, keepdims=True) + 1e-6
        delta = sd * (g_z - beta * v6_z)
    elif kind == "resid_orth":
        dot = (g_z * v6_z).mean(axis=1, keepdims=True)
        delta = g_z - beta * dot * v6_z
    elif kind == "anchored_z":
        mu = S_sub.mean(axis=1, keepdims=True)
        sd = S_sub.std(axis=1, keepdims=True) + 1e-6
        S_out[rows, top20] = (1.0 - alpha) * S_sub + alpha * (mu + sd * g_z)
        return S_out.astype(np.float32)
    else:
        raise ValueError(kind)
    S_out[rows, top20] = S_sub + alpha * delta
    return S_out.astype(np.float32)


def add_dual_delta(S_base, top20_A, L_A, Sv6_A, top20_B, L_B, Sv6_B, kind, alpha_A, alpha_B, beta_A, beta_B, union_avg=False):
    """Apply G3 residuals from BOTH v6 Top-20 (Pass A) and v8_hub Top-20 (Pass B) cleanly."""
    N, nC = S_base.shape
    rows = np.arange(N)[:, None]
    gA, vA = z20(L_A), z20(Sv6_A)
    gB, vB = z20(L_B), z20(Sv6_B)

    if kind == "resid_z":
        dA = gA - beta_A * vA
        dB = gB - beta_B * vB
    elif kind == "resid_z_sd":
        sdA = S_base[rows, top20_A].std(axis=1, keepdims=True) + 1e-6
        sdB = S_base[rows, top20_B].std(axis=1, keepdims=True) + 1e-6
        dA = sdA * (gA - beta_A * vA)
        dB = sdB * (gB - beta_B * vB)
    elif kind == "resid_orth":
        dA = gA - beta_A * (gA * vA).mean(axis=1, keepdims=True) * vA
        dB = gB - beta_B * (gB * vB).mean(axis=1, keepdims=True) * vB
    else:
        raise ValueError(kind)

    if not union_avg:
        S_out = S_base.copy()
        if alpha_A != 0.0:
            S_out[rows, top20_A] += alpha_A * dA
        if alpha_B != 0.0:
            S_out[rows, top20_B] += alpha_B * dB
        return S_out.astype(np.float32)
    else:
        # True weighted average on overlap, unattenuated single-pass value on symmetric difference
        num = np.zeros((N, nC), np.float32)
        den = np.zeros((N, nC), np.float32)
        num[rows, top20_A] += alpha_A * dA
        den[rows, top20_A] += alpha_A
        num[rows, top20_B] += alpha_B * dB
        den[rows, top20_B] += alpha_B
        tot_w = alpha_A + alpha_B
        delta_union = np.where(den > 0, tot_w * (num / np.maximum(den, 1e-9)), 0.0)
        return (S_base + delta_union).astype(np.float32)


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    g3_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g3-cross-rerank")
    out_dir = os.path.join(REPO_ROOT, ".bot/artifacts/exp-v9-fusion")
    cache_dir = os.path.join(REPO_ROOT, "work/.cache/exp-v9-fusion")

    assets = ValAssets(rerank_cache)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(rerank_cache, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(rerank_cache, "cache32.npz")),
    }
    metas = {k: compute_observable_meta(assets, sp) for k, sp in splits.items()}
    mult_masks = {}
    for k, sp in splits.items():
        mult = np.zeros(sp.N, np.int32)
        nq = sp.N // 8
        for pi in range(8):
            sl = slice(pi * nq, (pi + 1) * nq)
            vc = np.bincount(sp.ans[sl], minlength=sp.n_cand)
            mult[sl] = vc[sp.ans[sl]]
        mult_masks[k] = (mult == 1, mult >= 2)

    embs_z = np.load(os.path.join(stylo_work, "stylo_embs_full.npz"))
    graphs_v8 = {
        k: precompute_pool_graphs_with_stylo(
            assets, splits[k], [embs_z["E_full_val"].astype(np.float32), embs_z["E_inv_val"].astype(np.float32)], stylo_weight=1.0
        )
        for k in ("s31", "s32")
    }

    s1 = np.load(os.path.join(cache_dir, "val_stage1_cache.npz"))
    g3A = np.load(os.path.join(g3_art, "tier1_val_logits.npz"))
    g3B = np.load(os.path.join(out_dir, "g3_modeB_val_logits.npz"))

    s31, s32 = splits["s31"], splits["s32"]
    S_v6 = {"s31": s1["s31_S_v6"], "s32": s1["s32_S_v6"]}
    S_v8hub = {"s31": s1["s31_S_v8hub"], "s32": s1["s32_S_v8hub"]}
    S_v8em = {"s31": s1["s31_S_v8em"], "s32": s1["s32_S_v8em"]}

    r_v6 = {k: rr(S_v6[k], splits[k].ans) for k in ("s31", "s32")}
    r_v8em = {k: rr(S_v8em[k], splits[k].ans) for k in ("s31", "s32")}
    say(f"[PARITY] v6: s31={r_v6['s31'].mean():.6f} s32={r_v6['s32'].mean():.6f} | v8_stylo: s31={r_v8em['s31'].mean():.6f} s32={r_v8em['s32'].mean():.6f}")

    # Standalone G3 on v6 Top-20 vs G3 zero-shot on v8_hub Top-20!
    def ans_pos(t20, ans):
        hit = t20 == ans[:, None]
        out = np.full(len(ans), -1, np.int64)
        m = hit.any(1); out[m] = hit[m].argmax(1)
        return out

    for tag in ("s31", "s32"):
        rA = rr_top20(g3A[f"{tag}_logits"], ans_pos(g3A[f"{tag}_top20"], splits[tag].ans))
        rB = rr_top20(g3B[f"{tag}_v8hub_logits"], ans_pos(g3B[f"{tag}_v8hub_top20"], splits[tag].ans))
        say(f"[STANDALONE G3 {tag}] on v6 Top-20 = {rA.mean():.4f} | ZERO-SHOT on v8_hub Top-20 = {rB.mean():.4f} ({(rB-rA).mean():+.4f})")

    results = {}

    def eval_family(label, build_fn, grid, apply_em=False, em_cfg=(0.25, 0.65, 2.5)):
        cands = []
        for p in grid:
            S31_c = build_fn("s31", **p)
            if apply_em:
                S31_c = apply_loo_soft_em_safe(S31_c, graphs_v8["s31"], tau=em_cfg[0], conf_thr=em_cfg[1], weight=1.0, gamma=em_cfg[2])
            cands.append((p, rr(S31_c, s31.ans)))

        r31_oof = np.zeros(s31.N, np.float32)
        fold_picks = []
        for f in range(5):
            tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
            bi = max(range(len(cands)), key=lambda i: float(cands[i][1][tr].mean()))
            r31_oof[te] = cands[bi][1][te]
            fold_picks.append(cands[bi][0])

        ba = max(range(len(cands)), key=lambda i: float(cands[i][1].mean()))
        bp = cands[ba][0]
        S32_f = build_fn("s32", **bp)
        if apply_em:
            S32_f = apply_loo_soft_em_safe(S32_f, graphs_v8["s32"], tau=em_cfg[0], conf_thr=em_cfg[1], weight=1.0, gamma=em_cfg[2])
        r32_f = rr(S32_f, s32.ans)

        m31 = full_metrics(r31_oof, r_v8em["s31"], r_v6["s31"], s31, metas["s31"], mult_masks["s31"])
        m32 = full_metrics(r32_f, r_v8em["s32"], r_v6["s32"], s32, metas["s32"], mult_masks["s32"])
        say(
            f"{label:40s} | p={bp}\n"
            f"    s31-OOF={m31['all']:.4f}({m31['d_v8']:+.4f},cz={m31['cz_v8']:+.2f}) | "
            f"s32-FRZ={m32['all']:.4f}({m32['d_v8']:+.4f}±{m32['se_v8']:.4f},cz={m32['cz_v8']:+.2f}, vs_v6={m32['d_v6']:+.4f}) | "
            f"HD0={m32['nohd']:.4f}({m32['d_nohd_v8']:+.4f})\n"
            f"    s32 slices: n1={m32['n1']:.4f}({m32['dn1_v8']:+.4f}) n2={m32['n2']:.4f}({m32['dn2_v8']:+.4f}) "
            f"n3={m32['n3']:.4f}({m32['dn3_v8']:+.4f}) n5={m32['n5']:.4f}({m32['dn5_v8']:+.4f}) | "
            f"lo={m32['n1_lo']:.4f}({m32['dn1_lo_v8']:+.4f}) hi={m32['n1_hi']:.4f}({m32['dn1_hi_v8']:+.4f}) | "
            f"sing={m32['d_sing_v8']:+.4f} rep={m32['d_rep_v8']:+.4f}"
        )
        results[label] = dict(best_p=bp, fold_picks=fold_picks, apply_em=apply_em, em_cfg=list(em_cfg) if apply_em else None, s31=m31, s32=m32)

    g_1d = [dict(alpha=a, beta=b) for a in (0.12, 0.16, 0.20, 0.24, 0.28, 0.35, 0.45) for b in (0.75, 0.85, 0.95, 1.00, 1.05, 1.15)]
    g_sd = [dict(alpha=a, beta=b) for a in (0.35, 0.50, 0.65, 0.80, 1.00) for b in (0.85, 0.95, 1.00, 1.10)]
    g_anch = [dict(alpha=a, beta=0.0) for a in (0.15, 0.25, 0.35, 0.45)]

    say("\n=== 1. MODE A & MODE C(A): G3 on v6 Top-20 ===")
    eval_family(
        "Mode A: v8_em + resid_z(v6_t20)",
        lambda k, alpha, beta: add_top20_delta(S_v8em[k], g3A[f"{k}_top20"], g3A[f"{k}_logits"], g3A[f"{k}_Sv6_20"], "resid_z", alpha, beta),
        g_1d, apply_em=False,
    )
    eval_family(
        "Mode C(A): (v8_hub + resid_z(v6_t20)) -> EM",
        lambda k, alpha, beta: add_top20_delta(S_v8hub[k], g3A[f"{k}_top20"], g3A[f"{k}_logits"], g3A[f"{k}_Sv6_20"], "resid_z", alpha, beta),
        g_1d, apply_em=True,
    )

    say("\n=== 2. MODE B & MODE C(B): Zero-Shot G3 on v8_hub Top-20 ===")
    eval_family(
        "Mode B0: v8_em + anchored_z(v8_t20)",
        lambda k, alpha, beta: add_top20_delta(S_v8em[k], g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"], "anchored_z", alpha, beta),
        g_anch, apply_em=False,
    )
    eval_family(
        "Mode B1: v8_em + resid_z(v8_t20)",
        lambda k, alpha, beta: add_top20_delta(S_v8em[k], g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"], "resid_z", alpha, beta),
        g_1d, apply_em=False,
    )
    eval_family(
        "Mode B2: v8_em + resid_z_sd(v8_t20)",
        lambda k, alpha, beta: add_top20_delta(S_v8em[k], g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"], "resid_z_sd", alpha, beta),
        g_sd, apply_em=False,
    )
    eval_family(
        "Mode B3: v8_em + resid_orth(v8_t20)",
        lambda k, alpha, beta: add_top20_delta(S_v8em[k], g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"], "resid_orth", alpha, beta),
        g_1d, apply_em=False,
    )
    eval_family(
        "Mode C(B1): (v8_hub + resid_z(v8_t20)) -> EM",
        lambda k, alpha, beta: add_top20_delta(S_v8hub[k], g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"], "resid_z", alpha, beta),
        g_1d, apply_em=True,
    )
    eval_family(
        "Mode C(B2): (v8_hub + resid_z_sd(v8_t20)) -> EM",
        lambda k, alpha, beta: add_top20_delta(S_v8hub[k], g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"], "resid_z_sd", alpha, beta),
        g_sd, apply_em=True,
    )
    eval_family(
        "Mode C(B3): (v8_hub + resid_orth(v8_t20)) -> EM",
        lambda k, alpha, beta: add_top20_delta(S_v8hub[k], g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"], "resid_orth", alpha, beta),
        g_1d, apply_em=True,
    )

    say("\n=== 3. MODE AB & MODE C(AB): Dual-Pass Union (v6 Top-20 + v8_hub Top-20) ===")
    g_dual_sym = [dict(alpha=a, beta=b) for a in (0.14, 0.18, 0.22, 0.26, 0.30, 0.36) for b in (0.85, 0.95, 1.00, 1.05, 1.15)]
    g_dual_asym = [
        dict(alpha_A=aA, alpha_B=aB, beta=b)
        for aA in (0.06, 0.10, 0.14, 0.18)
        for aB in (0.06, 0.10, 0.14, 0.18, 0.22)
        for b in (0.90, 1.00, 1.05)
    ]

    eval_family(
        "Mode AB-avg: v8_em + UnionAvg(v6+v8)",
        lambda k, alpha, beta: add_dual_delta(
            S_v8em[k], g3A[f"{k}_top20"], g3A[f"{k}_logits"], g3A[f"{k}_Sv6_20"],
            g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"],
            "resid_z", alpha * 0.5, alpha * 0.5, beta, beta, union_avg=True,
        ),
        g_dual_sym, apply_em=False,
    )
    eval_family(
        "Mode C(AB-avg): (v8_hub + UnionAvg) -> EM",
        lambda k, alpha, beta: add_dual_delta(
            S_v8hub[k], g3A[f"{k}_top20"], g3A[f"{k}_logits"], g3A[f"{k}_Sv6_20"],
            g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"],
            "resid_z", alpha * 0.5, alpha * 0.5, beta, beta, union_avg=True,
        ),
        g_dual_sym, apply_em=True,
    )
    eval_family(
        "Mode C(AB-add): (v8_hub + DualAdd) -> EM",
        lambda k, alpha_A, alpha_B, beta: add_dual_delta(
            S_v8hub[k], g3A[f"{k}_top20"], g3A[f"{k}_logits"], g3A[f"{k}_Sv6_20"],
            g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"],
            "resid_z", alpha_A, alpha_B, beta, beta, union_avg=False,
        ),
        g_dual_asym, apply_em=True,
    )
    eval_family(
        "Mode C(AB-avg-sd): (v8_hub+UnionAvgSD)->EM",
        lambda k, alpha, beta: add_dual_delta(
            S_v8hub[k], g3A[f"{k}_top20"], g3A[f"{k}_logits"], g3A[f"{k}_Sv6_20"],
            g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"],
            "resid_z_sd", alpha * 0.5, alpha * 0.5, beta, beta, union_avg=True,
        ),
        [dict(alpha=a, beta=b) for a in (0.45, 0.60, 0.75, 0.90) for b in (0.90, 1.00, 1.10)],
        apply_em=True,
    )

    # Strict s31 5-fold OOF Winner Selection!
    win_lbl = max(results.keys(), key=lambda lbl: results[lbl]["s31"]["all"])
    w = results[win_lbl]
    say("\n" + "=" * 90)
    say(f">>> STRICT s31-OOF WINNER: {win_lbl}")
    say(f"    Params: {w['best_p']} | apply_em={w['apply_em']} | em_cfg={w['em_cfg']}")
    say(f"    s31-OOF: {w['s31']['all']:.4f} (Δ_v8={w['s31']['d_v8']:+.4f}, cz={w['s31']['cz_v8']:+.2f}, Δ_v6={w['s31']['d_v6']:+.4f})")
    say(f"    s32-FRZ: {w['s32']['all']:.4f} (Δ_v8={w['s32']['d_v8']:+.4f}±{w['s32']['se_v8']:.4f}, cz={w['s32']['cz_v8']:+.2f}, Δ_v6={w['s32']['d_v6']:+.4f})")
    say(f"    s32 HD0: {w['s32']['nohd']:.4f} ({w['s32']['d_nohd_v8']:+.4f}) | n1={w['s32']['n1']:.4f}({w['s32']['dn1_v8']:+.4f}) n2={w['s32']['n2']:.4f} n3={w['s32']['n3']:.4f} n5={w['s32']['n5']:.4f} | lo={w['s32']['n1_lo']:.4f}({w['s32']['dn1_lo_v8']:+.4f})")
    say("=" * 90)

    out_json = os.path.join(out_dir, "all_modes_comparison.json")
    with open(out_json, "w") as f:
        json.dump(dict(winner=win_lbl, results=results), f, indent=2)
    say(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
