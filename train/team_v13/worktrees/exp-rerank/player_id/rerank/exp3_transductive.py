#!/usr/bin/env python3
"""Track 3: Transductive & Graph Reranking for id2 (honoring real id2 multiplicity!).

Tests genuinely orthogonal transductive methods on top of BOTH:
  (i) Exact v6 pre-hubness score matrix (fair direct comparison vs v6 hubness), AND
  (ii) Best Track 2 color-split fused score matrix (checking orthogonality on top of Track 2!).

Methods:
  1. Unbalanced / Relaxed Log-Sinkhorn (KL-penalized column marginal — respects multi-query players!)
  2. Iterative / Softmax Column Hubness (soft-max / logsumexp column penalty vs v6 hard top-k mean)
  3. Score-Profile alpha-Query Expansion (alpha-QE across queries sharing same player)
  4. Database-Side Augmentation (DBA on candidate gallery)
  5. Leave-One-Out Soft-EM Transductive Candidate Augmentation (high-confidence other queries augment c!)
  6. k-Reciprocal Encoding Reranking (Zhong et al., CVPR 2017) on joint Q+C embedding graph
  7. Manifold / Graph Diffusion (Personalized PageRank on candidate-candidate affinity graph)

Strict leakage-free protocol: select hyperparams ONLY on seed-31; evaluate FROZEN on s32, s33, s34_tm, s35_subp.
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from player_id.rerank.harness import (
    DEFAULT_CACHE, SZ, SEQ_MODELS, ValAssets, load_or_build_split,
    zrow, l2norm, rr, paired_summary,
)
from player_id.rerank.exp1_calib_qmf import (
    fit_cl_torch, sweep_hub_fast, apply_hub_fast, compute_observable_meta,
)

# ---------------------------------------------------------------------------
# Transductive Reranking Primitives (all strictly per-pool, label-free!)
# ---------------------------------------------------------------------------

def logsumexp_hub(S, n_pools, al, beta, scale=1.0):
    """Smooth softmax/LSE column hubness: S - al * (1/beta) * logmeanexp(beta * S, axis=query)."""
    Sn = (S / scale).astype(np.float64).reshape(n_pools, -1, S.shape[1])
    mx = Sn.max(axis=1, keepdims=True)
    lse = mx + np.log(np.exp(beta * (Sn - mx)).mean(axis=1, keepdims=True)) / beta
    return (Sn - al * lse).reshape(S.shape).astype(np.float32)


def unbalanced_sinkhorn(S, n_pools, T=1.0, rho=0.5, iters=10, scale=1.0):
    """Unbalanced Entropic OT / Relaxed Sinkhorn in log-domain.
    Row marginal is exact (each query sums to 1); column marginal has KL penalty `rho`
    so repeated players can naturally accumulate mass > nQ/nC without false 1-to-1 distortion!
    rho -> 0: no column penalty; rho -> inf: exact Sinkhorn.
    """
    Sn = (S / scale).astype(np.float64).reshape(n_pools, -1, S.shape[1])
    nq, nc = Sn.shape[1], Sn.shape[2]
    L0 = Sn / T
    log_a = -np.log(float(nq))
    log_b = -np.log(float(nc))
    damp = rho / (rho + T)
    u = np.zeros((n_pools, nq, 1), np.float64)
    v = np.zeros((n_pools, 1, nc), np.float64)
    for _ in range(iters):
        # Exact row normalization
        lu = L0 + v
        mx = lu.max(axis=2, keepdims=True)
        u = log_a - (mx + np.log(np.exp(lu - mx).sum(axis=2, keepdims=True)))
        # Relaxed KL column normalization
        lv = L0 + u
        mx2 = lv.max(axis=1, keepdims=True)
        v = damp * (log_b - (mx2 + np.log(np.exp(lv - mx2).sum(axis=1, keepdims=True))))
    return (L0 + u + v).reshape(S.shape).astype(np.float32)


def score_alpha_qe(S, n_pools, tau=0.3, topk=5, gamma=0.3, thr=0.25):
    """Score-profile alpha-Query Expansion: queries whose posterior distributions strongly overlap
    (same underlying player!) share score evidence. Leave-one-out (diagonal = 0).
    """
    Sp = S.astype(np.float64).reshape(n_pools, -1, S.shape[1])
    out = np.empty_like(Sp)
    for pi in range(n_pools):
        s = Sp[pi]  # [nQ, nC]
        # Posterior probability profile per query
        z = s / tau
        z -= z.max(axis=1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(axis=1, keepdims=True)
        # Cosine similarity of posterior distributions
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
        W = Pn @ Pn.T  # [nQ, nQ]
        np.fill_diagonal(W, 0.0)
        # Keep only confident same-player matches above threshold & top-k
        if topk < W.shape[1]:
            part = np.partition(W, W.shape[1] - topk, axis=1)[:, -topk:-topk + 1]
            W = np.where(W >= part, W, 0.0)
        W = np.where(W >= thr, W ** 2, 0.0)
        wsum = W.sum(axis=1, keepdims=True)
        # Weighted average of neighbor score profiles, scaled by total confidence
        delta = (W @ s) / (1.0 + wsum)
        out[pi] = s + gamma * delta
    return out.reshape(S.shape).astype(np.float32)


def precompute_pool_graphs(assets, split):
    """Precompute per-pool candidate centroids and query centroids in concatenated L2 embedding space
    (4 seq models + A_large + MLP) for fast DBA, k-Reciprocal, Graph Diffusion, and Soft-EM.
    """
    E_cat = l2norm(np.concatenate(
        [assets.E_seq[m] for m in SEQ_MODELS] + [assets.E_A, assets.E_mlp],
        axis=1,
    ))
    graphs = []
    for p in split.pools:
        cidx = assets.loc(np.stack(p["cand"]))  # [nC, 10]
        q_list = [assets.loc(g) for g in p["q"]]
        Ec = E_cat[cidx]  # [nC, 10, D]
        C_cent = l2norm(Ec.mean(1))  # [nC, D]
        Q_cent = l2norm(np.stack([E_cat[g].mean(0) for g in q_list]))  # [nQ, D]
        q_sizes = np.array([len(g) for g in q_list], np.float32)
        # Also store per-color candidate sum & query games for color-aware Soft-EM
        c_scol = assets.g_scol[cidx]
        graphs.append(dict(
            C_cent=C_cent, Q_cent=Q_cent, q_sizes=q_sizes,
            cidx=cidx, q_list=q_list, c_scol=c_scol,
        ))
    return E_cat, graphs


def apply_dba(S, graphs, k=5, alpha=3.0, gamma=0.2):
    """Database-Side Augmentation (DBA): smooth each candidate's score column with its top-k gallery neighbors."""
    n_pools = len(graphs)
    Sp = S.astype(np.float64).reshape(n_pools, -1, S.shape[1])
    out = np.empty_like(Sp)
    for pi, g in enumerate(graphs):
        C = g["C_cent"].astype(np.float64)
        W = C @ C.T  # [nC, nC]
        np.fill_diagonal(W, -1.0)
        part = np.partition(W, W.shape[1] - k, axis=1)[:, -k:-k + 1]
        M = np.where(W >= part, np.maximum(W, 0.0) ** alpha, 0.0)
        M /= M.sum(axis=1, keepdims=True) + 1e-12
        out[pi] = (1.0 - gamma) * Sp[pi] + gamma * (Sp[pi] @ M.T)
    return out.reshape(S.shape).astype(np.float32)


def apply_graph_diffusion(S, graphs, k=10, alpha=0.15, tau=1.0, gamma=0.25):
    """Manifold / Graph Diffusion (Personalized PageRank) over the candidate-candidate similarity graph."""
    n_pools = len(graphs)
    Sp = S.astype(np.float64).reshape(n_pools, -1, S.shape[1])
    out = np.empty_like(Sp)
    for pi, g in enumerate(graphs):
        C = g["C_cent"].astype(np.float64)
        nC = len(C)
        W = np.maximum(C @ C.T, 0.0)
        np.fill_diagonal(W, 0.0)
        part = np.partition(W, nC - k, axis=1)[:, -k:-k + 1]
        A = np.where(W >= part, W ** 3, 0.0)
        A = 0.5 * (A + A.T)
        d = A.sum(axis=1)
        inv_s = np.where(d > 0, d ** (-0.5), 0.0)
        Sn = (inv_s[:, None] * A) * inv_s[None, :]
        # Closed-form PPR diffusion matrix (1-alpha) * (I - alpha * Sn)^{-1}
        PPR = (1.0 - alpha) * np.linalg.inv(np.eye(nC) - alpha * Sn)
        # Diffuse softmax probabilities then convert back to log-odds (or blend directly with S)
        s = Sp[pi]
        z = s / tau
        z -= z.max(axis=1, keepdims=True)
        Y0 = np.exp(z); Y0 /= Y0.sum(axis=1, keepdims=True)
        F = Y0 @ PPR
        out[pi] = s + gamma * np.log(np.maximum(F, 1e-12))
    return out.reshape(S.shape).astype(np.float32)


def apply_k_reciprocal(S, graphs, k1=15, k2=4, lam=0.2, use_score_sim=True):
    """k-Reciprocal Encoding Reranking (Zhong et al., CVPR 2017) on joint (Q + C) graph.
    Uses either embedding cosine or fused-score-calibrated affinity for Q-C block.
    """
    n_pools = len(graphs)
    Sp = S.astype(np.float64).reshape(n_pools, -1, S.shape[1])
    out = np.empty_like(Sp)
    for pi, g in enumerate(graphs):
        Q = g["Q_cent"].astype(np.float64)
        C = g["C_cent"].astype(np.float64)
        nQ, nC = len(Q), len(C)
        # Build joint distance matrix [nQ+nC, nQ+nC]
        # Base cosine distances
        QC_cos = Q @ C.T
        if use_score_sim:
            # Map z-scored fused S into [0, 1] similarity aligned with cosine scale
            s_row = (Sp[pi] - Sp[pi].mean(1, keepdims=True)) / (Sp[pi].std(1, keepdims=True) + 1e-9)
            QC_sim = 1.0 / (1.0 + np.exp(-0.5 * s_row))
        else:
            QC_sim = 0.5 * (QC_cos + 1.0)
        CC_sim = 0.5 * (C @ C.T + 1.0)
        QQ_sim = 0.5 * (Q @ Q.T + 1.0)
        # Symmetrize joint distance in [0, 1]
        M = nQ + nC
        D = np.zeros((M, M), np.float64)
        D[:nQ, :nQ] = 1.0 - QQ_sim
        D[nQ:, nQ:] = 1.0 - CC_sim
        D[:nQ, nQ:] = 1.0 - QC_sim
        D[nQ:, :nQ] = 1.0 - QC_sim.T
        np.fill_diagonal(D, 0.0)
        D = np.maximum(D, 0.0)

        # Initial rank list (top k1+1)
        init_rank = np.argpartition(D, k1 + 1, axis=1)[:, :k1 + 1]
        # Sort each row's top k1+1
        row_vals = np.take_along_axis(D, init_rank, axis=1)
        order = np.argsort(row_vals, axis=1)
        init_rank = np.take_along_axis(init_rank, order, axis=1)

        # Reciprocal membership boolean matrix [M, M]
        in_k1 = np.zeros((M, M), bool)
        rows_idx = np.repeat(np.arange(M), k1 + 1)
        in_k1[rows_idx, init_rank.ravel()] = True
        recip = in_k1 & in_k1.T

        # Gaussian kernel weight matrix V [M, M]
        V = np.where(recip, np.exp(-D), 0.0)
        V /= V.sum(axis=1, keepdims=True) + 1e-12

        # Local query expansion (k2 nearest neighbors)
        if k2 > 1:
            nn_k2 = init_rank[:, :k2]
            V = np.array([V[nn_k2[i]].mean(0) for i in range(M)])

        # Jaccard distance between queries (0..nQ) and candidates (nQ..M)
        Vq = V[:nQ]  # [nQ, M]
        Vc = V[nQ:]  # [nC, M]
        # Vectorized min / max sum via sparse nonzero blocks or direct broadcast?
        # M <= 900, nQ <= 500, nC <= 500: direct min via chunking over queries is ~0.08s!
        jaccard_sim = np.zeros((nQ, nC), np.float64)
        # Since Vq, Vc are sparse (mostly zeros), keep only columns with nonzero entries in Vq or Vc
        for i in range(0, nQ, 50):
            vb = Vq[i:i + 50]  # [B, M]
            mn = np.minimum(vb[:, None, :], Vc[None, :, :]).sum(axis=2)
            mx = np.maximum(vb[:, None, :], Vc[None, :, :]).sum(axis=2)
            jaccard_sim[i:i + 50] = mn / (mx + 1e-12)
        # Combine with original z-scored S
        s_z = (Sp[pi] - Sp[pi].mean(1, keepdims=True)) / (Sp[pi].std(1, keepdims=True) + 1e-9)
        j_z = (jaccard_sim - jaccard_sim.mean(1, keepdims=True)) / (jaccard_sim.std(1, keepdims=True) + 1e-9)
        out[pi] = (1.0 - lam) * s_z + lam * j_z
    return out.reshape(S.shape).astype(np.float32)


def apply_loo_soft_em(S, graphs, tau=0.5, conf_thr=0.5, weight=1.0, gamma=0.5):
    """Leave-One-Out Soft-EM Transductive Candidate Augmentation.
    High-confidence queries r != q softly augment candidate c's centroid (weighted by p(c|r) * n_r).
    Strictly leave-one-out: query q NEVER augments any candidate when scoring q itself!
    """
    n_pools = len(graphs)
    Sp = S.astype(np.float64).reshape(n_pools, -1, S.shape[1])
    out = np.empty_like(Sp)
    for pi, g in enumerate(graphs):
        s = Sp[pi]  # [nQ, nC]
        nQ, nC = s.shape
        Q = g["Q_cent"].astype(np.float64)  # [nQ, D]
        C = g["C_cent"].astype(np.float64)  # [nC, D]
        qn = g["q_sizes"].astype(np.float64)  # [nQ]

        # Posterior P[r, c]
        z = s / tau
        z -= z.max(axis=1, keepdims=True)
        P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
        # Gate by query confidence (only queries with max prob >= conf_thr contribute!)
        P_eff = np.where(P >= conf_thr, P, 0.0) * (weight * qn[:, None])  # [nQ, nC]

        # Total augmented numerator for each candidate c: 10 * C[c] + sum_r P_eff[r, c] * Q[r]
        # Total augmented denominator: 10 + sum_r P_eff[r, c]
        # For scoring query q against candidate c (leave-one-out):
        #   dot(Q[q], num_c - P_eff[q, c] * Q[q]) / norm(num_c - P_eff[q, c] * Q[q])
        num_tot = 10.0 * C + P_eff.T @ Q  # [nC, D]
        # Precompute norms and dots!
        # dot_tot[q, c] = Q[q] @ num_tot[c]
        dot_tot = Q @ num_tot.T  # [nQ, nC]
        # Leave-one-out dot: subtract P_eff[q, c] * ||Q[q]||^2 (= P_eff[q, c] since ||Q[q]||=1)
        dot_loo = dot_tot - P_eff
        # Leave-one-out squared norm: ||num_tot[c]||^2 - 2 * P_eff[q, c] * dot_tot[q, c] + P_eff[q, c]^2
        n2_tot = (num_tot ** 2).sum(axis=1)[None, :]  # [1, nC]
        n2_loo = np.maximum(n2_tot - 2.0 * P_eff * dot_tot + P_eff ** 2, 1e-9)
        sim_em = dot_loo / np.sqrt(n2_loo)
        sim_base = Q @ C.T
        # Pure delta from transductive augmentation (z-scored)
        d_em = sim_em - sim_base
        out[pi] = s + gamma * (d_em / (d_em.std(axis=1, keepdims=True) + 1e-6))
    return out.reshape(S.shape).astype(np.float32)


def run_track3():
    t0 = time.time()
    assets = ValAssets(DEFAULT_CACHE)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(DEFAULT_CACHE, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(DEFAULT_CACHE, "cache32.npz")),
        "s33": load_or_build_split(assets, "seed33", 33, reps=8, nq=500, maxcand=400, max_mult=0),
        "s34": load_or_build_split(assets, "seed34_tm", 34, reps=8, nq=333, maxcand=500, max_mult=0),
        "s35": load_or_build_split(assets, "seed35_subp", 35, reps=8, nq=333, maxcand=500, max_mult=2),
    }
    s31 = splits["s31"]
    graphs = {k: precompute_pool_graphs(assets, splits[k])[1] for k in splits}
    print(f"Precomputed pool graphs in {time.time()-t0:.1f}s", flush=True)

    # Load Track 2 features if available so we test orthogonality on BOTH v6 and Track 2!
    t2_path = os.path.join(DEFAULT_CACHE, "track2_feats.npz")
    t2 = np.load(t2_path) if os.path.exists(t2_path) else None
    metas = {k: compute_observable_meta(assets, sp) for k, sp in splits.items()}

    # Build two base score matrices (BEFORE post-fusion hubness):
    #   (A) Exact v6 pre-hubness S_v6_raw
    w_v6 = fit_cl_torch(s31.X_v6, s31.ans, max_iter=25)
    S_v6_raw = {k: (splits[k].X_v6 @ w_v6).astype(np.float32) for k in splits}
    sc_v6 = float(S_v6_raw["s31"].std(1).mean())
    S_v6_hub = {k: apply_hub_fast(S_v6_raw[k], 8, 0.4, 0.02, sc_v6) for k in splits}
    base_v6 = {k: rr(S_v6_hub[k], splits[k].ans) for k in splits}
    print("=== TRACK 3 BASELINE v6 === " + " | ".join(f"{k}={base_v6[k].mean():.4f}" for k in ("s31", "s32", "s33", "s34", "s35")), flush=True)

    #   (B) Track 2 color-split fused score matrix (if available)
    if t2 is not None:
        def build_t2(k):
            return np.stack([
                splits[k].F["D"],
                t2[f"{k}_D_bal"].astype(np.float32),
                splits[k].F["A"],
                t2[f"{k}_A_bal_l2"].astype(np.float32),
                t2[f"{k}_A_both"].astype(np.float32),
                t2[f"{k}_A_pplda_bal"].astype(np.float32),
                zrow(splits[k].F["plda_f2"]),
                t2[f"{k}_M_cent"].astype(np.float32),
                t2[f"{k}_M_pplda_bal"].astype(np.float32),
                t2[f"{k}_seq_bal_l2"].astype(np.float32),
                t2[f"{k}_seq_both"].astype(np.float32),
                t2[f"{k}_seq_pplda_bal"].astype(np.float32),
                splits[k].seq5,
            ], -1)
        X_t2 = {k: build_t2(k) for k in splits}
        w_t2 = fit_cl_torch(X_t2["s31"], s31.ans, lam=5e-2, max_iter=25)
        S_t2_raw = {k: (X_t2[k] @ w_t2).astype(np.float32) for k in splits}
        sc_t2 = float(S_t2_raw["s31"].std(1).mean())
        hb_t2 = sweep_hub_fast(S_t2_raw["s31"], 8, np.arange(s31.N), s31.ans, sc_t2)
        S_t2_hub = {k: apply_hub_fast(S_t2_raw[k], 8, hb_t2[0], hb_t2[1], sc_t2) for k in splits}
        base_t2 = {k: rr(S_t2_hub[k], splits[k].ans) for k in splits}
        print(f"=== TRACK 2 BASE (hb={hb_t2}) === " + " | ".join(f"{k}={base_t2[k].mean():.4f}" for k in ("s31", "s32", "s33", "s34", "s35")), flush=True)

    results = {}

    def run_sweep(tag, S_in, base_ref, grid, apply_fn):
        # Select best hyperparam ONLY on s31!
        best_p, best_v = None, -1.0
        for p in grid:
            v = rr(apply_fn(S_in["s31"], "s31", p), s31.ans).mean()
            if v > best_v:
                best_v, best_p = v, p
        row = {"best_param_s31": list(best_p) if isinstance(best_p, tuple) else best_p}
        for k in ("s31", "s32", "s33", "s34", "s35"):
            rk = rr(apply_fn(S_in[k], k, best_p), splits[k].ans)
            row[k] = paired_summary(rk, base_ref[k], splits[k].sizes, splits[k].ans_player)
        results[tag] = row
        s_str = " | ".join(f"{k}:{row[k]['all']:.4f}({row[k]['d']:+.4f},cz={row[k]['cz']:+.1f})" for k in ("s32", "s33", "s34", "s35"))
        print(f"{tag:32s} | {s_str} | p={best_p}", flush=True)
        return best_p

    # --- PART A: On top of v6 (replacing or augmenting v6 hubness) ---
    print("\n--- Track 3A: Transductive Reranking on v6 ---", flush=True)
    # 1. Smooth LSE hubness (replaces hard top-k hubness on S_v6_raw)
    run_sweep("v6/lse_hub", S_v6_raw, base_v6,
              [(al, b) for al in (0.3, 0.4, 0.5, 0.6, 0.8) for b in (0.5, 1.0, 2.0, 4.0)],
              lambda S, k, p: logsumexp_hub(S, 8, p[0], p[1], sc_v6))
    # 2. Unbalanced Sinkhorn (replaces v6 hubness on S_v6_raw)
    run_sweep("v6/unbal_sinkhorn", S_v6_raw, base_v6,
              [(T, rho) for T in (0.25, 0.5, 1.0, 1.5) for rho in (0.1, 0.3, 0.6, 1.0, 2.0)],
              lambda S, k, p: unbalanced_sinkhorn(S, 8, T=p[0], rho=p[1], iters=10, scale=sc_v6))
    # 3. Score-Profile alpha-QE (on top of S_v6_hub)
    run_sweep("v6+hub/score_alpha_qe", S_v6_hub, base_v6,
              [(tau, gm, thr) for tau in (0.25, 0.5) for gm in (0.1, 0.25, 0.5) for thr in (0.3, 0.6)],
              lambda S, k, p: score_alpha_qe(S, 8, tau=p[0], topk=5, gamma=p[1], thr=p[2]))
    # 4. DBA on candidate gallery (on top of S_v6_hub)
    run_sweep("v6+hub/dba", S_v6_hub, base_v6,
              [(kk, gm) for kk in (3, 5, 10) for gm in (0.05, 0.10, 0.20)],
              lambda S, k, p: apply_dba(S, graphs[k], k=p[0], alpha=3.0, gamma=p[1]))
    # 5. Manifold Graph Diffusion (on top of S_v6_hub)
    run_sweep("v6+hub/graph_diffusion", S_v6_hub, base_v6,
              [(al, gm) for al in (0.05, 0.15, 0.30) for gm in (0.05, 0.15, 0.30)],
              lambda S, k, p: apply_graph_diffusion(S, graphs[k], k=10, alpha=p[0], tau=0.5, gamma=p[1]))
    # 6. Leave-One-Out Soft-EM Transductive Candidate Augmentation (on top of S_v6_hub)
    run_sweep("v6+hub/loo_soft_em", S_v6_hub, base_v6,
              [(tau, thr, gm) for tau in (0.25, 0.5) for thr in (0.4, 0.7) for gm in (0.1, 0.25, 0.5, 0.8)],
              lambda S, k, p: apply_loo_soft_em(S, graphs[k], tau=p[0], conf_thr=p[1], weight=1.0, gamma=p[2]))
    # 7. k-Reciprocal Encoding Reranking (Zhong et al., on top of S_v6_hub)
    run_sweep("v6+hub/k_reciprocal", S_v6_hub, base_v6,
              [(k1, lam) for k1 in (12,) for lam in (0.05, 0.10, 0.20)],
              lambda S, k, p: apply_k_reciprocal(S, graphs[k], k1=p[0], k2=4, lam=p[1], use_score_sim=True))

    # --- PART B: Test the top transductive methods on top of Track 2 color-split fusion! ---
    if t2 is not None:
        print("\n--- Track 3B: Orthogonality Check on top of Track 2 Color-Split Fusion (delta vs Track 2 base) ---", flush=True)
        run_sweep("t2/lse_hub", S_t2_raw, base_t2,
                  [(al, b) for al in (0.3, 0.4, 0.5, 0.6, 0.8) for b in (0.5, 1.0, 2.0, 4.0)],
                  lambda S, k, p: logsumexp_hub(S, 8, p[0], p[1], sc_t2))
        run_sweep("t2/unbal_sinkhorn", S_t2_raw, base_t2,
                  [(T, rho) for T in (0.25, 0.5, 1.0, 1.5) for rho in (0.1, 0.3, 0.6, 1.0, 2.0)],
                  lambda S, k, p: unbalanced_sinkhorn(S, 8, T=p[0], rho=p[1], iters=10, scale=sc_t2))
        run_sweep("t2+hub/score_alpha_qe", S_t2_hub, base_t2,
                  [(tau, gm, thr) for tau in (0.25, 0.5) for gm in (0.1, 0.25, 0.5) for thr in (0.3, 0.6)],
                  lambda S, k, p: score_alpha_qe(S, 8, tau=p[0], topk=5, gamma=p[1], thr=p[2]))
        run_sweep("t2+hub/loo_soft_em", S_t2_hub, base_t2,
                  [(tau, thr, gm) for tau in (0.25, 0.5) for thr in (0.4, 0.7) for gm in (0.1, 0.25, 0.5, 0.8)],
                  lambda S, k, p: apply_loo_soft_em(S, graphs[k], tau=p[0], conf_thr=p[1], weight=1.0, gamma=p[2]))

    out_path = os.path.join(DEFAULT_CACHE, "exp3_transductive.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"DONE Track 3 in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    run_track3()
