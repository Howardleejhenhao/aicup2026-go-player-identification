#!/usr/bin/env python3
"""Track 4: id1 Exact Assignment (Hungarian / Sinkhorn / Iterative Assignment)
+ Final Orthogonal Stack (Color-Balanced Sub-Centers + Color-Balanced Pool-PLDA + Safe LOO-Soft-EM)
with FULL 5-fold player-disjoint OOF on s31, frozen multi-seed evaluation (s32, s33, s34_tm, s35_subp),
n=1/2/3/5 + HD==0 + color-cliff + singleton/repeat breakdowns, and determinism verification.
"""
import os
import sys
import json
import time
import math
import pickle
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from player_id.rerank.harness import (
    DEFAULT_CACHE, SZ, ValAssets, load_or_build_split,
    zrow, l2norm, rr, paired_summary,
)
from player_id.rerank.exp1_calib_qmf import (
    fit_cl_torch, sweep_hub_fast, apply_hub_fast, compute_observable_meta,
)
from player_id.rerank.exp3_transductive import precompute_pool_graphs


# ---------------------------------------------------------------------------
# Safe Unnormalized Leave-One-Out Soft-EM (zero variance blowup on singletons!)
# ---------------------------------------------------------------------------

def apply_loo_soft_em_safe(S, graphs, tau=0.25, conf_thr=0.65, weight=1.0, gamma=3.0):
    """Leave-One-Out Soft-EM Transductive Candidate Augmentation (raw cosine delta, no row-std blowup).
    Only queries r != q with posterior p(c|r) >= conf_thr softly augment candidate c's embedding centroid.
    Strictly leave-one-out: query q NEVER augments any candidate when scoring q itself.
    """
    n_pools = len(graphs)
    Sp = S.astype(np.float64).reshape(n_pools, -1, S.shape[1])
    out = np.empty_like(Sp)
    for pi, g in enumerate(graphs):
        s = Sp[pi]
        Q = g["Q_cent"].astype(np.float64)
        C = g["C_cent"].astype(np.float64)
        qn = g["q_sizes"].astype(np.float64)
        z = s / tau
        z -= z.max(axis=1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(axis=1, keepdims=True)
        P_eff = np.where(P >= conf_thr, P, 0.0) * (weight * qn[:, None])
        num_tot = 10.0 * C + P_eff.T @ Q
        dot_tot = Q @ num_tot.T
        dot_loo = dot_tot - P_eff
        n2_tot = (num_tot ** 2).sum(axis=1)[None, :]
        n2_loo = np.maximum(n2_tot - 2.0 * P_eff * dot_tot + P_eff ** 2, 1e-9)
        d_em = dot_loo / np.sqrt(n2_loo) - (Q @ C.T)
        out[pi] = s + gamma * d_em
    return out.reshape(S.shape).astype(np.float32)


# ---------------------------------------------------------------------------
# Track 4A: id1 Exact Assignment
# ---------------------------------------------------------------------------

def hungarian_rerank(S, boost=1e3):
    """Exact 1-to-1 linear sum assignment boost (preserves full top-5 ordering for ranks 2..5)."""
    r, c = linear_sum_assignment(-S.astype(np.float64))
    out = S.astype(np.float64).copy()
    out[r, c] += boost
    return out.astype(np.float32)


def sinkhorn_log(S, T=0.5, iters=30):
    L = S.astype(np.float64) / T
    for _ in range(iters):
        L -= L.max(axis=1, keepdims=True)
        L -= np.log(np.exp(L).sum(axis=1, keepdims=True))
        L -= L.max(axis=0, keepdims=True)
        L -= np.log(np.exp(L).sum(axis=0, keepdims=True))
    return L.astype(np.float32)


def iterative_greedy_assign(S, boost=1e3):
    nQ, nC = S.shape
    out = S.astype(np.float64).copy()
    used_q = np.zeros(nQ, bool)
    used_c = np.zeros(nC, bool)
    S_work = S.astype(np.float64)
    for _ in range(min(nQ, nC)):
        rem_c = np.flatnonzero(~used_c)
        rem_q = np.flatnonzero(~used_q)
        if len(rem_c) == 1:
            out[rem_q[0], rem_c[0]] += boost
            break
        sub = S_work[np.ix_(rem_q, rem_c)]
        top2 = np.partition(sub, -2, axis=1)[:, -2:]
        bi = int(np.argmax(top2[:, 1] - top2[:, 0]))
        q = rem_q[bi]
        c = rem_c[int(np.argmax(sub[bi]))]
        out[q, c] += boost
        used_q[q] = True
        used_c[c] = True
    return out.astype(np.float32)


def run_id1_study(cache_dir=DEFAULT_CACHE):
    print("\n================ TRACK 4A: id1 EXACT ASSIGNMENT ================", flush=True)
    val_out = np.load(os.path.join(cache_dir, "emb", "val_out.npz"))
    V = pickle.load(open(os.path.join(cache_dir, "val.pkl"), "rb"))
    meta = np.load(os.path.join(cache_dir, "meta.npz"))
    player = meta["player"]
    games_A = np.asarray(val_out["games"])
    emb_A = l2norm(val_out["emb"].astype(np.float32))
    g2i = {int(g): i for i, g in enumerate(games_A)}

    # (a) Control on val.pkl id1 (WITH-replacement, 249/400 distinct)
    fw = pickle.load(open(os.path.join(cache_dir, "D_fuse_weights.pkl"), "rb"))
    names = fw["names"]
    wD1 = np.array([fw["W"][("id1", 0.1)][n] for n in names], np.float32)
    D_val1 = zrow(np.load(os.path.join(cache_dir, "D_id1_val_feats.npy")).astype(np.float32) @ wD1)
    c_emb = l2norm(np.stack([emb_A[[g2i[int(g)] for g in gs]].mean(0) for gs in V["id1_cand"]]))
    q_emb = l2norm(np.stack([emb_A[[g2i[int(g)] for g in gs]].mean(0) for gs in V["id1_q"]]))
    S_val1 = (D_val1 + 1.0 * zrow(q_emb @ c_emb.T)).astype(np.float32)
    ans1 = V["id1_ans"]
    ctrl_val = dict(
        base=float(rr(S_val1, ans1).mean()),
        hungarian=float(rr(hungarian_rerank(S_val1), ans1).mean()),
        sinkhorn_T1=float(rr(sinkhorn_log(S_val1, 1.0), ans1).mean()),
    )
    print(f"[Control val.pkl id1, with-replacement 249/400 distinct] {ctrl_val}", flush=True)

    # (b) Control on p2_id1fin.pkl (6 reps x 400q, with-replacement)
    p1 = pickle.load(open(os.path.join(cache_dir, "p2_id1fin.pkl"), "rb"))
    r_b, r_h, r_s = [], [], []
    for rep in p1["reps"]:
        Sd3 = rep["S"]["D"] + rep["S"]["A"]
        r_b.append(rr(Sd3, rep["ans"]).mean())
        r_h.append(rr(hungarian_rerank(Sd3), rep["ans"]).mean())
        r_s.append(rr(sinkhorn_log(Sd3, 1.0), rep["ans"]).mean())
    ctrl_p2 = dict(base=float(np.mean(r_b)), hungarian=float(np.mean(r_h)), sinkhorn_T1=float(np.mean(r_s)))
    print(f"[Control p2_id1fin 6 reps, with-replacement] {ctrl_p2}", flush=True)

    # (c) 10 realistic 1-to-1 id1 validation pools (400 cands x 100 games, 400 queries 5/10/15/20)
    pl_A = player[games_A]
    o = np.argsort(pl_A, kind="stable")
    gs_A = games_A[o]; pls_A = pl_A[o]
    up, st, cn = np.unique(pls_A, return_index=True, return_counts=True)
    elig = up[cn >= 120]
    start = dict(zip(up, st)); count = dict(zip(up, cn))
    print(f"[1-to-1 id1 sim] eligible val players with >=120 games: {len(elig)}", flush=True)

    rng = np.random.default_rng(42)
    id1_res = {}
    for regime, frac_1to1 in [("1to1_exact_100pct", 1.0), ("1to1_95pct_robust", 0.95)]:
        acc = {m: [] for m in ("base", "hungarian", "iter_greedy", "sink_T0.3", "sink_T0.5", "sink_T1.0", "sink_T0.5+hung")}
        top1_acc = {m: [] for m in acc}
        distinct_base = []
        n_reps = 10
        for _ in range(n_reps):
            ps = rng.choice(elig, (min(400, len(elig)) // 4) * 4, replace=False)
            nC = len(ps)
            cand_c = np.zeros((nC, emb_A.shape[1]), np.float32)
            q_vecs, ans = [], []
            q_sizes = np.repeat([5, 10, 15, 20], nC // 4)
            rng.shuffle(q_sizes)
            rest_g = []
            for k, p in enumerate(ps):
                g = rng.permutation(gs_A[start[p]:start[p] + count[p]])
                cand_c[k] = l2norm(emb_A[[g2i[int(x)] for x in g[:100]]].mean(0))
                rest_g.append(g[100:])
            q_owners = np.arange(nC)
            if frac_1to1 < 1.0:
                n_rep = int(round((1.0 - frac_1to1) * nC))
                ridx = rng.choice(nC, n_rep, replace=False)
                q_owners[ridx] = rng.choice(nC, n_rep, replace=True)
            for qi, k in enumerate(q_owners):
                g_q = rng.choice(rest_g[k], int(q_sizes[qi]), replace=False)
                q_vecs.append(l2norm(emb_A[[g2i[int(x)] for x in g_q]].mean(0)))
                ans.append(k)
            S = zrow(np.stack(q_vecs) @ cand_c.T)
            ans = np.array(ans)
            distinct_base.append(len(set(S.argmax(1))))
            outs = {
                "base": S,
                "hungarian": hungarian_rerank(S),
                "iter_greedy": iterative_greedy_assign(S),
                "sink_T0.3": sinkhorn_log(S, 0.3),
                "sink_T0.5": sinkhorn_log(S, 0.5),
                "sink_T1.0": sinkhorn_log(S, 1.0),
                "sink_T0.5+hung": hungarian_rerank(sinkhorn_log(S, 0.5)),
            }
            for m, Sm in outs.items():
                acc[m].append(rr(Sm, ans))
                top1_acc[m].append((Sm.argmax(1) == ans).astype(np.float64))
        base_all = np.concatenate(acc["base"])
        print(f"  [{regime}] mean distinct top1={np.mean(distinct_base):.1f}/{nC}", flush=True)
        id1_res[regime] = {}
        for m in acc:
            rm = np.concatenate(acc[m])
            d = rm - base_all
            se = float(d.std() / math.sqrt(len(d)))
            t1 = float(np.concatenate(top1_acc[m]).mean())
            id1_res[regime][m] = dict(score=float(rm.mean()), d=float(d.mean()), se=se, z=float(d.mean() / (se + 1e-12)), top1=t1)
            print(f"    {m:16s}: score={rm.mean():.4f} (d={d.mean():+.4f}±{se:.4f}, z={d.mean()/(se+1e-12):+.1f}) | top1={t1:.4f}", flush=True)

    # (d) Real test pub & priv (d3_alarge) Assignment Diagnostics
    print("\n--- Real Test id1 (pub & priv, d3_alarge) Assignment Diagnostics ---", flush=True)
    test_id1 = {}
    for nm in ("pub", "priv"):
        S = np.load(os.path.join(cache_dir, "sub", f"sub_d3_alarge_{nm}_score.npy"))
        t_base = np.argsort(-S, axis=1)[:, :5]
        S_h = hungarian_rerank(S); t_h = np.argsort(-S_h, axis=1)[:, :5]
        S_sk = sinkhorn_log(S, 0.5); t_sk = np.argsort(-S_sk, axis=1)[:, :5]
        S_skh = hungarian_rerank(S_sk); t_skh = np.argsort(-S_skh, axis=1)[:, :5]
        ch_h = np.flatnonzero(t_h[:, 0] != t_base[:, 0])
        ch_sk = np.flatnonzero(t_sk[:, 0] != t_base[:, 0])
        ch_skh = np.flatnonzero(t_skh[:, 0] != t_base[:, 0])
        print(f"  {nm}: distinct_base={len(set(t_base[:,0]))}/400 | hungarian_changed={len(ch_h)} {ch_h.tolist()} | sink(0.5)_changed={len(ch_sk)} {ch_sk.tolist()} | sink+hung_changed={len(ch_skh)} {ch_skh.tolist()}", flush=True)
        details = []
        for q in ch_h:
            oc = int(t_base[q, 0]); nc = int(t_h[q, 0])
            ork = int(np.where(np.argsort(-S[q]) == nc)[0][0]) + 1
            msg = f"q={q:3d}: {oc}({S[q,oc]:.2f}) -> {nc}({S[q,nc]:.2f}, was rank #{ork}, gap={S[q,oc]-S[q,nc]:.2f})"
            print("    " + msg, flush=True)
            details.append(dict(q=int(q), old_c=oc, new_c=nc, old_rank=ork, gap=float(S[q, oc] - S[q, nc])))
        test_id1[nm] = dict(
            distinct_base=int(len(set(t_base[:, 0]))),
            hung_changed=ch_h.tolist(),
            sink05_changed=ch_sk.tolist(),
            sink05_hung_changed=ch_skh.tolist(),
            hung_eq_sinkhung=bool(np.array_equal(t_h[:, 0], t_skh[:, 0])),
            details=details,
        )
    return dict(ctrl_val=ctrl_val, ctrl_p2=ctrl_p2, sim=id1_res, test=test_id1)


# ---------------------------------------------------------------------------
# Track 4B: Final Orthogonal Stack + Full 5-Fold OOF & Frozen Multi-Seed Validation
# ---------------------------------------------------------------------------

def run_final_stack(cache_dir=DEFAULT_CACHE):
    print("\n================ TRACK 4B: FINAL ORTHOGONAL STACK & STRICT OOF ================", flush=True)
    assets = ValAssets(cache_dir)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(cache_dir, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(cache_dir, "cache32.npz")),
        "s33": load_or_build_split(assets, "seed33", 33, reps=8, nq=500, maxcand=400, max_mult=0),
        "s34": load_or_build_split(assets, "seed34_tm", 34, reps=8, nq=333, maxcand=500, max_mult=0),
        "s35": load_or_build_split(assets, "seed35_subp", 35, reps=8, nq=333, maxcand=500, max_mult=2),
    }
    metas = {k: compute_observable_meta(assets, sp) for k, sp in splits.items()}
    t2 = np.load(os.path.join(cache_dir, "track2_feats.npz"))
    graphs = {k: precompute_pool_graphs(assets, splits[k])[1] for k in splits}
    s31 = splits["s31"]

    # Exact v6 baseline: 5-fold OOF on s31, frozen from all-s31 on s32..s35
    S_v6_oof31 = np.zeros((s31.N, s31.n_cand), np.float32)
    for f in range(5):
        tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
        wf = fit_cl_torch(s31.X_v6[tr], s31.ans[tr], max_iter=30)
        Sr = s31.X_v6 @ wf; sc = float(Sr[tr].std(1).mean())
        hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc)
        S_v6_oof31[te] = apply_hub_fast(Sr, 8, hb[0], hb[1], sc)[te]
    w_v6 = fit_cl_torch(s31.X_v6, s31.ans, max_iter=30)
    Sr31 = s31.X_v6 @ w_v6; sc_v6 = float(Sr31.std(1).mean()); hb_v6 = (0.4, 0.02)
    base_rr = {"s31": rr(S_v6_oof31, s31.ans)}
    for k in ("s32", "s33", "s34", "s35"):
        base_rr[k] = rr(apply_hub_fast(splits[k].X_v6 @ w_v6, 8, hb_v6[0], hb_v6[1], sc_v6), splits[k].ans)
    print("v6 BASE (s31=OOF, s32..s35=frozen): " + " | ".join(f"{k}={base_rr[k].mean():.4f}" for k in ("s31", "s32", "s33", "s34", "s35")), flush=True)

    # Precompute multiplicity masks (singleton vs repeat) per split
    mult_masks = {}
    for k, sp in splits.items():
        mult = np.zeros(sp.N, np.int32)
        nq = sp.N // 8
        for pi in range(8):
            sl = slice(pi * nq, (pi + 1) * nq)
            vc = np.bincount(sp.ans[sl], minlength=sp.n_cand)
            mult[sl] = vc[sp.ans[sl]]
        mult_masks[k] = (mult == 1, mult >= 2)

    def build_X_v7_lite(k):
        return np.stack([splits[k].F["D"], splits[k].F["A"], zrow(splits[k].F["plda_f2"]), zrow(splits[k].F["mlp_g2g"]), t2[f"{k}_seq_bal_l2"].astype(np.float32)], -1)

    def build_X_v7_clean(k):
        return np.stack([
            splits[k].F["D"], splits[k].F["A"],
            t2[f"{k}_A_bal_l2"].astype(np.float32), t2[f"{k}_A_both"].astype(np.float32), t2[f"{k}_A_pplda_bal"].astype(np.float32),
            zrow(splits[k].F["plda_f2"]),
            t2[f"{k}_M_cent"].astype(np.float32), t2[f"{k}_M_pplda_bal"].astype(np.float32),
            t2[f"{k}_seq_bal_l2"].astype(np.float32), t2[f"{k}_seq_both"].astype(np.float32), t2[f"{k}_seq_pplda_bal"].astype(np.float32),
            splits[k].seq5,
        ], -1)

    def build_X_v7_full(k):
        return np.stack([
            splits[k].F["D"], t2[f"{k}_D_bal"].astype(np.float32),
            splits[k].F["A"], t2[f"{k}_A_bal_l2"].astype(np.float32), t2[f"{k}_A_both"].astype(np.float32), t2[f"{k}_A_pplda_bal"].astype(np.float32),
            zrow(splits[k].F["plda_f2"]),
            t2[f"{k}_M_cent"].astype(np.float32), t2[f"{k}_M_pplda_bal"].astype(np.float32),
            t2[f"{k}_seq_bal_l2"].astype(np.float32), t2[f"{k}_seq_both"].astype(np.float32), t2[f"{k}_seq_pplda_bal"].astype(np.float32),
            splits[k].seq5,
        ], -1)

    stack_results = {}

    def eval_full_oof(label, build_fn, lam=5e-2, em_cfg=None):
        Xmap = {k: build_fn(k) for k in ("s31", "s32", "s33", "s34", "s35")}
        X31 = Xmap["s31"]

        def apply_all(S_raw, k, hb, sc):
            Sh = apply_hub_fast(S_raw, 8, hb[0], hb[1], sc)
            if em_cfg is not None:
                tau, thr, gm = em_cfg
                Sh = apply_loo_soft_em_safe(Sh, graphs[k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm)
            return Sh

        # 5-fold player-disjoint OOF on s31
        S_oof = np.zeros((s31.N, s31.n_cand), np.float32)
        fold_hbs = []
        for f in range(5):
            tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
            wf = fit_cl_torch(X31[tr], s31.ans[tr], lam=lam, max_iter=30)
            Sr = X31 @ wf; sc = float(Sr[tr].std(1).mean())
            hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc)
            S_oof[te] = apply_all(Sr, "s31", hb, sc)[te]
            fold_hbs.append(hb)
        r31 = rr(S_oof, s31.ans)

        # Fit once on all s31 -> frozen eval on s32, s33, s34, s35
        wall = fit_cl_torch(X31, s31.ans, lam=lam, max_iter=30)
        Sr31 = X31 @ wall; sc31 = float(Sr31.std(1).mean())
        hb31 = sweep_hub_fast(Sr31, 8, np.arange(s31.N), s31.ans, sc31)

        row = {"w31": np.round(wall, 3).tolist(), "scale31": round(sc31, 4), "hub31": list(hb31), "fold_hubs": str(fold_hbs), "em_cfg": em_cfg}
        for k, rk_override in [("s31", r31)] + [(k, None) for k in ("s32", "s33", "s34", "s35")]:
            rk = rk_override if rk_override is not None else rr(apply_all(Xmap[k] @ wall, k, hb31, sc31), splits[k].ans)
            ps = paired_summary(rk, base_rr[k], splits[k].sizes, splits[k].ans_player)
            m1 = splits[k].sizes == 1
            sc_ans = metas[k]["same_col"][np.arange(splits[k].N), splits[k].ans]
            no_hd = ~metas[k]["q_has_hd"]
            m_sing, m_rep = mult_masks[k]
            ps["nohd"] = float(rk[no_hd].mean())
            ps["d_nohd"] = float((rk[no_hd] - base_rr[k][no_hd]).mean())
            ps["n1_lo"] = float(rk[m1 & (sc_ans <= 0.4)].mean())
            ps["n1_hi"] = float(rk[m1 & (sc_ans >= 0.6)].mean())
            ps["d_n1_lo"] = float((rk[m1 & (sc_ans <= 0.4)] - base_rr[k][m1 & (sc_ans <= 0.4)]).mean())
            ps["d_sing"] = float((rk[m_sing] - base_rr[k][m_sing]).mean())
            ps["d_rep"] = float((rk[m_rep] - base_rr[k][m_rep]).mean())
            row[k] = ps
        stack_results[label] = row
        s_str = " | ".join(f"{k}:{row[k]['all']:.4f}({row[k]['d']:+.4f},cz={row[k]['cz']:+.1f})" for k in ("s31", "s32", "s33", "s34", "s35"))
        print(f"{label:30s} | {s_str}", flush=True)
        print(f"   s32: n1={row['s32']['n1']:.4f}({row['s32']['dn1']:+.4f}) n2={row['s32']['n2']:.4f}({row['s32']['dn2']:+.4f}) n3={row['s32']['n3']:.4f}({row['s32']['dn3']:+.4f}) n5={row['s32']['n5']:.4f}({row['s32']['dn5']:+.4f}) | HD=0:{row['s32']['nohd']:.4f}({row['s32']['d_nohd']:+.4f}) | lo:{row['s32']['n1_lo']:.4f}({row['s32']['d_n1_lo']:+.4f}) | sing:{row['s32']['d_sing']:+.4f} rep:{row['s32']['d_rep']:+.4f}", flush=True)
        return wall, sc31, hb31

    eval_full_oof("v7_lite (5f seq_bal_l2)", build_X_v7_lite, lam=1e-2, em_cfg=None)
    eval_full_oof("v7_clean (12f no-Dbal)", build_X_v7_clean, lam=5e-2, em_cfg=None)
    w_full, sc_full, hb_full = eval_full_oof("v7_full (13f +Dbal)", build_X_v7_full, lam=5e-2, em_cfg=None)
    eval_full_oof("v7_clean + safe_EM(g=2.5)", build_X_v7_clean, lam=5e-2, em_cfg=(0.25, 0.65, 2.5))
    eval_full_oof("v7_full + safe_EM(g=2.5)", build_X_v7_full, lam=5e-2, em_cfg=(0.25, 0.65, 2.5))
    eval_full_oof("v7_full + safe_EM(g=4.0)", build_X_v7_full, lam=5e-2, em_cfg=(0.25, 0.65, 4.0))

    # Deterministic repeatability check on v7_full + safe_EM(g=2.5)
    X32 = build_X_v7_full("s32")
    S_run1 = apply_loo_soft_em_safe(apply_hub_fast(X32 @ w_full, 8, hb_full[0], hb_full[1], sc_full), graphs["s32"], tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5)
    S_run2 = apply_loo_soft_em_safe(apply_hub_fast(X32 @ w_full, 8, hb_full[0], hb_full[1], sc_full), graphs["s32"], tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5)
    max_det_diff = float(np.abs(S_run1 - S_run2).max())
    assert max_det_diff == 0.0, f"Non-deterministic output: {max_det_diff}"
    print(f"\nDETERMINISM CHECK PASSED: max|S_run1 - S_run2| = {max_det_diff:.1e}", flush=True)
    return stack_results


if __name__ == "__main__":
    t0 = time.time()
    r_id1 = run_id1_study()
    r_stk = run_final_stack()
    out_path = os.path.join(DEFAULT_CACHE, "exp4_id1_and_stack.json")
    json.dump(dict(id1=r_id1, stack=r_stk), open(out_path, "w"), indent=2)
    print(f"\nDONE Track 4 in {time.time() - t0:.1f}s -> {out_path}", flush=True)
