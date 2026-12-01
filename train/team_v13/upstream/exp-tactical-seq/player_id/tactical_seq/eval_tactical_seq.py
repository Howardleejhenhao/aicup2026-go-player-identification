#!/usr/bin/env python3
"""Strictly Paired Evaluation & Reusable Export for TacticalSeqNet vs v6, v8_stylo, and v9_stylo_g3.

Strict anti-leakage protocol:
  - ALL weights and hyperparameters are selected EXCLUSIVELY by s31 5-fold player-disjoint OOF.
  - s32 is evaluated STRICTLY FROZEN (fitted once on all s31).
  - Reproduces exact v6 (0.6517), v8_stylo (0.7256), and v9_stylo_g3 (0.7533 / 0.7398) before evaluating TacticalSeqNet.
  - Evaluates:
      (a) Standalone TacticalSeqNet (per-model + ensemble, all scorers) + orthogonality correlations
      (b) v6 + TacticalSeqNet
      (c) v8_stylo + TacticalSeqNet (post-EM, pre-EM with TacSeq graph)
      (d) v9_stylo_g3 + TacticalSeqNet (post-EM, pre-EM + TacSeq graph)
      (e) Joint Pre-Hubness CL Fusion: [X_v8 (18d), TacSeq] -> s31 5-fold fit_cl_torch -> sweep_hub_fast -> G3 Top-20 -> LOO-Soft-EM
  - Exports reusable float32 val (s31, s32) + test (pub2, priv2) score matrices & embeddings if GO (or --force_export)!
"""
import os
import sys
import json
import math
import time
import pickle
import argparse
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
    os.path.join(WORKTREE, "player_id", "fusion_v9"),
    THIS_DIR,
):
    if p not in sys.path:
        sys.path.insert(0, p)

from player_id.rerank.harness import (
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
from scale_full import score_dense_pool_extended, build_test_pools
from step1_parity_and_modeA import STYLO_6_STD, z20

WIN_ALPHA = 0.16
WIN_BETA = 1.05
WIN_EM_CFG = (0.25, 0.65, 2.5)


def top1_acc(S, ans):
    return float((S.argmax(axis=1) == ans).mean())


def row_pearson(A, B):
    a = A - A.mean(axis=1, keepdims=True)
    b = B - B.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)) + 1e-12
    return float((num / den).mean())


def metrics_vs_ref(rk, ref, split, meta, mult_mask, S=None):
    ps = paired_summary(rk, ref, split.sizes, split.ans_player)
    m1 = split.sizes == 1
    sc_ans = meta["same_col"][np.arange(split.N), split.ans]
    no_hd = ~meta["q_has_hd"]
    m_sing, m_rep = mult_mask
    return dict(
        all=float(rk.mean()),
        top1=top1_acc(S, split.ans) if S is not None else None,
        d=float(ps["d"]),
        se=float(ps["cse"]),
        cz=float(ps["cz"]),
        nohd=float(rk[no_hd].mean()),
        d_nohd=float((rk[no_hd] - ref[no_hd]).mean()),
        n1=float(ps["n1"]),
        dn1=float(ps["dn1"]),
        n2=float(ps["n2"]),
        dn2=float(ps["dn2"]),
        n3=float(ps["n3"]),
        dn3=float(ps["dn3"]),
        n5=float(ps["n5"]),
        dn5=float(ps["dn5"]),
        n1_lo=float(rk[m1 & (sc_ans <= 0.4)].mean()),
        dn1_lo=float((rk[m1 & (sc_ans <= 0.4)] - ref[m1 & (sc_ans <= 0.4)]).mean()),
        n1_hi=float(rk[m1 & (sc_ans >= 0.6)].mean()),
        dn1_hi=float((rk[m1 & (sc_ans >= 0.6)] - ref[m1 & (sc_ans >= 0.6)]).mean()),
        d_sing=float((rk[m_sing] - ref[m_sing]).mean()),
        d_rep=float((rk[m_rep] - ref[m_rep]).mean()),
    )


def build_v9_pre_em(S_v8hub, top20_B, L_B, Sv6_B, alpha=WIN_ALPHA, beta=WIN_BETA):
    S_out = S_v8hub.copy()
    rows = np.arange(S_out.shape[0])[:, None]
    delta = z20(L_B) - float(beta) * z20(Sv6_B)
    S_out[rows, top20_B] = S_out[rows, top20_B] + float(alpha) * delta
    return S_out.astype(np.float32)


def score_model_splits(E_val, E_test, val_scol, test_scol, splits, test_pools_map, g2r_val, g2r_test):
    """Score one embedding matrix across s31, s32, pub2, priv2."""
    out = {}
    for sk in ("s31", "s32"):
        out[sk] = score_dense_pool_extended(
            E_val, val_scol, splits[sk].pools, g2r_val,
            plda_model=None, shrink=0.5, lam=0.5, compute_g2g=True, compute_plda=True,
        )
    for tk, pools in test_pools_map.items():
        out[tk] = score_dense_pool_extended(
            E_test, test_scol, pools, g2r_test,
            plda_model=None, shrink=0.5, lam=0.5, compute_g2g=True, compute_plda=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embs", nargs="+", required=True, help="List of emb_*.npz files")
    ap.add_argument("--cache_dir", default=os.path.join(REPO_ROOT, "work/.cache/exp-tactical-seq"))
    ap.add_argument("--out_dir", default=os.path.join(REPO_ROOT, ".bot/artifacts/exp-tactical-seq"))
    ap.add_argument("--force_export", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    v9_out = os.path.join(REPO_ROOT, ".bot/artifacts/exp-v9-fusion")
    v9_cache = os.path.join(REPO_ROOT, "work/.cache/exp-v9-fusion")
    test_pkl_path = os.path.join(stylo_work, "test_assets/test.pkl")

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

    val_meta = np.load(os.path.join(args.cache_dir, "val_meta.npz"))
    val_games = val_meta["val_games"]
    val_scol = val_meta["scol"]
    assert np.array_equal(assets.vg, val_games), "val_games mismatch with ValAssets!"
    g2r_val = np.full(assets.n_all, -1, np.int32)
    g2r_val[val_games] = np.arange(len(val_games), dtype=np.int32)

    T = pickle.load(open(test_pkl_path, "rb"))
    test_pools_map = build_test_pools(T)
    test_meta = np.load(os.path.join(args.cache_dir, "test_meta.npz"))
    id2_games = test_meta["id2_games"]
    test_scol = test_meta["scol"]
    g2r_test = np.full(len(T["hd"]), -1, np.int32)
    g2r_test[id2_games] = np.arange(len(id2_games), dtype=np.int32)

    # Load exact v6, v8_stylo, and v9_stylo_g3 baselines + pre-hubness X_v8 (18d)!
    t2 = np.load(os.path.join(rerank_cache, "track2_feats.npz"))
    S_raw = load_all_stylo_scores(stylo_work)
    for sn in ("s31", "s32"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))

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

    X_v8 = {"s31": get_v8_X("s31"), "s32": get_v8_X("s32")}

    s1 = np.load(os.path.join(v9_cache, "val_stage1_cache.npz"))
    g3B = np.load(os.path.join(v9_out, "g3_modeB_val_logits.npz"))
    embs_v8 = np.load(os.path.join(stylo_work, "stylo_embs_full.npz"))
    E_v8_list = [embs_v8["E_full_val"].astype(np.float32), embs_v8["E_inv_val"].astype(np.float32)]

    graphs_v8 = {
        k: precompute_pool_graphs_with_stylo(assets, splits[k], E_v8_list, stylo_weight=1.0)
        for k in ("s31", "s32")
    }

    S_v6 = {"s31": s1["s31_S_v6"], "s32": s1["s32_S_v6"]}
    S_v8hub = {"s31": s1["s31_S_v8hub"], "s32": s1["s32_S_v8hub"]}
    S_v8em = {"s31": s1["s31_S_v8em"], "s32": s1["s32_S_v8em"]}

    S_v9_pre = {
        k: build_v9_pre_em(S_v8hub[k], g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"])
        for k in ("s31", "s32")
    }
    tau, thr, gm = WIN_EM_CFG
    S_v9em = {
        k: apply_loo_soft_em_safe(S_v9_pre[k], graphs_v8[k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm)
        for k in ("s31", "s32")
    }

    r_v6 = {k: rr(S_v6[k], splits[k].ans) for k in ("s31", "s32")}
    r_v8 = {k: rr(S_v8em[k], splits[k].ans) for k in ("s31", "s32")}
    r_v9 = {k: rr(S_v9em[k], splits[k].ans) for k in ("s31", "s32")}
    say("[PARITY CHECK]")
    say(f"  v6         : s31={r_v6['s31'].mean():.4f} (top1={top1_acc(S_v6['s31'], splits['s31'].ans):.4f}) | s32={r_v6['s32'].mean():.4f} (top1={top1_acc(S_v6['s32'], splits['s32'].ans):.4f})")
    say(f"  v8_stylo   : s31={r_v8['s31'].mean():.4f} (top1={top1_acc(S_v8em['s31'], splits['s31'].ans):.4f}) | s32={r_v8['s32'].mean():.4f} (top1={top1_acc(S_v8em['s32'], splits['s32'].ans):.4f})")
    say(f"  v9_stylo_g3: s31={r_v9['s31'].mean():.4f} (top1={top1_acc(S_v9em['s31'], splits['s31'].ans):.4f}) | s32={r_v9['s32'].mean():.4f} (top1={top1_acc(S_v9em['s32'], splits['s32'].ans):.4f})")

    # Load all TacticalSeqNet embeddings
    models = {}
    E_val_list, E_test_list = [], []
    for ep_path in args.embs:
        z = np.load(ep_path)
        name = os.path.basename(ep_path).replace("emb_", "").replace(".npz", "")
        Ev = l2norm(z["E_val"].astype(np.float32))
        Et = l2norm(z["E_test"].astype(np.float32))
        assert np.isfinite(Ev).all() and np.isfinite(Et).all(), f"NaN/Inf in {name}!"
        models[name] = (Ev, Et)
        E_val_list.append(Ev)
        E_test_list.append(Et)
        say(f"Loaded {name}: E_val={Ev.shape}, E_test={Et.shape}")

    mnames_ind = list(models.keys())
    if len(E_val_list) > 1:
        Ev_ens = l2norm(np.concatenate(E_val_list, axis=1))
        Et_ens = l2norm(np.concatenate(E_test_list, axis=1))
        models["ENS_concat"] = (Ev_ens, Et_ens)

    # Score every model + ensemble on s31, s32, pub2, priv2 (with timing!)
    say("\n=== (a) STANDALONE TACTICAL-SEQ-NET SCORES ===")
    all_scores = {}
    standalone_summary = {}
    t_score_start = time.time()
    for name, (Ev, Et) in models.items():
        sc = score_model_splits(Ev, Et, val_scol, test_scol, splits, test_pools_map, g2r_val, g2r_test)
        all_scores[name] = sc
        standalone_summary[name] = {}
        for skey in ("cent", "bal_l2", "both", "g2g", "pool_plda", "pool_plda_bal"):
            r31 = rr(sc["s31"][skey], splits["s31"].ans)
            r32 = rr(sc["s32"][skey], splits["s32"].ans)
            t1_31 = top1_acc(sc["s31"][skey], splits["s31"].ans)
            t1_32 = top1_acc(sc["s32"][skey], splits["s32"].ans)
            m32 = metrics_vs_ref(r32, r_v9["s32"], splits["s32"], metas["s32"], mult_masks["s32"], S=sc["s32"][skey])
            standalone_summary[name][skey] = dict(
                s31_rr=float(r31.mean()), s31_top1=t1_31,
                s32_rr=float(r32.mean()), s32_top1=t1_32,
                s32_hd0=m32["nohd"], s32_n1=m32["n1"], s32_n2=m32["n2"],
                s32_n3=m32["n3"], s32_n5=m32["n5"], s32_n1_lo=m32["n1_lo"], s32_n1_hi=m32["n1_hi"],
            )
            say(f"  {name:22s} {skey:13s} | s31={r31.mean():.4f} (t1={t1_31:.4f}) | s32={r32.mean():.4f} (t1={t1_32:.4f}, HD0={m32['nohd']:.4f}, n1={m32['n1']:.4f}, lo={m32['n1_lo']:.4f}, hi={m32['n1_hi']:.4f})")
    score_dt = time.time() - t_score_start
    say(f"  (Scored {len(models)} models x 4 splits [s31, s32, pub2, priv2] in {score_dt:.1f}s)")

    comp_keys = ["bal_l2", "both", "g2g", "pool_plda_bal"]
    main_m = "ENS_concat" if "ENS_concat" in all_scores else mnames_ind[0]

    # Per-model equal composites
    S_model_eq = {}
    for mn in models.keys():
        S_model_eq[mn] = {
            sn: zrow(np.mean([all_scores[mn][sn][sk] for sk in comp_keys], axis=0)).astype(np.float32)
            for sn in ("s31", "s32", "pub2", "priv2")
        }

    def build_equal_comp(split_name):
        mats = []
        for mn in mnames_ind:
            for sk in comp_keys:
                mats.append(all_scores[mn][split_name][sk])
        if "ENS_concat" in all_scores:
            for sk in comp_keys:
                mats.append(all_scores["ENS_concat"][split_name][sk])
        return zrow(np.mean(mats, axis=0)).astype(np.float32)

    S_ts_eq = {sn: build_equal_comp(sn) for sn in ("s31", "s32", "pub2", "priv2")}
    for sn in ("s31", "s32"):
        r_eq = rr(S_ts_eq[sn], splits[sn].ans)
        t1_eq = top1_acc(S_ts_eq[sn], splits[sn].ans)
        m_eq = metrics_vs_ref(r_eq, r_v9[sn], splits[sn], metas[sn], mult_masks[sn], S=S_ts_eq[sn])
        say(f"  {'COMP_tacseq_eq':22s} {'mean_z':13s} | {sn}={r_eq.mean():.4f} (t1={t1_eq:.4f}, HD0={m_eq['nohd']:.4f}, n1={m_eq['n1']:.4f}, lo={m_eq['n1_lo']:.4f}, hi={m_eq['n1_hi']:.4f})")
        standalone_summary.setdefault("COMP_tacseq_eq", {})[sn] = dict(
            rr=float(r_eq.mean()), top1=t1_eq, hd0=m_eq["nohd"],
            n1=m_eq["n1"], n2=m_eq["n2"], n3=m_eq["n3"], n5=m_eq["n5"], n1_lo=m_eq["n1_lo"], n1_hi=m_eq["n1_hi"],
        )

    # CL-weighted TacticalSeqNet composite strictly via s31 5-fold OOF
    feat_list_names = [(mn, sk) for mn in models.keys() for sk in ("cent", "bal_l2", "both", "g2g", "pool_plda", "pool_plda_bal")]
    X_ts = {
        sn: np.stack([all_scores[mn][sn][sk] for mn, sk in feat_list_names], axis=-1).astype(np.float32)
        for sn in ("s31", "s32", "pub2", "priv2")
    }
    S_ts_cl_s31_oof = np.zeros_like(S_ts_eq["s31"])
    for f in range(5):
        tr = np.flatnonzero(splits["s31"].fold != f)
        te = np.flatnonzero(splits["s31"].fold == f)
        wf = fit_cl_torch(X_ts["s31"][tr], splits["s31"].ans[tr], lam=0.05, max_iter=35)
        S_ts_cl_s31_oof[te] = zrow(X_ts["s31"][te] @ wf)
    w_ts_full = fit_cl_torch(X_ts["s31"], splits["s31"].ans, lam=0.05, max_iter=35)
    S_ts_cl = {
        "s31": S_ts_cl_s31_oof.astype(np.float32),
        "s32": zrow(X_ts["s32"] @ w_ts_full).astype(np.float32),
        "pub2": zrow(X_ts["pub2"] @ w_ts_full).astype(np.float32),
        "priv2": zrow(X_ts["priv2"] @ w_ts_full).astype(np.float32),
    }
    for sn in ("s31", "s32"):
        r_cl = rr(S_ts_cl[sn], splits[sn].ans)
        t1_cl = top1_acc(S_ts_cl[sn], splits[sn].ans)
        m_cl = metrics_vs_ref(r_cl, r_v9[sn], splits[sn], metas[sn], mult_masks[sn], S=S_ts_cl[sn])
        say(f"  {'COMP_tacseq_CL':22s} {'s31_oof_w':13s} | {sn}={r_cl.mean():.4f} (t1={t1_cl:.4f}, HD0={m_cl['nohd']:.4f}, n1={m_cl['n1']:.4f}, lo={m_cl['n1_lo']:.4f}, hi={m_cl['n1_hi']:.4f})")
        standalone_summary.setdefault("COMP_tacseq_CL", {})[sn] = dict(
            rr=float(r_cl.mean()), top1=t1_cl, hd0=m_cl["nohd"],
            n1=m_cl["n1"], n2=m_cl["n2"], n3=m_cl["n3"], n5=m_cl["n5"], n1_lo=m_cl["n1_lo"], n1_hi=m_cl["n1_hi"],
        )

    # Orthogonality correlation diagnostic on s32
    ref_mats_s32 = dict(
        D=splits["s32"].F["D"],
        A_large=splits["s32"].F["A"],
        SeqNet2=splits["s32"].seq5,
        Stylo_shape_resid=S_raw["s32"]["COMP_shape_resid"],
        Stylo_mid_inv=S_raw["s32"]["COMP_mid_inv"],
        Stylo_tactical=S_raw["s32"]["COMP_tactical"],
        Stylo_ccmlp=S_raw["s32"]["COMP_ccmlp"],
        v8_hub=S_v8hub["s32"],
    )
    corrs_s32 = {}
    say("\n=== ORTHOGONALITY (row-wise Pearson on s32 vs COMP_tacseq_eq) ===")
    for rk, rm in ref_mats_s32.items():
        c = row_pearson(S_ts_eq["s32"], rm)
        corrs_s32[rk] = c
        say(f"  corr(COMP_tacseq_eq, {rk:18s}) = {c:.4f}")
    if len(mnames_ind) > 1:
        for i in range(len(mnames_ind)):
            for j in range(i + 1, len(mnames_ind)):
                mi, mj = mnames_ind[i], mnames_ind[j]
                cij = row_pearson(S_model_eq[mi]["s32"], S_model_eq[mj]["s32"])
                corrs_s32[f"{mi}__vs__{mj}"] = cij
                say(f"  corr({mi}, {mj}) = {cij:.4f}")

    # Helper for strict s31 5-fold OOF grid selection + frozen s32 evaluation
    def eval_strict_grid(label, build_fn, grid, ref_dict, ref_name):
        cands = []
        for p in grid:
            S31_c = build_fn("s31", **p)
            cands.append((p, rr(S31_c, splits["s31"].ans)))
        r31_oof = np.zeros(splits["s31"].N, np.float32)
        fold_picks = []
        for f in range(5):
            tr = np.flatnonzero(splits["s31"].fold != f)
            te = np.flatnonzero(splits["s31"].fold == f)
            bi = max(range(len(cands)), key=lambda i: float(cands[i][1][tr].mean()))
            r31_oof[te] = cands[bi][1][te]
            fold_picks.append(cands[bi][0])
        ba = max(range(len(cands)), key=lambda i: float(cands[i][1].mean()))
        bp = cands[ba][0]
        S32_f = build_fn("s32", **bp)
        r32_f = rr(S32_f, splits["s32"].ans)
        m31 = metrics_vs_ref(r31_oof, ref_dict["s31"], splits["s31"], metas["s31"], mult_masks["s31"])
        m32 = metrics_vs_ref(r32_f, ref_dict["s32"], splits["s32"], metas["s32"], mult_masks["s32"], S=S32_f)
        say(
            f"  {label:48s} | p={bp}\n"
            f"    s31-OOF={m31['all']:.4f} (Δ_{ref_name}={m31['d']:+.4f}±{m31['se']:.4f}, cz={m31['cz']:+.2f}) | "
            f"s32-FRZ={m32['all']:.4f} (Δ_{ref_name}={m32['d']:+.4f}±{m32['se']:.4f}, cz={m32['cz']:+.2f}, top1={m32['top1']:.4f})\n"
            f"    s32 slices: HD0={m32['nohd']:.4f}({m32['d_nohd']:+.4f}) n1={m32['n1']:.4f}({m32['dn1']:+.4f}) "
            f"n2={m32['n2']:.4f}({m32['dn2']:+.4f}) n3={m32['n3']:.4f}({m32['dn3']:+.4f}) n5={m32['n5']:.4f}({m32['dn5']:+.4f}) "
            f"| lo={m32['n1_lo']:.4f}({m32['dn1_lo']:+.4f}) hi={m32['n1_hi']:.4f}({m32['dn1_hi']:+.4f}) | sing={m32['d_sing']:+.4f} rep={m32['d_rep']:+.4f}"
        )
        return dict(best_p=bp, fold_picks=fold_picks, s31=m31, s32=m32)

    results = {}

    # === (b) v6 + TacticalSeqNet ===
    say("\n=== (b) STRICT PAIRED: v6 + TacticalSeqNet ===")
    alphas_v6 = [dict(alpha=a) for a in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65)]
    results["v6_plus_ts_eq"] = eval_strict_grid(
        "v6 + TacSeq(eq)", lambda k, alpha: S_v6[k] + alpha * S_ts_eq[k], alphas_v6, r_v6, "v6"
    )
    results["v6_plus_ts_cl"] = eval_strict_grid(
        "v6 + TacSeq(CL)", lambda k, alpha: S_v6[k] + alpha * S_ts_cl[k], alphas_v6, r_v6, "v6"
    )

    # Precompute EM graphs enriched with TacticalSeqNet embeddings
    graphs_v8_ts = {}
    for w_ts in (0.5, 1.0):
        E_comb = E_v8_list + [w_ts * l2norm(e) for e in E_val_list]
        graphs_v8_ts[w_ts] = {
            k: precompute_pool_graphs_with_stylo(assets, splits[k], E_comb, stylo_weight=1.0)
            for k in ("s31", "s32")
        }
    all_graphs = {"v8": graphs_v8, "ts05": graphs_v8_ts[0.5], "ts10": graphs_v8_ts[1.0]}

    # === (c) v8_stylo + TacticalSeqNet (post-hubness baseline) ===
    say("\n=== (c) STRICT PAIRED: v8_stylo + TacticalSeqNet (post-hubness) ===")
    alphas_v8 = [dict(alpha=a) for a in (0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24)]
    results["v8em_plus_ts_eq"] = eval_strict_grid(
        "v8_em + TacSeq(eq) [post-EM]", lambda k, alpha: S_v8em[k] + alpha * S_ts_eq[k], alphas_v8, r_v8, "v8"
    )
    results["v8hub_plus_ts_cl_em"] = eval_strict_grid(
        "(v8_hub + TacSeq(CL)) -> EM(v8+TS graph)",
        lambda k, alpha, w_g: apply_loo_soft_em_safe(
            S_v8hub[k] + alpha * S_ts_cl[k], graphs_v8_ts[w_g][k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm
        ),
        [dict(alpha=a, w_g=w) for a in (0.04, 0.08, 0.12, 0.18) for w in (0.5, 1.0)],
        r_v8, "v8",
    )

    # === (d) v9_stylo_g3 + TacticalSeqNet (post-hubness baseline) ===
    say("\n=== (d) STRICT PAIRED: v9_stylo_g3 + TacticalSeqNet (post-hubness) ===")
    alphas_v9 = [dict(alpha=a) for a in (0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18)]
    results["v9pre_plus_ts_eq_em_v8g"] = eval_strict_grid(
        "(v9_pre + TacSeq(eq)) -> EM(v8 graph)",
        lambda k, alpha: apply_loo_soft_em_safe(
            S_v9_pre[k] + alpha * S_ts_eq[k], graphs_v8[k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm
        ),
        alphas_v9, r_v9, "v9",
    )
    results["v9pre_plus_ts_eq_em_tsg"] = eval_strict_grid(
        "(v9_pre + TacSeq(eq)) -> EM(v8+TS graph)",
        lambda k, alpha, w_g: apply_loo_soft_em_safe(
            S_v9_pre[k] + alpha * S_ts_eq[k], graphs_v8_ts[w_g][k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm
        ),
        [dict(alpha=a, w_g=w) for a in (0.04, 0.08, 0.12, 0.18) for w in (0.5, 1.0)],
        r_v9, "v9",
    )

    # === (e) STRICT PAIRED: JOINT PRE-HUBNESS CL FUSION ([X_v8, TacSeq] -> CL -> sweep_hub_fast -> G3 -> EM) ===
    say("\n=== (e) STRICT PAIRED: JOINT PRE-HUBNESS CL FUSION ([X_v8, TacSeq] -> CL -> Hub -> G3 -> EM) ===")
    joint_sets = [
        ("ts_eq_1d", ["COMP_tacseq_eq"], lambda k: [S_ts_eq[k]]),
        ("ts_pplda_bal_1d", [f"{main_m}__pool_plda_bal"], lambda k: [all_scores[main_m][k]["pool_plda_bal"]]),
        (
            "ts_main_4d",
            [f"{main_m}__{sk}" for sk in comp_keys],
            lambda k: [all_scores[main_m][k][sk] for sk in comp_keys],
        ),
    ]
    if len(mnames_ind) > 1:
        joint_sets.append((
            "ts_per_model_eq",
            [f"{mn}__eq" for mn in mnames_ind],
            lambda k: [S_model_eq[mn][k] for mn in mnames_ind],
        ))
        joint_sets.append((
            "ts_per_model_pplda",
            [f"{mn}__pool_plda_bal" for mn in mnames_ind] + ["ENS_concat__pool_plda_bal"],
            lambda k: [all_scores[mn][k]["pool_plda_bal"] for mn in mnames_ind] + [all_scores["ENS_concat"][k]["pool_plda_bal"]],
        ))


    joint_meta = {}
    s31, s32 = splits["s31"], splits["s32"]
    for set_name, fnames, getter in joint_sets:
        X31_j = np.concatenate([X_v8["s31"], np.stack(getter("s31"), axis=-1).astype(np.float32)], axis=-1)
        X32_j = np.concatenate([X_v8["s32"], np.stack(getter("s32"), axis=-1).astype(np.float32)], axis=-1)

        # Precompute strict 5-fold OOF hubness-calibrated matrices per lam
        hub_31_by_lam = {}
        hub_32_by_lam = {}
        w_by_lam = {}
        hb_by_lam = {}
        for lam in (0.01, 0.03):
            S31_h = np.zeros((s31.N, s31.n_cand), np.float32)
            for f in range(5):
                tr = np.flatnonzero(s31.fold != f)
                te = np.flatnonzero(s31.fold == f)
                wf = fit_cl_torch(X31_j[tr], s31.ans[tr], lam=lam, max_iter=25)
                Sr = X31_j @ wf
                sc_f = float(Sr[tr].std(1).mean())
                hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc_f)
                S31_h[te] = apply_hub_fast(Sr, 8, hb[0], hb[1], sc_f)[te]
            w_full = fit_cl_torch(X31_j, s31.ans, lam=lam, max_iter=30)
            Sr_full = X31_j @ w_full
            sc_full = float(Sr_full.std(1).mean())
            hb_full = sweep_hub_fast(Sr_full, 8, np.arange(s31.N), s31.ans, sc_full)
            S32_h = apply_hub_fast(X32_j @ w_full, 8, hb_full[0], hb_full[1], sc_full)
            hub_31_by_lam[lam] = S31_h
            hub_32_by_lam[lam] = S32_h
            w_by_lam[lam] = w_full
            hb_by_lam[lam] = hb_full

        grid_joint = [dict(lam=lam, gkey=gk) for lam in (0.01, 0.03) for gk in ("v8", "ts05", "ts10")]

        def _build_v8_joint(k, lam, gkey):
            Sh = hub_31_by_lam[lam] if k == "s31" else hub_32_by_lam[lam]
            return apply_loo_soft_em_safe(Sh, all_graphs[gkey][k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm)

        def _build_v9_joint(k, lam, gkey):
            Sh = hub_31_by_lam[lam] if k == "s31" else hub_32_by_lam[lam]
            Spre = build_v9_pre_em(Sh, g3B[f"{k}_v8hub_top20"], g3B[f"{k}_v8hub_logits"], g3B[f"{k}_v8hub_Sv6_20"])
            return apply_loo_soft_em_safe(Spre, all_graphs[gkey][k], tau=tau, conf_thr=thr, weight=1.0, gamma=gm)

        res_v8 = eval_strict_grid(f"v8_joint[{set_name}]", _build_v8_joint, grid_joint, r_v8, "v8")
        res_v9 = eval_strict_grid(f"v9_joint[{set_name}]", _build_v9_joint, grid_joint, r_v9, "v9")
        lam9 = res_v9["best_p"]["lam"]
        w9_vec = w_by_lam[lam9]
        say(f"    -> w_ts({set_name}, lam={lam9})={np.round(w9_vec[18:], 4).tolist()} (vs w_ccmlp={w9_vec[17]:.4f}, hb={hb_by_lam[lam9]})")
        results[f"v8_joint_{set_name}"] = res_v8
        results[f"v9_joint_{set_name}"] = res_v9
        joint_meta[set_name] = dict(
            ts_feat_names=fnames,
            best_v9_lam=lam9,
            best_v9_gkey=res_v9["best_p"]["gkey"],
            w_full=w9_vec.tolist(),
            w_ts=w9_vec[18:].tolist(),
            w_ccmlp=float(w9_vec[17]),
            hb_full=[float(hb_by_lam[lam9][0]), float(hb_by_lam[lam9][1])],
        )

    # Strict s31 OOF winners across ALL candidates (post-hubness + joint pre-hubness)
    v9_keys = [k for k in results.keys() if k.startswith("v9")]
    best_v9_k = max(v9_keys, key=lambda k: results[k]["s31"]["all"])
    w9 = results[best_v9_k]
    v8_keys = [k for k in results.keys() if k.startswith("v8")]
    best_v8_k = max(v8_keys, key=lambda k: results[k]["s31"]["all"])
    w8 = results[best_v8_k]

    go_v9 = (w9["s32"]["d"] >= 0.004) and (w9["s32"]["cz"] >= 2.5)
    go_v8 = (w8["s32"]["d"] >= 0.006) and (w8["s32"]["cz"] >= 2.5)
    is_go = go_v9 or go_v8

    say("\n" + "=" * 96)
    say(f">>> STRICT s31-OOF WINNER ON TOP OF v8_stylo  : {best_v8_k} (p={w8['best_p']})")
    say(f"    s31-OOF: {w8['s31']['all']:.4f} (Δ_v8={w8['s31']['d']:+.4f}±{w8['s31']['se']:.4f}, cz={w8['s31']['cz']:+.2f})")
    say(f"    s32-FRZ: {w8['s32']['all']:.4f} (Δ_v8={w8['s32']['d']:+.4f}±{w8['s32']['se']:.4f}, cz={w8['s32']['cz']:+.2f}, top1={w8['s32']['top1']:.4f})")
    say(f">>> STRICT s31-OOF WINNER ON TOP OF v9_stylo_g3: {best_v9_k} (p={w9['best_p']})")
    say(f"    s31-OOF: {w9['s31']['all']:.4f} (Δ_v9={w9['s31']['d']:+.4f}±{w9['s31']['se']:.4f}, cz={w9['s31']['cz']:+.2f})")
    say(f"    s32-FRZ: {w9['s32']['all']:.4f} (Δ_v9={w9['s32']['d']:+.4f}±{w9['s32']['se']:.4f}, cz={w9['s32']['cz']:+.2f}, Δ_v6={w9['s32']['all']-r_v6['s32'].mean():+.4f}, top1={w9['s32']['top1']:.4f})")
    say(f"    GO GATE: go_v9={go_v9} (need >=+0.004 & >=2.5 SE), go_v8={go_v8} (need >=+0.006 & >=2.5 SE) -> OVERALL GO={is_go}")
    say("=" * 96)

    out_json = dict(
        baselines=dict(
            v6=dict(s31=float(r_v6["s31"].mean()), s32=float(r_v6["s32"].mean())),
            v8_stylo=dict(s31=float(r_v8["s31"].mean()), s32=float(r_v8["s32"].mean())),
            v9_stylo_g3=dict(s31=float(r_v9["s31"].mean()), s32=float(r_v9["s32"].mean())),
        ),
        models=list(models.keys()),
        score_all_splits_sec=round(score_dt, 2),
        cl_feat_names=[f"{m}__{s}" for m, s in feat_list_names],
        cl_weights=w_ts_full.tolist(),
        corrs_s32=corrs_s32,
        standalone=standalone_summary,
        paired=results,
        joint_meta=joint_meta,
        best_v9_key=best_v9_k,
        best_v8_key=best_v8_k,
        go_v9=bool(go_v9),
        go_v8=bool(go_v8),
        is_go=bool(is_go),
    )
    with open(os.path.join(args.out_dir, "eval_results.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    say(f"Saved evaluation JSON -> {os.path.join(args.out_dir, 'eval_results.json')}")

    if is_go or args.force_export:
        say("Exporting reusable float32 val (s31, s32) + test (pub2, priv2) score matrices & embeddings...")
        score_export = dict(
            s31_COMP_eq=S_ts_eq["s31"].astype(np.float32),
            s32_COMP_eq=S_ts_eq["s32"].astype(np.float32),
            pub2_COMP_eq=S_ts_eq["pub2"].astype(np.float32),
            priv2_COMP_eq=S_ts_eq["priv2"].astype(np.float32),
            s31_COMP_cl=S_ts_cl["s31"].astype(np.float32),
            s32_COMP_cl=S_ts_cl["s32"].astype(np.float32),
            pub2_COMP_cl=S_ts_cl["pub2"].astype(np.float32),
            priv2_COMP_cl=S_ts_cl["priv2"].astype(np.float32),
        )
        for sk in ("cent", "bal_l2", "both", "g2g", "pool_plda_bal"):
            for sn in ("s31", "s32", "pub2", "priv2"):
                score_export[f"{sn}_{sk}"] = all_scores[main_m][sn][sk].astype(np.float32)
        if len(mnames_ind) > 1:
            for mn in mnames_ind:
                for sn in ("s31", "s32", "pub2", "priv2"):
                    score_export[f"{sn}_{mn}_eq"] = S_model_eq[mn][sn].astype(np.float32)
                    score_export[f"{sn}_{mn}_pool_plda_bal"] = all_scores[mn][sn]["pool_plda_bal"].astype(np.float32)
        sc_path = os.path.join(args.out_dir, "tactical_seq_scores_f32.npz")
        np.savez(sc_path, **score_export)

        emb_export = {}
        for mn in mnames_ind:
            Ev, Et = models[mn]
            emb_export[f"E_val_{mn}"] = Ev.astype(np.float32)
            emb_export[f"E_test_{mn}"] = Et.astype(np.float32)
        emb_path = os.path.join(args.out_dir, "tactical_seq_embs_f32.npz")
        np.savez(emb_path, **emb_export)
        say(
            f"Exported scores ({os.path.getsize(sc_path)/1e6:.1f} MB) & "
            f"embs ({os.path.getsize(emb_path)/1e6:.1f} MB) to {args.out_dir}!"
        )


if __name__ == "__main__":
    main()
