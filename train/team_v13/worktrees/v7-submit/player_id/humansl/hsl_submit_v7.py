#!/usr/bin/env python3
"""v7 submission generator: `v7_clean + Safe LOO-Soft-EM (g=2.5)` (id2) + `d3_alarge + Hungarian` (id1).

Exact deployment of the frozen winning stack from `.bot/artifacts/exp-rerank/REPORT.md`
(`player_id/rerank/exp4_id1_and_stack.py`, branch `exp/transductive-rerank` @ `554cab5`):
  - id2 (`pub2`, `priv2`, 400q x 600c):
      12 color-balanced / set-to-set features:
        [D, A, A_bal_l2(0.5), A_both(1.5,0.5), A_pplda_bal(0.5,0.5),
         plda_f2, M_cent, M_pplda_bal(0.5,0.5),
         seq_bal_l2(0.5), seq_both(1.5,0.5), seq_pplda_bal(0.5,0.5), seq5]
      fused with exact frozen seed-31 conditional-logit weights `V7_CLEAN_W31`,
      divided by frozen `V7_CLEAN_SCALE31 = 3.580490827560425`,
      top-k column hubness (`alpha=0.4, kfrac=0.02`),
      then Safe Leave-One-Out Soft-EM (`tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5`)
      in concatenated L2 embedding space (`f_s0, f_s1, f_s2, f_s3mn, A_large, MLP`).
  - id1 (`pub`, `priv`, 400q x 400c):
      `d3_alarge` + exact 1-to-1 Hungarian assignment (`linear_sum_assignment`, boost=+1e3,
      preserving original score ordering for ranks 2..5).

Never touches remote GPU or writes to `<remote training host>`. Uses full float32 on local MPS/CPU
(never CPU bf16) and caches test sequence embeddings locally for deterministic reuse.
"""
import os
import sys
import glob
import time
import pickle
import argparse
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if WORKTREE not in sys.path:
    sys.path.insert(0, WORKTREE)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import hsl_fuse
import hsl_infer
import seq_net
from player_id.rerank.harness import (
    SEQ_MODELS,
    zrow,
    l2norm,
    g2g_sim_fast,
    cent_sim_fast,
    pool_plda_fast,
)
from player_id.rerank.exp2_set2set_color import score_pool_fast

# ---------------------------------------------------------------------------
# Frozen seed-31 hyperparameters (exact unrounded values from exp4_id1_and_stack.py)
# ---------------------------------------------------------------------------
V7_CLEAN_FEAT_NAMES = (
    "D",
    "A",
    "A_bal_l2",
    "A_both",
    "A_pplda_bal",
    "plda_f2",
    "M_cent",
    "M_pplda_bal",
    "seq_bal_l2",
    "seq_both",
    "seq_pplda_bal",
    "seq5",
)

V7_CLEAN_W31 = np.array(
    [
        0.6311390399932861,
        0.21872566640377045,
        0.1373264044523239,
        0.13460390269756317,
        0.16007214784622192,
        0.2808004319667816,
        0.3945055902004242,
        0.4358634352684021,
        0.6074864864349365,
        0.5269585251808167,
        0.4055618941783905,
        0.5182673931121826,
    ],
    dtype=np.float32,
)
V7_CLEAN_SCALE31 = 3.580490827560425
V7_CLEAN_HUB = (0.4, 0.02)  # (alpha, kfrac)
V7_CLEAN_EM = (0.25, 0.65, 1.0, 2.5)  # (tau, conf_thr, weight, gamma)

# Exact v6 parameters for test-side CUDA parity cross-check
V6_W31 = np.array([0.783, 0.549, 0.597, 1.005, 1.822], dtype=np.float32)
V6_HUB = (0.4, 0.02)


# ---------------------------------------------------------------------------
# Pure, Shared Scoring Primitives (imported directly by verify_v7_parity.py)
# ---------------------------------------------------------------------------

def hungarian_rerank(S, boost=1e3):
    """Exact 1-to-1 linear sum assignment boost (preserves ranks 2..5 ordering)."""
    r, c = linear_sum_assignment(-np.asarray(S, dtype=np.float64))
    out = np.asarray(S, dtype=np.float64).copy()
    out[r, c] += float(boost)
    return out.astype(np.float32)


def apply_hub_single_pool(S, alpha=0.4, kfrac=0.02, scale=V7_CLEAN_SCALE31):
    """Per-pool scaled top-k column hubness (exact match to exp1_calib_qmf.apply_hub_fast)."""
    Sn = (np.asarray(S, dtype=np.float32) / np.float32(scale)).astype(np.float32)
    nq = Sn.shape[0]
    k = max(1, int(round(kfrac * nq)))
    col = np.partition(Sn, nq - k, axis=0)[-k:, :].mean(axis=0, keepdims=True)
    return (Sn - np.float32(alpha) * col).astype(np.float32)


def apply_loo_soft_em_single_pool(
    S,
    E_seq_list,
    E_A,
    E_mlp,
    cidx,
    q_list,
    tau=0.25,
    conf_thr=0.65,
    weight=1.0,
    gamma=2.5,
):
    """Safe unnormalized Leave-One-Out Soft-EM for one pool.

    Exact match to `exp3_transductive.precompute_pool_graphs` + `exp4_id1_and_stack.apply_loo_soft_em_safe`.
    """
    nc = float(cidx.shape[1])
    assert int(nc) == 10, f"Expected 10 games per candidate, got {cidx.shape[1]}"

    # Concatenate L2-normalized per-game embeddings across all 6 models (4 seq + A_large + MLP)
    # Only slice the games actually referenced in this pool to keep memory tiny & fast.
    used_games = np.unique(np.concatenate([cidx.ravel(), np.concatenate(q_list)]))
    g2loc = np.searchsorted(used_games, cidx)
    q_loc = [np.searchsorted(used_games, g) for g in q_list]

    cat_parts = [l2norm(E[used_games]) for E in E_seq_list] + [
        l2norm(E_A[used_games]),
        l2norm(E_mlp[used_games]),
    ]
    E_cat = l2norm(np.concatenate(cat_parts, axis=1))

    C_cent = l2norm(E_cat[g2loc].mean(1)).astype(np.float64)
    Q_cent = l2norm(np.stack([E_cat[g].mean(0) for g in q_loc])).astype(np.float64)
    qn = np.array([len(g) for g in q_list], dtype=np.float64)

    s = np.asarray(S, dtype=np.float64)
    z = s / float(tau)
    z -= z.max(axis=1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(axis=1, keepdims=True)
    P_eff = np.where(P >= float(conf_thr), P, 0.0) * (float(weight) * qn[:, None])

    num_tot = nc * C_cent + P_eff.T @ Q_cent
    dot_tot = Q_cent @ num_tot.T
    dot_loo = dot_tot - P_eff
    n2_tot = (num_tot ** 2).sum(axis=1)[None, :]
    n2_loo = np.maximum(n2_tot - 2.0 * P_eff * dot_tot + P_eff ** 2, 1e-9)
    d_em = dot_loo / np.sqrt(n2_loo) - (Q_cent @ C_cent.T)
    return (s + float(gamma) * d_em).astype(np.float32)


def build_v7_clean_features_pool(
    D_z,
    A_z,
    plda_z,
    E_seq_list,
    E_A,
    E_mlp,
    scol,
    cidx,
    q_list,
    quantize_track2_fp16=False,
):
    """Compute the 12 `v7_clean` features for a single id2 pool.

    Parameters
    ----------
    D_z : [nQ, nC] float32 (already row z-scored)
    A_z : [nQ, nC] float32 (already row z-scored)
    plda_z : [nQ, nC] float32 (raw or z-scored PLDA; row z-scored here)
    E_seq_list : list of 4 L2-normalized embedding tables [n_games, d] in order (f_s0, f_s1, f_s2, f_s3mn)
    E_A : [n_games, 256] L2-normalized A_large embeddings
    E_mlp : [n_games, d_m] L2-normalized MLP embeddings
    scol : [n_games] int8 color array (0=B, 1=W)
    cidx : [nC, 10] int64 candidate game indices
    q_list : list of nQ 1D int64 query game-index arrays
    quantize_track2_fp16 : bool, only for exact fp16 parity testing against cached track2_feats.npz
    """
    cidx = np.asarray(cidx, dtype=np.int64)
    q_list = [np.asarray(g, dtype=np.int64) for g in q_list]
    assert len(E_seq_list) == 4, f"Expected 4 sequence models, got {len(E_seq_list)}"

    # Track 2 features for A_large
    A_bal_l2 = zrow(score_pool_fast(E_A, cidx, q_list, scol, matcher="subcent_bal_l2", param=0.5))
    A_both = zrow(score_pool_fast(E_A, cidx, q_list, scol, matcher="subcent_both", param=(1.5, 0.5)))
    A_pplda_bal = zrow(score_pool_fast(E_A, cidx, q_list, scol, matcher="pool_plda_bal", param=(0.5, 0.5)))

    # Track 2 features for MLP
    M_cent = zrow(score_pool_fast(E_mlp, cidx, q_list, scol, matcher="cent", param=None))
    M_pplda_bal = zrow(score_pool_fast(E_mlp, cidx, q_list, scol, matcher="pool_plda_bal", param=(0.5, 0.5)))

    # Track 2 + seq5 features across the 4 sequence models
    acc_bal = np.zeros_like(D_z, dtype=np.float32)
    acc_both = np.zeros_like(D_z, dtype=np.float32)
    acc_pplda = np.zeros_like(D_z, dtype=np.float32)
    seq5_parts = []
    for E in E_seq_list:
        acc_bal += zrow(score_pool_fast(E, cidx, q_list, scol, matcher="subcent_bal_l2", param=0.5))
        acc_both += zrow(score_pool_fast(E, cidx, q_list, scol, matcher="subcent_both", param=(1.5, 0.5)))
        acc_pplda += zrow(score_pool_fast(E, cidx, q_list, scol, matcher="pool_plda_bal", param=(0.5, 0.5)))
        Gm = zrow(g2g_sim_fast(E, cidx, q_list, beta=10.0))
        Pm = zrow(pool_plda_fast(E, cidx, q_list, shrink=0.5))
        seq5_parts.append(zrow(Gm + Pm))
    seq_bal_l2 = zrow(acc_bal / 4.0)
    seq_both = zrow(acc_both / 4.0)
    seq_pplda_bal = zrow(acc_pplda / 4.0)
    seq5 = zrow(np.mean(seq5_parts, axis=0))

    if quantize_track2_fp16:
        q16 = lambda arr: arr.astype(np.float16).astype(np.float32)
        A_bal_l2 = q16(A_bal_l2)
        A_both = q16(A_both)
        A_pplda_bal = q16(A_pplda_bal)
        M_cent = q16(M_cent)
        M_pplda_bal = q16(M_pplda_bal)
        seq_bal_l2 = q16(seq_bal_l2)
        seq_both = q16(seq_both)
        seq_pplda_bal = q16(seq_pplda_bal)

    X = np.stack(
        [
            np.asarray(D_z, dtype=np.float32),
            np.asarray(A_z, dtype=np.float32),
            A_bal_l2,
            A_both,
            A_pplda_bal,
            zrow(plda_z),
            M_cent,
            M_pplda_bal,
            seq_bal_l2,
            seq_both,
            seq_pplda_bal,
            seq5,
        ],
        axis=-1,
    ).astype(np.float32)
    return X


def score_id2_pool_v7(
    D_z,
    A_z,
    plda_z,
    E_seq_list,
    E_A,
    E_mlp,
    scol,
    cidx,
    q_list,
    w=V7_CLEAN_W31,
    scale=V7_CLEAN_SCALE31,
    hub=V7_CLEAN_HUB,
    em=V7_CLEAN_EM,
    quantize_track2_fp16=False,
    return_intermediates=False,
):
    """Exact `v7_clean + Safe LOO-Soft-EM (g=2.5)` scorer for one id2 pool."""
    X = build_v7_clean_features_pool(
        D_z=D_z,
        A_z=A_z,
        plda_z=plda_z,
        E_seq_list=E_seq_list,
        E_A=E_A,
        E_mlp=E_mlp,
        scol=scol,
        cidx=cidx,
        q_list=q_list,
        quantize_track2_fp16=quantize_track2_fp16,
    )
    S_lin = (X @ np.asarray(w, dtype=np.float32)).astype(np.float32)
    S_hub = apply_hub_single_pool(S_lin, alpha=hub[0], kfrac=hub[1], scale=scale)
    if em is not None:
        tau, conf_thr, weight, gamma = em
        S_final = apply_loo_soft_em_single_pool(
            S_hub,
            E_seq_list=E_seq_list,
            E_A=E_A,
            E_mlp=E_mlp,
            cidx=np.asarray(cidx, dtype=np.int64),
            q_list=[np.asarray(g, dtype=np.int64) for g in q_list],
            tau=tau,
            conf_thr=conf_thr,
            weight=weight,
            gamma=gamma,
        )
    else:
        S_final = S_hub
    if return_intermediates:
        return S_final, dict(X=X, S_lin=S_lin, S_hub=S_hub)
    return S_final


def score_id2_pool_v6_ref(D_z, A_z, plda_z, E_seq_list, E_mlp, cidx, q_list):
    """Exact reproduction of `hsl_submit4.py` (v6) for test-side CUDA parity verification."""
    cidx = np.asarray(cidx, dtype=np.int64)
    q_list = [np.asarray(g, dtype=np.int64) for g in q_list]
    seq = zrow(sum(zrow(cent_sim_fast(E, cidx, q_list)) for E in E_seq_list) / len(E_seq_list))
    X = np.stack(
        [
            np.asarray(D_z, dtype=np.float32),
            np.asarray(A_z, dtype=np.float32),
            zrow(plda_z),
            zrow(g2g_sim_fast(E_mlp, cidx, q_list, beta=10.0)),
            seq,
        ],
        axis=-1,
    ).astype(np.float32)
    S = (X @ V6_W31).astype(np.float32)
    k = max(1, int(round(V6_HUB[1] * len(q_list))))
    col = np.sort(S, axis=0)[-k:].mean(0)
    return (S - V6_HUB[0] * col[None]).astype(np.float32)


# ---------------------------------------------------------------------------
# Single-Process Safe Shard Loader + Float32 Sequence Embedding (Never CPU bf16!)
# ---------------------------------------------------------------------------

def load_seq_parts_single_proc(parts_dir, L, games=None):
    """Single-process equivalent of `seq_net.load_dir` (immune to macOS spawn issues)."""
    files = sorted(glob.glob(os.path.join(parts_dir, "part_*.npz")))
    assert files, f"No part_*.npz found in {parts_dir}"
    keep = None if games is None else set(int(g) for g in games)
    rows = []
    for path in files:
        z = np.load(path)
        g = z["gidx"]
        b = np.flatnonzero(np.diff(g)) + 1
        lp = np.clip(np.log(z["actual"] + 1e-6), -14, 0)
        lr = np.clip(lp - np.log(z["maximum"] + 1e-6), -14, 2)
        X = np.concatenate([lp, lr, z["value"]], 1).astype(np.float16)
        act = z["action"].astype(np.int16)
        mn = np.minimum(z["move_number"], seq_net.MNMAX).astype(np.int16)
        for s, e in zip(np.r_[0, b], np.r_[b, len(g)]):
            gi = int(g[s])
            if keep is None or gi in keep:
                ee = min(e, s + L)
                rows.append((gi, X[s:ee], act[s:ee], mn[s:ee]))
    rows.sort(key=lambda r: r[0])
    N = len(rows)
    gid = np.array([r[0] for r in rows], dtype=np.int64)
    lens = np.array([len(r[1]) for r in rows], dtype=np.int64)
    Xa = np.zeros((N, L, 30), dtype=np.float16)
    Aa = np.full((N, L), 362, dtype=np.int16)
    Ma = np.zeros((N, L), dtype=np.int16)
    for i, (_, x, ac, m) in enumerate(rows):
        n_m = len(x)
        Xa[i, :n_m] = x
        Aa[i, :n_m] = ac
        Ma[i, :n_m] = m
    return gid, lens, Xa, Aa, Ma


def embed_seq_fp32(ckpt_path, gid, lens, Xa, Aa, Ma, dev="cpu", bs=512):
    """Embed sequence games strictly in float32 (no bf16 autocast on CPU/MPS)."""
    c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = c["args"]
    assert Xa.shape[1] == a["L"], f"Loaded L={Xa.shape[1]} != ckpt L={a['L']}"
    net = seq_net.SeqNet2(a, c["mu"], c["sd"]).to(dev)
    net.load_state_dict(c["model"])
    net.eval()
    N = len(lens)
    out = np.zeros((N, a["emb"]), dtype=np.float16)
    ar = torch.arange(a["L"])[None]
    with torch.no_grad():
        for i in range(0, N, bs):
            x = torch.from_numpy(Xa[i:i + bs]).to(dev)
            ac = torch.from_numpy(Aa[i:i + bs]).to(dev)
            mn = torch.from_numpy(Ma[i:i + bs]).to(dev)
            valid = (ar < torch.from_numpy(lens[i:i + bs])[:, None]).to(dev)
            out[i:i + bs] = net(x, ac, mn, valid).float().cpu().numpy().astype(np.float16)
    return gid, out


def load_or_compute_test_seq_embeddings(
    ckpts,
    parts_dir,
    need_games,
    n_test_games,
    cache_dir=None,
    dev=None,
    cpu_check_n=600,
):
    """Load cached test embeddings or compute once in fp32 on local MPS/CPU, with CPU fp32 cross-check."""
    if dev is None:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    assert dev in ("mps", "cpu"), f"Refusing non-local device {dev}; never touch remote CUDA GPU here"

    E_seq = []
    stats = {}
    loaded_by_L = {}
    rng = np.random.default_rng(0)
    sub_idx = None

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    for name, ckpt_path in zip(SEQ_MODELS, ckpts):
        cache_path = os.path.join(cache_dir, f"{name}_test_fp32.npz") if cache_dir else None
        if cache_path and os.path.exists(cache_path):
            z = np.load(cache_path)
            sg, se = z["games"].astype(np.int64), z["emb"]
            assert np.array_equal(sg, need_games), f"Cached {cache_path} game IDs mismatch"
            E_seq.append(hsl_fuse.l2_table(n_test_games, sg, se))
            stats[name] = dict(source="cache", path=cache_path, n=int(len(sg)))
            print(f"[seq] loaded cached {name}: {len(sg)} games from {cache_path}", flush=True)
            continue

        t0 = time.time()
        c_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        L = int(c_meta["args"]["L"])
        if L not in loaded_by_L:
            print(f"[seq] loading test_parts (L={L}) for {len(need_games)} games...", flush=True)
            loaded_by_L[L] = load_seq_parts_single_proc(parts_dir, L, games=need_games)
        gid, lens, Xa, Aa, Ma = loaded_by_L[L]
        assert np.array_equal(gid, need_games), "Loaded shard game IDs do not match need_games"

        sg, se = embed_seq_fp32(ckpt_path, gid, lens, Xa, Aa, Ma, dev=dev, bs=512)
        if cache_path:
            np.savez(cache_path, games=sg, emb=se)
        E_seq.append(hsl_fuse.l2_table(n_test_games, sg, se))
        dt = time.time() - t0
        info = dict(source=f"computed_{dev}_fp32", n=int(len(sg)), sec=round(dt, 2))

        if cpu_check_n > 0 and dev != "cpu":
            if sub_idx is None:
                sub_idx = np.sort(rng.choice(len(gid), min(cpu_check_n, len(gid)), replace=False))
            _, ce = embed_seq_fp32(
                ckpt_path,
                gid[sub_idx],
                lens[sub_idx],
                Xa[sub_idx],
                Aa[sub_idx],
                Ma[sub_idx],
                dev="cpu",
                bs=512,
            )
            A_ = se[sub_idx].astype(np.float32)
            B_ = ce.astype(np.float32)
            cos = (A_ * B_).sum(1) / (np.linalg.norm(A_, axis=1) * np.linalg.norm(B_, axis=1) + 1e-12)
            max_d = float(np.abs(A_ - B_).max())
            info.update(
                dev_vs_cpu_n=int(len(sub_idx)),
                dev_vs_cpu_max_diff=max_d,
                dev_vs_cpu_cos_min=float(cos.min()),
                dev_vs_cpu_cos_mean=float(cos.mean()),
            )
            assert cos.min() >= 0.9999, f"{name} {dev} vs CPU fp32 cosine too low: {cos.min()}"
            print(
                f"[seq] {name}: {len(sg)}g on {dev} fp32 in {dt:.1f}s | {dev} vs CPU fp32 ({len(sub_idx)}g): "
                f"max|d|={max_d:.6f} cos_min={cos.min():.6f} cos_mean={cos.mean():.6f}",
                flush=True,
            )
        else:
            print(f"[seq] {name}: {len(sg)}g on {dev} fp32 in {dt:.1f}s", flush=True)
        stats[name] = info
    return E_seq, stats


# ---------------------------------------------------------------------------
# Main Submission Generator
# ---------------------------------------------------------------------------

def generate_v7_submission(args):
    t0 = time.time()
    T = pickle.load(open(os.path.join(args.test_dir, "test.pkl"), "rb"))
    n_test = len(T["hd"])
    scol = T["scol"]
    id2_pools = [p for p in T["pools"] if p["kind"] == "id2"]
    need = np.unique(
        np.concatenate([np.concatenate([g for _, g in p["q"]] + p["cand"]) for p in id2_pools])
    )
    print(f"[v7] n_test_games={n_test}, id2 games needed={len(need)}", flush=True)
    assert all(len(c) == 10 for p in id2_pools for c in p["cand"]), "PLDA/EM assumes 10 games/cand"

    # 1. Load test_gf2 features (or compute from test_parts if absent)
    test_gf2_path = os.path.join(args.test_dir, "test_gf2.npz")
    tg = np.load(test_gf2_path)
    ids_gf, Ft = tg["gidx"].astype(np.int64), tg["F"].astype(np.float32)
    assert np.isin(need, ids_gf).all(), "Some id2 test games missing from test_gf2.npz"
    assert np.isfinite(Ft).all(), "Non-finite values in test_gf2.npz"

    # 2. Fit PLDA identically to hsl_submit4.py (strictly on non-val training players)
    meta = np.load(os.path.join(args.val_cache, "meta.npz"))
    V = pickle.load(open(os.path.join(args.val_cache, "val.pkl"), "rb"))
    n_all = len(meta["rank"])
    player = meta["player"]
    isv = np.zeros(player.max() + 1, dtype=bool)
    isv[V["val_players"]] = True
    gf = np.load(os.path.join(args.test_dir, "gf2_target.npz"))
    m_tr = gf["gidx"] < n_all
    gids, Fm = gf["gidx"][m_tr], gf["F"][m_tr]
    trm = ~isv[player[gids]]
    plda = hsl_fuse.PLDA(Fm[trm], player[gids][trm])
    ZG = np.zeros((n_test, Fm.shape[1]), dtype=np.float32)
    ZG[ids_gf] = plda.transform(Ft)
    print(f"[v7] PLDA fitted on {int(trm.sum())} non-val training games", flush=True)

    # 3. MLP embeddings (exact CPU float32 deterministic)
    E_mlp = hsl_fuse.l2_table(n_test, ids_gf, hsl_infer.mlp_embed(args.mlp, Ft))

    # 4. A_large embeddings (exact saved CUDA test_out.npz)
    ao = np.load(os.path.join(args.test_dir, "test_out.npz"))
    E_A = l2norm(ao["emb"].astype(np.float32))
    assert E_A.shape[0] == n_test, f"A_large test_out rows {E_A.shape[0]} != {n_test}"

    # 5. Sequence model embeddings (4 v5 checkpoints, fp32 on local MPS/CPU, cached)
    ckpts = [os.path.join(args.test_dir, "ckpts", f"{m}.pt") for m in SEQ_MODELS]
    E_seq, seq_stats = load_or_compute_test_seq_embeddings(
        ckpts=ckpts,
        parts_dir=os.path.join(args.test_dir, "test_parts"),
        need_games=need,
        n_test_games=n_test,
        cache_dir=os.path.join(args.test_dir, "seq_emb"),
        dev=args.dev or None,
        cpu_check_n=args.cpu_n,
    )

    # 6. Score all 4 pools (pub, pub2, priv, priv2)
    rows = []
    pool_summary = {}
    os.makedirs(args.scores_dir, exist_ok=True)
    for p in T["pools"]:
        nm = p["name"]
        kind = p["kind"]
        q = [g for _, g in p["q"]]
        d3 = np.load(os.path.join(args.sub_scores_dir, f"sub_d3_alarge_{nm}_score.npy"))
        assert d3.shape == (len(q), len(p["cand"])), f"{nm}: shape mismatch {d3.shape}"

        if kind == "id2":
            cidx = np.stack(p["cand"])
            Dd = zrow(np.load(os.path.join(args.sub_scores_dir, f"sub_d1_{nm}_score.npy")))
            Aa = d3 - Dd
            assert abs(Aa.mean(1)).max() < 1e-3 and abs(Aa.std(1) - 1.0).max() < 1e-2, (
                f"{nm}: d3 - z(D) is not z-scored A"
            )
            # Confirm A_large test_out.npz matches d3 - z(D) to float32 tolerance
            Aa_emb = zrow(g2g_sim_fast(E_A, cidx, q, beta=10.0))
            a_max_diff = float(np.abs(Aa - Aa_emb).max())
            assert a_max_diff < 1e-4, f"{nm}: A_large test_out mismatch vs d3-z(D): {a_max_diff}"

            plda_raw = plda.scores(ZG, p["cand"], q, 10)

            # Cross-check v6 CUDA score matrix reconstruction if available
            v6_ref_path = os.path.join(args.sub_scores_dir, f"sub_d3_hsl_v6_{nm}_score.npy")
            v6_check = {}
            if os.path.exists(v6_ref_path):
                S_v6_rec = score_id2_pool_v6_ref(Dd, Aa, plda_raw, E_seq, E_mlp, cidx, q)
                S_v6_cuda = np.load(v6_ref_path)
                v6_diff = np.abs(S_v6_rec - S_v6_cuda)
                v6_corr = float(np.corrcoef(S_v6_rec.ravel(), S_v6_cuda.ravel())[0, 1])
                v6_t1_agree = float((S_v6_rec.argmax(1) == S_v6_cuda.argmax(1)).mean())
                v6_check = dict(
                    max_diff=float(v6_diff.max()),
                    mean_diff=float(v6_diff.mean()),
                    corr=v6_corr,
                    top1_agree=v6_t1_agree,
                )
                assert v6_corr >= 0.99999, f"{nm}: v6 CUDA reconstruction corr too low: {v6_corr}"
                print(
                    f"[v7] v6 CUDA parity [{nm}]: corr={v6_corr:.8f} max|d|={v6_diff.max():.6f} "
                    f"mean|d|={v6_diff.mean():.6f} top1_agree={v6_t1_agree:.4f}",
                    flush=True,
                )

            # Compute exact v7_clean + Safe LOO-Soft-EM (g=2.5)
            S = score_id2_pool_v7(
                D_z=Dd,
                A_z=Aa,
                plda_z=plda_raw,
                E_seq_list=E_seq,
                E_A=E_A,
                E_mlp=E_mlp,
                scol=scol,
                cidx=cidx,
                q_list=q,
            )
            assert np.isfinite(S).all() and S.dtype == np.float32 and S.shape == (400, 600)

            score_out_path = os.path.join(args.scores_dir, f"{nm}_v7_score.npy")
            np.save(score_out_path, S)
            t = np.argsort(-S, axis=1)[:, :5]
            distinct_t1 = int(len(set(t[:, 0].tolist())))
            vc = np.bincount(t[:, 0], minlength=S.shape[1])
            mult_hist = {int(k): int(v) for k, v in zip(*np.unique(vc[vc > 0], return_counts=True))}
            pool_summary[nm] = dict(
                kind=kind,
                nQ=len(q),
                nC=len(p["cand"]),
                a_emb_max_diff=a_max_diff,
                v6_cuda_parity=v6_check,
                distinct_top1=distinct_t1,
                top1_mult_hist=mult_hist,
                score_path=score_out_path,
            )
            print(
                f"[v7] {nm} ({kind}): saved {score_out_path} | distinct_top1={distinct_t1}/400 | mult={mult_hist}",
                flush=True,
            )
        else:
            # id1: exact Hungarian assignment on d3_alarge
            S = hungarian_rerank(d3, boost=1e3)
            t_base = np.argsort(-d3, axis=1)[:, :5]
            t = np.argsort(-S, axis=1)[:, :5]
            ch = np.flatnonzero(t[:, 0] != t_base[:, 0])
            details = []
            for qi in ch:
                oc = int(t_base[qi, 0])
                nc = int(t[qi, 0])
                ork = int(np.where(np.argsort(-d3[qi]) == nc)[0][0]) + 1
                details.append(
                    dict(
                        q_idx=int(qi),
                        qid=p["q"][qi][0],
                        q_size=int(len(q[qi])),
                        old_c=oc,
                        old_cid=p["cand_ids"][oc],
                        new_c=nc,
                        new_cid=p["cand_ids"][nc],
                        old_rank=ork,
                        gap=float(d3[qi, oc] - d3[qi, nc]),
                    )
                )
            assert len(set(t[:, 0].tolist())) == len(q), f"{nm}: Hungarian top-1 not 1-to-1!"
            pool_summary[nm] = dict(
                kind=kind,
                nQ=len(q),
                nC=len(p["cand"]),
                distinct_base=int(len(set(t_base[:, 0].tolist()))),
                distinct_v7=int(len(set(t[:, 0].tolist()))),
                n_changed=int(len(ch)),
                changes=details,
            )
            print(
                f"[v7] {nm} ({kind}): Hungarian changed {len(ch)} top-1 rows "
                f"(distinct {pool_summary[nm]['distinct_base']} -> {pool_summary[nm]['distinct_v7']}/400)",
                flush=True,
            )

        for (qid, _), tt in zip(p["q"], t):
            assert all(p["cand_ids"][j].split("_p_")[0] == qid.split("_q_")[0] for j in tt), (
                f"Pool prefix mismatch on {qid}"
            )
            rows.append([qid] + [p["cand_ids"][j] for j in tt])

    # 7. Write & validate CSV
    sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
    sample_ref = pd.read_csv(os.path.join(args.test_dir, "sample_submission_player_v2.csv"))
    assert len(sub) == 1600, f"Expected 1600 rows, got {len(sub)}"
    assert list(sub.columns) == list(sample_ref.columns), "Header mismatch vs sample submission"
    assert set(sub.question_id) == set(sample_ref.question_id), "question_id set mismatch"
    assert all(len(set(r[1:])) == 5 for r in rows), "Duplicate candidate within a top-5 row"
    assert not sub.isna().any().any(), "NaN values found in submission"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sub.to_csv(args.out, index=False)
    print(f"[v7] wrote {args.out} ({len(sub)} rows) in {time.time() - t0:.1f}s", flush=True)

    # 8. Quick diff summary vs v6 reference CSV
    if args.ref_csv and os.path.exists(args.ref_csv):
        ref_df = pd.read_csv(args.ref_csv)
        assert list(ref_df.columns) == list(sub.columns), "Header mismatch vs ref_csv"
        assert (ref_df.question_id.values == sub.question_id.values).all(), "Row order mismatch vs ref_csv"
        for p in T["pools"]:
            nm = p["name"]
            qids = [qid for qid, _ in p["q"]]
            r_sub = ref_df.set_index("question_id").loc[qids].values
            v_sub = sub.set_index("question_id").loc[qids].values
            t1_ch = int((r_sub[:, 0] != v_sub[:, 0]).sum())
            t5_ch = int(sum(set(a) != set(b) for a, b in zip(r_sub, v_sub)))
            print(
                f"[v7 vs v6] {nm:5s} ({p['kind']}): top1_changed={t1_ch}/400 ({t1_ch/400:.4f}) "
                f"| top5_set_changed={t5_ch}/400 ({t5_ch/400:.4f})",
                flush=True,
            )

    return pool_summary, seq_stats


def parse_args():
    repo_root = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
    default_test_dir = os.path.join(WORKTREE, ".cache_data", "test")
    default_val_cache = os.path.join(repo_root, ".worktrees", "exp-rerank", ".cache_data")
    default_sub_scores = os.path.join(default_val_cache, "sub")
    default_mlp = os.path.join(
        repo_root, ".bot", "artifacts", "player-humansl", "models", "mlp_f2_v2.pt"
    )
    default_sub_dir = os.path.join(repo_root, ".bot", "artifacts", "player-humansl", "submission")

    ap = argparse.ArgumentParser(description="Generate v7 candidate submission CSV & score matrices.")
    ap.add_argument("--test_dir", default=default_test_dir)
    ap.add_argument("--val_cache", default=default_val_cache)
    ap.add_argument("--sub_scores_dir", default=default_sub_scores)
    ap.add_argument("--mlp", default=default_mlp)
    ap.add_argument(
        "--out",
        default=os.path.join(default_sub_dir, "submission_player_d3_hsl_v7.csv"),
    )
    ap.add_argument("--scores_dir", default=default_sub_dir)
    ap.add_argument(
        "--ref_csv",
        default=os.path.join(default_sub_dir, "submission_player_d3_hsl_v6.csv"),
    )
    ap.add_argument("--dev", default="", help="mps or cpu (default: mps if available else cpu)")
    ap.add_argument("--cpu_n", type=int, default=600, help="games to cross-check dev vs CPU fp32")
    return ap.parse_args()


if __name__ == "__main__":
    generate_v7_submission(parse_args())
