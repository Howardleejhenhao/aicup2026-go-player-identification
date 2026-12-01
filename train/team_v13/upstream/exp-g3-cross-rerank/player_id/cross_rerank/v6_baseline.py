#!/usr/bin/env python3
"""Step 1: Reproduce exact v6 baseline on seed-31 and seed-32, measure Top-20 recall,
per-n breakdown, color-mismatch breakdown, and verify zero player overlap with train players.

Read-only on AICUP_GO_ROOT. Writes a compact JSON summary (and optional compact Top-20 cache).
"""
import os
import sys
import json
import math
import time
import argparse
import numpy as np
import torch

torch.set_num_threads(4)

ROOT = os.path.abspath(os.environ.get("AICUP_GO_ROOT", os.path.expanduser("~/aicup_go")))
PLAYER_ID_SRC = os.environ.get("PLAYER_ID_SRC", os.path.join(ROOT, "src"))
SEQX_DIR = os.environ.get("SEQX_DIR", os.path.join(ROOT, "runs/HSL_v5/code"))
sys.path.insert(0, PLAYER_ID_SRC)
sys.path.insert(0, SEQX_DIR)

from common import g2g_sim, sgf_color, load_val
import seqx_eval as X

SZ = (1, 2, 3, 5)
MODELS = ["f_s0", "f_s1", "f_s2", "f_s3mn"]
HGRID = [
    (al, kf)
    for al in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
    for kf in (1.0, 0.1, 0.05, 0.02, 0.01, 0.005)
]


def zrow(s):
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


def nrm(E):
    return E / (np.linalg.norm(E, axis=-1, keepdims=True) + 1e-9)


def rr(S, y):
    top = np.argpartition(-S, 5, 1)[:, :5]
    v = np.take_along_axis(S, top, 1)
    top = np.take_along_axis(top, np.argsort(-v, 1), 1)
    hit = top == y[:, None]
    return np.where(hit.any(1), np.exp(-hit.argmax(1).astype(float)), 0.0)


def recall_at_k(S, y, ks=(1, 5, 10, 20, 50)):
    # Exact rank of true answer (0-indexed)
    true_s = S[np.arange(len(y)), y][:, None]
    ranks = (S > true_s).sum(1)  # 0-indexed rank (ties broken optimistically; float scores have ~0 ties)
    out = {f"R@{k}": float((ranks < k).mean()) for k in ks}
    wrong = ranks >= 1
    out["median_err_rank"] = float(np.median(ranks[wrong] + 1)) if wrong.any() else 0.0
    return out, ranks


def fit_cl(X_feat, y, lam=1e-2, iters=80):
    Xt = torch.from_numpy(X_feat)
    yt = torch.from_numpy(y.astype(np.int64))
    w = torch.zeros(X_feat.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def clo():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ w, yt) + lam * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(clo)
    return w.detach().numpy()


def apply_hub(S, pool, al, kf, scale):
    out = np.empty_like(S)
    S_s = S / scale
    for p in np.unique(pool):
        m = pool == p
        s = S_s[m]
        k = max(1, int(round(kf * len(s))))
        col = np.sort(s, 0)[-k:].mean(0)
        out[m] = s - al * col[None]
    return out


def se_cluster(d, apl):
    m = d.mean()
    _, inv = np.unique(apl, return_inverse=True)
    s = np.bincount(inv, weights=d - m)
    return float(math.sqrt((s ** 2).sum()) / len(d))


def compute_v6_components(cache_path, seed):
    t0 = time.time()
    C = np.load(cache_path)
    assert int(C["seed"]) == seed
    meta = np.load(os.path.join(ROOT, "data/proc/meta.npz"))
    player = meta["player"]
    n_all = len(meta["rank"])
    scol = sgf_color(meta["color"], meta["hd"])
    vg = np.asarray(np.load(os.path.join(ROOT, "runs/HSL_final/seqH_big_v2.npz"))["games"])
    pools, n_elig = X.build_pools(vg, player, seed, 8, 500, 10, [1, 2, 3, 5], 400)
    assert (np.concatenate([p["ans"] for p in pools]) == C["ans"]).all()
    assert (np.concatenate([p["sizes"] for p in pools]) == C["sizes"]).all()

    N = len(C["ans"])
    G = np.zeros((4, N, 400), np.float32)
    P = np.zeros((4, N, 400), np.float32)
    Cn = np.zeros((4, N, 400), np.float32)
    for mi, m in enumerate(MODELS):
        e = np.load(os.path.join(ROOT, f"runs/HSL_v5/final/{m}.npz"))
        E = X.l2tab(n_all, e["games"], e["emb"])
        for pi, p in enumerate(pools):
            sl = slice(pi * 500, (pi + 1) * 500)
            pp = dict(cand=p["cand"], q=p["q"])
            G[mi, sl] = zrow(g2g_sim(E, p["cand"], p["q"], beta=10.0))
            P[mi, sl] = zrow(X.pool_plda_scores(E, pp, 0.5, 10))
            cent = nrm(np.stack([E[c].mean(0) for c in p["cand"]]))
            Cn[mi, sl] = zrow(np.stack([(E[g] @ cent.T).mean(0) for g in p["q"]]))

    seq5 = zrow(np.mean([zrow(G[i] + P[i]) for i in range(4)], 0))
    cent = zrow(Cn.mean(0))
    F = {k[2:]: C[k] for k in C.files if k.startswith("F_")}
    X_cent = np.stack([F["D"], F["A"], zrow(F["plda_f2"]), zrow(F["mlp_g2g"]), cent], -1).astype(np.float32)
    S_v5 = F["D"] + F["A"] + 6.0 * zrow((zrow(F["plda_f2"]) + 1.5 * seq5 + zrow(F["mlp_g2g"])) / 3.5)

    # Same-color count for true candidate (for n=1 color-mismatch diagnostic)
    n_same_true = np.zeros(N, np.int32)
    q_col0 = np.zeros(N, np.int32)
    idx = 0
    for p in pools:
        for qi, gq in enumerate(p["q"]):
            a = p["ans"][qi]
            gc = p["cand"][a]
            q_col0[idx] = int(scol[gq[0]])
            n_same_true[idx] = int((scol[gc] == scol[gq[0]]).sum())
            idx += 1

    print(f"[seed-{seed}] built G/P/C in {time.time()-t0:.1f}s | n_elig={n_elig}", flush=True)
    return dict(
        seed=seed,
        pools=pools,
        ans=C["ans"],
        sizes=C["sizes"],
        fold=C["fold"],
        pool=C["pool"],
        apl=C["ans_player"],
        F=F,
        G=G,
        P=P,
        C=Cn,
        seq5=seq5,
        cent=cent,
        X_cent=X_cent,
        S_v5=S_v5,
        n_same_true=n_same_true,
        q_col0=q_col0,
    )


def fit_v6(D, idx):
    y = D["ans"][idx]
    w = fit_cl(D["X_cent"][idx], y)
    S = D["X_cent"] @ w
    scale = float(S[idx].std(1).mean())
    best = max(HGRID, key=lambda g: rr(apply_hub(S, D["pool"], g[0], g[1], scale)[idx], y).mean())
    return dict(w=w, scale=scale, hub=best)


def apply_v6(D, idx, P):
    S_pre = D["X_cent"] @ P["w"]
    S_hub = apply_hub(S_pre, D["pool"], P["hub"][0], P["hub"][1], P["scale"])
    return S_hub[idx], (S_pre / P["scale"])[idx]


def summarize(tag, S, D):
    r = rr(S, D["ans"])
    rec, ranks = recall_at_k(S, D["ans"])
    out = dict(
        all=float(r.mean()),
        **{f"n{n}": float(r[D["sizes"] == n].mean()) for n in SZ},
        **rec,
    )
    for n in SZ:
        m = D["sizes"] == n
        out[f"R20_n{n}"] = float((ranks[m] < 20).mean())
        out[f"R1_n{n}"] = float((ranks[m] < 1).mean())
    # Color mismatch breakdown at n=1
    m1 = D["sizes"] == 1
    hi = m1 & (D["n_same_true"] >= 6)
    lo = m1 & (D["n_same_true"] <= 4)
    out["n1_same_ge6"] = float(r[hi].mean())
    out["n1_same_le4"] = float(r[lo].mean())
    out["n1_color_cliff"] = out["n1_same_le4"] - out["n1_same_ge6"]
    print(
        f"{tag:24s} | all={out['all']:.4f} (n1={out['n1']:.4f} n2={out['n2']:.4f} n3={out['n3']:.4f} n5={out['n5']:.4f})"
        f" | R@1={out['R@1']*100:.1f}% R@5={out['R@5']*100:.1f}% R@20={out['R@20']*100:.1f}%"
        f" (n1:{out['R20_n1']*100:.1f}% n2:{out['R20_n2']*100:.1f}% n3:{out['R20_n3']*100:.1f}% n5:{out['R20_n5']*100:.1f}%)"
        f" | n1_cliff={out['n1_same_ge6']:.4f}->{out['n1_same_le4']:.4f} ({out['n1_color_cliff']:+.4f})",
        flush=True,
    )
    return out, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--cache_dir", default="", help="if set, save compact v6 G/P/C + S_v6 npz here")
    args = ap.parse_args()

    # Anti-leakage check on val vs train players
    meta = np.load(os.path.join(ROOT, "data/proc/meta.npz"))
    V = load_val()
    val_p = set(int(x) for x in V["val_players"])
    gf = np.load(os.path.join(ROOT, "runs/HSL_feats/gf2_target.npz"))
    g = gf["gidx"][gf["gidx"] < len(meta["rank"])]
    all_p = set(int(x) for x in np.unique(meta["player"][g]))
    tr_p = all_p - val_p
    assert tr_p.isdisjoint(val_p), "train/val player overlap!"

    D31 = compute_v6_components(os.path.join(ROOT, "runs/HSL_fuse/cache31.npz"), 31)
    D32 = compute_v6_components(os.path.join(ROOT, "runs/HSL_fuse/cache32.npz"), 32)
    assert set(int(x) for x in np.unique(D31["apl"])).issubset(val_p)
    assert set(int(x) for x in np.unique(D32["apl"])).issubset(val_p)

    # v5 baseline
    s31_v5, r31_v5 = summarize("v5_fixed_s31", D31["S_v5"], D31)
    s32_v5, r32_v5 = summarize("v5_fixed_s32", D32["S_v5"], D32)

    # v6 (a) seed-31 5-fold OOF
    N31 = len(D31["ans"])
    S31_v6_oof = np.zeros((N31, 400), np.float32)
    S31_v6_pre_oof = np.zeros((N31, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(D31["fold"] != k)
        te = np.flatnonzero(D31["fold"] == k)
        P_k = fit_v6(D31, tr)
        S31_v6_oof[te], S31_v6_pre_oof[te] = apply_v6(D31, te, P_k)
    s31_v6_oof, r31_v6_oof = summarize("v6_s31_oof", S31_v6_oof, D31)

    # v6 (b) fit on all seed-31 -> frozen on seed-32
    P_all31 = fit_v6(D31, np.arange(N31))
    S32_v6_frz, S32_v6_pre_frz = apply_v6(D32, np.arange(len(D32["ans"])), P_all31)
    s32_v6_frz, r32_v6_frz = summarize("v6_s32_frozen", S32_v6_frz, D32)

    # Also apply exact params31 to seed-31 (in-sample linear weights, for reference only)
    S31_v6_p31, S31_v6_pre_p31 = apply_v6(D31, np.arange(N31), P_all31)
    s31_v6_p31, _ = summarize("v6_s31_params31_ref", S31_v6_p31, D31)

    res = dict(
        n_train_players=len(tr_p),
        n_val_players=len(val_p),
        params31=dict(w=np.round(P_all31["w"], 4).tolist(), scale=P_all31["scale"], hub=list(P_all31["hub"])),
        v5_s31=s31_v5,
        v5_s32=s32_v5,
        v6_s31_oof=s31_v6_oof,
        v6_s32_frozen=s32_v6_frz,
        v6_s31_params31_ref=s31_v6_p31,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved", args.out_json)

    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)
        for tag, D, Sv6, Spre in [
            ("s31", D31, S31_v6_oof, S31_v6_pre_oof),
            ("s32", D32, S32_v6_frz, S32_v6_pre_frz),
        ]:
            # Save Top-20 indices + all needed score slices (tiny: ~3 MB per seed!)
            K = 20
            top20 = np.argpartition(-Sv6, K, axis=1)[:, :K]
            tv = np.take_along_axis(Sv6, top20, 1)
            top20 = np.take_along_axis(top20, np.argsort(-tv, 1), 1).astype(np.int32)
            gather = lambda M: np.take_along_axis(M, top20, -1).astype(np.float32)
            out_npz = os.path.join(args.cache_dir, f"val_top20_{tag}.npz")
            np.savez_compressed(
                out_npz,
                top20=top20,
                ans=D["ans"],
                sizes=D["sizes"],
                fold=D["fold"],
                pool=D["pool"],
                apl=D["apl"],
                Sv6_20=gather(Sv6),
                Spre_20=gather(Spre),
                Sv5_20=gather(D["S_v5"]),
                F_D_20=gather(D["F"]["D"]),
                F_A_20=gather(D["F"]["A"]),
                F_plda_20=gather(zrow(D["F"]["plda_f2"])),
                F_mlp_20=gather(zrow(D["F"]["mlp_g2g"])),
                F_mlp_mean_20=gather(zrow(D["F"]["mlp_mean"])),
                seq5_20=gather(D["seq5"]),
                cent_20=gather(D["cent"]),
                G_20=np.stack([gather(D["G"][m]) for m in range(4)], 0),
                P_20=np.stack([gather(D["P"][m]) for m in range(4)], 0),
                C_20=np.stack([gather(D["C"][m]) for m in range(4)], 0),
                r_v6=rr(Sv6, D["ans"]).astype(np.float32),
            )
            print(f"Saved compact Top-20 cache: {out_npz} ({os.path.getsize(out_npz)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
