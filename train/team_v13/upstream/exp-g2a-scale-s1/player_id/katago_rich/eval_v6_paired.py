#!/usr/bin/env python3
"""Strictly paired Track G2 evaluation harness against exact v6 (cent/cl+hub) on seed-31 (5-fold OOF)
and seed-32 (frozen parameters fitted on all seed-31, plus seed-32 5-fold OOF).

Reproduces exact v5 (0.6569 / 0.6461) and exact v6 (0.6666 / 0.6517) from cached score matrices,
and evaluates any new per-game embeddings (or score matrices) standalone AND fused on top of v6,
reporting BOTH official competition score (top-5 exp(-rank)) AND Top-1 accuracy (overall + n=1,2,3,5),
with paired delta +/- naive SE and player-clustered SE.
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

SZ = (1, 2, 3, 5)
HGRID = [
    (al, kf)
    for al in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
    for kf in (1.0, 0.1, 0.05, 0.02, 0.01, 0.005)
]


def zrow(s):
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


def l2norm(e):
    return e / (np.linalg.norm(e, axis=-1, keepdims=True) + 1e-9)


def l2tab(n_all, games, emb):
    E = np.zeros((n_all, emb.shape[1]), np.float32)
    E[games] = emb.astype(np.float32)
    return l2norm(E)


def g2g_sim(e, cand, q, beta=10.0):
    ce = np.concatenate([e[c] for c in cand])
    bounds = np.cumsum([0] + [len(c) for c in cand])
    out = np.zeros((len(q), len(cand)), np.float32)
    for i, g in enumerate(q):
        x = np.exp(beta * (e[g] @ ce.T).astype(np.float64))
        cs = np.concatenate([np.zeros((len(g), 1)), np.cumsum(x, 1)], 1)
        m = (cs[:, bounds[1:]] - cs[:, bounds[:-1]]) / np.diff(bounds)
        out[i] = (np.log(m) / beta).mean(0)
    return out


def pool_plda_scores(E, cand, q, shrink=0.5, nc=10):
    X = [E[c] for c in cand]
    mc = np.stack([x.mean(0) for x in X])
    d = mc.shape[1]
    dev = np.concatenate([x - x.mean(0) for x in X])
    Sw = dev.T @ dev / (len(dev) - len(X))
    Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / d * np.eye(d)
    mu0 = mc.mean(0)
    Sb = np.cov(mc.T) - Sw / nc
    w_, U = np.linalg.eigh((Sb + Sb.T) / 2)
    Sb = (U * np.clip(w_, 1e-4 * max(float(w_.max()), 1e-6), None)) @ U.T
    Swi = np.linalg.inv(Sw)
    Sbi = np.linalg.inv(Sb)
    Sp = np.linalg.inv(Sbi + nc * Swi)
    muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T
    nqs = np.array([len(g) for g in q])
    mq = np.stack([E[g].mean(0) for g in q])
    out = np.zeros((len(q), len(mc)), np.float32)
    for nq in np.unique(nqs):
        idx = np.flatnonzero(nqs == nq)
        M = Sw / nq + Sp
        Li = np.linalg.inv(np.linalg.cholesky(M))
        dif = (mq[idx][:, None, :] - muh[None]) @ Li.T
        out[idx] = -0.5 * (dif ** 2).sum(-1)
    return out


def build_pools(games, player, seed, reps=8, nq=500, cand=10, sizes=(1, 2, 3, 5), maxcand=400):
    pl = player[games]
    o = np.argsort(pl, kind="stable")
    gs = games[o]
    pls = pl[o]
    up, st, cn = np.unique(pls, return_index=True, return_counts=True)
    elig = up[cn >= cand + max(sizes)]
    start = dict(zip(up, st))
    count = dict(zip(up, cn))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        ps = rng.choice(elig, min(maxcand, len(elig)), replace=False)
        cd, rest = [], []
        for p in ps:
            g = rng.permutation(gs[start[p]:start[p] + count[p]])
            cd.append(g[:cand])
            rest.append(g[cand:])
        q, ans = [], []
        for _ in range(nq):
            k = int(rng.integers(len(ps)))
            n = int(rng.choice(sizes))
            q.append(rng.choice(rest[k], n, replace=False))
            ans.append(k)
        out.append(dict(cand=cd, q=q, ans=np.array(ans), sizes=np.array([len(x) for x in q]), players=ps))
    return out, len(elig)


def score_embedding_on_pools(E, pools, beta=10.0, shrink=0.5):
    """Return dict of z-scored (4000, 400) matrices: g2g, pool_plda, cent, seq5_style."""
    N = sum(len(p["ans"]) for p in pools)
    G = np.zeros((N, 400), np.float32)
    P = np.zeros((N, 400), np.float32)
    C = np.zeros((N, 400), np.float32)
    pos = 0
    for p in pools:
        nq = len(p["ans"])
        sl = slice(pos, pos + nq)
        pos += nq
        G[sl] = zrow(g2g_sim(E, p["cand"], p["q"], beta=beta))
        P[sl] = zrow(pool_plda_scores(E, p["cand"], p["q"], shrink=shrink, nc=10))
        cent = l2norm(np.stack([E[c].mean(0) for c in p["cand"]]))
        C[sl] = zrow(np.stack([(E[g] @ cent.T).mean(0) for g in p["q"]]))
    S5 = zrow(G + P)
    return dict(g2g=G, plda=P, cent=C, seq5=S5)


def metrics_per_q(S, y):
    """Return (exp_score [N], top1_hit [N]) for official top-5 exp(-rank) and Top-1 accuracy."""
    top = np.argpartition(-S, 5, 1)[:, :5]
    v = np.take_along_axis(S, top, 1)
    top = np.take_along_axis(top, np.argsort(-v, 1), 1)
    hit = top == y[:, None]
    exp_r = np.where(hit.any(1), np.exp(-hit.argmax(1).astype(float)), 0.0)
    top1_r = (top[:, 0] == y).astype(np.float64)
    return exp_r, top1_r


def se_cluster(d, apl):
    m = d.mean()
    _, inv = np.unique(apl, return_inverse=True)
    s = np.bincount(inv, weights=d - m)
    return float(math.sqrt((s ** 2).sum()) / len(d))


def summarize_paired(r, base, sizes, apl):
    d = r - base
    se = float(d.std() / math.sqrt(len(d)))
    cse = se_cluster(d, apl)
    out = dict(
        all=float(r.mean()),
        delta=float(d.mean()),
        se=se,
        cse=cse,
        z_se=float(d.mean() / (se + 1e-12)),
        z_cse=float(d.mean() / (cse + 1e-12)),
    )
    for n in SZ:
        m = sizes == n
        out[f"n{n}"] = float(r[m].mean())
        out[f"d_n{n}"] = float(d[m].mean())
    return out


def summarize_standalone(r, sizes):
    out = dict(all=float(r.mean()))
    for n in SZ:
        out[f"n{n}"] = float(r[sizes == n].mean())
    return out


def fit_cl(X, y, lam=1e-2, iters=80):
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y.astype(np.int64))
    w = torch.zeros(X.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def clo():
        opt.zero_grad()
        l = torch.nn.functional.cross_entropy(Xt @ w, yt) + lam * (w ** 2).sum()
        l.backward()
        return l

    opt.step(clo)
    return w.detach().numpy()


def apply_hub(S, pool, al, kf, scale):
    out = np.empty_like(S)
    S = S / scale
    for p in np.unique(pool):
        m = pool == p
        s = S[m]
        k = max(1, int(round(kf * len(s))))
        col = np.sort(s, 0)[-k:].mean(0)
        out[m] = s - al * col[None]
    return out


def fit_v6_stack(X, y, pool, idx, lam=1e-2):
    w = fit_cl(X[idx], y[idx], lam=lam)
    S = X @ w
    sc = float(S[idx].std(1).mean())
    best = max(HGRID, key=lambda g: metrics_per_q(apply_hub(S, pool, g[0], g[1], sc)[idx], y[idx])[0].mean())
    return dict(w=w, scale=sc, hub=best)


def apply_v6_stack(X, pool, idx, P):
    S = X @ P["w"]
    return apply_hub(S, pool, P["hub"][0], P["hub"][1], P["scale"])[idx]


def ensure_v6s(eval_dir, seed):
    outp = os.path.join(eval_dir, f"v6s{seed}.npz")
    meta = np.load(os.path.join(eval_dir, "meta.npz"))
    player = meta["player"]
    n_all = len(meta["rank"])
    vg = np.asarray(np.load(os.path.join(eval_dir, "seqH_big_v2.npz"))["games"])
    pools, _ = build_pools(vg, player, seed)
    C = np.load(os.path.join(eval_dir, f"cache{seed}.npz"))
    assert (np.concatenate([p["ans"] for p in pools]) == C["ans"]).all()
    assert (np.concatenate([p["sizes"] for p in pools]) == C["sizes"]).all()
    if os.path.exists(outp):
        return outp, pools
    t0 = time.time()
    models = ["f_s0", "f_s1", "f_s2", "f_s3mn"]
    N = len(C["ans"])
    G = np.zeros((4, N, 400), np.float32)
    P = G.copy()
    Cn = G.copy()
    for mi, m in enumerate(models):
        e = np.load(os.path.join(eval_dir, "v5", f"{m}.npz"))
        E = l2tab(n_all, e["games"], e["emb"])
        sc = score_embedding_on_pools(E, pools, beta=10.0, shrink=0.5)
        G[mi], P[mi], Cn[mi] = sc["g2g"], sc["plda"], sc["cent"]
        print(f"  v6s{seed} {m} done {time.time() - t0:.1f}s", flush=True)
    np.savez_compressed(outp, G=G, P=P, C=Cn, seed=seed, models=np.array(models))
    return outp, pools


class V6EvalData:
    def __init__(self, eval_dir, seed):
        v6p, self.pools = ensure_v6s(eval_dir, seed)
        C = np.load(os.path.join(eval_dir, f"cache{seed}.npz"))
        V = np.load(v6p)
        self.seed = seed
        self.ans = C["ans"]
        self.sizes = C["sizes"]
        self.fold = C["fold"]
        self.pool = C["pool"]
        self.apl = C["ans_player"]
        self.N = len(self.ans)
        G, P, Cn = V["G"], V["P"], V["C"]
        self.seq5 = zrow(np.mean([zrow(G[i] + P[i]) for i in range(4)], 0))
        self.cent = zrow(Cn.mean(0))
        # Exact fuse_v6.py 'cent' feature matrix: [D, A, z(plda_f2), z(mlp_g2g), cent]
        self.X_v6 = np.stack(
            [C["F_D"], C["F_A"], zrow(C["F_plda_f2"]), zrow(C["F_mlp_g2g"]), self.cent], -1
        ).astype(np.float32)
        self.S_v5 = (
            C["F_D"]
            + C["F_A"]
            + 6.0 * zrow((zrow(C["F_plda_f2"]) + 1.5 * self.seq5 + zrow(C["F_mlp_g2g"])) / 3.5)
        )


def eval_arm(A, B, extra_A=None, extra_B=None, lam=1e-2):
    """Evaluate v6 (+ optional list of extra (4000,400) features) on:
      (a) seed-31 5-fold OOF
      (b) seed-32 frozen (fit on all seed-31)
      (c) seed-32 5-fold OOF
    """
    XA = A.X_v6 if not extra_A else np.concatenate([A.X_v6] + [zrow(e)[..., None] for e in extra_A], -1).astype(np.float32)
    XB = B.X_v6 if not extra_B else np.concatenate([B.X_v6] + [zrow(e)[..., None] for e in extra_B], -1).astype(np.float32)

    S31_oof = np.zeros((A.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(A.fold != k)
        te = np.flatnonzero(A.fold == k)
        P = fit_v6_stack(XA, A.ans, A.pool, tr, lam=lam)
        S31_oof[te] = apply_v6_stack(XA, A.pool, te, P)

    P_all31 = fit_v6_stack(XA, A.ans, A.pool, np.arange(A.N), lam=lam)
    S32_froz = apply_v6_stack(XB, B.pool, np.arange(B.N), P_all31)

    S32_oof = np.zeros((B.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(B.fold != k)
        te = np.flatnonzero(B.fold == k)
        P = fit_v6_stack(XB, B.ans, B.pool, tr, lam=lam)
        S32_oof[te] = apply_v6_stack(XB, B.pool, te, P)

    return dict(
        s31_oof=metrics_per_q(S31_oof, A.ans),
        s32_froz=metrics_per_q(S32_froz, B.ans),
        s32_oof=metrics_per_q(S32_oof, B.ans),
        w_all31=np.round(P_all31["w"], 4).tolist(),
        hub_all31=P_all31["hub"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--extra", nargs="*", default=[], help="name=path_to_scores.npz (keys S31, S32)")
    args = ap.parse_args()

    A = V6EvalData(args.eval_dir, 31)
    B = V6EvalData(args.eval_dir, 32)

    v5_31_exp, v5_31_t1 = metrics_per_q(A.S_v5, A.ans)
    v5_32_exp, v5_32_t1 = metrics_per_q(B.S_v5, B.ans)
    print(f"v5 fixed: seed31 exp={v5_31_exp.mean():.4f} (exp 0.6569) top1={v5_31_t1.mean():.4f} | seed32 exp={v5_32_exp.mean():.4f} (exp 0.6461) top1={v5_32_t1.mean():.4f}")

    base = eval_arm(A, B)
    print(
        f"v6 (cent/cl+hub): "
        f"s31-OOF exp={base['s31_oof'][0].mean():.4f} (exp 0.6666) top1={base['s31_oof'][1].mean():.4f} | "
        f"s32-froz exp={base['s32_froz'][0].mean():.4f} (exp 0.6517) top1={base['s32_froz'][1].mean():.4f} | "
        f"s32-OOF exp={base['s32_oof'][0].mean():.4f} top1={base['s32_oof'][1].mean():.4f} | "
        f"w={base['w_all31']} hub={base['hub_all31']}"
    )

    out = dict(
        v5=dict(
            s31_exp=summarize_standalone(v5_31_exp, A.sizes),
            s31_top1=summarize_standalone(v5_31_t1, A.sizes),
            s32_exp=summarize_standalone(v5_32_exp, B.sizes),
            s32_top1=summarize_standalone(v5_32_t1, B.sizes),
        ),
        v6=dict(
            s31_oof_exp=summarize_standalone(base["s31_oof"][0], A.sizes),
            s31_oof_top1=summarize_standalone(base["s31_oof"][1], A.sizes),
            s32_froz_exp=summarize_standalone(base["s32_froz"][0], B.sizes),
            s32_froz_top1=summarize_standalone(base["s32_froz"][1], B.sizes),
            s32_oof_exp=summarize_standalone(base["s32_oof"][0], B.sizes),
            s32_oof_top1=summarize_standalone(base["s32_oof"][1], B.sizes),
            w_all31=base["w_all31"],
            hub_all31=base["hub_all31"],
        ),
        arms={},
    )

    loaded = {}
    for spec in args.extra:
        name, path = spec.split("=", 1)
        z = np.load(path)
        loaded[name] = (z["S31"].astype(np.float32), z["S32"].astype(np.float32))

    for name, (s31, s32) in loaded.items():
        st31_exp, st31_t1 = metrics_per_q(s31, A.ans)
        st32_exp, st32_t1 = metrics_per_q(s32, B.ans)
        r = eval_arm(A, B, [s31], [s32])
        rec = dict(
            standalone=dict(
                s31_exp=summarize_standalone(st31_exp, A.sizes),
                s31_top1=summarize_standalone(st31_t1, A.sizes),
                s32_exp=summarize_standalone(st32_exp, B.sizes),
                s32_top1=summarize_standalone(st32_t1, B.sizes),
            ),
            v6_plus=dict(
                s31_oof_exp=summarize_paired(r["s31_oof"][0], base["s31_oof"][0], A.sizes, A.apl),
                s31_oof_top1=summarize_paired(r["s31_oof"][1], base["s31_oof"][1], A.sizes, A.apl),
                s32_froz_exp=summarize_paired(r["s32_froz"][0], base["s32_froz"][0], B.sizes, B.apl),
                s32_froz_top1=summarize_paired(r["s32_froz"][1], base["s32_froz"][1], B.sizes, B.apl),
                s32_oof_exp=summarize_paired(r["s32_oof"][0], base["s32_oof"][0], B.sizes, B.apl),
                s32_oof_top1=summarize_paired(r["s32_oof"][1], base["s32_oof"][1], B.sizes, B.apl),
                w_all31=r["w_all31"],
                hub_all31=r["hub_all31"],
            ),
        )
        out["arms"][name] = rec
        a31 = rec["v6_plus"]["s31_oof_exp"]
        b32 = rec["v6_plus"]["s32_froz_exp"]
        print(
            f"[ARM {name}] standalone s31 exp={st31_exp.mean():.4f} top1={st31_t1.mean():.4f} | "
            f"v6+ s31-OOF {a31['all']:.4f} ({a31['delta']:+.4f}±{a31['se']:.4f}, z={a31['z_se']:+.2f}) | "
            f"s32-froz {b32['all']:.4f} ({b32['delta']:+.4f}±{b32['se']:.4f}, z={b32['z_se']:+.2f}) | w={r['w_all31']}"
        )

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
