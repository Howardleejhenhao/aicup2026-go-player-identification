#!/usr/bin/env python3
"""Evaluation of new sequence-model embeddings (seq_h2.py) on the HumanSL-covered pseudo-test of protocol2.py (competition score, paired).
  dev  EMB.npz               seq-only g2g score on held-out dev players (seq_h2.py --dev N) - for hyper-parameter selection, validation players untouched
  val  EMB.npz [EMB2 ...]    id2 pseudo-test of the v4 evaluation (seed 31, 8 pools x 500 questions, 400 candidates x 10 games, query 1/2/3/5 games, player-disjoint):
                             d3 + v * H, H = z(plda + ws * seq + mlp) [z-scored parts], v / ws chosen by 5-fold CV over the ANSWER player; the D, A_large, PLDA, MLP matrices
                             come from the protocol2 dump p2_fin.pkl (identical questions; asserted) and are the same as in the v4 submission path.
                             Several EMB files = an ensemble (z of the mean of their per-embedding z-scores).
  id1  EMB.npz               id1 proxy (400 candidates x 15 games, query 5/10/15, seed 41, p2_id1fin.pkl): d3 vs d3 + v * H
Baselines for comparison: --base EMB (default runs/HSL_final/seqH_big_v2.npz = the v4 sequence model).
Usage (work root, AICUP_GO_ROOT + PLAYER_ID_SRC set): seqx_eval.py MODE EMB.npz [EMB2.npz ...] [--out OUT.json] [--betas 10]"""
import os, sys, json, pickle, argparse, math, numpy as np
sys.path.insert(0, os.environ["PLAYER_ID_SRC"])
from common import ROOT, g2g_sim

z = lambda s: ((s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)).astype(np.float32)
rr = lambda S, ans: (lambda hit: np.where(hit.any(1), np.exp(-hit.argmax(1).astype(float)), 0.0))(np.argsort(-S, 1)[:, :5] == ans[:, None])


def l2tab(n, games, emb):
    E = np.zeros((n, emb.shape[1]), np.float32); E[games] = emb.astype(np.float32); return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def build_pools(games, player, seed, reps, nq, cand, sizes, maxcand):
    """Same sampling as protocol2.py / hsl_val_check.py, from the annotated games `games` (ascending) of the evaluation players."""
    pl = player[games]; o = np.argsort(pl, kind="stable"); gs = games[o]; pls = pl[o]; up, st, cn = np.unique(pls, return_index=True, return_counts=True)
    elig = up[cn >= cand + max(sizes)]; start = dict(zip(up, st)); count = dict(zip(up, cn)); rng = np.random.default_rng(seed); out = []
    for rep in range(reps):
        ps = rng.choice(elig, min(maxcand, len(elig)), replace=False); cd, rest = [], []
        for p in ps:
            g = rng.permutation(gs[start[p]:start[p] + count[p]]); cd.append(g[:cand]); rest.append(g[cand:])
        q, ans = [], []
        for _ in range(nq):
            k = int(rng.integers(len(ps))); n = int(rng.choice(sizes)); q.append(rng.choice(rest[k], n, replace=False)); ans.append(k)
        out.append(dict(cand=cd, q=q, ans=np.array(ans), sizes=np.array([len(x) for x in q]), players=ps))
    return out, len(elig)


def cohort_norm(E, p, raw, beta, cohort_games, player, topk, ncoh=3000):
    """Per-candidate score normalisation against impostors (AS-norm style, candidate side only): the candidate's single-game g2g scores against games of players that are
    NOT in the pool give mean / std (over the topk most similar impostor games; topk <= 0: all); raw -> (raw - mean_c) / std_c.  Needs no other question of the pool."""
    pp = set(int(x) for x in p["players"]); cg = np.array([g for g in cohort_games if int(player[g]) not in pp]); cg = np.random.default_rng(1).permutation(cg)[:ncoh]
    s1 = g2g_sim(E, p["cand"], [np.array([g]) for g in cg], beta=beta)            # [ncoh, ncand]
    if topk > 0: s1 = -np.sort(-s1, 0)[:topk]
    return (raw - s1.mean(0, keepdims=True)) / (s1.std(0, keepdims=True) + 1e-6)


def pool_plda_scores(E, p, shrink=0.1, nc=10):
    """Gaussian two-level model fitted on the pool's own candidate games (10 labelled games per candidate): pooled within-player covariance Sw (shrunk to a scaled identity),
    between-player covariance Sb from the candidate means; score = -0.5 (query mean - posterior mean of the candidate)^T (Sw/nq + Sp)^-1 (...) (same arithmetic as hsl_fuse.PLDA.scores)."""
    X = [E[c] for c in p["cand"]]; mc = np.stack([x.mean(0) for x in X]); d = mc.shape[1]; dev = np.concatenate([x - x.mean(0) for x in X]); Sw = dev.T @ dev / (len(dev) - len(X))
    Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / d * np.eye(d); mu0 = mc.mean(0); Sb = np.cov(mc.T) - Sw / nc; w_, U = np.linalg.eigh((Sb + Sb.T) / 2); Sb = (U * np.clip(w_, 1e-4 * w_.max(), None)) @ U.T
    Swi = np.linalg.inv(Sw); Sbi = np.linalg.inv(Sb); Sp = np.linalg.inv(Sbi + nc * Swi); muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T
    nqs = np.array([len(g) for g in p["q"]]); mq = np.stack([E[g].mean(0) for g in p["q"]]); out = np.zeros((len(p["q"]), len(mc)), np.float32)
    for nq in np.unique(nqs):
        idx = np.flatnonzero(nqs == nq); M = Sw / nq + Sp; Li = np.linalg.inv(np.linalg.cholesky(M)); dif = (mq[idx][:, None, :] - muh[None]) @ Li.T; out[idx] = -0.5 * (dif ** 2).sum(-1)
    return out


def pool_lda_g2g(E, p, shrink, alpha, beta):
    """g2g score in a space whitened by the pool's pooled within-player covariance (power alpha of Sw^-1/2, fitted on the candidates' labelled games), embeddings re-normalised."""
    X = [E[c] for c in p["cand"]]; dev = np.concatenate([x - x.mean(0) for x in X]); d = dev.shape[1]; Sw = dev.T @ dev / (len(dev) - len(X)); Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / d * np.eye(d)
    w_, U = np.linalg.eigh(Sw); T = (U * w_ ** (-alpha / 2)) @ U.T; mu = np.concatenate(X).mean(0)
    ids = np.unique(np.concatenate(list(p["cand"]) + list(p["q"]))); loc = lambda g: np.searchsorted(ids, g); El = (E[ids] - mu) @ T; El /= np.linalg.norm(El, axis=1, keepdims=True) + 1e-9
    return g2g_sim(El, [loc(c) for c in p["cand"]], [loc(g) for g in p["q"]], beta=beta)


def seq_scores(embs, n, pools, beta, cohort=0, cohort_games=None, player=None, plda_w=0.0, shrink=0.1, lda_w=0.0, alpha=1.0):
    """z-scored seq score matrix per pool (several embedding files: z of the mean of the per-file z-scores).  cohort != 0: per-candidate impostor normalisation first (topk = cohort, -1 = all)."""
    Es = [l2tab(n, e["games"], e["emb"]) for e in embs]; out = []
    for p in pools:
        S = []
        for E in Es:
            raw = g2g_sim(E, p["cand"], p["q"], beta=beta)
            if cohort: raw = cohort_norm(E, p, raw, beta, cohort_games, player, cohort if cohort > 0 else 0)
            zz = z(raw)
            if plda_w: zz = z(zz + plda_w * z(pool_plda_scores(E, p, shrink, len(p["cand"][0]))))
            if lda_w: zz = z(zz + lda_w * z(pool_lda_g2g(E, p, shrink, alpha, beta)))
            S.append(zz)
        out.append(S[0] if len(S) == 1 else z(sum(S) / len(S)))
    return out


def cv_select(R, folds, keys):
    """R[key] = per-question reward array; folds: fold id of each question (by answer player).  Returns CV reward per question and chosen keys per fold."""
    n = len(folds); cv = np.zeros(n); chosen = []
    for f in np.unique(folds):
        tr = folds != f; best = max(keys, key=lambda k: R[k][tr].mean()); cv[~tr] = R[best][~tr]; chosen.append(best)
    return cv, chosen


def fuse_eval(P, seq_list, sizes, folds, vs=(2, 3, 4, 5, 6, 8, 10), wss=(0.5, 1.0, 1.5, 2.0, 3.0)):
    """P: dict(d3, plda, mlp lists per pool); seq_list: per-pool z seq matrices.  Returns reward arrays for the fixed v4 form and the CV-selected form."""
    R = {}; d3 = np.concatenate(P["d3"]); pl_ = np.concatenate([z(x) for x in P["plda"]]); ml_ = np.concatenate([z(x) for x in P["mlp"]]); sq = np.concatenate(seq_list); ans = P["ans"]
    for ws in wss:
        H = z((pl_ + ws * sq + ml_) / (2 + ws))
        for v in vs: R[(v, ws)] = rr(d3 + v * H, ans)
    cv, chosen = cv_select(R, folds, list(R))
    return dict(R=R, cv=cv, chosen=chosen, fixed=R[(4, 1.0)], d3=rr(d3, ans), seq_only=rr(sq, ans))


def summarize(r, sizes, ref=None, name=""):
    def line(x): return {"all": float(x.mean()), **{f"n{k}": float(x[sizes == k].mean()) for k in np.unique(sizes)}}
    out = {}
    for k in ("d3", "seq_only", "fixed", "cv"):
        out[k] = line(r[k])
        if ref is not None and k in ("fixed", "cv") and ref is not r: d = r[k] - ref[k]; out[k]["diff_vs_base_" + k] = float(d.mean()); out[k]["se"] = float(d.std() / math.sqrt(len(d)))
        if k in ("fixed", "cv"): d = r[k] - r["d3"]; out[k]["diff_vs_d3"] = float(d.mean()); out[k]["se_vs_d3"] = float(d.std() / math.sqrt(len(d)))
    out["cv_chosen"] = [list(map(float, c)) for c in r["chosen"]]; return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["dev", "val", "id1"]); ap.add_argument("emb", nargs="+"); ap.add_argument("--out", default=""); ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--base", default="runs/HSL_final/seqH_big_v2.npz"); ap.add_argument("--reps", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--plda_w", type=float, default=0.0, help="add this weight of the pool-fitted Gaussian (PLDA-style) score on the embeddings to the g2g score"); ap.add_argument("--lda_w", type=float, default=0.0); ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--shrink", type=float, default=0.1); ap.add_argument("--cohort", type=int, default=0, help="per-candidate impostor normalisation of the seq score (top-K impostor games; -1 = all; 0 = off)")
    a = ap.parse_args(); H_ = os.path.join(ROOT, "runs/HSL_feats"); meta = np.load(os.path.join(ROOT, "data/proc/meta.npz")); player = meta["player"]; n_all = len(meta["rank"])
    embs = [np.load(f) for f in a.emb]
    if a.mode == "dev":
        e = embs[0]; g = e["dev_games"]; pools, ne = build_pools(g, player, a.seed or 5, a.reps or 6, 500, 10, [1, 2, 3, 5], 400)
        Ss = seq_scores([dict(games=x["dev_games"], emb=x["dev_emb"]) for x in embs], n_all, pools, a.beta, a.cohort, g, player, a.plda_w, a.shrink, a.lda_w, a.alpha); ans = np.concatenate([p["ans"] for p in pools]); sizes = np.concatenate([p["sizes"] for p in pools])
        sc = rr(np.concatenate(Ss), ans); res = {"all": float(sc.mean()), **{f"n{k}": float(sc[sizes == k].mean()) for k in (1, 2, 3, 5)}, "eligible_dev_players": ne, "questions": len(ans)}
        print("DEV seq-only", " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items()))
        if a.out: json.dump(res, open(a.out, "w"), indent=1)
        return
    kind = a.mode; cfg = dict(val=dict(pkl="p2_fin.pkl", seed=31, reps=8, nq=500, cand=10, sizes=[1, 2, 3, 5], key="big_g2g"), id1=dict(pkl="p2_id1fin.pkl", seed=41, reps=6, nq=400, cand=15, sizes=[5, 10, 15], key="big_g2g"))[kind]
    dump = pickle.load(open(os.path.join(ROOT, "runs/HSL_res", cfg["pkl"]), "rb")); base = np.load(os.path.join(ROOT, a.base)); g0 = np.load(os.path.join(H_, "gf_target.npz"))["gidx"]
    vg = np.asarray(base["games"]); assert (np.sort(vg) == vg).all()
    pools, ne = build_pools(vg, player, cfg["seed"], cfg["reps"], cfg["nq"], cfg["cand"], cfg["sizes"], 400); print("eligible players", ne)
    for p, r in zip(pools, dump["reps"]): assert (r["ans"] == p["ans"]).all() and (r["sizes"] == p["sizes"]).all() and (r["players"] == p["players"]).all(), "question sampling differs from the reference dump"
    P = dict(d3=[r["S"]["D"] + r["S"]["A"] for r in dump["reps"]], plda=[r["S"]["plda_f2"] for r in dump["reps"]], mlp=[r["S"]["mlp_g2g"] for r in dump["reps"]], ans=np.concatenate([p["ans"] for p in pools]))
    sizes = np.concatenate([p["sizes"] for p in pools]); ap_ = np.concatenate([p["players"][p["ans"]] for p in pools]); up = np.unique(ap_)
    fold_of = dict(zip(np.random.default_rng(0).permutation(up), np.arange(len(up)) % 5)); folds = np.array([fold_of[x] for x in ap_])
    ours = seq_scores([dict(games=e["games"], emb=e["emb"]) for e in embs], n_all, pools, a.beta, a.cohort, vg, player, a.plda_w, a.shrink, a.lda_w, a.alpha); res = {"questions": int(len(sizes)), "mode": kind, "emb": a.emb}
    # baseline (v4 sequence model) rebuilt from its saved embeddings; checked against the dump's own big_g2g where they come from the same model
    bs_ = seq_scores([dict(games=base["games"], emb=base["emb"])], n_all, pools, 10.0)
    chk = float(np.mean([np.corrcoef(b[i], r["S"][cfg["key"]][i])[0, 1] for b, r in zip(bs_, dump["reps"]) for i in range(0, len(b), 50)])); print("baseline seq matrix vs dump big_g2g corr %.4f" % chk)
    rb = fuse_eval(P, bs_, sizes, folds); rn = fuse_eval(P, ours, sizes, folds)
    res["baseline_v4"] = summarize(rb, sizes); res["new"] = summarize(rn, sizes, rb)
    for nm, r in (("baseline_v4", rb), ("new", rn)):
        s = summarize(r, sizes, rb if nm == "new" else None)
        for k in ("d3", "seq_only", "fixed", "cv"): print(f"{nm:12s} {k:9s}", " ".join(f"{x}={y:.4f}" for x, y in s[k].items()))
        print(f"{nm:12s} CV chosen (v, ws) per fold:", [tuple(c) for c in r["chosen"]])
    # CV with only v selectable and ws = 1 (the v4 structure)
    for nm, r in (("baseline_v4", rb), ("new", rn)):
        R1 = {k: v for k, v in r["R"].items() if k[1] == 1.0}; cv1, ch = cv_select(R1, folds, list(R1)); res[nm]["cv_v_only"] = {"all": float(cv1.mean()), **{f"n{k}": float(cv1[sizes == k].mean()) for k in np.unique(sizes)}, "chosen_v": [c[0] for c in ch]}
        if nm == "new": d = cv1 - cv_select({k: v for k, v in rb["R"].items() if k[1] == 1.0}, folds, [k for k in rb["R"] if k[1] == 1.0])[0]; res[nm]["cv_v_only"].update(diff_vs_base=float(d.mean()), se=float(d.std() / math.sqrt(len(d))))
        print(nm, "CV (v only, ws=1):", res[nm]["cv_v_only"])
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
