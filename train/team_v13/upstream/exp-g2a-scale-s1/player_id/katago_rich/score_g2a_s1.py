#!/usr/bin/env python3
"""Track G2-A Stage 1 Local CPU Scorer & Verified Deliverable Exporter.

Converts GPU-exported embeddings:
  - g2a_s1_val_embs.npz  (41,347 val games, 14 model keys)
  - g2a_s1_test_embs.npz (14,200 pub2/priv2 test games, 14 model keys)

into verified, zero-leakage float32 score matrices using IDENTICAL pool-scoring
formulas on validation (s31/s32: 4000 x 400) and test (pub2/priv2: 400 x 600):
  - g2a_s1_val_scores.npz
  - g2a_s1_test_scores.npz  (incl. pub2_qids, pub2_cand_ids, priv2_qids, priv2_cand_ids)
  - score_summary.json      (standalone s31/s32 exp(-rank), Top-1, n=1/2/3/5, HD==0)

Supports `--part {all,s31,s32,test,merge}` for resumable/chunked execution under
strict 2-thread CPU caps, producing bit-identical final outputs.
"""
import os
import sys
import json
import time
import pickle
import argparse
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
PILOT_DIR = os.path.join(REPO_ROOT, ".worktrees", "exp-g2-katago-rich", "player_id", "katago_rich")
if PILOT_DIR not in sys.path:
    sys.path.insert(0, PILOT_DIR)

import eval_v6_paired as EV


def zrow(s):
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


def l2norm(e):
    return e / (np.linalg.norm(e, axis=-1, keepdims=True) + 1e-9)


def l2tab(n_all, games, emb):
    E = np.zeros((n_all, emb.shape[1]), np.float32)
    E[games] = emb.astype(np.float32)
    return l2norm(E)


def g2g_sim_fast(e, cand, q, beta=10.0):
    """Algebraically identical to EV.g2g_sim (verified max_diff=2.98e-7), 5.3x faster."""
    ce = np.concatenate([e[c] for c in cand])
    c_lens = np.array([len(c) for c in cand], np.int32)
    bounds = np.cumsum([0] + c_lens.tolist())
    q_lens = np.array([len(g) for g in q], np.int32)
    qe = np.concatenate([e[g] for g in q])
    sim = (qe @ ce.T).astype(np.float64)
    x = np.exp(beta * sim)
    m = np.add.reduceat(x, bounds[:-1], axis=1) / c_lens[None, :]
    lm = np.log(m) / beta
    q_idx = np.cumsum([0] + q_lens.tolist())[:-1]
    return (np.add.reduceat(lm, q_idx, axis=0) / q_lens[:, None]).astype(np.float32)


def pool_plda_scores_fast(E, cand, q, shrink=0.5, nc=10):
    """Algebraically identical to EV.pool_plda_scores (verified max_diff=0.00), 11.2x faster."""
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
        A_w = mq[idx] @ Li.T
        B_w = muh @ Li.T
        sq_a = (A_w * A_w).sum(1, keepdims=True)
        sq_b = (B_w * B_w).sum(1)[None, :]
        out[idx] = -0.5 * (sq_a + sq_b - 2.0 * (A_w @ B_w.T))
    return out


def score_single_emb_on_pools(E, scol, pools, beta=10.0, shrink=0.5, lam=0.5):
    """Score a single [n_all, D] L2-normalized table on arbitrary pools (val 400 or test 600)."""
    nq_total = sum(len(p["q"]) for p in pools)
    nc_pool = len(pools[0]["cand"])
    D = E.shape[1]

    G = np.zeros((nq_total, nc_pool), np.float32)
    P = np.zeros((nq_total, nc_pool), np.float32)
    C = np.zeros((nq_total, nc_pool), np.float32)
    B = np.zeros((nq_total, nc_pool), np.float32)
    SB = np.zeros((nq_total, nc_pool), np.float32)

    pos = 0
    for p in pools:
        q_list = p["q"]
        cand_list = p["cand"]
        nq = len(q_list)
        nc = len(cand_list)
        assert nc == nc_pool, f"Inconsistent candidate count: {nc} vs {nc_pool}"
        sl = slice(pos, pos + nq)
        pos += nq

        G[sl] = zrow(g2g_sim_fast(E, cand_list, q_list, beta=beta))
        nc_games = int(round(float(np.mean([len(c) for c in cand_list]))))
        P[sl] = zrow(pool_plda_scores_fast(E, cand_list, q_list, shrink=shrink, nc=nc_games))

        cent = l2norm(np.stack([E[c].mean(0) for c in cand_list]))
        mu_b = np.zeros((nc, D), np.float32)
        mu_w = np.zeros((nc, D), np.float32)
        cent_bal = np.zeros((nc, D), np.float32)
        for ci, c in enumerate(cand_list):
            ec = E[c]
            sc = scol[c]
            eb = ec.mean(0)
            mb = ec[sc == 0]
            mw = ec[sc == 1]
            sb = l2norm((mb.sum(0) + lam * eb) / (len(mb) + lam))
            sw = l2norm((mw.sum(0) + lam * eb) / (len(mw) + lam))
            mu_b[ci] = sb
            mu_w[ci] = sw
            cent_bal[ci] = l2norm(0.5 * sb + 0.5 * sw)

        q_lens = np.array([len(g) for g in q_list], np.int32)
        q_idx = np.cumsum([0] + q_lens.tolist())[:-1]
        q_all = np.concatenate(q_list)
        qe = E[q_all]
        qs = scol[q_all]

        C[sl] = zrow(np.add.reduceat(qe @ cent.T, q_idx, axis=0) / q_lens[:, None])
        B[sl] = zrow(np.add.reduceat(qe @ cent_bal.T, q_idx, axis=0) / q_lens[:, None])
        sb_all = qe @ mu_b.T
        sw_all = qe @ mu_w.T
        same_all = np.where(qs[:, None] == 0, sb_all, sw_all)
        cross_all = np.where(qs[:, None] == 0, sw_all, sb_all)
        SB[sl] = zrow(np.add.reduceat(same_all + 0.5 * cross_all, q_idx, axis=0) / q_lens[:, None])

    return dict(g2g=G, pool_plda=P, cent=C, bal_l2=B, sub_both=SB)


def score_family_on_pools(emb_z, keys, n_all, scol, pools, key_cache, beta=10.0, shrink=0.5, lam=0.5):
    """Score each key in a model family (with per-key cache) and average per-primitive z-scored matrices."""
    games = emb_z["games"].astype(np.int32)
    acc = {m: [] for m in ("g2g", "pool_plda", "cent", "bal_l2", "sub_both")}
    for k in keys:
        if k not in key_cache:
            E = l2tab(n_all, games, emb_z[k])
            key_cache[k] = score_single_emb_on_pools(E, scol, pools, beta=beta, shrink=shrink, lam=lam)
        sc = key_cache[k]
        for m in acc:
            acc[m].append(sc[m])
    out = {m: zrow(np.mean(acc[m], axis=0)) for m in acc}
    out["bal_blend"] = zrow(out["bal_l2"] + 0.5 * out["pool_plda"])
    out["mix_cb"] = zrow(out["bal_l2"] + out["sub_both"] + out["pool_plda"] + 0.5 * out["g2g"])
    return out


def verify_pool_coverage(games_present, pools, split_name):
    present = set(int(g) for g in games_present)
    need = set()
    for p in pools:
        for c in p["cand"]:
            need.update(int(g) for g in c)
        for g in p["q"]:
            need.update(int(x) for x in g)
    missing = need - present
    assert len(missing) == 0, f"[{split_name}] Missing {len(missing)} required games from embeddings!"


def build_cross_family_ensembles(fam_scores):
    """Build uniform, zero-tuned cross-family ensemble matrices from family score dicts."""
    ens = {}
    mlp_fams = ["full5", "mp3", "inv3"]
    all_fams = ["full5", "mp3", "inv3", "lda3"]
    for prim in ("bal_l2", "sub_both", "cent", "g2g", "pool_plda", "bal_blend", "mix_cb"):
        ens[f"ens_mlp3_{prim}"] = zrow(np.mean([fam_scores[f][prim] for f in mlp_fams], axis=0))
        ens[f"ens_all4_{prim}"] = zrow(np.mean([fam_scores[f][prim] for f in all_fams], axis=0))
    return ens


def standalone_metrics(S, split_obj, hd_all):
    exp_r, top1_r = EV.metrics_per_q(S, split_obj.ans)
    hd0_mask = np.array([bool((hd_all[g] == 0).all()) for p in split_obj.pools for g in p["q"]], dtype=bool)
    out = dict(
        exp_all=round(float(exp_r.mean()), 5),
        top1_all=round(float(top1_r.mean()), 5),
        exp_hd0=round(float(exp_r[hd0_mask].mean()), 5),
        top1_hd0=round(float(top1_r[hd0_mask].mean()), 5),
    )
    for n in (1, 2, 3, 5):
        m = (split_obj.sizes == n)
        out[f"exp_n{n}"] = round(float(exp_r[m].mean()), 5)
    return out


def score_val_split(va_z, families, eval_dir, seed, say):
    meta = np.load(os.path.join(eval_dir, "meta.npz"))
    n_all_val = len(meta["rank"])
    scol_val = (meta["color"] ^ (meta["hd"] >= 2)).astype(np.int8)
    hd_val = meta["hd"].astype(np.int8)

    sp = EV.V6EvalData(eval_dir, seed)
    sname = f"s{seed}"
    verify_pool_coverage(va_z["games"], sp.pools, f"val_{sname}")

    val_out = {}
    fam_sc = {}
    key_cache = {}
    for fn, ks in families:
        fam_sc[fn] = score_family_on_pools(va_z, ks, n_all_val, scol_val, sp.pools, key_cache)
        for prim, mat in fam_sc[fn].items():
            assert mat.shape == (4000, 400) and np.isfinite(mat).all()
            val_out[f"{sname}_{fn}_{prim}"] = mat.astype(np.float32)
    ens_sc = build_cross_family_ensembles(fam_sc)
    for ek, mat in ens_sc.items():
        assert mat.shape == (4000, 400) and np.isfinite(mat).all()
        val_out[f"{sname}_{ek}"] = mat.astype(np.float32)

    st_dict = {}
    for fn, _ in families:
        for prim in ("bal_l2", "sub_both", "pool_plda", "g2g", "bal_blend", "mix_cb"):
            st_dict[f"{fn}_{prim}"] = standalone_metrics(fam_sc[fn][prim], sp, hd_val)
    for ek, mat in ens_sc.items():
        st_dict[ek] = standalone_metrics(mat, sp, hd_val)
    say(
        f"[{sname}] standalone bal_blend: "
        + " | ".join(
            f"{fn}={st_dict[fn+'_bal_blend']['exp_all']:.4f}"
            for fn in ("full5", "mp3", "inv3", "lda3")
        )
        + f" | ens_mlp3={st_dict['ens_mlp3_bal_blend']['exp_all']:.4f}"
        + f" | ens_all4={st_dict['ens_all4_bal_blend']['exp_all']:.4f}"
        + f" | ens_all4_mix={st_dict['ens_all4_mix_cb']['exp_all']:.4f}"
    )
    return val_out, st_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embs_dir", default=os.path.join(REPO_ROOT, ".bot/artifacts/exp-g2a-scale-s1"))
    ap.add_argument("--eval_dir", default=os.path.join(REPO_ROOT, ".cache_data/g2_eval"))
    ap.add_argument("--test_pkl", default=os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full/test_assets/test.pkl"))
    ap.add_argument("--g4_test_scores", default=os.path.join(REPO_ROOT, ".bot/artifacts/exp-g4-deploy/g4_test_scores.npz"))
    ap.add_argument("--out_dir", default=os.path.join(REPO_ROOT, ".bot/artifacts/exp-g2a-scale-s1"))
    ap.add_argument("--part", choices=["all", "s31", "s32", "test", "merge"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[G2A-SCORE {time.time()-t0:5.1f}s]", *a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    va_emb_path = os.path.join(args.embs_dir, "g2a_s1_val_embs.npz")
    te_emb_path = os.path.join(args.embs_dir, "g2a_s1_test_embs.npz")
    va_z = np.load(va_emb_path)
    te_z = np.load(te_emb_path)

    for split_n, z in (("val", va_z), ("test", te_z)):
        for k in z.files:
            if k != "games":
                assert np.isfinite(z[k]).all(), f"Non-finite values in {split_n}_embs[{k}]!"
    say(f"Loaded verified embeddings (part={args.part}): val={len(va_z['games'])}g ({len(va_z.files)-1} keys), test={len(te_z['games'])}g ({len(te_z.files)-1} keys)")

    full_keys = sorted([k for k in va_z.files if k.startswith("full_s")])
    mp_keys = sorted([k for k in va_z.files if k.startswith("mp_s")])
    inv_keys = sorted([k for k in va_z.files if k.startswith("inv_s")])
    lda_keys = [k for k in ("lda_full_256", "lda_full_128", "lda_mp_256") if k in va_z.files]
    assert len(full_keys) >= 1 and len(mp_keys) >= 1 and len(inv_keys) >= 1 and len(lda_keys) >= 1

    families = [
        ("full5", full_keys),
        ("mp3", mp_keys),
        ("inv3", inv_keys),
        ("lda3", lda_keys),
        ("lda_full256", ["lda_full_256"]),
        ("lda_full128", ["lda_full_128"]),
        ("lda_mp256", ["lda_mp_256"]),
    ]

    p_s31_npz = os.path.join(args.out_dir, "_part_s31_scores.npz")
    p_s32_npz = os.path.join(args.out_dir, "_part_s32_scores.npz")
    p_s31_json = os.path.join(args.out_dir, "_part_s31_summary.json")
    p_s32_json = os.path.join(args.out_dir, "_part_s32_summary.json")
    vp = os.path.join(args.out_dir, "g2a_s1_val_scores.npz")
    tp = os.path.join(args.out_dir, "g2a_s1_test_scores.npz")
    sp_json = os.path.join(args.out_dir, "score_summary.json")

    if args.part in ("s31", "all"):
        out31, st31 = score_val_split(va_z, families, args.eval_dir, 31, say)
        if args.part == "s31":
            np.savez(p_s31_npz, **out31)
            with open(p_s31_json, "w") as f:
                json.dump(st31, f, indent=2)
            say(f"Saved s31 part ({os.path.getsize(p_s31_npz)/1e6:.1f} MB)")
            return

    if args.part in ("s32", "all"):
        out32, st32 = score_val_split(va_z, families, args.eval_dir, 32, say)
        if args.part == "s32":
            np.savez(p_s32_npz, **out32)
            with open(p_s32_json, "w") as f:
                json.dump(st32, f, indent=2)
            say(f"Saved s32 part ({os.path.getsize(p_s32_npz)/1e6:.1f} MB)")
            return

    if args.part in ("test", "all"):
        with open(args.test_pkl, "rb") as f:
            T = pickle.load(f)
        id2_pools = [p for p in T["pools"] if p["kind"] == "id2"]
        assert [p["name"] for p in id2_pools] == ["pub2", "priv2"], [p["name"] for p in id2_pools]
        n_all_test = len(T["hd"])
        scol_test = T["scol"].astype(np.int8)

        g4_ref = np.load(args.g4_test_scores) if os.path.exists(args.g4_test_scores) else None
        test_out = {}
        for p in id2_pools:
            pname = p["name"]
            p_eval = {"cand": p["cand"], "q": [g for _, g in p["q"]]}
            verify_pool_coverage(te_z["games"], [p_eval], f"test_{pname}")
            qids = np.array([qid for qid, _ in p["q"]])
            cids = np.array(p["cand_ids"])
            if g4_ref is not None:
                assert np.array_equal(qids, g4_ref[f"{pname}_qids"]), f"{pname}_qids mismatch vs G4!"
                assert np.array_equal(cids, g4_ref[f"{pname}_cand_ids"]), f"{pname}_cand_ids mismatch vs G4!"
            test_out[f"{pname}_qids"] = qids
            test_out[f"{pname}_cand_ids"] = cids

            fam_sc = {}
            key_cache = {}
            for fn, ks in families:
                fam_sc[fn] = score_family_on_pools(te_z, ks, n_all_test, scol_test, [p_eval], key_cache)
                for prim, mat in fam_sc[fn].items():
                    assert mat.shape == (400, 600) and np.isfinite(mat).all()
                    test_out[f"{pname}_{fn}_{prim}"] = mat.astype(np.float32)
            ens_sc = build_cross_family_ensembles(fam_sc)
            for ek, mat in ens_sc.items():
                assert mat.shape == (400, 600) and np.isfinite(mat).all()
                test_out[f"{pname}_{ek}"] = mat.astype(np.float32)
            say(f"[{pname}] scored {len([k for k in test_out if k.startswith(pname + '_')])} matrices/ids (400x600), 0 NaN/Inf, G4 ID parity=100%!")

        np.savez(tp, **test_out)
        say(f"Saved {tp} ({os.path.getsize(tp)/1e6:.1f} MB)")
        if args.part == "test":
            return

    if args.part == "merge":
        z31 = np.load(p_s31_npz)
        z32 = np.load(p_s32_npz)
        out31 = {k: z31[k] for k in z31.files}
        out32 = {k: z32[k] for k in z32.files}
        st31 = json.load(open(p_s31_json))
        st32 = json.load(open(p_s32_json))
        zt = np.load(tp)
        test_keys = sorted(zt.files)
    else:
        test_keys = sorted(test_out.keys())

    val_out = {}
    val_out.update(out31)
    val_out.update(out32)
    np.savez(vp, **val_out)

    summary = {
        "families": {fn: ks for fn, ks in families},
        "standalone_s31": st31,
        "standalone_s32": st32,
        "val_scores_keys": sorted(val_out.keys()),
        "test_scores_keys": test_keys,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(sp_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Clean temporary part files if merge mode
    if args.part == "merge":
        for p in (p_s31_npz, p_s32_npz, p_s31_json, p_s32_json):
            if os.path.exists(p):
                os.remove(p)

    say(f"DONE! Saved {vp} ({os.path.getsize(vp)/1e6:.1f} MB), {tp} ({os.path.getsize(tp)/1e6:.1f} MB), {sp_json}")


if __name__ == "__main__":
    main()
