#!/usr/bin/env python3
"""Fast chunked Mac MPS Mode B (G3 5-seed on v8_hub Top-20) extractor for s31 & s32.
Caches Stage-1 arrays & per-pool outputs under work/.cache/exp-v9-fusion/ for resumable <90s chunks,
and verifies Mac MPS parity vs the RTX 5060 workstation tier1_val_logits.npz on pool 0 of BOTH s31 and s32.
"""
import os
import sys
import json
import time
import pickle
import argparse
import numpy as np
import scipy.sparse as sp
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
G3_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-g3-cross-rerank")
os.environ.setdefault("PLAYER_ID_SRC", os.path.join(REPO_ROOT, "player_id"))

for p in (
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(WORKTREE, "player_id", "stylometry"),
    os.path.join(G3_WT, "player_id", "cross_rerank"),
    THIS_DIR,
):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import g2g_sim, sgf_color
import hsl_fuse
import seqx_eval as X_seq
from v6_baseline import fit_v6, apply_v6

from g3_mac_infer import (
    MODELS_V5,
    zrow,
    nrm,
    make_color_demeaned,
    build_tfidf_views,
    plda_whitened_table,
    load_g3_models,
    build_semantic_game_table,
    prepare_pool_context,
    extract_episodes_from_context,
    run_g3_ensemble,
)


def build_or_load_stage1_cache(cache_dir, rerank_cache, stylo_work, v8_art, say):
    """Build & cache exact Stage-1 + v8_hub + v8_em scores for s31 and s32 (takes ~35s once, 0.5s after)."""
    s1_path = os.path.join(cache_dir, "val_stage1_cache.npz")
    if os.path.exists(s1_path):
        say(f"Loaded Stage-1 cache from {s1_path}")
        return np.load(s1_path)

    from player_id.rerank.harness import ValAssets, load_or_build_split
    from player_id.rerank.exp1_calib_qmf import fit_cl_torch, sweep_hub_fast, apply_hub_fast
    from player_id.rerank.exp4_id1_and_stack import apply_loo_soft_em_safe
    from fuse_v8_stylo import load_all_stylo_scores, build_stylo_composites, precompute_pool_graphs_with_stylo

    meta_tr = np.load(os.path.join(rerank_cache, "meta.npz"))
    player = meta_tr["player"]
    n_all = len(player)
    emb_dir = os.path.join(rerank_cache, "emb")
    vg = np.asarray(np.load(os.path.join(emb_dir, "seqH_big_v2.npz"))["games"])
    E_seq_val = [X_seq.l2tab(n_all, np.load(os.path.join(emb_dir, f"{m}.npz"))["games"], np.load(os.path.join(emb_dir, f"{m}.npz"))["emb"]) for m in MODELS_V5]

    assets = ValAssets(rerank_cache)
    splits = {
        "s31": load_or_build_split(assets, "seed31", 31, existing_cache=os.path.join(rerank_cache, "cache31.npz")),
        "s32": load_or_build_split(assets, "seed32", 32, existing_cache=os.path.join(rerank_cache, "cache32.npz")),
    }
    t2 = np.load(os.path.join(rerank_cache, "track2_feats.npz"))
    S_raw = load_all_stylo_scores(stylo_work)
    for sn in ("s31", "s32"):
        S_raw[sn].update(build_stylo_composites(S_raw[sn]))
    embs_z = np.load(os.path.join(stylo_work, "stylo_embs_full.npz"))
    graphs_v8 = {
        k: precompute_pool_graphs_with_stylo(
            assets, splits[k], [embs_z["E_full_val"].astype(np.float32), embs_z["E_inv_val"].astype(np.float32)], stylo_weight=1.0
        )
        for k in ("s31", "s32")
    }
    STYLO_6_STD = ["COMP_shape_resid", "COMP_mid_inv", "COMP_joseki_open", "COMP_tactical", "COMP_svd_plda", "COMP_ccmlp"]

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

    s31, s32 = splits["s31"], splits["s32"]
    X31_v8, X32_v8 = get_v8_X("s31"), get_v8_X("s32")
    S_v8hub = {"s31": np.zeros((s31.N, 400), np.float32)}
    S_v8em = {"s31": np.zeros((s31.N, 400), np.float32)}
    for f in range(5):
        tr = np.flatnonzero(s31.fold != f); te = np.flatnonzero(s31.fold == f)
        wf = fit_cl_torch(X31_v8[tr], s31.ans[tr], lam=5e-2, max_iter=50)
        Sr = X31_v8 @ wf; sc = float(Sr[tr].std(1).mean())
        hb = sweep_hub_fast(Sr, 8, tr, s31.ans[tr], sc)
        Sh = apply_hub_fast(Sr, 8, hb[0], hb[1], sc)
        S_v8hub["s31"][te] = Sh[te]
        S_v8em["s31"][te] = apply_loo_soft_em_safe(Sh, graphs_v8["s31"], tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5)[te]
    wp = json.load(open(os.path.join(v8_art, "v8_stylo_results.json")))["winner_params"]
    S_v8hub["s32"] = apply_hub_fast(X32_v8 @ np.array(wp["w31"], np.float32), 8, wp["hub31"][0], wp["hub31"][1], float(wp["scale31"]))
    S_v8em["s32"] = apply_loo_soft_em_safe(S_v8hub["s32"], graphs_v8["s32"], tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5)

    out = {}
    P_all31_saved = None
    for seed, tag in [(31, "s31"), (32, "s32")]:
        C = np.load(os.path.join(rerank_cache, f"cache{seed}.npz"))
        pools, _ = X_seq.build_pools(vg, player, seed, 8, 500, 10, [1, 2, 3, 5], 400)
        N = len(C["ans"])
        G_all = np.zeros((4, N, 400), np.float32)
        P_all = np.zeros((4, N, 400), np.float32)
        C_all = np.zeros((4, N, 400), np.float32)
        for mi, E in enumerate(E_seq_val):
            for pi, p in enumerate(pools):
                sl = slice(pi * 500, (pi + 1) * 500)
                pp = dict(cand=p["cand"], q=p["q"])
                G_all[mi, sl] = zrow(g2g_sim(E, p["cand"], p["q"], beta=10.0))
                P_all[mi, sl] = zrow(X_seq.pool_plda_scores(E, pp, 0.5, 10))
                ct = nrm(np.stack([E[c].mean(0) for c in p["cand"]]))
                C_all[mi, sl] = zrow(np.stack([(E[g] @ ct.T).mean(0) for g in p["q"]]))
        seq5_all = zrow(np.mean([zrow(G_all[i] + P_all[i]) for i in range(4)], 0))
        cent_all = zrow(C_all.mean(0))
        G_mean_all = zrow(G_all.mean(0))
        P_mean_all = zrow(P_all.mean(0))
        F_D_all = C["F_D"].astype(np.float32)
        F_A_all = C["F_A"].astype(np.float32)
        F_plda_all = zrow(C["F_plda_f2"])
        F_mlp_all = zrow(C["F_mlp_g2g"])
        S_v5_all = F_D_all + F_A_all + 6.0 * zrow((F_plda_all + 1.5 * seq5_all + F_mlp_all) / 3.5)

        X_cent_all = np.stack([F_D_all, F_A_all, F_plda_all, F_mlp_all, cent_all], -1).astype(np.float32)
        D_wrap = dict(ans=C["ans"], fold=C["fold"], pool=C["pool"], X_cent=X_cent_all)
        if seed == 31:
            S_v6_all = np.zeros((N, 400), np.float32)
            S_pre_all = np.zeros((N, 400), np.float32)
            for fk in range(5):
                tr_k = np.flatnonzero(C["fold"] != fk); te_k = np.flatnonzero(C["fold"] == fk)
                Pk = fit_v6(D_wrap, tr_k)
                S_v6_all[te_k], S_pre_all[te_k] = apply_v6(D_wrap, te_k, Pk)
            P_all31_saved = fit_v6(D_wrap, np.arange(N))
        else:
            S_v6_all, S_pre_all = apply_v6(D_wrap, np.arange(N), P_all31_saved)

        for nm, arr in [
            ("S_v6", S_v6_all), ("S_pre", S_pre_all), ("S_v5", S_v5_all),
            ("F_D", F_D_all), ("F_A", F_A_all), ("F_plda", F_plda_all), ("F_mlp", F_mlp_all),
            ("seq5", seq5_all), ("cent", cent_all), ("G_mean", G_mean_all), ("P_mean", P_mean_all),
            ("S_v8hub", S_v8hub[tag]), ("S_v8em", S_v8em[tag]),
        ]:
            out[f"{tag}_{nm}"] = arr.astype(np.float32)
        say(f"Computed Stage-1 + v8 cache for {tag}")

    np.savez(s1_path, **out)
    say(f"Saved Stage-1 cache -> {s1_path} ({os.path.getsize(s1_path)/1e6:.1f} MB)")
    return np.load(s1_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["s31", "s32", "cache_only", "merge"], required=True)
    ap.add_argument("--pools", nargs="*", type=int, default=[])
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

    rerank_cache = os.path.join(REPO_ROOT, ".worktrees/exp-rerank/.cache_data")
    v7_cache = os.path.join(REPO_ROOT, ".worktrees/v7-submit/.cache_data/test")
    stylo_work = os.path.join(REPO_ROOT, "work/.cache/exp-stylometry-full")
    g3_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-g3-cross-rerank")
    v8_art = os.path.join(REPO_ROOT, ".bot/artifacts/exp-stylometry-full")
    out_dir = os.path.join(REPO_ROOT, ".bot/artifacts/exp-v9-fusion")
    cache_dir = os.path.join(REPO_ROOT, "work/.cache/exp-v9-fusion")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    if args.split == "merge":
        merged = {}
        for tag in ("s31", "s32"):
            for key in ("v8hub_top20", "v8hub_logits", "v8hub_Sv6_20"):
                parts = []
                for pi in range(8):
                    fp = os.path.join(cache_dir, f"modeB_{tag}_p{pi}.npz")
                    assert os.path.exists(fp), f"Missing {fp}"
                    parts.append(np.load(fp)[key])
                merged[f"{tag}_{key}"] = np.concatenate(parts, axis=0)
        mpath = os.path.join(out_dir, "g3_modeB_val_logits.npz")
        np.savez(mpath, **merged)
        say(f"Merged 16 pools -> {mpath} ({os.path.getsize(mpath)/1e6:.2f} MB)")
        for k, v in merged.items():
            say(f"  {k:22s}: shape={v.shape}, dtype={v.dtype}, finite={np.isfinite(v).all()}")
        return

    s1 = build_or_load_stage1_cache(cache_dir, rerank_cache, stylo_work, v8_art, say)
    if args.split == "cache_only":
        return

    tag = args.split
    seed = 31 if tag == "s31" else 32
    pools_todo = [pi for pi in (args.pools if args.pools else list(range(8)))
                  if not os.path.exists(os.path.join(cache_dir, f"modeB_{tag}_p{pi}.npz"))]
    if not pools_todo:
        say(f"All requested pools for {tag} already cached!")
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ck, models = load_g3_models(os.path.join(g3_art, "tier1_set2set_5seed.pt"), device)

    meta_tr = np.load(os.path.join(rerank_cache, "meta.npz"))
    val_pkl = pickle.load(open(os.path.join(rerank_cache, "val.pkl"), "rb"))
    offs = np.load(os.path.join(rerank_cache, "offs.npy"))
    player = meta_tr["player"]
    n_all = len(player)
    scol = sgf_color(meta_tr["color"], meta_tr["hd"])
    hd = meta_tr["hd"]
    glen = np.diff(offs).astype(np.int32)
    isv = np.zeros(int(player.max()) + 1, dtype=bool)
    isv[list(val_pkl["val_players"])] = True

    fw = pickle.load(open(os.path.join(rerank_cache, "D_fuse_weights.pkl"), "rb"))
    d_names = fw["names"]
    wD = np.array([fw["W"][("id2", 0.01)][nm] for nm in d_names], np.float32)
    db = np.load(os.path.join(rerank_cache, "dbg.npz"))
    idf, bg = db["idf"], db["bg"]

    gf = np.load(os.path.join(v7_cache, "gf2_target.npz"))
    gm = gf["gidx"] < n_all
    gf_gidx, gf_F = gf["gidx"][gm], gf["F"][gm].astype(np.float32)
    tr_gf_mask = ~isv[player[gf_gidx]]
    val_gf_mask = isv[player[gf_gidx]]

    G_sem_t = torch.from_numpy(build_semantic_game_table(n_all, gf_gidx, gf_F, ck["sem_mu"], ck["sem_sd"], scol, hd, glen))
    plda_val = hsl_fuse.PLDA(gf_F[tr_gf_mask], player[gf_gidx[tr_gf_mask]])
    E_plda_val = plda_whitened_table(n_all, gf_gidx[val_gf_mask], gf_F[val_gf_mask], plda_val.mu, plda_val.sd, plda_val.Sw)
    E_plda_val_deb, _, _ = make_color_demeaned(E_plda_val, gf_gidx[val_gf_mask], scol)

    Xv = sp.load_npz(os.path.join(rerank_cache, "dbg_Xval.npz")).tocsr()
    rl = np.zeros(n_all, np.int64)
    rl[db["games"]] = np.diff(Xv.indptr)
    X_val_csr = sp.csr_matrix((Xv.data, Xv.indices, np.concatenate([[0], np.cumsum(rl)])), shape=(n_all, Xv.shape[1]))
    X_val_tf = build_tfidf_views(X_val_csr, idf)

    emb_dir = os.path.join(rerank_cache, "emb")
    vg = np.asarray(np.load(os.path.join(emb_dir, "seqH_big_v2.npz"))["games"])
    ea = np.load(os.path.join(emb_dir, "valemb_A_large.npz"))
    E_A_val = X_seq.l2tab(n_all, ea["games"], ea["emb"])
    E_A_val_deb, _, _ = make_color_demeaned(E_A_val, ea["games"], scol)

    emlp = np.load(os.path.join(emb_dir, "mlp_f2_v2.npz"))
    E_mlp_val = X_seq.l2tab(n_all, emlp["games"], emlp["emb"])
    E_mlp_val_deb, _, _ = make_color_demeaned(E_mlp_val, emlp["games"], scol)

    E_seq_val, E_seq_val_deb = [], []
    for mname in MODELS_V5:
        es = np.load(os.path.join(emb_dir, f"{mname}.npz"))
        Em = X_seq.l2tab(n_all, es["games"], es["emb"])
        Emd, _, _ = make_color_demeaned(Em, es["games"], scol)
        E_seq_val.append(Em)
        E_seq_val_deb.append(Emd)

    pools, _ = X_seq.build_pools(vg, player, seed, 8, 500, 10, [1, 2, 3, 5], 400)
    t20_v8hub_all = np.argsort(-s1[f"{tag}_S_v8hub"], axis=1)[:, :20].astype(np.int32)
    g3_ref = np.load(os.path.join(g3_art, "tier1_val_logits.npz"))
    say(f"Ready on {device}; running {tag} pools={pools_todo}")

    for pi in pools_todo:
        tp = time.time()
        p = pools[pi]
        sl = slice(pi * 500, (pi + 1) * 500)
        pre = {nm: s1[f"{tag}_{nm}"][sl] for nm in ("S_v6", "S_pre", "S_v5", "F_D", "F_A", "F_plda", "F_mlp", "seq5", "cent", "G_mean", "P_mean")}
        ctx = prepare_pool_context(
            p, X_val_csr, X_val_tf, idf, bg, wD, d_names,
            E_A_val, E_A_val_deb, E_seq_val, E_seq_val_deb,
            E_mlp_val, E_mlp_val_deb, E_plda_val, E_plda_val_deb,
            plda_val.scores, None, scol, hd, glen,
            precomputed_stage1=pre, rng_seed=1000 * seed + pi,
        )
        # Verify exact Mac MPS parity on pool 0 of each split!
        if pi == 0:
            ep_v6 = extract_episodes_from_context(ctx, custom_top20=None, K=20)
            L_v6 = run_g3_ensemble(models, ep_v6, G_sem_t, device)
            ref_top20 = g3_ref[f"{tag}_top20"][sl]
            ref_L = g3_ref[f"{tag}_logits"][sl]
            row_exact = (ep_v6["top20"] == ref_top20).all(axis=1)
            corr = float(np.corrcoef(L_v6.ravel(), ref_L.ravel())[0, 1])
            exact_maxd = float(np.max(np.abs(L_v6[row_exact] - ref_L[row_exact])))
            exact_meand = float(np.mean(np.abs(L_v6[row_exact] - ref_L[row_exact])))
            say(f"  [PARITY {tag} p0] exact_rows={row_exact.sum()}/500, exact_maxd={exact_maxd:.5f}, exact_meand={exact_meand:.5f}, corr={corr:.7f}")
            assert corr > 0.9999 and exact_maxd < 0.05

        ep_v8h = extract_episodes_from_context(ctx, custom_top20=t20_v8hub_all[sl], K=20, sort_by_v6=True)
        L_v8h = run_g3_ensemble(models, ep_v8h, G_sem_t, device)
        fp = os.path.join(cache_dir, f"modeB_{tag}_p{pi}.npz")
        np.savez(
            fp,
            v8hub_top20=ep_v8h["top20"].astype(np.int32),
            v8hub_logits=L_v8h.astype(np.float32),
            v8hub_Sv6_20=ep_v8h["Sv6_20"].astype(np.float32),
        )
        say(f"  [{tag} p{pi}] saved in {time.time()-tp:.1f}s -> {fp}")


if __name__ == "__main__":
    main()
