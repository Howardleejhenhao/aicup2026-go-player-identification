#!/usr/bin/env python3
"""val_clean600: Zero-overlap, pub2/priv2-matched validation benchmark builder & loader.

Constructs and caches two complementary zero-overlap benchmark layers in
`<REPO_ROOT>/work/.cache/val_clean600/`:

  Layer 1 (`clean_sub_s31.npz`, `clean_sub_s32.npz`):
    Zero-overlap subpools extracted from existing `s31` (tune) and `s32` (frozen holdout),
    retaining all 400 candidates/pool and complete real neural reranker logits (`G3_T1` + `G3_T2`)
    plus exact Stage-1 features (`v6`, `v7`, `Stylo`, `v8`, `G4`, `TacSeq`).
    Slices:
      - `sing83`   : 8 base pools x 4 reps = 32 subpools (280q x 400c, 83.21% singletons, pub2-matched)
      - `sing78`   : 8 base pools x 4 reps = 32 subpools (280q x 400c, 77.86% singletons, priv2-matched)
      - `sing100`  : 8 base pools x 4 reps = 32 subpools (270q x 400c, 100.0% singletons, stress test)
      - `clean_max`: 8 base pools x 1 rep  =  8 subpools (~445q x 400c, ~38.5% singletons, 0% overlap)

  Layer 2 (`clean_full600.npz`, `clean_full520_g4.npz` + per-slice precomputed Stage-1 scores & EM graphs):
    Freshly sampled strictly zero-overlap pools with exact test query-size balance
    `q_sizes = {1: 100, 2: 100, 3: 100, 5: 100}` and `cand_games = 10`, 16 independent pools per slice:
      - `clean_full600`    : 400q x 600c drawn from all 641 val players (>=10 games)
                             (slices: `sing83`, `sing78`, `sing100`; full v6/v7/Stylo-dense/TacSeq coverage)
      - `clean_full520_g4` : 400q x 520c drawn from all 527 G4-covered val players using ONLY
                             the 30,163 G4-covered games (slices: `sing83`, `sing78`, `sing100`;
                             100% coverage of v6/v7/Stylo-dense/G4/TacSeq with zero missing embeddings)
"""
from __future__ import annotations

import os
import sys
import json
import time
import pickle
import numpy as np
import scipy.sparse as sp
import torch

torch.set_num_threads(2)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if os.path.basename(os.path.dirname(WORKTREE)) == ".worktrees":
    REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))
else:
    REPO_ROOT = WORKTREE

CACHE_DIR = os.path.join(REPO_ROOT, "work", ".cache", "val_clean600")

RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
V8_WT = os.path.join(REPO_ROOT, ".worktrees", "scale-stylometry-v8")
V9_WT = os.path.join(REPO_ROOT, ".worktrees", "fuse-v9-stylo-g3")
V10_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v10-mega")
G4_WT = os.path.join(REPO_ROOT, ".worktrees", "g4-base35-deploy")

for _p in (
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(V8_WT, "player_id", "stylometry"),
    os.path.join(V10_WT, "player_id", "fusion_v10"),
    os.path.join(G4_WT, "player_id", "teachers_deploy"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from player_id.rerank.harness import (
    SEQ_MODELS,
    ValAssets,
    load_or_build_split,
    group_sims_local,
    g2g_sim_fast,
    cent_sim_fast,
    pool_plda_fast,
    zrow,
    l2norm,
)
from player_id.rerank.exp1_calib_qmf import fit_cl_torch, sweep_hub_fast, apply_hub_fast
from player_id.rerank.exp2_set2set_color import score_pool_fast
import hsl_fuse
import hsl_infer
import hsl_submit_v7 as V7S
from scale_full import score_dense_pool_extended
from .postproc import l2norm_f32

PATHS = dict(
    rerank_cache=os.path.join(REPO_ROOT, ".worktrees", "exp-rerank", ".cache_data"),
    v7_cache=os.path.join(REPO_ROOT, ".worktrees", "v7-submit", ".cache_data", "test"),
    stylo_work=os.path.join(REPO_ROOT, "work", ".cache", "exp-stylometry-full"),
    v8_art=os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-stylometry-full"),
    v9_art=os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-v9-fusion"),
    v9_cache=os.path.join(REPO_ROOT, "work", ".cache", "exp-v9-fusion"),
    g4_art=os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-g4-deploy"),
    ts_art=os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-tactical-seq"),
    t2_art=os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-g3-tier2"),
    v10_art=os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-v10-fusion"),
)

SEED_L1_S31 = 20260131
SEED_L1_S32 = 20260132
SEED_L2_600 = 20260600
SEED_L2_520 = 20260520

L1_SLICE_SPECS = dict(
    sing83=dict(reps=4, n_sing=233, n_pair=22, n_triple=1),   # 280q, 83.21% singletons
    sing78=dict(reps=4, n_sing=218, n_pair=28, n_triple=2),   # 280q, 77.86% singletons
    sing100=dict(reps=4, n_sing=270, n_pair=0, n_triple=0),   # 270q, 100.0% singletons
    clean_max=dict(reps=1, mode="max_clean"),                 # ~445q, ~38.5% singletons, 0% overlap
)

L2_SLICE_SPECS = dict(
    sing83=dict(reps=16, n_sing=332, n_pair=31, n_triple=2),  # 400q, 83.00% singletons, 365 uniq players
    sing78=dict(reps=16, n_sing=312, n_pair=38, n_triple=4),  # 400q, 78.00% singletons, 354 uniq players
    sing100=dict(reps=16, n_sing=400, n_pair=0, n_triple=0),  # 400q, 100.0% singletons, 400 uniq players
)


def assert_zero_overlap(pools: list[dict], player: np.ndarray | None = None) -> dict:
    """Assert 0.00% Q-Q game-ID overlap, 0.00% Q-C game-ID overlap, and player integrity."""
    tot_q = 0
    tot_sing = 0
    qq_ov = 0
    qc_ov = 0
    size_hist: dict[int, int] = {}
    mult_hist: dict[int, int] = {}

    for pi, p in enumerate(pools):
        cand = [np.asarray(c, dtype=np.int64) for c in p["cand"]]
        qs = [np.asarray(g, dtype=np.int64) for g in p["q"]]
        ans = np.asarray(p["ans"], dtype=np.int64)
        players = np.asarray(p["players"], dtype=np.int64) if "players" in p else None

        cand_flat = np.concatenate(cand)
        cand_set = set(cand_flat.tolist())
        assert len(cand_set) == len(cand_flat), f"Pool {pi}: duplicate candidate game IDs!"

        seen_q: set[int] = set()
        for qi, g in enumerate(qs):
            g_list = g.tolist()
            assert len(set(g_list)) == len(g_list), f"Pool {pi} q {qi}: duplicate games within query!"
            ov_c = len(cand_set.intersection(g_list))
            ov_q = len(seen_q.intersection(g_list))
            qc_ov += ov_c
            qq_ov += ov_q
            assert ov_c == 0, f"Pool {pi} q {qi}: Q-C game overlap detected!"
            assert ov_q == 0, f"Pool {pi} q {qi}: Q-Q game overlap detected!"
            seen_q.update(g_list)
            sz = len(g_list)
            size_hist[sz] = size_hist.get(sz, 0) + 1
            if player is not None and players is not None:
                tp = int(players[ans[qi]])
                assert np.all(player[g] == tp), f"Pool {pi} q {qi}: query game player mismatch!"
                assert np.all(player[cand[ans[qi]]] == tp), f"Pool {pi} q {qi}: cand game player mismatch!"

        vc = np.bincount(ans, minlength=len(cand))
        q_mult = vc[ans]
        tot_q += len(ans)
        tot_sing += int((q_mult == 1).sum())
        for m in q_mult.tolist():
            mult_hist[m] = mult_hist.get(m, 0) + 1

    assert qq_ov == 0 and qc_ov == 0
    return dict(
        n_pools=len(pools),
        total_q=tot_q,
        qq_overlaps=qq_ov,
        qc_overlaps=qc_ov,
        sing_pct=round(100.0 * tot_sing / max(tot_q, 1), 2),
        size_hist=dict(sorted(size_hist.items())),
        mult_hist=dict(sorted(mult_hist.items())),
    )


def build_v8_ecat_val(assets: ValAssets) -> np.ndarray:
    """Build aligned [N_val_games, D] L2-normalized 8-modality v8 E_cat matrix."""
    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    assert np.array_equal(embs_z["val_games"].astype(np.int64), assets.vg)
    parts = [l2norm_f32(assets.E_seq[m]) for m in SEQ_MODELS] + [
        l2norm_f32(assets.E_A),
        l2norm_f32(assets.E_mlp),
        l2norm_f32(embs_z["E_full_val"]),
        l2norm_f32(embs_z["E_inv_val"]),
    ]
    return l2norm_f32(np.concatenate(parts, axis=1))


def build_v10_ecat_val(assets: ValAssets) -> np.ndarray:
    """Build aligned [N_val_games, D] L2-normalized 9-modality v10 E_cat matrix (incl. G4 768d)."""
    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    g4_ve = np.load(os.path.join(PATHS["g4_art"], "g4_val_embs.npz"))
    vg = assets.vg
    g4_map = np.full(int(max(vg.max(), g4_ve["games"].max())) + 1, -1, np.int32)
    g4_map[g4_ve["games"]] = np.arange(len(g4_ve["games"]), dtype=np.int32)
    idx_in_g4 = g4_map[vg]
    E_g4 = np.zeros((len(vg), 768), np.float32)
    ok = idx_in_g4 >= 0
    E_g4[ok] = np.concatenate(
        [
            g4_ve["emb_s0"][idx_in_g4[ok]].astype(np.float32),
            g4_ve["emb_s1"][idx_in_g4[ok]].astype(np.float32),
            g4_ve["emb_s2"][idx_in_g4[ok]].astype(np.float32),
        ],
        axis=1,
    )
    E_g4 = l2norm_f32(E_g4)
    parts = [l2norm_f32(assets.E_seq[m]) for m in SEQ_MODELS] + [
        l2norm_f32(assets.E_A),
        l2norm_f32(assets.E_mlp),
        l2norm_f32(embs_z["E_full_val"]),
        l2norm_f32(embs_z["E_inv_val"]),
        E_g4,
    ]
    return l2norm_f32(np.concatenate(parts, axis=1))


def compute_v8_fingerprints(E_cat: np.ndarray, pools: list[dict], g2loc_fn) -> dict:
    """Compute the 7 v8 E_cat query-geometry fingerprints averaged across pools."""
    keys = ("qmax", "p90", "p95", "gt060", "gt070", "gt075", "cos_dist_t1")
    vals = {k: [] for k in keys}
    for p in pools:
        cidx = g2loc_fn(np.stack(p["cand"]))
        q_list = [g2loc_fn(np.asarray(g, dtype=np.int64)) for g in p["q"]]
        C = l2norm_f32(E_cat[cidx].mean(1))
        Q = l2norm_f32(np.stack([E_cat[g].mean(0) for g in q_list]))
        QQ = Q @ Q.T
        np.fill_diagonal(QQ, -2.0)
        qmax_v = QQ.max(axis=1)
        QC = Q @ C.T
        vals["qmax"].append(float(qmax_v.mean()))
        vals["p90"].append(float(np.percentile(qmax_v, 90)))
        vals["p95"].append(float(np.percentile(qmax_v, 95)))
        vals["gt060"].append(float((qmax_v > 0.60).mean()))
        vals["gt070"].append(float((qmax_v > 0.70).mean()))
        vals["gt075"].append(float((qmax_v > 0.75).mean()))
        vals["cos_dist_t1"].append(float(len(set(QC.argmax(axis=1).tolist()))))
    return {
        k: dict(mean=round(float(np.mean(v)), 4), std=round(float(np.std(v)), 4))
        for k, v in vals.items()
    }


def compute_test_v8_fingerprints() -> dict:
    """Compute exact 7 v8 E_cat fingerprints on real pub2 and priv2 test pools."""
    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    T = pickle.load(open(os.path.join(PATHS["v7_cache"], "test.pkl"), "rb"))
    n_test = len(T["hd"])
    id2_games = embs_z["id2_games"].astype(np.int64)

    E_seq_test = []
    for m in SEQ_MODELS:
        z = np.load(os.path.join(PATHS["v7_cache"], "seq_emb", f"{m}_test_fp32.npz"))
        E_seq_test.append(hsl_fuse.l2_table(n_test, z["games"].astype(np.int64), z["emb"]))
    ta = np.load(os.path.join(PATHS["v7_cache"], "test_out.npz"))
    E_A_test = l2norm_f32(ta["emb"])

    tgf = np.load(os.path.join(PATHS["v7_cache"], "test_gf2.npz"))
    t_ids, Ft = tgf["gidx"].astype(np.int64), tgf["F"].astype(np.float32)
    E_mlp_test = hsl_fuse.l2_table(
        n_test, t_ids, hsl_infer.mlp_embed(os.path.join(PATHS["stylo_work"], "test_assets", "mlp_f2_v2.pt"), Ft)
    )
    E_st_full_tbl = hsl_fuse.l2_table(n_test, id2_games, embs_z["E_full_test"].astype(np.float32))
    E_st_inv_tbl = hsl_fuse.l2_table(n_test, id2_games, embs_z["E_inv_test"].astype(np.float32))
    E_list_t = E_seq_test + [E_A_test, E_mlp_test, E_st_full_tbl, E_st_inv_tbl]

    out = {}
    for p in T["pools"]:
        if p["kind"] != "id2":
            continue
        pname = p["name"]
        cidx = np.stack(p["cand"]).astype(np.int64)
        q_list = [np.asarray(g, dtype=np.int64) for _, g in p["q"]]
        used = np.unique(np.concatenate([cidx.ravel(), np.concatenate(q_list)]))
        E_cat = l2norm_f32(np.concatenate([l2norm_f32(E[used]) for E in E_list_t], axis=1))
        p_eval = dict(cand=p["cand"], q=q_list)
        fp = compute_v8_fingerprints(E_cat, [p_eval], lambda g, u=used: np.searchsorted(u, g))
        out[pname] = {k: v["mean"] for k, v in fp.items()}
    return out


# ---------------------------------------------------------------------------
# Layer 1 Builder: Zero-Overlap Multi-Slice Subpools from s31 / s32
# ---------------------------------------------------------------------------

def _pick_disjoint_queries_for_player(qis: list[int], pool_q: list[np.ndarray], rng: np.random.Generator, prefer_max: bool = False) -> list[int]:
    if len(qis) <= 1:
        return list(qis)
    if prefer_max:
        order = sorted(qis, key=lambda i: (len(pool_q[i]), float(rng.random())))
    else:
        order = [qis[i] for i in rng.permutation(len(qis))]
    used: set[int] = set()
    kept: list[int] = []
    for qi in order:
        gs = set(pool_q[qi].tolist())
        if not (gs & used):
            used |= gs
            kept.append(int(qi))
    return kept


def build_layer1_clean_subpools(assets: ValAssets, split, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_base = len(split.pools)
    nq_orig = split.N // n_base
    out = {}

    for sname, spec in L1_SLICE_SPECS.items():
        reps = int(spec["reps"])
        sub_local_idx = []
        sub_global_idx = []
        sub_base_pool = []
        sub_rep_id = []
        sub_pools_for_audit = []

        for pi, p in enumerate(split.pools):
            by_k: dict[int, list[int]] = {}
            for qi, k in enumerate(p["ans"].tolist()):
                by_k.setdefault(int(k), []).append(qi)
            all_ks = sorted(by_k.keys())

            for r in range(reps):
                if spec.get("mode") == "max_clean":
                    chosen = []
                    for k in all_ks:
                        chosen.extend(_pick_disjoint_queries_for_player(by_k[k], p["q"], rng, prefer_max=True))
                else:
                    n_sing = int(spec["n_sing"])
                    n_pair = int(spec["n_pair"])
                    n_triple = int(spec["n_triple"])
                    clean_by_k = {
                        k: _pick_disjoint_queries_for_player(by_k[k], p["q"], rng, prefer_max=False)
                        for k in all_ks
                    }
                    k3_elig = [k for k in all_ks if len(clean_by_k[k]) >= 3]
                    if len(k3_elig) < n_triple:
                        for k in all_ks:
                            if len(by_k[k]) >= 3 and len(clean_by_k[k]) < 3:
                                clean_by_k[k] = _pick_disjoint_queries_for_player(by_k[k], p["q"], rng, prefer_max=True)
                        k3_elig = [k for k in all_ks if len(clean_by_k[k]) >= 3]
                    assert len(k3_elig) >= n_triple
                    k3_sel = rng.choice(k3_elig, size=n_triple, replace=False).tolist() if n_triple > 0 else []
                    used_k = set(k3_sel)

                    k2_elig = [k for k in all_ks if k not in used_k and len(clean_by_k[k]) >= 2]
                    if len(k2_elig) < n_pair:
                        for k in all_ks:
                            if k not in used_k and len(by_k[k]) >= 2 and len(clean_by_k[k]) < 2:
                                clean_by_k[k] = _pick_disjoint_queries_for_player(by_k[k], p["q"], rng, prefer_max=True)
                        k2_elig = [k for k in all_ks if k not in used_k and len(clean_by_k[k]) >= 2]
                    assert len(k2_elig) >= n_pair
                    k2_sel = rng.choice(k2_elig, size=n_pair, replace=False).tolist() if n_pair > 0 else []
                    used_k.update(k2_sel)

                    k1_elig = [k for k in all_ks if k not in used_k]
                    assert len(k1_elig) >= n_sing
                    k1_sel = rng.choice(k1_elig, size=n_sing, replace=False).tolist()

                    chosen = []
                    for k in k3_sel:
                        chosen.extend(clean_by_k[k][:3])
                    for k in k2_sel:
                        chosen.extend(clean_by_k[k][:2])
                    for k in k1_sel:
                        chosen.append(clean_by_k[k][0])

                chosen = sorted(chosen)
                loc_arr = np.array(chosen, dtype=np.int32)
                glob_arr = loc_arr + int(pi * nq_orig)
                sub_local_idx.append(loc_arr)
                sub_global_idx.append(glob_arr)
                sub_base_pool.append(pi)
                sub_rep_id.append(r)
                sub_pools_for_audit.append(
                    dict(
                        cand=p["cand"],
                        q=[p["q"][i] for i in chosen],
                        ans=p["ans"][loc_arr],
                        players=p["players"],
                    )
                )

        audit = assert_zero_overlap(sub_pools_for_audit, player=assets.player)
        offsets = np.zeros(len(sub_global_idx) + 1, dtype=np.int32)
        for i, arr in enumerate(sub_global_idx):
            offsets[i + 1] = offsets[i] + len(arr)
        glob_flat = np.concatenate(sub_global_idx).astype(np.int32)
        loc_flat = np.concatenate(sub_local_idx).astype(np.int32)
        mult_flat = np.zeros(len(glob_flat), dtype=np.int32)
        for si in range(len(sub_global_idx)):
            a, b = int(offsets[si]), int(offsets[si + 1])
            ans_s = split.ans[glob_flat[a:b]]
            vc = np.bincount(ans_s, minlength=split.n_cand)
            mult_flat[a:b] = vc[ans_s]

        out[sname] = dict(
            offsets=offsets,
            global_q_idx=glob_flat,
            local_q_idx=loc_flat,
            base_pool=np.array(sub_base_pool, dtype=np.int32),
            rep_id=np.array(sub_rep_id, dtype=np.int32),
            mult=mult_flat,
            audit=audit,
        )
    return out


def save_layer1(path: str, data: dict) -> None:
    packed = {}
    meta = {}
    for sname, d in data.items():
        meta[sname] = d["audit"]
        for k in ("offsets", "global_q_idx", "local_q_idx", "base_pool", "rep_id", "mult"):
            packed[f"{sname}__{k}"] = d[k]
    packed["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **packed)


def load_layer1(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    out = {}
    for sname, audit in meta.items():
        out[sname] = dict(
            offsets=z[f"{sname}__offsets"],
            global_q_idx=z[f"{sname}__global_q_idx"],
            local_q_idx=z[f"{sname}__local_q_idx"],
            base_pool=z[f"{sname}__base_pool"],
            rep_id=z[f"{sname}__rep_id"],
            mult=z[f"{sname}__mult"],
            audit=audit,
        )
    return out


def build_or_load_layer1(assets: ValAssets, split_name: str, split, force: bool = False) -> dict:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"clean_sub_{split_name}.npz")
    if os.path.exists(path) and not force:
        return load_layer1(path)
    seed = SEED_L1_S31 if split_name == "s31" else SEED_L1_S32
    data = build_layer1_clean_subpools(assets, split, seed)
    save_layer1(path, data)
    return data


# ---------------------------------------------------------------------------
# Layer 2 Builder: Real 400q x 600c (and 400q x 520c G4-full) Zero-Overlap Pools
# ---------------------------------------------------------------------------

def _build_one_layer2_slice(
    eligible_games: np.ndarray,
    player: np.ndarray,
    seed: int,
    reps: int,
    nc: int,
    n_sing: int,
    n_pair: int,
    n_triple: int,
    cand_games: int = 10,
) -> list[dict]:
    nq = n_sing + 2 * n_pair + 3 * n_triple
    assert nq == 400
    pl = player[eligible_games]
    o = np.argsort(pl, kind="stable")
    gs = eligible_games[o]
    pls = pl[o]
    up, st, cn = np.unique(pls, return_index=True, return_counts=True)
    elig_p = up[cn >= cand_games]
    assert len(elig_p) >= nc
    p_games = {int(p): gs[s:s + c] for p, s, c in zip(up, st, cn) if c >= cand_games}

    rng = np.random.default_rng(seed)
    base_sizes = np.array([1] * 100 + [2] * 100 + [3] * 100 + [5] * 100, dtype=np.int32)
    pools = []

    for rep in range(reps):
        ps = rng.choice(elig_p, size=nc, replace=False)
        cd, rest = [], []
        rest_len = np.zeros(nc, dtype=np.int32)
        for idx, p in enumerate(ps):
            g_perm = rng.permutation(p_games[int(p)])
            cd.append(g_perm[:cand_games].astype(np.int64))
            r_g = g_perm[cand_games:].astype(np.int64)
            rest.append(r_g)
            rest_len[idx] = len(r_g)

        sz_perm = rng.permutation(base_sizes)
        pos = 0
        slot_groups = []
        for _ in range(n_triple):
            slot_groups.append((3, sz_perm[pos:pos + 3].tolist()))
            pos += 3
        for _ in range(n_pair):
            slot_groups.append((2, sz_perm[pos:pos + 2].tolist()))
            pos += 2
        for _ in range(n_sing):
            slot_groups.append((1, [int(sz_perm[pos])]))
            pos += 1
        assert pos == nq

        order_groups = sorted(range(len(slot_groups)), key=lambda i: (-sum(slot_groups[i][1]), float(rng.random())))
        used_c = np.zeros(nc, dtype=bool)
        q_list, ans_list = [], []
        for gi in order_groups:
            _, szs = slot_groups[gi]
            need = int(sum(szs))
            avail = np.flatnonzero((~used_c) & (rest_len >= need))
            assert len(avail) > 0
            ck = int(rng.choice(avail))
            used_c[ck] = True
            cursor = 0
            for s in szs:
                q_list.append(rest[ck][cursor:cursor + s])
                ans_list.append(ck)
                cursor += s

        q_ord = rng.permutation(nq)
        q_final = [q_list[i] for i in q_ord]
        ans_final = np.array([ans_list[i] for i in q_ord], dtype=np.int32)
        sizes_final = np.array([len(g) for g in q_final], dtype=np.int32)
        pools.append(
            dict(
                cand=cd,
                q=q_final,
                ans=ans_final,
                sizes=sizes_final,
                players=ps.astype(np.int64),
                ans_player=ps[ans_final].astype(np.int64),
            )
        )
    return pools


def _save_layer2_pools(path: str, slices: dict, audits: dict) -> None:
    packed = {}
    for sname, pools in slices.items():
        cand_all = np.stack([np.stack(p["cand"]) for p in pools]).astype(np.int64)
        ans_all = np.stack([p["ans"] for p in pools]).astype(np.int32)
        sizes_all = np.stack([p["sizes"] for p in pools]).astype(np.int32)
        players_all = np.stack([p["players"] for p in pools]).astype(np.int64)
        q_flat = np.concatenate([np.concatenate(p["q"]) for p in pools]).astype(np.int64)
        q_offs = np.concatenate([[0], np.cumsum(sizes_all.ravel())]).astype(np.int64)
        packed[f"{sname}__cand"] = cand_all
        packed[f"{sname}__ans"] = ans_all
        packed[f"{sname}__sizes"] = sizes_all
        packed[f"{sname}__players"] = players_all
        packed[f"{sname}__q_flat"] = q_flat
        packed[f"{sname}__q_offs"] = q_offs
    packed["audits_json"] = np.array(json.dumps(audits))
    np.savez_compressed(path, **packed)


def _load_layer2_pools(path: str) -> tuple[dict, dict]:
    z = np.load(path, allow_pickle=False)
    audits = json.loads(str(z["audits_json"]))
    slices = {}
    for sname in audits.keys():
        cand_all = z[f"{sname}__cand"]
        ans_all = z[f"{sname}__ans"]
        sizes_all = z[f"{sname}__sizes"]
        players_all = z[f"{sname}__players"]
        q_flat = z[f"{sname}__q_flat"]
        q_offs = z[f"{sname}__q_offs"]
        R, nq = ans_all.shape
        pools = []
        idx = 0
        for r in range(R):
            qs = []
            for _ in range(nq):
                qs.append(q_flat[q_offs[idx]:q_offs[idx + 1]])
                idx += 1
            pools.append(
                dict(
                    cand=[cand_all[r, c] for c in range(cand_all.shape[1])],
                    q=qs,
                    ans=ans_all[r],
                    sizes=sizes_all[r],
                    players=players_all[r],
                    ans_player=players_all[r][ans_all[r]],
                )
            )
        slices[sname] = pools
    return slices, audits


# ---------------------------------------------------------------------------
# Fast Layer 2 Stage-1 Scoring (Per-Slice Cached, Strict s31-Fitted Weights)
# ---------------------------------------------------------------------------

def _fast_pool_plda_bal(Z: np.ndarray, scol: np.ndarray, pools: list[dict], g2r: np.ndarray, shrink: float = 0.5, lam: float = 0.5) -> np.ndarray:
    """Fast color-balanced pool-PLDA (exact match to scale_full.score_dense_pool_extended['pool_plda_bal'])."""
    d = Z.shape[1]
    out = []
    for p in pools:
        cidx = np.stack([g2r[c] for c in p["cand"]])
        q_r = [g2r[q] for q in p["q"]]
        nC, nc = cidx.shape
        c_scol = scol[cidx]
        Zg = Z[cidx].astype(np.float64)
        mc_raw = Zg.mean(1)
        sub_m = []
        for col in (0, 1):
            m = (c_scol == col).astype(np.float64)
            n_col = m.sum(1, keepdims=True)
            s_col = (Zg * m[:, :, None]).sum(1)
            sub_m.append((s_col + lam * mc_raw) / (n_col + lam))
        mc = 0.5 * sub_m[0] + 0.5 * sub_m[1]
        dev = (Zg - mc_raw[:, None, :]).reshape(-1, d)
        Sw = (dev.T @ dev) / max(len(dev) - nC, 1)
        Sw = (1.0 - shrink) * Sw + shrink * np.diag(np.diag(Sw)) + 1e-3 * np.eye(d)
        Sb = np.cov(mc.T) - Sw / nc
        w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
        Sb = (U * np.clip(w_, 1e-4 * max(float(w_.max()), 1e-6), None)) @ U.T
        Swi = np.linalg.inv(Sw)
        Sbi = np.linalg.inv(Sb)
        Sp = np.linalg.inv(Sbi + nc * Swi)
        mu0 = mc.mean(0)
        muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T
        nqs = np.array([len(g) for g in q_r])
        mq = np.stack([Z[g].mean(0) for g in q_r]).astype(np.float64)
        sc = np.zeros((len(q_r), nC), np.float32)
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq)
            M = Sw / nq + Sp
            L = np.linalg.cholesky(M)
            aq = np.linalg.solve(L, mq[idx].T).T
            ac = np.linalg.solve(L, muh.T).T
            d2 = (aq ** 2).sum(1, keepdims=True) + (ac ** 2).sum(1)[None, :] - 2.0 * (aq @ ac.T)
            sc[idx] = (-0.5 * d2).astype(np.float32)
        out.append(zrow(sc))
    return np.concatenate(out, axis=0).astype(np.float32)


def _fast_bal_l2(Z: np.ndarray, scol: np.ndarray, pools: list[dict], g2r: np.ndarray, lam: float = 0.5) -> np.ndarray:
    """Fast color-balanced L2 centroid score (exact match to scale_full.score_dense_pool_extended['bal_l2'])."""
    E = l2norm_f32(Z)
    out = []
    for p in pools:
        cidx = np.stack([g2r[c] for c in p["cand"]])
        q_r = [g2r[q] for q in p["q"]]
        Eg_c = E[cidx]
        c_scol = scol[cidx]
        mu_e = Eg_c.mean(1)
        sub_c = {}
        for col in (0, 1):
            m = (c_scol == col).astype(np.float32)
            n_col = m.sum(1, keepdims=True)
            s_col = (Eg_c * m[:, :, None]).sum(1)
            sub_c[col] = l2norm_f32((s_col + lam * mu_e) / (n_col + lam))
        cent_bal = l2norm_f32(0.5 * sub_c[0] + 0.5 * sub_c[1])
        qg = np.concatenate(q_r)
        cnt = np.array([len(x) for x in q_r], np.int32)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        Sg = E[qg] @ cent_bal.T
        out.append(zrow(np.add.reduceat(Sg, off, axis=0) / cnt[:, None]))
    return np.concatenate(out, axis=0).astype(np.float32)


def _color_balanced_subcenter_scores_local(E: np.ndarray, g_to_row: np.ndarray, pools: list[dict], color: np.ndarray, tau: float = 2.0) -> np.ndarray:
    En = l2norm_f32(E)
    out_list = []
    for p in pools:
        cidx = np.stack([g_to_row[c] for c in p["cand"]])
        c_col = color[np.stack(p["cand"])]
        Ec = En[cidx]
        mu_all = Ec.mean(axis=1)
        mB = (c_col == 0).astype(np.float32)[:, :, None]
        mW = (c_col == 1).astype(np.float32)[:, :, None]
        muB = l2norm_f32(((Ec * mB).sum(axis=1) + float(tau) * mu_all) / (mB.sum(axis=1) + float(tau)))
        muW = l2norm_f32(((Ec * mW).sum(axis=1) + float(tau) * mu_all) / (mW.sum(axis=1) + float(tau)))
        cent_cb = l2norm_f32(0.5 * muB + 0.5 * muW)
        q_r = [g_to_row[g] for g in p["q"]]
        qg = np.concatenate(q_r)
        cnt = np.array([len(x) for x in q_r], dtype=np.int32)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        Sg = En[qg] @ cent_cb.T
        out_list.append(zrow(np.add.reduceat(Sg, off, axis=0) / cnt[:, None]))
    return np.concatenate(out_list, axis=0).astype(np.float32)



def _fast_pool_plda_unbal(E_loc: np.ndarray, cidx: np.ndarray, q_list: list[np.ndarray], shrink: float = 0.5) -> np.ndarray:
    nc = cidx.shape[1]
    Cg = E_loc[cidx].astype(np.float64)
    mc = Cg.mean(1)
    d = mc.shape[1]
    dev = (Cg - mc[:, None, :]).reshape(-1, d)
    Sw = dev.T @ dev / (len(dev) - len(mc))
    Sw = (1.0 - shrink) * Sw + shrink * (np.trace(Sw) / d) * np.eye(d)
    mu0 = mc.mean(0)
    Sb = np.cov(mc.T) - Sw / nc
    w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
    Sb = (U * np.clip(w_, 1e-4 * max(float(w_.max()), 1e-6), None)) @ U.T
    Swi = np.linalg.inv(Sw)
    Sbi = np.linalg.inv(Sb)
    Sp = np.linalg.inv(Sbi + nc * Swi)
    muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T
    nqs = np.array([len(g) for g in q_list])
    mq = np.stack([E_loc[g].mean(0) for g in q_list]).astype(np.float64)
    out = np.zeros((len(q_list), len(mc)), np.float32)
    for nq in np.unique(nqs):
        idx = np.flatnonzero(nqs == nq)
        L = np.linalg.cholesky(Sw / nq + Sp)
        aq = np.linalg.solve(L, mq[idx].T).T
        ac = np.linalg.solve(L, muh.T).T
        d2 = (aq ** 2).sum(1, keepdims=True) + (ac ** 2).sum(1)[None, :] - 2.0 * (aq @ ac.T)
        out[idx] = (-0.5 * d2).astype(np.float32)
    return out

def _score_g4_emb_pools(g4_ve, pools: list[dict], color: np.ndarray) -> dict[str, np.ndarray]:
    g4_g = g4_ve["games"].astype(np.int64)
    max_g = int(max(g4_g.max(), max(int(np.max(c)) for p in pools for c in p["cand"])))
    g2r = np.full(max_g + 1, -1, dtype=np.int32)
    g2r[g4_g] = np.arange(len(g4_g), dtype=np.int32)

    E_lda = g4_ve["emb_lda128"].astype(np.float32)
    lda_pool_l = []
    for p in pools:
        cidx = np.stack([g2r[c] for c in p["cand"]])
        q_r = [g2r[g] for g in p["q"]]
        assert (cidx >= 0).all() and all((qr >= 0).all() for qr in q_r)
        lda_pool_l.append(zrow(_fast_pool_plda_unbal(E_lda, cidx, q_r, shrink=0.5)))
    S_lda_pool = np.concatenate(lda_pool_l, axis=0).astype(np.float32)

    cb_l, pool_l = [], []
    for sk in ("emb_s0", "emb_s1", "emb_s2"):
        Es = g4_ve[sk].astype(np.float32)
        cb_l.append(_color_balanced_subcenter_scores_local(Es, g2r, pools, color, tau=2.0))
        pl_s = []
        for p in pools:
            cidx = np.stack([g2r[c] for c in p["cand"]])
            q_r = [g2r[g] for g in p["q"]]
            pl_s.append(zrow(_fast_pool_plda_unbal(Es, cidx, q_r, shrink=0.5)))
        pool_l.append(np.concatenate(pl_s, axis=0).astype(np.float32))

    S_mlp3_cb = zrow(np.mean(cb_l, axis=0))
    S_mlp3_pool = zrow(np.mean(pool_l, axis=0))
    S_g4_mix_emb = zrow((S_lda_pool + S_mlp3_cb + S_mlp3_pool) / 3.0)
    return dict(g4_lda_pool=S_lda_pool, g4_mlp3_cbcent=S_mlp3_cb, g4_mlp3_pool=S_mlp3_pool, g4_mix_emb=S_g4_mix_emb)


def get_or_fit_l2_s31_params(assets: ValAssets, say=print) -> dict:
    """Fit (once, strictly on s31) frozen Stage-1 CL weights for dense-stylo v8/v10 Layer 2 reference baselines."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    p_path = os.path.join(CACHE_DIR, "l2_s31_fit_params.json")
    if os.path.exists(p_path):
        return json.load(open(p_path))

    t0 = time.time()
    say("  [L2] Fitting strict s31-only frozen CL weights (using precomputed s31 matrices)...")
    s31 = load_or_build_split(
        assets, "seed31", 31, existing_cache=os.path.join(PATHS["rerank_cache"], "cache31.npz")
    )
    t2_f = np.load(os.path.join(PATHS["rerank_cache"], "track2_feats.npz"))
    X31_v7 = np.stack(
        [
            s31.F["D"], s31.F["A"],
            t2_f["s31_A_bal_l2"].astype(np.float32),
            t2_f["s31_A_both"].astype(np.float32),
            t2_f["s31_A_pplda_bal"].astype(np.float32),
            zrow(s31.F["plda_f2"]),
            t2_f["s31_M_cent"].astype(np.float32),
            t2_f["s31_M_pplda_bal"].astype(np.float32),
            t2_f["s31_seq_bal_l2"].astype(np.float32),
            t2_f["s31_seq_both"].astype(np.float32),
            t2_f["s31_seq_pplda_bal"].astype(np.float32),
            s31.seq5,
        ],
        axis=-1,
    ).astype(np.float32)

    g2r = np.full(assets.n_all, -1, dtype=np.int32)
    g2r[assets.vg] = np.arange(len(assets.vg), dtype=np.int32)
    val_scol = assets.g_scol.astype(np.int8)

    st_tac_z = np.load(os.path.join(PATHS["stylo_work"], "scores_tac_full.npz"))
    st_loc_z = np.load(os.path.join(PATHS["stylo_work"], "scores_svd_local.npz"))
    st_jos_z = np.load(os.path.join(PATHS["stylo_work"], "scores_svd_joseki.npz"))
    st_mid_z = np.load(os.path.join(PATHS["stylo_work"], "scores_svd_midinv.npz"))
    st_mlp_z = np.load(os.path.join(PATHS["stylo_work"], "scores_mlp_full.npz"))

    st31_tac = st_tac_z["s31__tac_pool_plda_bal"].astype(np.float32)
    st31_svd = zrow((
        st_loc_z["s31__svd_local_pool_plda_bal"].astype(np.float32)
        + st_jos_z["s31__svd_joseki_pool_plda_bal"].astype(np.float32)
        + st_mid_z["s31__svd_midinv_pool_plda_bal"].astype(np.float32)
    ) / 3.0)
    st31_cc = zrow((
        st_mlp_z["s31__ccmlp_bal_l2"].astype(np.float32)
        + st_mlp_z["s31__ccmlp_pool_plda_bal"].astype(np.float32)
        + st_mlp_z["s31__ccmlp_inv_bal_l2"].astype(np.float32)
        + st_mlp_z["s31__ccmlp_inv_pool_plda_bal"].astype(np.float32)
    ) / 4.0)

    # Precomputed TacSeq and G4 s31 scores (exact match to _score_g4_emb_pools / _fast_pool_plda_bal!)
    ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
    ts31 = zrow((
        ts_s["s31_conv_tf_d192_s0_pool_plda_bal"].astype(np.float32)
        + ts_s["s31_ecapa_tf_d192_s1_pool_plda_bal"].astype(np.float32)
        + ts_s["s31_conv_tf_inv_d192_s2_pool_plda_bal"].astype(np.float32)
    ) / 3.0)
    g4_vs = np.load(os.path.join(PATHS["g4_art"], "g4_val_scores.npz"))
    g4_31_mix_emb = zrow((
        g4_vs["s31_lda_pool"].astype(np.float32)
        + g4_vs["s31_mlp3_cbcent"].astype(np.float32)
        + g4_vs["s31_mlp3_pool"].astype(np.float32)
    ) / 3.0)

    X31_v8d = np.concatenate([X31_v7, np.stack([st31_tac, st31_svd, st31_cc], axis=-1)], axis=-1)
    X31_v8ts = np.concatenate([X31_v8d, ts31[:, :, None]], axis=-1)
    X31_v10g4 = np.concatenate([X31_v8d, g4_31_mix_emb[:, :, None]], axis=-1)
    X31_v10d = np.concatenate([X31_v8d, g4_31_mix_emb[:, :, None], ts31[:, :, None]], axis=-1)

    fit_params = {}
    for tag, Xtr, lam in [
        ("v8_dense", X31_v8d, 0.05),
        ("v8_ts_dense", X31_v8ts, 0.05),
        ("v10_g4only_dense", X31_v10g4, 0.02),
        ("v10_dense", X31_v10d, 0.02),
    ]:
        w = fit_cl_torch(Xtr, s31.ans, lam=lam)
        S_lin = np.einsum("ijk,k->ij", Xtr, w).astype(np.float32)
        sc = float(S_lin.std(1).mean())
        hb = sweep_hub_fast(S_lin, len(s31.pools), np.arange(len(s31.ans)), s31.ans, sc)
        fit_params[tag] = dict(w=w.tolist(), scale=sc, hub=[float(hb[0]), float(hb[1])])

    json.dump(fit_params, open(p_path, "w"), indent=2)
    say(f"  [L2] Fitted & cached s31 params in {time.time()-t0:.1f}s -> {p_path}")
    return fit_params



def _prep_fast_D_val(assets: ValAssets):
    from player_id.feat_d import GROUPS
    fw = pickle.load(open(os.path.join(PATHS["rerank_cache"], "D_fuse_weights.pkl"), "rb"))
    wD = np.array([fw["W"][("id2", 0.01)][n] for n in fw["names"]], np.float32)
    db = np.load(os.path.join(PATHS["rerank_cache"], "dbg.npz"))
    idf, bg = db["idf"], db["bg"]
    Xv = sp.load_npz(os.path.join(PATHS["rerank_cache"], "dbg_Xval.npz")).tocsr()
    # Map db["games"] -> assets.vg order
    if np.array_equal(db["games"], assets.vg):
        Xv_vg = Xv
    else:
        g2r_db = np.full(assets.n_all, -1, np.int32)
        g2r_db[db["games"]] = np.arange(len(db["games"]), dtype=np.int32)
        Xv_vg = Xv[g2r_db[assets.vg]].tocsr()
    # Pre-split per group once (only 41,347 rows!)
    grp_data = []
    for g, (a, b) in sorted(GROUPS.items()):
        Xg = Xv_vg[:, a:b].tocsr().astype(np.float32)
        bgg = (bg[a:b] / bg[a:b].sum()).astype(np.float64)
        grp_data.append((g, Xg, idf[a:b].astype(np.float64), 1.0 / bgg))
    return grp_data, wD


def _fast_D_score_pool(grp_data, wD, cidx: np.ndarray, q_loc: list[np.ndarray]) -> np.ndarray:
    from player_id.rerank.harness import _sp_row_norm, MUS
    n_vg = grp_data[0][1].shape[0]
    nC, nc = cidx.shape
    nQ = len(q_loc)
    Ac = sp.csr_matrix(
        (np.ones(nC * nc, np.float32), (np.repeat(np.arange(nC), nc), cidx.ravel())),
        shape=(nC, n_vg),
    )
    q_rows = np.concatenate([np.full(len(g), i, np.int32) for i, g in enumerate(q_loc)])
    q_cols = np.concatenate(q_loc)
    Aq = sp.csr_matrix((np.ones(len(q_rows), np.float32), (q_rows, q_cols)), shape=(nQ, n_vg))
    out = {}
    for g, Xg, idfg, inv_bgg in grp_data:
        Cb = (Ac @ Xg).tocsr()
        Qb = (Aq @ Xg).tocsr()
        # Fast L1/L2 norm in float32
        c_n1 = np.asarray(Cb.sum(1)).ravel().astype(np.float64)
        q_n1 = np.asarray(Qb.sum(1)).ravel().astype(np.float64)
        c_l1 = sp.diags(np.where(c_n1 > 0, 1.0 / c_n1, 0.0).astype(np.float32)) @ Cb
        q_l1 = sp.diags(np.where(q_n1 > 0, 1.0 / q_n1, 0.0).astype(np.float32)) @ Qb
        c_w = c_l1.multiply(idfg.astype(np.float32)).tocsr()
        q_w = q_l1.multiply(idfg.astype(np.float32)).tocsr()
        c_n2 = np.sqrt(np.asarray(c_w.multiply(c_w).sum(1)).ravel())
        q_n2 = np.sqrt(np.asarray(q_w.multiply(q_w).sum(1)).ravel())
        c = sp.diags(np.where(c_n2 > 0, 1.0 / c_n2, 0.0).astype(np.float32)) @ c_w
        qq = sp.diags(np.where(q_n2 > 0, 1.0 / q_n2, 0.0).astype(np.float32)) @ q_w
        out["c_" + g] = zrow((qq @ c.T).toarray())

        ql_sum = np.asarray(q_l1.sum(1)).ravel()[:, None]
        # Reuse Cb CSR structure directly (zero tocoo/rebuild!)
        cb_scaled = Cb.data.astype(np.float64) * inv_bgg[Cb.indices]
        S_nz = sp.csr_matrix((np.empty_like(Cb.data, dtype=np.float32), Cb.indices, Cb.indptr), shape=Cb.shape, copy=False)
        for mu in MUS:
            S_nz.data = np.log1p(cb_scaled / mu).astype(np.float32)
            const = np.log(mu / (c_n1 + mu))[None, :]
            out[f"n{mu}_" + g] = zrow((q_l1 @ S_nz.T).toarray() + ql_sum * const)
    Fmat = np.stack([s for _, s in sorted(out.items())], -1)
    return zrow(Fmat @ wD)



def _fast_pool_plda_bal_single(E_loc: np.ndarray, scol: np.ndarray, cidx: np.ndarray, q_list: list[np.ndarray], shrink: float = 0.5, lam: float = 0.5) -> np.ndarray:
    nC, nc = cidx.shape
    d = E_loc.shape[1]
    c_scol = scol[cidx]
    Zg = E_loc[cidx].astype(np.float64)
    mc_raw = Zg.mean(1)
    sub_m = []
    for col in (0, 1):
        m = (c_scol == col).astype(np.float64)
        sub_m.append(((Zg * m[:, :, None]).sum(1) + lam * mc_raw) / (m.sum(1, keepdims=True) + lam))
    mc = 0.5 * sub_m[0] + 0.5 * sub_m[1]
    dev = (Zg - mc_raw[:, None, :]).reshape(-1, d)
    Sw = (dev.T @ dev) / max(len(dev) - nC, 1)
    Sw = (1.0 - shrink) * Sw + shrink * (np.trace(Sw) / d) * np.eye(d)
    Sb = np.cov(mc.T) - Sw / nc
    w_, U = np.linalg.eigh((Sb + Sb.T) / 2.0)
    Sb = (U * np.clip(w_, 1e-4 * max(float(w_.max()), 1e-6), None)) @ U.T
    Swi = np.linalg.inv(Sw)
    Sbi = np.linalg.inv(Sb)
    Sp = np.linalg.inv(Sbi + nc * Swi)
    mu0 = mc.mean(0)
    muh = (Sp @ (Sbi @ mu0[:, None] + nc * Swi @ mc.T)).T
    nqs = np.array([len(g) for g in q_list])
    mq = np.stack([E_loc[g].mean(0) for g in q_list]).astype(np.float64)
    sc = np.zeros((len(q_list), nC), np.float32)
    for nq in np.unique(nqs):
        idx = np.flatnonzero(nqs == nq)
        L = np.linalg.cholesky(Sw / nq + Sp)
        aq = np.linalg.solve(L, mq[idx].T).T
        ac = np.linalg.solve(L, muh.T).T
        d2 = (aq ** 2).sum(1, keepdims=True) + (ac ** 2).sum(1)[None, :] - 2.0 * (aq @ ac.T)
        sc[idx] = (-0.5 * d2).astype(np.float32)
    return sc


def _fast_v7_features_pool(D_z, A_z, plda_z, E_seq_list, E_A, E_mlp, scol, cidx, q_list):
    A_bal_l2 = zrow(score_pool_fast(E_A, cidx, q_list, scol, matcher="subcent_bal_l2", param=0.5))
    A_both = zrow(score_pool_fast(E_A, cidx, q_list, scol, matcher="subcent_both", param=(1.5, 0.5)))
    A_pplda_bal = zrow(_fast_pool_plda_bal_single(E_A, scol, cidx, q_list, shrink=0.5, lam=0.5))
    M_cent = zrow(score_pool_fast(E_mlp, cidx, q_list, scol, matcher="cent", param=None))
    M_pplda_bal = zrow(_fast_pool_plda_bal_single(E_mlp, scol, cidx, q_list, shrink=0.5, lam=0.5))
    acc_bal = np.zeros_like(D_z, dtype=np.float32)
    acc_both = np.zeros_like(D_z, dtype=np.float32)
    acc_pplda = np.zeros_like(D_z, dtype=np.float32)
    seq5_parts = []
    for E in E_seq_list:
        acc_bal += zrow(score_pool_fast(E, cidx, q_list, scol, matcher="subcent_bal_l2", param=0.5))
        acc_both += zrow(score_pool_fast(E, cidx, q_list, scol, matcher="subcent_both", param=(1.5, 0.5)))
        acc_pplda += zrow(_fast_pool_plda_bal_single(E, scol, cidx, q_list, shrink=0.5, lam=0.5))
        Gm = zrow(g2g_sim_fast(E, cidx, q_list, beta=10.0))
        Pm = zrow(_fast_pool_plda_unbal(E, cidx, q_list, shrink=0.5))
        seq5_parts.append(zrow(Gm + Pm))
    return np.stack([
        D_z, A_z, A_bal_l2, A_both, A_pplda_bal, zrow(plda_z),
        M_cent, M_pplda_bal,
        zrow(acc_bal / 4.0), zrow(acc_both / 4.0), zrow(acc_pplda / 4.0),
        zrow(np.mean(seq5_parts, axis=0)),
    ], axis=-1).astype(np.float32)



def _fast_assets_plda(assets: ValAssets, cidx: np.ndarray, q_list: list[np.ndarray]) -> np.ndarray:
    nc = cidx.shape[1]
    mc = assets.ZG[cidx].mean(1).astype(np.float64)
    Sp = np.linalg.inv(assets.plda_Sbi + nc * assets.plda_Swi)
    muh = (Sp @ (assets.plda_Sbi @ assets.plda_mu0[:, None] + nc * assets.plda_Swi @ mc.T)).T
    nqs = np.array([len(g) for g in q_list])
    mq = np.stack([assets.ZG[g].mean(0) for g in q_list]).astype(np.float64)
    out = np.zeros((len(q_list), len(mc)), np.float32)
    for nq in np.unique(nqs):
        idx = np.flatnonzero(nqs == nq)
        L = np.linalg.cholesky(assets.plda_Sw / nq + Sp)
        aq = np.linalg.solve(L, mq[idx].T).T
        ac = np.linalg.solve(L, muh.T).T
        d2 = (aq ** 2).sum(1, keepdims=True) + (ac ** 2).sum(1)[None, :] - 2.0 * (aq @ ac.T)
        out[idx] = (-0.5 * d2).astype(np.float32)
    return out


def _score_one_layer2_slice(
    assets: ValAssets,
    pools: list[dict],
    include_g4: bool,
    fit_params: dict,
    shared_res: dict,
) -> dict:
    R = len(pools)
    grp_data, wD = shared_res["grp_data"], shared_res["wD"]
    g2r, val_scol = shared_res["g2r"], shared_res["val_scol"]
    E_cat_v8 = shared_res["E_cat_v8"]
    E_cat_v10 = shared_res["E_cat_v10"]

    E_seq_list = [assets.E_seq[m] for m in SEQ_MODELS]
    X_v6_l, X_v7_l = [], []
    C_v8_l, Q_v8_l, qn_l = [], [], []
    C_v10_l, Q_v10_l = [], []

    for p in pools:
        cidx = assets.loc(np.stack(p["cand"]))
        q_loc = [assets.loc(g) for g in p["q"]]

        D_p = _fast_D_score_pool(grp_data, wD, cidx, q_loc)
        A_p = zrow(g2g_sim_fast(assets.E_A, cidx, q_loc))
        P_p = zrow(_fast_assets_plda(assets, cidx, q_loc))
        Mg_p = zrow(g2g_sim_fast(assets.E_mlp, cidx, q_loc))
        C_p = zrow(np.mean([zrow(cent_sim_fast(Em, cidx, q_loc)) for Em in E_seq_list], axis=0))
        X_v6_l.append(np.stack([D_p, A_p, P_p, Mg_p, C_p], axis=-1).astype(np.float32))

        X_v7_p = V7S.build_v7_clean_features_pool(
            D_z=D_p, A_z=A_p, plda_z=P_p,
            E_seq_list=E_seq_list, E_A=assets.E_A, E_mlp=assets.E_mlp,
            scol=assets.g_scol, cidx=cidx, q_list=q_loc,
        )
        X_v7_l.append(X_v7_p)

        C_v8_l.append(l2norm_f32(E_cat_v8[cidx].mean(1)))
        Q_v8_l.append(l2norm_f32(np.stack([E_cat_v8[g].mean(0) for g in q_loc])))
        qn_l.append(np.array([len(g) for g in q_loc], dtype=np.float32))
        if include_g4 and E_cat_v10 is not None:
            C_v10_l.append(l2norm_f32(E_cat_v10[cidx].mean(1)))
            Q_v10_l.append(l2norm_f32(np.stack([E_cat_v10[g].mean(0) for g in q_loc])))

    X_v6 = np.concatenate(X_v6_l, axis=0)
    S_v6_lin = np.einsum("ijk,k->ij", X_v6, V7S.V6_W31).astype(np.float32)
    sc_v6 = float(S_v6_lin.std(1).mean())
    S_v6 = apply_hub_fast(S_v6_lin, R, V7S.V6_HUB[0], V7S.V6_HUB[1], sc_v6)
    X_v7 = np.concatenate(X_v7_l, axis=0)
    S_v7_hub = apply_hub_fast(
        np.einsum("ijk,k->ij", X_v7, V7S.V7_CLEAN_W31).astype(np.float32),
        R, V7S.V7_CLEAN_HUB[0], V7S.V7_CLEAN_HUB[1], V7S.V7_CLEAN_SCALE31,
    )

    st_tac = _fast_pool_plda_bal(shared_res["Zt_val"], val_scol, pools, g2r)
    st_svd = zrow((
        _fast_pool_plda_bal(shared_res["Zu_loc"], val_scol, pools, g2r)
        + _fast_pool_plda_bal(shared_res["Zu_jos"], val_scol, pools, g2r)
        + _fast_pool_plda_bal(shared_res["Zu_mid"], val_scol, pools, g2r)
    ) / 3.0)
    st_cc = zrow((
        _fast_bal_l2(shared_res["E_st_full"], val_scol, pools, g2r)
        + _fast_pool_plda_bal(shared_res["E_st_full"], val_scol, pools, g2r)
        + _fast_bal_l2(shared_res["E_st_inv"], val_scol, pools, g2r)
        + _fast_pool_plda_bal(shared_res["E_st_inv"], val_scol, pools, g2r)
    ) / 4.0)
    ts_s = zrow(np.mean([_fast_pool_plda_bal(E_m, val_scol, pools, g2r) for E_m in shared_res["E_ts_list"]], axis=0))

    X_v8d = np.concatenate([X_v7, np.stack([st_tac, st_svd, st_cc], axis=-1)], axis=-1)
    p8 = fit_params["v8_dense"]
    S_v8_hub = apply_hub_fast(
        np.einsum("ijk,k->ij", X_v8d, np.array(p8["w"], np.float32)).astype(np.float32),
        R, p8["hub"][0], p8["hub"][1], p8["scale"],
    )
    X_v8ts = np.concatenate([X_v8d, ts_s[:, :, None]], axis=-1)
    p8t = fit_params["v8_ts_dense"]
    S_v8ts_hub = apply_hub_fast(
        np.einsum("ijk,k->ij", X_v8ts, np.array(p8t["w"], np.float32)).astype(np.float32),
        R, p8t["hub"][0], p8t["hub"][1], p8t["scale"],
    )

    entry = dict(
        S_v6=S_v6.astype(np.float32),
        S_v7_hub=S_v7_hub.astype(np.float32),
        S_v8_hub=S_v8_hub.astype(np.float32),
        S_v8ts_hub=S_v8ts_hub.astype(np.float32),
        S_ts=ts_s.astype(np.float32),
        C_v8=np.stack(C_v8_l).astype(np.float16),
        Q_v8=np.stack(Q_v8_l).astype(np.float16),
        qn=np.stack(qn_l).astype(np.float32),
    )

    if include_g4:
        g4_d = _score_g4_emb_pools(shared_res["g4_ve"], pools, assets.color)
        X_v10g4 = np.concatenate([X_v8d, g4_d["g4_mix_emb"][:, :, None]], axis=-1)
        p10g = fit_params["v10_g4only_dense"]
        S_v10g4_hub = apply_hub_fast(
            np.einsum("ijk,k->ij", X_v10g4, np.array(p10g["w"], np.float32)).astype(np.float32),
            R, p10g["hub"][0], p10g["hub"][1], p10g["scale"],
        )
        X_v10d = np.concatenate([X_v8d, g4_d["g4_mix_emb"][:, :, None], ts_s[:, :, None]], axis=-1)
        p10 = fit_params["v10_dense"]
        S_v10_hub = apply_hub_fast(
            np.einsum("ijk,k->ij", X_v10d, np.array(p10["w"], np.float32)).astype(np.float32),
            R, p10["hub"][0], p10["hub"][1], p10["scale"],
        )
        entry["S_g4"] = g4_d["g4_mix_emb"].astype(np.float32)
        entry["S_v10g4_hub"] = S_v10g4_hub.astype(np.float32)
        entry["S_v10_hub"] = S_v10_hub.astype(np.float32)
        entry["C_v10"] = np.stack(C_v10_l).astype(np.float16)
        entry["Q_v10"] = np.stack(Q_v10_l).astype(np.float16)
    return entry


def _load_shared_l2_resources(assets: ValAssets, include_g4: bool) -> dict:
    grp_data, wD = _prep_fast_D_val(assets)
    embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
    ts_e = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_embs_f32.npz"))
    g2r = np.full(assets.n_all, -1, dtype=np.int32)
    g2r[assets.vg] = np.arange(len(assets.vg), dtype=np.int32)
    return dict(
        grp_data=grp_data, wD=wD,
        g2r=g2r, val_scol=assets.g_scol.astype(np.int8),
        Zt_val=np.load(os.path.join(PATHS["stylo_work"], "vec_tac.npz"))["Zt_val"].astype(np.float32),
        Zu_loc=np.load(os.path.join(PATHS["stylo_work"], "vec_local.npz"))["Zu_loc_val"].astype(np.float32),
        Zu_jos=np.load(os.path.join(PATHS["stylo_work"], "vec_joseki.npz"))["Zu_jos_val"].astype(np.float32),
        Zu_mid=np.load(os.path.join(PATHS["stylo_work"], "vec_midinv.npz"))["Zu_mid_val"].astype(np.float32),
        E_st_full=embs_z["E_full_val"].astype(np.float32),
        E_st_inv=embs_z["E_inv_val"].astype(np.float32),
        E_ts_list=[
            ts_e["E_val_conv_tf_d192_s0"].astype(np.float32),
            ts_e["E_val_ecapa_tf_d192_s1"].astype(np.float32),
            ts_e["E_val_conv_tf_inv_d192_s2"].astype(np.float32),
        ],
        E_cat_v8=build_v8_ecat_val(assets),
        E_cat_v10=build_v10_ecat_val(assets) if include_g4 else None,
        g4_ve=np.load(os.path.join(PATHS["g4_art"], "g4_val_embs.npz")) if include_g4 else None,
    )


def build_or_load_layer2(
    assets: ValAssets,
    kind: str = "full600",
    with_scores: bool = True,
    slices_filter: tuple[str, ...] | None = None,
    force: bool = False,
    say=print,
) -> dict:
    """Build or load frozen Layer 2 benchmark (`full600` or `full520_g4`), caching scores per slice."""
    assert kind in ("full600", "full520_g4")
    os.makedirs(CACHE_DIR, exist_ok=True)
    pool_path = os.path.join(CACHE_DIR, f"clean_{kind}.npz")

    if os.path.exists(pool_path) and not force:
        slices, audits = _load_layer2_pools(pool_path)
    else:
        if kind == "full600":
            elig_games, nc, base_seed = assets.vg, 600, SEED_L2_600
        else:
            g4_ve = np.load(os.path.join(PATHS["g4_art"], "g4_val_embs.npz"))
            elig_games, nc, base_seed = g4_ve["games"].astype(np.int64), 520, SEED_L2_520
        slices, audits = {}, {}
        for idx, (sname, spec) in enumerate(L2_SLICE_SPECS.items()):
            pools = _build_one_layer2_slice(
                elig_games, assets.player, base_seed + idx * 100,
                reps=spec["reps"], nc=nc,
                n_sing=spec["n_sing"], n_pair=spec["n_pair"], n_triple=spec["n_triple"],
            )
            audits[sname] = assert_zero_overlap(pools, player=assets.player)
            slices[sname] = pools
        _save_layer2_pools(pool_path, slices, audits)

    result = dict(kind=kind, slices=slices, audits=audits, scores=None, fit_params=None)
    if not with_scores:
        return result

    target_sn = list(slices.keys()) if slices_filter is None else list(slices_filter)
    fit_params = get_or_fit_l2_s31_params(assets, say=say)
    scores = {}
    shared_res = None
    include_g4 = kind == "full520_g4"

    for sname in target_sn:
        sp_path = os.path.join(CACHE_DIR, f"clean_{kind}_scores_{sname}.npz")
        if os.path.exists(sp_path) and not force:
            z = np.load(sp_path, allow_pickle=False)
            scores[sname] = {k: z[k] for k in z.files}
        else:
            if shared_res is None:
                shared_res = _load_shared_l2_resources(assets, include_g4=include_g4)
            t0 = time.time()
            entry = _score_one_layer2_slice(assets, slices[sname], include_g4, fit_params, shared_res)
            np.savez(sp_path, **entry)
            scores[sname] = entry
            say(f"  [L2:{kind}] scored & cached {sname} ({len(slices[sname])} pools) in {time.time()-t0:.1f}s")

    result["scores"] = scores
    result["fit_params"] = fit_params
    return result
