#!/usr/bin/env python3
"""Route A: late fusion of HSL3 score matrices into v13 just before Stage 3 (QA-ebBP).
No reranker retraining:  S' = S_pre_stage3 + sum_j w_j * H_j ,  H_j row-z-scored HSL3 matrices.

  stage lock_s31    choose w (and temp_scale) on s31 / clean_sub_s31 ONLY, with the chain's
                    objective (sing83 + 0.25*mean3, sing100 & clean_max >= default - 0.0005),
                    evaluated by CQA.eval_clean_split_with_fn + QAE.apply_qa_ebbp (locked cfg),
                    S_qq rebuilt exactly like step_v13_calibrate_and_export.py (8P_s1_s2_coexist).
  stage accept_s32  ONE frozen evaluation of the locked fusion on s32 (refuses to run twice).
  stage export      submission CSV (id1 rows copied from sub_v12_ultra_slot5.csv as the chain
                    does) + the chain's audit laws. NOTHING is uploaded.
  stage all         the three in order.

s31 leakage: s31_pre_stage3 is fully out-of-fold (v13), the HSL3 matrices have no parameter
fitted on s31/s32 (pool-local, label-free primitives), so only the scalars w / temp_scale see s31.

HSL3 inputs: --hsl3-val a_val.npz[,b_val.npz] --hsl3-test a_test.npz[,b_test.npz]
  (keys s31_<prim>, s32_<prim> [4000,400]; pub2_<prim>, priv2_<prim> [400,600], *_qids, *_cand_ids)
  --prims bal_blend[,mix_cb]   --combine mean (one averaged column, one w)
                               --combine separate (one column and one w per file x prim)
Everything is written to --out-dir (default runs/T1FUSE/routeA/<tag>/); S_qq caches go to
runs/T1FUSE/cache/. The team tree and the artifact files are only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from datetime import datetime
from types import SimpleNamespace

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"          # same cap as common_v3 (which forces 4 anyway)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # CPU only

import numpy as np  # noqa: E402

from aicup_go.paths import path as _layout_path  # noqa: E402  [refactor] data root = $AICUP_GO_ROOT (configs/paths.json)
HERE = _layout_path("t1fuse_dir")
PRESET = "8P_s1_s2_coexist"
W_GRID_REL = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50]
S32_DEFAULT_SING83 = 0.801232       # hard-coded in step_v13_calibrate_and_export.py L268
T0 = time.time()


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.1f}s] {msg}", flush=True)


def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def dump_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(_py(obj), f, indent=2)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reroot(path: str) -> str:
    """[repo] Paths recorded in lock json files are absolute paths of the original machine; map ".../runs/..." onto
    the current $AICUP_GO_ROOT when the recorded path does not exist (path handling only, see CHANGES.md)."""
    if os.path.exists(path) or "/runs/" not in path:
        return path
    return os.path.join(os.path.dirname(os.path.dirname(HERE)), path[path.index("/runs/") + 1:])


def zrow(s: np.ndarray) -> np.ndarray:
    """Identical to player_id.rerank.harness.zrow."""
    s = np.asarray(s, dtype=np.float32)
    return ((s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-9)).astype(np.float32)


# =============================================================================
# chain bridge
# =============================================================================
def bootstrap(root: str) -> SimpleNamespace:
    """Import the team modules through the shadow root (see make_root.py)."""
    root = os.path.abspath(os.path.expanduser(root))
    v13 = os.path.join(root, ".worktrees", "exp-stylov3-846k", "player_id", "stylov3")
    v12 = os.path.join(root, ".worktrees", "exp-v12-ultra", "player_id", "v12_ultra")
    assert os.path.isdir(v13) and os.path.isdir(v12), f"not a chain root: {root} (run make_root.py)"
    for p in (v12, v13):
        if p not in sys.path:
            sys.path.insert(0, p)
    import common_v3 as V3
    import step_v13_calibrate_and_export as SV13
    assert os.path.abspath(V3.REPO_ROOT) == root, (V3.REPO_ROOT, root)
    return SimpleNamespace(root=root, V3=V3, V12=V3.V12, C11=V3.C11, CV=V3.CV, CJ=V3.CJ, CQA=V3.CQA,
                           QAE=V3.V12.QAE, SV13=SV13, TEMP_GRID=list(SV13.TEMP_GRID))


def make_split(M, vg: np.ndarray, player: np.ndarray, seed: int, cache_npz: str | None) -> SimpleNamespace:
    """Same questions as harness.load_or_build_split (pools rebuilt from the seed), without the
    pillar matrices. Cross-checked against cacheNN.npz like the harness does."""
    from player_id.rerank.harness import build_pools_custom, SZ
    pools, _ = build_pools_custom(vg, player, seed, reps=8, nq=500, cand=10, sizes=SZ, maxcand=400, max_mult=0)
    ans = np.concatenate([p["ans"] for p in pools])
    sizes = np.concatenate([p["sizes"] for p in pools])
    pool = np.concatenate([np.full(500, i, dtype=np.int64) for i in range(8)])
    ans_player = np.concatenate([p["players"][p["ans"]] for p in pools])
    up = np.unique(ans_player)
    fold_of = dict(zip(np.random.default_rng(0).permutation(up), np.arange(len(up)) % 5))
    fold = np.array([fold_of[x] for x in ans_player], dtype=np.int64)
    checked = False
    if cache_npz and os.path.exists(cache_npz):
        C = np.load(cache_npz)
        assert (ans == C["ans"]).all(), f"seed {seed}: ans != {cache_npz}"
        assert (sizes == C["sizes"]).all(), f"seed {seed}: sizes != {cache_npz}"
        for k, v in (("ans_player", ans_player), ("fold", fold), ("pool", pool)):
            if k in C.files:
                assert np.array_equal(np.asarray(C[k]).astype(np.int64), np.asarray(v).astype(np.int64)), f"seed {seed}: {k} != cache"
        checked = True
    return SimpleNamespace(name=f"seed{seed}", pools=pools, ans=ans, sizes=sizes, pool=pool, ans_player=ans_player,
                           fold=fold, N=len(ans), n_cand=len(pools[0]["cand"]), cache_checked=checked)


def build_ctx(M, mode: str) -> SimpleNamespace:
    """Evaluator context with what CQA.eval_clean_split_with_fn / paired_vs_ref / the S_qq builder use:
       .assets, .splits[s31|s32], .l1[s31|s32].
       full : the chain's C11.ValClean600Evaluator() (needs every evaluator artifact, loads Layer 2)
       lite : ValAssets + pools rebuilt from the seeds + clean_sub_* (team file if present, else the
              chain's deterministic builder, in memory). Never writes into the root.
       mini : like lite but assets = games/player only (tests without embeddings; no S_qq rebuild)."""
    if mode == "full":
        ev = M.C11.ValClean600Evaluator()
        return SimpleNamespace(assets=ev.assets, splits=ev.splits, l1=ev.l1, ev=ev, mode=mode)
    from player_id.val_clean600 import benchmark as BM
    rc = BM.PATHS["rerank_cache"]
    if mode == "lite":
        from player_id.rerank.harness import ValAssets, SEQ_MODELS, l2norm
        if os.path.exists(os.path.join(rc, "plda_val.npz")) and os.path.exists(os.path.join(rc, "offs.npy")):
            assets = ValAssets(rc)                       # the chain's own loader
            say("ctx[lite] assets = harness.ValAssets")
        else:
            # plda_val.npz / offs.npy are not used by the S_qq builder: load only what
            # CJ.load_pillar_embs_val + V12.build_val_sqq_all_pools read (same arithmetic as ValAssets).
            meta = np.load(os.path.join(rc, "meta.npz"))
            vg = np.asarray(np.load(os.path.join(rc, "emb", "seqH_big_v2.npz"))["games"], dtype=np.int64)
            assert np.all(vg[:-1] < vg[1:])
            scol = (meta["color"] ^ (meta["hd"] >= 2)).astype(np.int8)
            E_seq = {}
            for m in SEQ_MODELS:
                e = np.load(os.path.join(rc, "emb", f"{m}.npz"))
                assert np.array_equal(np.asarray(e["games"]), vg), f"emb/{m}.npz games != seqH_big_v2 games"
                E_seq[m] = l2norm(e["emb"].astype(np.float32))
            eA = np.load(os.path.join(rc, "emb", "valemb_A_large.npz"))
            assert np.array_equal(np.asarray(eA["games"]), vg), "valemb_A_large games != seqH_big_v2 games"
            assets = SimpleNamespace(vg=vg, player=meta["player"], scol=scol, g_scol=scol[vg], E_seq=E_seq,
                                     E_A=l2norm(eA["emb"].astype(np.float32)), loc=lambda g, _vg=vg: np.searchsorted(_vg, g))
            say("ctx[lite] assets = reduced loader (plda_val.npz / offs.npy absent; they are not needed for S_qq)")
    else:
        meta = np.load(os.path.join(rc, "meta.npz"))
        vg = np.asarray(np.load(os.path.join(rc, "emb", "seqH_big_v2.npz"))["games"], dtype=np.int64)
        assert np.all(vg[:-1] < vg[1:])
        assets = SimpleNamespace(vg=vg, player=meta["player"], loc=lambda g, _vg=vg: np.searchsorted(_vg, g))
    splits, l1 = {}, {}
    for sn, seed, l1seed in (("s31", 31, BM.SEED_L1_S31), ("s32", 32, BM.SEED_L1_S32)):
        splits[sn] = make_split(M, assets.vg, assets.player, seed, os.path.join(rc, f"cache{seed}.npz"))
        team_p = os.path.join(BM.CACHE_DIR, f"clean_sub_{sn}.npz")
        if os.path.exists(team_p):
            l1[sn] = BM.load_layer1(team_p)
            src = team_p
        else:
            l1[sn] = BM.build_layer1_clean_subpools(assets, splits[sn], l1seed)
            src = "rebuilt in memory (build_layer1_clean_subpools)"
        say(f"ctx[{mode}] {sn}: N={splits[sn].N} cache_checked={splits[sn].cache_checked} | clean_sub <- {src} | "
            + ", ".join(f"{k}={len(v['global_q_idx'])}q/{len(v['base_pool'])}sub" for k, v in l1[sn].items()))
    return SimpleNamespace(assets=assets, splits=splits, l1=l1, ev=None, mode=mode)


def get_sqq(M, ctx, which: str, mode: str, cache_dir: str):
    """S_qq for 's31' / 's32' (list of 8 dicts) or 'test' (dict pub2/priv2).
       rebuild  : exactly step_v13_calibrate_and_export.py L132-136 / L230-237 (cached float32)
       npz:PATH : a saved V12.save_sqq_npz file (e.g. _tmp_v3_sqq.npz)
       none     : no S_qq (QA-ebBP then runs without twin gating; tests only)"""
    if mode == "none":
        return None
    if mode.startswith("npz:"):
        s31, s32, test = M.V12.load_sqq_npz(mode[4:])
        return dict(s31=s31, s32=s32, test=test)[which]
    assert mode == "rebuild", mode
    os.makedirs(cache_dir, exist_ok=True)
    cp = os.path.join(cache_dir, f"sqq_{PRESET}_{which}.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        if which == "test":
            return {pn: {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(pn + "__")} for pn in ("pub2", "priv2")}
        return [{k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(f"p{pi}__")} for pi in range(8)]
    assert which == "test" or ctx.mode != "mini", "S_qq rebuild needs the embedding assets (use --evaluator lite|full)"
    M.V12.register_v12_joint_presets()
    t = time.time()
    if which == "test":
        emb = M.V12.load_emb_bundle_v12_test(g2a_s2_dir=M.V12.DEFAULT_G2A_S2_DIR)
        out = M.V12.build_test_sqq_all_pools(emb, preset_name=PRESET)
        payload = {f"{pn}__{k}": v.astype(np.float32) for pn, d in out.items() for k, v in d.items()}
    else:
        emb = M.V12.load_emb_bundle_v12_val(ctx.assets, g2a_s2_dir=M.V12.DEFAULT_G2A_S2_DIR)
        out = M.V12.build_val_sqq_all_pools(ctx.assets, ctx.splits[which], emb, preset_name=PRESET)
        payload = {f"p{pi}__{k}": v.astype(np.float32) for pi, d in enumerate(out) for k, v in d.items()}
    del emb
    np.savez_compressed(cp, **payload)
    say(f"S_qq[{which}] rebuilt in {time.time() - t:.1f}s -> {cp}")
    return out


# =============================================================================
# HSL3 columns
# =============================================================================
def load_hsl3(val_files: list[str], test_files: list[str], prims: list[str], combine: str) -> dict:
    """-> dict(names=[..], val={s31:[H..], s32:[H..]}, test={pub2:[H..], priv2:[H..]}, ids={pn:(qids,cids)}, files=..)
    Every H is float32, row-z-scored. combine=mean: one column = zrow(mean of the z-scored matrices)."""
    assert combine in ("mean", "separate")
    assert len(val_files) >= 1 and (not test_files or len(test_files) == len(val_files)), "need one test file per val file"
    val = {sn: [] for sn in ("s31", "s32")}
    test = {pn: [] for pn in ("pub2", "priv2")}
    ids, names = {}, []
    tags = [os.path.basename(f).replace("_val.npz", "").replace(".npz", "") for f in val_files]
    for fi, vf in enumerate(val_files):
        vz = np.load(vf)
        tz = np.load(test_files[fi]) if test_files else None
        if tz is not None:
            ttag = os.path.basename(test_files[fi]).replace("_test.npz", "").replace(".npz", "")
            assert ttag == tags[fi], f"val/test file order mismatch: {tags[fi]} vs {ttag}"
        for pr in prims:
            names.append(f"hsl3:{tags[fi]}:{pr}")
            for sn in val:
                a = vz[f"{sn}_{pr}"]
                assert a.shape == (4000, 400) and np.isfinite(a).all(), f"{vf}:{sn}_{pr} bad {a.shape}"
                val[sn].append(zrow(a))
            if tz is not None:
                for pn in test:
                    a = tz[f"{pn}_{pr}"]
                    assert a.shape == (400, 600) and np.isfinite(a).all(), f"{test_files[fi]}:{pn}_{pr} bad {a.shape}"
                    test[pn].append(zrow(a))
                    cur = (tz[f"{pn}_qids"], tz[f"{pn}_cand_ids"])
                    if pn in ids:
                        assert np.array_equal(ids[pn][0], cur[0]) and np.array_equal(ids[pn][1], cur[1]), "HSL3 test files disagree on ids"
                    ids[pn] = cur
    if combine == "mean":
        names = ["hsl3:mean(" + "+".join(n[5:] for n in names) + ")"]
        val = {sn: [zrow(np.mean(v, axis=0))] for sn, v in val.items()}
        test = {pn: ([zrow(np.mean(v, axis=0))] if v else []) for pn, v in test.items()}
    return dict(names=names, val=val, test=test, ids=ids, combine=combine, prims=list(prims),
                files=dict(val=[os.path.abspath(f) for f in val_files], test=[os.path.abspath(f) for f in test_files]),
                sha256={os.path.basename(f): sha256_file(f) for f in list(val_files) + list(test_files)})


def fuse(S_pre: np.ndarray, H_list: list[np.ndarray], w_abs: list[float]) -> np.ndarray:
    """S' = S_pre + sum_j w_j * H_j  (float32, like the chain's matrices)."""
    S = np.asarray(S_pre, dtype=np.float32).copy()
    assert len(H_list) == len(w_abs)
    for H, w in zip(H_list, w_abs):
        if w != 0.0:
            assert H.shape == S.shape, (H.shape, S.shape)
            S += np.float32(w) * H
    return S


# =============================================================================
# core: s31 lock
# =============================================================================
def eval_split(M, ctx, sn: str, S: np.ndarray, ts: float, qa_cfg: dict, sqq):
    fn = lambda Ssub, c, _ts=ts: M.SV13._apply_qa_with_temp_scale(Ssub, _ts, qa_cfg, c.get("S_qq_dict"))  # noqa: E731
    res = M.CQA.eval_clean_split_with_fn(ctx, sn, S, fn, S_qq_by_base_pool=sqq)
    return res, M.CQA.summarize_eval(res)


def _obj(sm: dict) -> float:
    return round(float(sm["sing83"] + 0.25 * sm["mean3"]), 6)


_PF = {}


def _pf_eval(key):
    """one (w_rel, temp) grid point in a forked worker (prefetch for the 1-column joint grid)."""
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    g = _PF
    w_abs = [float(w) * g["row_std"] for w in key[0]]
    S = fuse(g["S31"], g["H_list"], w_abs)
    res, sm = eval_split(g["M"], g["ctx"], "s31", S, key[1], g["qa_cfg"], g["sqq31"])
    return key, res, sm, float(g["M"].CV.rr(S, g["s31"].ans).mean())


def core_lock_s31(M, ctx, S31, H_list, names, qa_cfg, sqq31, *, w_grid_rel=None, temp_grid=None, temp_mode="joint",
                  passes=2, min_gain=0.0, parity_ref=None, v13_locked_ts=None) -> dict:
    """Lock (w, temp_scale) on s31 only. parity_ref = rerank_s31_locked_k50a.json['locked_ensemble']['s31_qa_ebbp']
    (asserted at w=0, ts=1.00 like the chain); v13_locked_ts = value from v13_s31_temp_calibration.json (asserted)."""
    w_grid_rel = list(W_GRID_REL if w_grid_rel is None else w_grid_rel)
    temp_grid = list(M.TEMP_GRID if temp_grid is None else temp_grid)
    assert any(abs(t - 1.0) < 1e-9 for t in temp_grid), "temp grid must contain 1.00"
    s31 = ctx.splits["s31"]
    S31 = np.asarray(S31, dtype=np.float32)
    assert S31.shape == (4000, 400) and np.isfinite(S31).all()
    C = len(H_list)
    row_std = float(S31.std(axis=1).mean())
    orig_base = float(M.CV.rr(S31, s31.ans).mean())
    say(f"s31_pre_stage3: orig_s31_no_em={orig_base:.6f} row_std_mean={row_std:.4f} | HSL3 columns={names}")
    for nm, H in zip(names, H_list):
        say(f"   {nm}: standalone s31 rr={float(M.CV.rr(H, s31.ans).mean()):.6f} "
            f"corr(z(S_pre),H)={float(np.corrcoef(zrow(S31).ravel(), H.ravel())[0, 1]):.4f}")

    evals: dict[tuple, dict] = {}
    order: list[dict] = []
    base_ref: dict = {}

    def finalize(r: dict) -> None:
        """paired stats vs the v13 baseline, then drop the per-question vectors."""
        if "_res" not in r or "res" not in base_ref:
            return
        if r is base_ref["row"]:
            r.update(delta_sing83_vs_v13=0.0, cz_sing83_vs_v13=0.0, delta_mean3_vs_v13=0.0)
        else:
            p = M.CQA.paired_vs_ref(ctx, "s31", r["_res"], base_ref["res"])
            r.update(delta_sing83_vs_v13=p["sing83"]["d"], cz_sing83_vs_v13=p["sing83"]["cz"], delta_mean3_vs_v13=p["mean3_d"])
        r.pop("_res")

    def run(w_rel: tuple, ts: float) -> dict:
        key = (tuple(round(float(w), 6) for w in w_rel), round(float(ts), 6))
        if key in evals:
            return evals[key]
        w_abs = [float(w) * row_std for w in key[0]]
        if key in pre:
            res, sm, orr = pre[key]
        else:
            S = fuse(S31, H_list, w_abs)
            res, sm = eval_split(M, ctx, "s31", S, ts, qa_cfg, sqq31)
            orr = float(M.CV.rr(S, s31.ans).mean())
        row = dict(w_rel=list(key[0]), w_abs=[round(w, 6) for w in w_abs], temp_scale=key[1],
                   orig_s31_no_em=round(orr, 6), **sm, obj_s31=_obj(sm))
        evals[key] = row
        order.append(row)
        row["_res"] = res
        finalize(row)
        return row

    pre: dict = {}
    NW = int(os.environ.get("FUSE_WORKERS", "1"))
    if NW > 1 and temp_mode == "joint" and C == 1:
        keys = [((0.0,), round(float(t), 6)) for t in temp_grid] + [((round(float(w), 6),), round(float(t), 6)) for w in w_grid_rel for t in temp_grid]
        keys = list(dict.fromkeys(keys))
        _PF.update(S31=S31, H_list=H_list, row_std=row_std, M=M, ctx=ctx, qa_cfg=qa_cfg, sqq31=sqq31, s31=s31)
        import multiprocessing as mp
        with mp.get_context("fork").Pool(NW) as pool:
            for k_, res_, sm_, orr_ in pool.imap_unordered(_pf_eval, keys):
                pre[k_] = (res_, sm_, orr_)
        say(f"prefetched {len(pre)} grid points with {NW} workers")
    zero = tuple([0.0] * C)

    def prefetch(cands):
        """evaluate the not-yet-seen (w_rel, ts) points in parallel (fork pool); results land in pre[]."""
        ks = [(tuple(round(float(w), 6) for w in wr), round(float(t), 6)) for wr, t in cands]
        ks = [k for k in dict.fromkeys(ks) if k not in pre and k not in evals]
        if NW <= 1 or not ks:
            return
        _PF.update(S31=S31, H_list=H_list, row_std=row_std, M=M, ctx=ctx, qa_cfg=qa_cfg, sqq31=sqq31, s31=s31)
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(NW, len(ks))) as pool:
            for k_, res_, sm_, orr_ in pool.imap_unordered(_pf_eval, ks):
                pre[k_] = (res_, sm_, orr_)
        say(f"prefetched {len(ks)} points with {NW} workers")

    if C > 1:
        prefetch([(zero, t) for t in temp_grid])
    # 1. unmodified v13 over the chain's temperature grid (= the chain's own calibration)
    base_rows = [run(zero, ts) for ts in temp_grid]
    r1 = next(r for r in base_rows if abs(r["temp_scale"] - 1.0) < 1e-9)
    parity = dict(checked=False)
    if parity_ref is not None:
        print(f"parity s31 sing83 {r1['sing83']:.6f} vs {parity_ref['sing83']:.6f} mean3 {r1['mean3']:.6f} vs {parity_ref['mean3']:.6f}", flush=True)
        assert abs(r1["sing83"] - parity_ref["sing83"]) < 5e-5, f"s31 parity mismatch: {r1['sing83']} vs {parity_ref['sing83']}"
        assert abs(r1["mean3"] - parity_ref["mean3"]) < 5e-5, f"s31 mean3 parity mismatch: {r1['mean3']} vs {parity_ref['mean3']}"
        parity = dict(checked=True, sing83=r1["sing83"], mean3=r1["mean3"])
        say(f"[s31 PARITY PASS] w=0 ts=1.00: sing83={r1['sing83']:.6f} mean3={r1['mean3']:.6f}")
    else:
        say("[s31 parity NOT checked] no rerank_s31_locked_k50a.json reference given")

    def safe(r):
        return bool(r["sing100"] >= r1["sing100"] - 0.0005 and r["clean_max"] >= r1["clean_max"] - 0.0005)

    def pick(rows):
        sr = [r for r in rows if safe(r)]
        return max(sr if sr else rows, key=lambda r: (r["obj_s31"], r["sing83"], r["mean3"]))   # first max wins ties

    base_best = pick(base_rows)
    if v13_locked_ts is not None:
        assert abs(base_best["temp_scale"] - float(v13_locked_ts)) < 1e-9, (
            f"re-derived v13 temp_scale {base_best['temp_scale']} != v13_s31_temp_calibration.json {v13_locked_ts}")
    ts_v13 = float(base_best["temp_scale"] if v13_locked_ts is None else v13_locked_ts)
    base = next(r for r in base_rows if abs(r["temp_scale"] - ts_v13) < 1e-9)
    say(f"v13 baseline on s31 (w=0, ts={ts_v13:.2f}): sing83={base['sing83']:.6f} mean3={base['mean3']:.6f} "
        f"sing100={base['sing100']:.6f} cmax={base['clean_max']:.6f} obj={base['obj_s31']:.6f}")

    # 2. coordinate sweeps over w_j (x temperature); with one column this is the full 2-D grid
    base_ref.update(row=base, res=base["_res"])
    for r in base_rows:
        finalize(r)
    cur_w, cur_ts = list(zero), ts_v13
    for ps in range(passes if C > 1 else 1):
        for j in range(C):
            if C > 1 and temp_mode == "joint":
                prefetch([(tuple(cur_w[:j] + [wj] + cur_w[j + 1:]), t) for wj in w_grid_rel for t in temp_grid])
            for wj in w_grid_rel:
                w_try = list(cur_w)
                w_try[j] = wj
                for ts in (temp_grid if temp_mode == "joint" else [cur_ts]):
                    run(tuple(w_try), ts)
            if temp_mode != "joint":
                b = pick(order)
                for ts in temp_grid:
                    run(tuple(b["w_rel"]), ts)
            b = pick(order)
            cur_w, cur_ts = list(b["w_rel"]), float(b["temp_scale"])
            say(f"  pass {ps + 1} col {j} ({names[j]}): best so far w_rel={cur_w} ts={cur_ts:.2f} "
                f"sing83={b['sing83']:.6f} mean3={b['mean3']:.6f} obj={b['obj_s31']:.6f} ({len(order)} evals)")
    best = pick(order)
    gain = round(best["obj_s31"] - base["obj_s31"], 6)
    if gain < float(min_gain) or all(abs(w) < 1e-12 for w in best["w_rel"]) and abs(best["temp_scale"] - ts_v13) < 1e-9:
        if gain < float(min_gain):
            say(f"s31 gain {gain:+.6f} < min_gain {min_gain}: locking the unmodified v13 (w=0)")
        best = base
    for r in order:
        r["safe_s100_cmax"] = safe(r)
    rows_out = [dict(r) for r in order]
    b = dict(best)
    say(f"LOCKED on s31: w_rel={b['w_rel']} (w_abs={b['w_abs']}) temp_scale={b['temp_scale']:.2f} | sing83={b['sing83']:.6f} "
        f"(d={b['delta_sing83_vs_v13']:+.6f}, cz={b['cz_sing83_vs_v13']:+.2f}) mean3={b['mean3']:.6f} "
        f"(d={b['delta_mean3_vs_v13']:+.6f}) obj gain={b['obj_s31'] - base['obj_s31']:+.6f}")
    return dict(
        generated_at=datetime.now().astimezone().isoformat(), s32_touched=False, columns=list(names),
        s31_row_std_mean=row_std, w_grid_rel=w_grid_rel, temp_grid=temp_grid, temp_mode=temp_mode, min_gain=min_gain,
        selection_rule="maximize (sing83 + 0.25*mean3) on clean_sub_s31 s.t. sing100 & clean_max >= (w=0, ts=1.00) - 0.0005; ties -> earlier (smaller w) row",
        s31_parity=parity, v13_locked_temp_scale=ts_v13,
        v13_baseline_s31=dict(base),
        locked=b, locked_w_abs=[float(w) * row_std for w in b["w_rel"]], locked_temp_scale=float(b["temp_scale"]),
        n_evals=len(rows_out), s31_results=rows_out,
    )


# =============================================================================
# core: one frozen s32 evaluation
# =============================================================================
def core_accept_s32(M, ctx, S32, H_list, lock: dict, qa_cfg, sqq32, *, parity=True) -> dict:
    s32 = ctx.splits["s32"]
    S32 = np.asarray(S32, dtype=np.float32)
    assert S32.shape == (4000, 400) and np.isfinite(S32).all()
    w_abs, ts_lock, ts_v13 = lock["locked_w_abs"], float(lock["locked_temp_scale"]), float(lock["v13_locked_temp_scale"])
    res_def, sum_def = eval_split(M, ctx, "s32", S32, 1.00, qa_cfg, sqq32)
    if parity:
        say(f"s32 default sing83 {sum_def['sing83']:.6f} vs team {S32_DEFAULT_SING83:.6f} (diff {sum_def['sing83'] - S32_DEFAULT_SING83:+.6f}; S_qq(s32) from the exp-bp-grid cache)")
        assert abs(sum_def["sing83"] - S32_DEFAULT_SING83) < 1e-3, f"s32 default parity mismatch: {sum_def['sing83']}"
        say(f"[s32 PARITY PASS] unmodified v13, ts=1.00: sing83={sum_def['sing83']:.6f}")
    if abs(ts_v13 - 1.0) < 1e-9:
        res_v13, sum_v13 = res_def, sum_def
    else:
        res_v13, sum_v13 = eval_split(M, ctx, "s32", S32, ts_v13, qa_cfg, sqq32)
    S32f = fuse(S32, H_list, w_abs)
    res_f, sum_f = eval_split(M, ctx, "s32", S32f, ts_lock, qa_cfg, sqq32)      # the ONE frozen look
    orig_v13 = float(M.CV.rr(S32, s32.ans).mean())
    orig_f = float(M.CV.rr(S32f, s32.ans).mean())
    paired = M.CQA.paired_vs_ref(ctx, "s32", res_f, res_v13)
    SV = M.SV13
    changed = any(abs(w) > 1e-12 for w in w_abs) or abs(ts_lock - ts_v13) > 1e-9
    gates = dict(
        sing83_or_mean3_ge_v13=bool(sum_f["sing83"] >= sum_v13["sing83"] or sum_f["mean3"] >= sum_v13["mean3"]),
        sing100_safe_vs_v13=bool(sum_f["sing100"] >= sum_v13["sing100"] - 0.0010),
        clean_max_safe_vs_v13=bool(sum_f["clean_max"] >= sum_v13["clean_max"] - 0.0010),
        orig_s32_safe_vs_v13=bool(orig_f >= orig_v13 - 0.0005),
    )
    info_gates = dict(
        orig_s32_gt_v12_ultra=bool(orig_f > SV.V12_REF_ORIG_S32),
        qa_sing83_ge_v12_ultra=bool(sum_f["sing83"] >= SV.V12_REF_SING83),
        qa_mean3_ge_v12_ultra=bool(sum_f["mean3"] >= SV.V12_REF_MEAN3),
        qa_sing100_safe_vs_v12=bool(sum_f["sing100"] >= SV.V12_REF_SING100 - 0.0010),
        qa_clean_max_safe_vs_v12=bool(sum_f["clean_max"] >= SV.V12_REF_CLEAN_MAX - 0.0010),
    )
    verdict = "NO-CHANGE" if not changed else ("GO" if all(gates.values()) else "NO-GO")
    for tag, sm, og in (("v13 ts=1.00", sum_def, orig_v13), (f"v13 ts={ts_v13:.2f}", sum_v13, orig_v13), (f"FUSED ts={ts_lock:.2f}", sum_f, orig_f)):
        say(f"[s32 {tag:15s}] orig={og:.6f} sing83={sm['sing83']:.6f} sing78={sm['sing78']:.6f} sing100={sm['sing100']:.6f} "
            f"mean3={sm['mean3']:.6f} cmax={sm['clean_max']:.6f} top1={sm['top1_sing83']:.6f}")
    say(f"[s32 FUSED vs v13] sing83 d={paired['sing83']['d']:+.6f} (cz={paired['sing83']['cz']:+.2f}) mean3 d={paired['mean3_d']:+.6f} "
        f"orig d={orig_f - orig_v13:+.6f} | verdict={verdict} gates={gates}")
    return dict(
        generated_at=datetime.now().astimezone().isoformat(), locked_w_rel=lock["locked"]["w_rel"], locked_w_abs=w_abs,
        locked_temp_scale=ts_lock, v13_locked_temp_scale=ts_v13, columns=lock["columns"], s32_parity_checked=bool(parity),
        v13_s32_default_ts1=dict(sum_def, orig_s32_no_em=round(orig_v13, 6)),
        v13_s32_locked=dict(sum_v13, orig_s32_no_em=round(orig_v13, 6)),
        fused_s32=dict(sum_f, orig_s32_no_em=round(orig_f, 6)),
        deltas_vs_v13={k: round(sum_f[k] - sum_v13[k], 6) for k in sum_f} | dict(orig_s32_no_em=round(orig_f - orig_v13, 6)),
        paired_vs_v13=paired, gates=gates, info_gates_vs_v12_ultra=info_gates, verdict=verdict,
    )


# =============================================================================
# core: CSV export + the chain's audit laws (step_v13_calibrate_and_export.py L373-560)
# =============================================================================
def core_export(M, out_dir: str, csv_name: str, T: dict, tz, H_test: dict, hsl3_ids: dict, w_abs: list, ts: float,
                qa_cfg: dict, sqq_test, refs: dict, v11_test_ref: dict | None = None, *, strict=True, extra: dict | None = None) -> dict:
    """tz: mapping with {pn}_pre_stage3 / {pn}_qids / {pn}_cand_ids (stylo_v3_fused_k50a_test_scores.npz).
    refs: dict of DataFrames; 'v12' is mandatory (id1 rows and row order are copied from it, as in the chain);
    optional 'v11', 'online14', 'v13'. strict=False relaxes only the flip-count sanity bound (synthetic tests)."""
    import pandas as pd
    SV = M.SV13
    os.makedirs(out_dir, exist_ok=True)
    cols = ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]
    ref_v12 = refs["v12"]
    ref_idx = {k: v.set_index("question_id") for k, v in refs.items()}
    is_id1 = np.array([q.startswith("pub_q_") or q.startswith("priv_q_") for q in ref_v12.question_id.values])
    assert int(is_id1.sum()) == 800
    for k, df in refs.items():
        assert list(df.columns) == cols, f"ref {k}: bad columns"
        assert (df.question_id.values == ref_v12.question_id.values).all(), f"ref {k}: question order differs from v12"
        assert (df.values[is_id1] == ref_v12.values[is_id1]).all(), f"ref {k}: id1 rows differ from v12_ultra!"
    sqq_test = sqq_test or {}

    def run_once(w_use, ts_use):
        rows, mats, diags = [], {}, {}
        for p in T["pools"]:
            pname = p["name"]
            if p["kind"] == "id1":
                for qid, _ in p["q"]:
                    rows.append([qid] + ref_idx["v12"].loc[qid].tolist())
                continue
            assert p["kind"] == "id2" and pname in ("pub2", "priv2")
            qids_t = [qid for qid, _ in p["q"]]
            cids_t = list(p["cand_ids"])
            assert list(np.asarray(tz[f"{pname}_qids"]).tolist()) == qids_t, f"{pname}_qids mismatch (v13 test scores)!"
            assert list(np.asarray(tz[f"{pname}_cand_ids"]).tolist()) == cids_t, f"{pname}_cand_ids mismatch (v13 test scores)!"
            if any(abs(w) > 0 for w in w_use):
                assert list(np.asarray(hsl3_ids[pname][0]).tolist()) == qids_t, f"{pname}_qids mismatch (HSL3)!"
                assert list(np.asarray(hsl3_ids[pname][1]).tolist()) == cids_t, f"{pname}_cand_ids mismatch (HSL3)!"
            S_pre = np.asarray(tz[f"{pname}_pre_stage3"]).astype(np.float32)
            assert S_pre.shape == (400, 600) and np.isfinite(S_pre).all(), f"bad pre_stage3 in {pname}"
            S_in = fuse(S_pre, H_test[pname], w_use) if any(abs(w) > 0 for w in w_use) else S_pre
            S_fin, diag = SV._apply_qa_with_temp_scale(S_in, ts_use, qa_cfg, sqq_test.get(pname), return_diag=True)
            S_fin = S_fin.astype(np.float32)
            assert np.isfinite(S_fin).all(), f"Non-finite post_stage3 in {pname}!"
            mats[pname], diags[pname] = S_fin, diag
            top5 = np.argsort(-S_fin.astype(np.float64), axis=1, kind="mergesort")[:, :5]
            for (qid, _), tt in zip(p["q"], top5):
                assert all(cids_t[j].split("_p_")[0] == qid.split("_q_")[0] for j in tt)
                rows.append([qid] + [cids_t[j] for j in tt])
        df = pd.DataFrame(rows, columns=cols)
        return df.set_index("question_id").loc[ref_v12.question_id.values].reset_index(), mats, diags

    # optional end-to-end parity: the unmodified v13 matrices must reproduce the v13 CSV
    repro = None
    if extra and extra.get("v13_locked_ts") is not None and "v13" in refs:
        df0, _, _ = run_once([0.0] * len(w_abs), float(extra["v13_locked_ts"]))
        n_diff = int((df0.values != refs["v13"].values).any(axis=1).sum())
        repro = dict(rows_differing_from_sub_v13=n_diff, temp_scale=float(extra["v13_locked_ts"]))
        say(f"[v13 CSV reproduction] rows differing from sub_v13_stylov3_slot1.csv: {n_diff}/1600")
        if strict:
            assert n_diff == 0, f"unmodified v13 does not reproduce its own CSV ({n_diff} rows differ): S_qq / cfg / temp mismatch"

    # Law 6: two independent runs -> det_diff == 0 and identical SHA256
    df1, mats1, diags1 = run_once(w_abs, ts)
    df2, mats2, _ = run_once(w_abs, ts)
    det_diff = max(float(np.max(np.abs(mats1[pn] - mats2[pn]))) for pn in ("pub2", "priv2"))
    assert det_diff == 0.0, f"Law 6 determinism failure: det_diff={det_diff}"
    csv_path = os.path.join(out_dir, csv_name)
    tmp_p2 = os.path.join(out_dir, "_tmp_det_check.csv")
    df1.to_csv(csv_path, index=False)
    df2.to_csv(tmp_p2, index=False)
    sha1, sha2 = sha256_file(csv_path), sha256_file(tmp_p2)
    os.remove(tmp_p2)
    assert sha1 == sha2, "Law 6 SHA256 mismatch"

    sub = pd.read_csv(csv_path)
    with open(csv_path, "r", encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    # Law 1
    assert n_lines == 1601 and len(sub) == 1600, f"Law 1 failed: {n_lines} lines"
    assert list(sub.columns) == cols
    assert (sub.question_id.values == ref_v12.question_id.values).all()
    # Law 2: id1 800/800 identical to every reference, no top-1 collision inside an id1 pool
    for k, df in refs.items():
        assert (sub.values[is_id1] == df.values[is_id1]).all(), f"Law 2 id1 vs {k} mismatch!"
    for pref in ("pub_q_", "priv_q_"):
        m = np.array([q.startswith(pref) for q in sub.question_id.values])
        assert int(m.sum()) == 400
        assert len(set(sub.loc[m, "top_1"].tolist())) == 400, f"Law 2 id1 collision in {pref}!"
    # Law 3
    assert not sub.isna().any().any(), "Law 3 NaN found!"
    for _, r in sub.iterrows():
        vals = [r["top_1"], r["top_2"], r["top_3"], r["top_4"], r["top_5"]]
        assert len(set(vals)) == 5, f"Law 3 duplicate top5 in {r['question_id']}"
        assert all(isinstance(v, str) and len(v) > 0 for v in vals)
    # Laws 4 & 5
    sub_idx = sub.set_index("question_id")
    pool_audits = {}
    for p in T["pools"]:
        if p["kind"] != "id2":
            continue
        pname = p["name"]
        cids = list(p["cand_ids"])
        cset = set(cids)
        qids = [qid for qid, _ in p["q"]]
        qlens = np.array([len(g) for _, g in p["q"]], dtype=np.int32)
        S_fin = mats1[pname]
        t5 = np.argsort(-S_fin.astype(np.float64), axis=1, kind="mergesort")[:, :5]
        sv = sub_idx.loc[qids].values
        for qi in range(len(qids)):
            exp_ids = [cids[j] for j in t5[qi]]
            assert list(sv[qi]) == exp_ids, f"Law 3 {pname} row {qi} CSV != argmax!"
            assert all(x in cset for x in exp_ids)
        S_pre = np.asarray(tz[f"{pname}_pre_stage3"]).astype(np.float32)
        S_in = fuse(S_pre, H_test[pname], w_abs) if any(abs(w) > 0 for w in w_abs) else S_pre
        health = M.CJ.distribution_health_audit(S_fin, S_v9=(v11_test_ref or {}).get(pname))
        col_stats = M.V12.estimate_pool_collision_stats((S_in.astype(np.float64) * ts).astype(np.float32))
        flips = {k: SV._flip_stats_vs_csv(sub_idx, ref_idx[k], qids, qlens) for k in refs}
        changed = any(abs(w) > 0 for w in w_abs)
        if strict:
            assert 0 < flips["v12"]["top1_flips"] < 200, f"Law 5 abnormal flips vs v12_ultra in {pname}: {flips['v12']}"
            if "v13" in flips:
                assert flips["v13"]["top1_flips"] < 200, f"abnormal flips vs v13 in {pname}: {flips['v13']}"
        pool_audits[pname] = dict(
            shape=list(S_fin.shape), finite=True, det_diff=0.0, changed_vs_v13_inputs=changed,
            row_std_pre_stage3=round(float(S_pre.std(axis=1).mean()), 4), row_std_fused=round(float(S_in.std(axis=1).mean()), 4),
            input_collision_stats=col_stats, qa_ebbp_diag=diags1[pname], health=health,
            **{f"flips_vs_{k}": v for k, v in flips.items()},
        )
        say(f"  [{pname}] distinct_top1={health.get('distinct_top1')} | " +
            " | ".join(f"flips vs {k}={v['top1_flips']} ({v['top1_flip_pct']}%)" for k, v in flips.items()) + f" | diag={diags1[pname]}")
    # Law 7: no temp files left in our output dir
    tmp_left = [f for f in os.listdir(out_dir) if f.startswith("_tmp_")]
    assert len(tmp_left) == 0, f"Law 7 temp files left behind: {tmp_left}"
    audit = dict(
        generated_at=datetime.now().astimezone().isoformat(), version="t1fuse_routeA_late_fusion", locked_w_abs=list(w_abs),
        locked_temp_scale=float(ts), csv_path=os.path.abspath(csv_path), csv_bytes=os.path.getsize(csv_path), csv_sha256=sha1,
        lines=n_lines, data_rows=len(sub), columns=list(sub.columns), id1_rows_copied_from="sub_v12_ultra_slot5.csv (chain behaviour)",
        refs_checked=sorted(refs), law1_1601_lines_exact_order=True, law2_id1_800_exact_match_all_refs=True, law2_id1_collisions=0,
        law3_id2_800_legal_unique_0nan_argmax_match=True, law4_law5_pools=pool_audits, law5_flip_bounds_enforced=bool(strict),
        law6_determinism_det_diff=det_diff, law6_sha256_identical=True, law7_tmp_files_remaining=tmp_left,
        v13_csv_reproduction=repro, all_laws_passed=True, aidea_uploaded=False,
    )
    say(f"ALL AUDIT LAWS PASSED: {csv_path} ({audit['csv_bytes']} bytes, 1601 lines) sha256={sha1}")
    return audit


# =============================================================================
# stage wrappers (disk)
# =============================================================================
def _paths(M) -> dict:
    SV, V12, C11 = M.SV13, M.V12, M.C11
    return dict(
        val=SV.VAL_SCORES_PATH, test=SV.TEST_SCORES_PATH, cal=SV.CAL_JSON_PATH,
        rerank=os.path.join(M.V3.OUT_DIR, "rerank_s31_locked_k50a.json"), v13_csv=SV.CSV_OUT_PATH,
        v12_csv=SV.V12_ULTRA_CSV, v11_csv=V12.ONLINE_V11_S1_CSV, o14_csv=V12.ONLINE_14_EBBP_CSV,
        test_pkl=os.path.join(C11.PATHS["v7_cache"], "test.pkl"), v11_art=C11.PATHS["v11_art"],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["lock_s31", "accept_s32", "export", "all"], required=True)
    ap.add_argument("--root", default=os.path.join(HERE, "root"))
    ap.add_argument("--hsl3-val", required=True, help="comma-separated *_val.npz")
    ap.add_argument("--hsl3-test", default="", help="comma-separated *_test.npz (same order); needed for export")
    ap.add_argument("--prims", default="bal_blend")
    ap.add_argument("--combine", choices=["mean", "separate"], default="mean")
    ap.add_argument("--tag", default="hsl3")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--evaluator", choices=["lite", "full"], default="lite")
    ap.add_argument("--sqq", default="rebuild", help="rebuild | npz:PATH")
    ap.add_argument("--w-grid", default=None, help="comma list, in units of the mean row std of s31_pre_stage3")
    ap.add_argument("--temp-mode", choices=["joint", "fixed"], default="joint")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--min-gain", type=float, default=0.0, help="minimum s31 objective gain over v13 to accept a fusion")
    ap.add_argument("--no-parity", action="store_true", help="skip the v13 parity asserts (debug only; never for a real run)")
    ap.add_argument("--force-s32", action="store_true", help="allow a second s32 evaluation in this out-dir (breaks one-shot)")
    ap.add_argument("--export-on-nogo", action="store_true", help="write the CSV (prefixed NOGO_) although s32 did not pass")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir or os.path.join(HERE, "routeA", args.tag))
    cache_dir = os.path.join(HERE, "cache")
    os.makedirs(out_dir, exist_ok=True)
    lock_p, s32_p, state_p = (os.path.join(out_dir, n) for n in ("lock_s31.json", "accept_s32.json", "state.json"))
    M = bootstrap(args.root)
    P = _paths(M)
    vfiles = [f for f in args.hsl3_val.split(",") if f]
    tfiles = [f for f in args.hsl3_test.split(",") if f]
    prims = [p for p in args.prims.split(",") if p]
    hs = load_hsl3(vfiles, tfiles, prims, args.combine)
    say(f"stage={args.stage} out_dir={out_dir} | HSL3 columns={hs['names']} | torch threads={__import__('torch').get_num_threads()}")
    qa_cfg = M.V12.load_locked_qa_ebbp_cfg()
    say(f"locked QA-ebBP cfg: {qa_cfg}")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    ctx = None
    stages = ["lock_s31", "accept_s32", "export"] if args.stage == "all" else [args.stage]

    if "lock_s31" in stages:
        assert not state.get("s32_touched", False) or args.force_s32, "REFUSING: s32 was already evaluated for this out-dir; use a new --tag"
        ctx = build_ctx(M, args.evaluator)
        vz = np.load(P["val"])
        parity_ref, v13_ts = None, None
        if not args.no_parity:
            parity_ref = json.load(open(P["rerank"]))["locked_ensemble"]["s31_qa_ebbp"]
        if os.path.exists(P["cal"]):
            v13_ts = float(json.load(open(P["cal"]))["locked_winner"]["temp_scale"])
        else:
            say(f"NOTE: {P['cal']} missing -> v13 temp_scale re-derived with the chain's rule")
        lock = core_lock_s31(
            M, ctx, vz["s31_pre_stage3"], hs["val"]["s31"], hs["names"], qa_cfg, get_sqq(M, ctx, "s31", args.sqq, cache_dir),
            w_grid_rel=[float(x) for x in args.w_grid.split(",")] if args.w_grid else None,
            temp_mode=args.temp_mode, passes=args.passes, min_gain=args.min_gain, parity_ref=parity_ref, v13_locked_ts=v13_ts)
        lock.update(hsl3=dict(files=hs["files"], prims=hs["prims"], combine=hs["combine"], sha256=hs["sha256"]),
                    v13_val_scores_sha256=sha256_file(P["val"]), qa_cfg=qa_cfg, sqq_mode=args.sqq, evaluator=args.evaluator)
        dump_json(lock_p, lock)
        state.update(lock_done=True, s32_touched=state.get("s32_touched", False))
        dump_json(state_p, state)
        say(f"Saved {lock_p}")

    if "accept_s32" in stages:
        assert os.path.exists(lock_p), "run --stage lock_s31 first"
        assert not state.get("s32_touched", False) or args.force_s32, "REFUSING: s32 was already evaluated once for this lock (one-shot rule)"
        lock = json.load(open(lock_p))
        assert lock["columns"] == hs["names"], "HSL3 columns differ from the s31 lock"
        for k, v in lock["hsl3"]["sha256"].items():
            assert hs["sha256"].get(k, v) == v, f"HSL3 file {k} changed since the s31 lock"
        ctx = ctx or build_ctx(M, args.evaluator)
        vz = np.load(P["val"])
        state.update(s32_touched=True, s32_touched_at=datetime.now().astimezone().isoformat())
        dump_json(state_p, state)
        acc = core_accept_s32(M, ctx, vz["s32_pre_stage3"], hs["val"]["s32"], lock, qa_cfg,
                              get_sqq(M, ctx, "s32", args.sqq, cache_dir), parity=not args.no_parity)
        dump_json(s32_p, acc)
        say(f"Saved {s32_p}")

    if "export" in stages:
        import pandas as pd
        assert os.path.exists(lock_p) and os.path.exists(s32_p), "run lock_s31 and accept_s32 first"
        assert tfiles, "--hsl3-test is required for the export"
        lock, acc = json.load(open(lock_p)), json.load(open(s32_p))
        assert lock["columns"] == hs["names"], "HSL3 columns differ from the s31 lock"
        if acc["verdict"] != "GO" and not args.export_on_nogo:
            say(f"NO CSV EXPORT: frozen s32 verdict is {acc['verdict']} (use --export-on-nogo to write it anyway)")
            return
        ctx = ctx or SimpleNamespace(mode="export-only")     # the test S_qq needs no validation assets
        tz = np.load(P["test"])
        for k, v in lock["hsl3"]["sha256"].items():
            assert hs["sha256"].get(k, v) == v, f"HSL3 file {k} changed since the s31 lock"
        with open(P["test_pkl"], "rb") as f:
            T = pickle.load(f)
        refs = dict(v12=pd.read_csv(P["v12_csv"]), v11=pd.read_csv(P["v11_csv"]), online14=pd.read_csv(P["o14_csv"]))
        if os.path.exists(P["v13_csv"]):
            refs["v13"] = pd.read_csv(P["v13_csv"])
        v11_ref = {pn: np.load(os.path.join(P["v11_art"], f"{pn}_v11_s1_final.npy")).astype(np.float32)
                   for pn in ("pub2", "priv2") if os.path.exists(os.path.join(P["v11_art"], f"{pn}_v11_s1_final.npy"))}
        name = ("" if acc["verdict"] == "GO" else "NOGO_") + f"sub_t1fuse_routeA_{args.tag}.csv"
        audit = core_export(M, out_dir, name, T, tz, hs["test"], hs["ids"], lock["locked_w_abs"], float(lock["locked_temp_scale"]),
                            qa_cfg, get_sqq(M, ctx, "test", args.sqq, cache_dir), refs, v11_ref, strict=not args.no_parity,
                            extra=dict(v13_locked_ts=lock["v13_locked_temp_scale"]))
        audit.update(s32_verdict=acc["verdict"], tag=args.tag, hsl3=lock["hsl3"])
        dump_json(os.path.join(out_dir, "csv_audit.json"), audit)
        say("Saved csv_audit.json | NOT uploaded (upload is a human decision)")


if __name__ == "__main__":
    main()
