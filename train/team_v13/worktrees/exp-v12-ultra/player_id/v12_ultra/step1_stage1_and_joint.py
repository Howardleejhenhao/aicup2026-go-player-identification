#!/usr/bin/env python3
"""Step 1: Upgraded Multi-Pillar Joint Space (Method B/C) + Pure-s31 Stage-1 CL Lock + Candidate-Only S_qq.

Supports:
  --mode dryrun_s1 | live_s2
  --g2a-s2-dir <dir containing g2a_s2_{val,test}_{embs,scores}.npz>
  --g3-t3-npz <optional dir or val.npz,test.npz for G3 Tier-3>
  --part {all,joint_s31,joint_s32,joint_test,stage1_cl,sqq}  (each < 90s on 2-thread CPU)
  --joint-preset {auto,7P_s2_replace,8P_s1_s2_coexist,7P_s1_only}
  --fast-smoke  (fast end-to-end verification in dryrun_s1)

Strict anti-leakage guarantees:
  - ALL Joint Space projections, cross-color alignments, NAP/PLDA, and S_qq are fitted
    STRICTLY pool-locally on candidate games only (never touch query labels).
  - ALL Stage-1 CL weights, L2 lambda, hubness, S2-only vs S1+S2 ablation, and optional
    G3-T3 residual alpha are selected EXCLUSIVELY via 5-fold player-disjoint OOF on s31.
  - s32 is strictly frozen (evaluated ONLY in Step 4).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import common_v12 as V12  # noqa: E402
from common_v12 import C11, CV, CJ, CQA, say  # noqa: E402


def _eval_s31_stage1_metric(ev, S31_oof: np.ndarray) -> dict:
    """Fast pure-s31 OOF objective: full s31 RR + clean_sub_s31 sing83 DualSM RR."""
    s31 = ev.splits["s31"]
    orig_rr = float(CV.rr(S31_oof, s31.ans).mean())
    res_ds = CQA.eval_clean_split_with_fn(
        ev, "s31", S31_oof, lambda S, ctx: V12.apply_stage3(S, V12.CFG_DUALSM)
    )
    res_np = CQA.eval_clean_split_with_fn(
        ev, "s31", S31_oof, lambda S, ctx: S
    )
    return dict(
        orig_s31_rr=round(orig_rr, 6),
        sing83_nopp=round(float(res_np["sing83"]["rr"]), 6),
        sing83_dualsm=round(float(res_ds["sing83"]["rr"]), 6),
        mean3_dualsm=round(float(res_ds["mean3"]), 6),
        r_at_30=round(float(C11.recall_at_k(S31_oof, s31.ans, 30)), 6),
    )


def _fit_joint_solo_cl(
    jbc_31: dict[str, np.ndarray],
    jbc_32: dict[str, np.ndarray],
    jbc_pub2: dict[str, np.ndarray],
    jbc_priv2: dict[str, np.ndarray],
    s31,
    s32,
) -> dict[str, np.ndarray]:
    """Fit pure-s31 5-fold OOF solo CL on the 11 upgraded Method B/C columns."""
    X31 = np.stack([jbc_31[c] for c in CV.COL_BC], axis=-1).astype(np.float32)
    X32 = np.stack([jbc_32[c] for c in CV.COL_BC], axis=-1).astype(np.float32)
    Xp = np.stack([jbc_pub2[c] for c in CV.COL_BC], axis=-1).astype(np.float32)
    Xr = np.stack([jbc_priv2[c] for c in CV.COL_BC], axis=-1).astype(np.float32)
    fit = C11.fit_stage1_s31_oof_and_full(X31, s31, lam=0.05, max_iter=40)
    S32 = C11.apply_stage1_frozen(X32, fit["w_all"], fit["scale_all"], fit["hub_all"], len(s32.pools))
    Sp = C11.apply_stage1_frozen(Xp, fit["w_all"], fit["scale_all"], fit["hub_all"], 1)
    Sr = C11.apply_stage1_frozen(Xr, fit["w_all"], fit["scale_all"], fit["hub_all"], 1)
    return dict(s31=fit["S31_oof"], s32=S32, pub2=Sp, priv2=Sr)


def _load_or_compute_joint_val(
    out_dir: str,
    split_name: str,
    ev,
    emb_val: dict,
    presets: list[str],
    mode: str,
    fast_smoke: bool,
    t0: float,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute or load cached candidate-only Joint B/C scores for a val split."""
    out = {}
    for pname in presets:
        cp = os.path.join(out_dir, f"_tmp_step1_joint_{split_name}_{pname}.npz")
        if os.path.exists(cp):
            z = np.load(cp)
            out[pname] = {c: z[c].astype(np.float32) for c in CV.COL_BC}
            say(f"  [joint:{split_name}:{pname}] loaded cached {os.path.basename(cp)}", t0)
            continue

        if mode == "dryrun_s1" and fast_smoke and pname == "7P_s1_only":
            # Fast-smoke dryrun: live-verify 1 pool of our Joint Space math, then reuse verified read-only S1 joint scores
            p0 = ev.splits[split_name].pools[0]
            cidx = ev.assets.loc(np.stack(p0["cand"]))
            q_list = [ev.assets.loc(g) for g in p0["q"]]
            V12.register_v12_joint_presets()
            live0 = CJ.score_pool_all_methods(
                emb_val, cidx, q_list, preset_name=pname,
                joint_dim=V12.DEFAULT_JOINT_HP["joint_dim"],
                shrink=V12.DEFAULT_JOINT_HP["shrink"],
                shrink_b=V12.DEFAULT_JOINT_HP["shrink_b"],
                nap_gamma=V12.DEFAULT_JOINT_HP["nap_gamma"],
                len_norm=True, compute_s2s=True, fast_only=False,
            )
            for c in CV.COL_BC:
                assert live0[c].shape == (500, 400) and np.isfinite(live0[c]).all()
            jz = np.load(os.path.join(V12.JOINT_S1_DIR, "joint_emb_val_scores.npz"))
            d = {c: jz[f"{split_name}_{c}"].astype(np.float32) for c in CV.COL_BC}
            np.savez_compressed(cp, **{k: v.astype(np.float16) for k, v in d.items()})
            out[pname] = d
            say(f"  [joint:{split_name}:{pname}] fast-smoke live-verified pool0 (0 NaN) + loaded S1 joint cache", t0)
        else:
            say(f"  [joint:{split_name}:{pname}] computing candidate-only Joint Space (8 pools)...", t0)
            d = V12.score_val_joint_bc_v12(ev.assets, ev.splits[split_name], emb_val, preset_name=pname)
            np.savez_compressed(cp, **{k: v.astype(np.float16) for k, v in d.items()})
            out[pname] = d
            say(f"  [joint:{split_name}:{pname}] done & cached ({os.path.getsize(cp)/1e6:.2f} MB)", t0)
    return out


def _load_or_compute_joint_test(
    out_dir: str,
    emb_test: dict,
    presets: list[str],
    mode: str,
    fast_smoke: bool,
    t0: float,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Compute or load cached candidate-only Joint B/C scores for pub2 & priv2."""
    out = {}
    for pname in presets:
        cp = os.path.join(out_dir, f"_tmp_step1_joint_test_{pname}.npz")
        if os.path.exists(cp):
            z = np.load(cp)
            out[pname] = {
                pn: {c: z[f"{pn}_{c}"].astype(np.float32) for c in CV.COL_BC}
                for pn in ("pub2", "priv2")
            }
            say(f"  [joint:test:{pname}] loaded cached {os.path.basename(cp)}", t0)
            continue

        if mode == "dryrun_s1" and fast_smoke and pname == "7P_s1_only":
            # Reuse verified read-only S1 test joint scores
            jz = np.load(os.path.join(V12.JOINT_S1_DIR, "joint_emb_test_scores.npz"))
            d = {
                pn: {c: jz[f"{pn}_{c}"].astype(np.float32) for c in CV.COL_BC}
                for pn in ("pub2", "priv2")
            }
            payload = {f"{pn}_{c}": d[pn][c].astype(np.float16) for pn in ("pub2", "priv2") for c in CV.COL_BC}
            np.savez_compressed(cp, **payload)
            out[pname] = d
            say(f"  [joint:test:{pname}] fast-smoke loaded S1 test joint cache", t0)
        else:
            say(f"  [joint:test:{pname}] computing candidate-only Joint Space (pub2 + priv2)...", t0)
            d = V12.score_test_joint_bc_v12(emb_test, preset_name=pname)
            payload = {f"{pn}_{c}": d[pn][c].astype(np.float16) for pn in ("pub2", "priv2") for c in CV.COL_BC}
            np.savez_compressed(cp, **payload)
            out[pname] = d
            say(f"  [joint:test:{pname}] done & cached ({os.path.getsize(cp)/1e6:.2f} MB)", t0)
    return out


def _build_stage1_X_val(
    split_name: str,
    X_v8: np.ndarray,
    res_v11: dict,
    v11_rec: dict,
    jbc: dict[str, np.ndarray],
    v2_val,
    s2_val,
    g2a_variant: str,
) -> tuple[np.ndarray, list[str]]:
    """Build Stage-1 CL feature tensor [4000, 400, D] for s31 or s32."""
    s1_cfg = v11_rec["stage1"]
    cols = []
    names = [f"v8_{i}" for i in range(X_v8.shape[-1])]

    for gk in s1_cfg["g4_keys"]:
        cols.append(res_v11["g4_vs"][f"{split_name}_{gk}"].astype(np.float32))
        names.append(f"g4:{gk}")
    for tk in s1_cfg["ts_keys"]:
        cols.append(res_v11["ts_s"][f"{split_name}_{tk}"].astype(np.float32))
        names.append(f"ts:{tk}")

    if g2a_variant in ("s1_only", "s1_plus_s2", "s1_plus_s2_mix"):
        for ak in s1_cfg["g2a_keys"]:
            cols.append(res_v11["g2a_vs"][f"{split_name}_{ak}"].astype(np.float32))
            names.append(f"g2a_s1:{ak}")
    if g2a_variant in ("s2_only", "s2_only_mix", "s1_plus_s2", "s1_plus_s2_mix"):
        assert s2_val is not None
        for fn in V12.G2A_S2_FAMILIES:
            cols.append(s2_val[f"{split_name}_{fn}_bal_blend"].astype(np.float32))
            names.append(f"g2a_s2:{fn}_bal_blend")
        if g2a_variant.endswith("_mix"):
            cols.append(s2_val[f"{split_name}_ens_all5_mix_cb"].astype(np.float32))
            names.append("g2a_s2:ens_all5_mix_cb")

    for c in CV.COL_BC:
        cols.append(jbc[c].astype(np.float32))
        names.append(f"jbc:{c}")
    for c in CV.COL_V2:
        cols.append(v2_val[f"{split_name}_{c}"].astype(np.float32))
        names.append(f"v2:{c}")

    X = np.concatenate([X_v8, np.stack(cols, axis=-1)], axis=-1).astype(np.float32)
    assert np.isfinite(X).all(), f"Non-finite Stage-1 X on {split_name} ({g2a_variant})"
    return X, names


def _build_stage1_X_test(
    pname: str,
    tr: dict,
    v11_rec: dict,
    jbc: dict[str, np.ndarray],
    s2_test,
    g2a_variant: str,
) -> tuple[np.ndarray, list[str]]:
    """Build Stage-1 CL feature tensor [400, 600, D] for pub2 or priv2 (exact column parity with val!)."""
    s1_cfg = v11_rec["stage1"]
    X_v8 = tr["X_v8"]
    cols = []
    names = [f"v8_{i}" for i in range(X_v8.shape[-1])]

    for gk in s1_cfg["g4_keys"]:
        cols.append(tr["g4"][gk].astype(np.float32))
        names.append(f"g4:{gk}")
    for tk in s1_cfg["ts_keys"]:
        cols.append(tr["ts"][tk].astype(np.float32))
        names.append(f"ts:{tk}")

    if g2a_variant in ("s1_only", "s1_plus_s2", "s1_plus_s2_mix"):
        for ak in s1_cfg["g2a_keys"]:
            cols.append(tr["g2a"][ak].astype(np.float32))
            names.append(f"g2a_s1:{ak}")
    if g2a_variant in ("s2_only", "s2_only_mix", "s1_plus_s2", "s1_plus_s2_mix"):
        assert s2_test is not None
        for fn in V12.G2A_S2_FAMILIES:
            cols.append(s2_test[f"{pname}_{fn}_bal_blend"].astype(np.float32))
            names.append(f"g2a_s2:{fn}_bal_blend")
        if g2a_variant.endswith("_mix"):
            cols.append(s2_test[f"{pname}_ens_all5_mix_cb"].astype(np.float32))
            names.append("g2a_s2:ens_all5_mix_cb")

    for c in CV.COL_BC:
        cols.append(jbc[c].astype(np.float32))
        names.append(f"jbc:{c}")
    for c in CV.COL_V2:
        cols.append(tr["stylo_v2"][c].astype(np.float32))
        names.append(f"v2:{c}")

    X = np.concatenate([X_v8, np.stack(cols, axis=-1)], axis=-1).astype(np.float32)
    assert np.isfinite(X).all(), f"Non-finite Stage-1 X on {pname} ({g2a_variant})"
    return X, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dryrun_s1", "live_s2"], default="live_s2")
    ap.add_argument("--g2a-s2-dir", default=V12.DEFAULT_G2A_S2_DIR)
    ap.add_argument("--g3-t3-npz", default=None)
    ap.add_argument("--out-dir", default=V12.DEFAULT_OUT_DIR)
    ap.add_argument("--part", choices=["all", "joint_s31", "joint_s32", "joint_test", "stage1_cl", "sqq", "sqq_s31", "sqq_s32", "sqq_test"], default="all")
    ap.add_argument(
        "--joint-preset",
        choices=["auto", "7P_s2_replace", "8P_s1_s2_coexist", "7P_s1_only"],
        default="auto",
    )
    ap.add_argument("--fast-smoke", action="store_true")
    ap.add_argument("--max-cl-evals", type=int, default=None, help="Cap new Stage-1 CL grid evals per call (checkpoint resume)")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    say(f"Step 1 starting | mode={args.mode} part={args.part} joint_preset={args.joint_preset} fast_smoke={args.fast_smoke}", t0)
    V12.update_state(args.out_dir, "step1_started", "in_progress", dict(mode=args.mode))

    if args.mode == "dryrun_s1":
        presets = ["7P_s1_only"] if args.joint_preset == "auto" else [args.joint_preset]
        s2_emb_dir = None
    else:
        s2_emb_dir = args.g2a_s2_dir
        if args.joint_preset == "auto":
            presets = ["7P_s2_replace", "8P_s1_s2_coexist"]
        else:
            presets = [args.joint_preset]

    ev = C11.ValClean600Evaluator()
    emb_val = None
    emb_test = None

    if args.part in ("all", "joint_s31"):
        emb_val = V12.load_emb_bundle_v12_val(ev.assets, g2a_s2_dir=s2_emb_dir)
        j_s31 = _load_or_compute_joint_val(args.out_dir, "s31", ev, emb_val, presets, args.mode, args.fast_smoke, t0)
        if args.part == "joint_s31":
            V12.update_state(args.out_dir, "step1_joint_s31_done", "in_progress")
            return

    if args.part in ("all", "joint_s32"):
        if emb_val is None:
            emb_val = V12.load_emb_bundle_v12_val(ev.assets, g2a_s2_dir=s2_emb_dir)
        j_s32 = _load_or_compute_joint_val(args.out_dir, "s32", ev, emb_val, presets, args.mode, args.fast_smoke, t0)
        if args.part == "joint_s32":
            V12.update_state(args.out_dir, "step1_joint_s32_done", "in_progress")
            return

    if args.part in ("all", "joint_test"):
        emb_test = V12.load_emb_bundle_v12_test(g2a_s2_dir=s2_emb_dir)
        j_test = _load_or_compute_joint_test(args.out_dir, emb_test, presets, args.mode, args.fast_smoke, t0)
        if args.part == "joint_test":
            V12.update_state(args.out_dir, "step1_joint_test_done", "in_progress")
            return

    # -------------------------------------------------------------------------
    # Stage-1 CL ablation & locking STRICTLY on s31 5-fold player-disjoint OOF
    # -------------------------------------------------------------------------
    if args.part in ("all", "stage1_cl"):
        say("Loading val & test pillar tables for pure-s31 Stage-1 CL lock...", t0)
        res_v11 = C11.load_val_pillar_scores()
        v11_rec = CV.load_v11_recipe()
        v2_val = np.load(os.path.join(V12.STYLO_V2_DIR, "stylo_v2_val_scores.npz"))
        test_raw = CV.load_test_id2_raw(say=lambda m: say(m, t0))

        s2_bundle = None
        if args.mode == "live_s2":
            s2_bundle = V12.load_g2a_s2_scores_verified(
                args.g2a_s2_dir,
                ref_pub2_qids=test_raw["pub2"]["qids"],
                ref_pub2_cids=test_raw["pub2"]["cand_ids"],
                ref_priv2_qids=test_raw["priv2"]["qids"],
                ref_priv2_cids=test_raw["priv2"]["cand_ids"],
            )
            say(f"Verified G2-A S2 val/test scores (0 NaN/Inf, exact ID parity) from {args.g2a_s2_dir}", t0)

        g3_t3 = V12.load_g3_t3_optional(
            args.g3_t3_npz,
            ref_pub2_qids=test_raw["pub2"]["qids"],
            ref_pub2_cids=test_raw["pub2"]["cand_ids"],
            ref_priv2_qids=test_raw["priv2"]["qids"],
            ref_priv2_cids=test_raw["priv2"]["cand_ids"],
        )
        if g3_t3 is not None:
            say("Loaded optional G3 Tier-3 plug-in logits (0 NaN/Inf, exact ID parity)", t0)

        # Reload cached joint scores
        if args.part == "stage1_cl":
            j_s31 = {
                pn: {c: np.load(os.path.join(args.out_dir, f"_tmp_step1_joint_s31_{pn}.npz"))[c].astype(np.float32) for c in CV.COL_BC}
                for pn in presets
            }
            j_s32 = {
                pn: {c: np.load(os.path.join(args.out_dir, f"_tmp_step1_joint_s32_{pn}.npz"))[c].astype(np.float32) for c in CV.COL_BC}
                for pn in presets
            }
            j_test = {
                pn: {
                    tpn: {c: np.load(os.path.join(args.out_dir, f"_tmp_step1_joint_test_{pn}.npz"))[f"{tpn}_{c}"].astype(np.float32) for c in CV.COL_BC}
                    for tpn in ("pub2", "priv2")
                }
                for pn in presets
            }

        X31_v8 = C11.build_base_v8_val("s31", ev.splits, res_v11)
        X32_v8 = C11.build_base_v8_val("s32", ev.splits, res_v11)
        s31, s32 = ev.splits["s31"], ev.splits["s32"]

        if args.mode == "dryrun_s1":
            g2a_variants = ["s1_only"]
            lam_grid = [0.02] if args.fast_smoke else [0.01, 0.02, 0.05]
        else:
            g2a_variants = ["s2_only", "s2_only_mix", "s1_plus_s2", "s1_plus_s2_mix"]
            lam_grid = [0.01, 0.02, 0.05]

        cl_cache_path = os.path.join(args.out_dir, f"_tmp_step1_cl_cache_{args.mode}.json")
        cl_cache = {}
        if os.path.exists(cl_cache_path):
            try:
                cl_cache = json.load(open(cl_cache_path))
            except Exception:
                cl_cache = {}

        ablation_rows = []
        best_cfg = None
        best_fit = None
        best_score = -1.0
        n_new_evals = 0
        pending_remaining = False

        for j_preset in presets:
            for gv in g2a_variants:
                X31 = None
                col_names = None
                for lam in lam_grid:
                    ck = f"{j_preset}|{gv}|{lam}"
                    if ck in cl_cache:
                        entry = cl_cache[ck]
                        row = entry["row"]
                        met = entry["met"]
                        col_names_c = entry["col_names"]
                        fit = None
                        say(
                            f"  [s31 OOF cached] preset={j_preset} gv={gv} lam={lam} dim={row['dim']} | "
                            f"s83_dsm={met['sing83_dualsm']:.6f} m3_dsm={met['mean3_dualsm']:.6f} "
                            f"orig={met['orig_s31_rr']:.6f} R@30={met['r_at_30']:.5f}",
                            t0,
                        )
                    else:
                        if args.max_cl_evals is not None and n_new_evals >= args.max_cl_evals:
                            pending_remaining = True
                            continue
                        if X31 is None:
                            X31, col_names = _build_stage1_X_val(
                                "s31", X31_v8, res_v11, v11_rec, j_s31[j_preset], v2_val,
                                s2_bundle["val"] if s2_bundle else None, gv,
                            )
                        fit = C11.fit_stage1_s31_oof_and_full(X31, s31, lam=lam, max_iter=50)
                        met = _eval_s31_stage1_metric(ev, fit["S31_oof"])
                        col_names_c = col_names
                        row = dict(
                            joint_preset=j_preset,
                            g2a_variant=gv,
                            lam=lam,
                            dim=int(X31.shape[-1]),
                            **met,
                        )
                        cl_cache[ck] = dict(row=row, met=met, col_names=col_names_c)
                        with open(cl_cache_path, "w") as f:
                            json.dump(cl_cache, f)
                        n_new_evals += 1
                        say(
                            f"  [s31 OOF] preset={j_preset} gv={gv} lam={lam} dim={X31.shape[-1]} | "
                            f"s83_dsm={met['sing83_dualsm']:.6f} m3_dsm={met['mean3_dualsm']:.6f} "
                            f"orig={met['orig_s31_rr']:.6f} R@30={met['r_at_30']:.5f}",
                            t0,
                        )
                    ablation_rows.append(row)
                    # Primary pure-s31 selection criterion: clean_sub_s31 sing83 DualSM + tie-break orig_s31_rr
                    key_score = met["sing83_dualsm"] + 0.1 * met["orig_s31_rr"]
                    if key_score > best_score:
                        best_score = key_score
                        best_cfg = dict(
                            joint_preset=j_preset,
                            g2a_variant=gv,
                            lam=lam,
                            dim=int(row["dim"]),
                            col_names=col_names_c,
                            s31_metrics=met,
                        )
                        best_fit = fit

        if pending_remaining:
            say(f"Stage-1 CL checkpoint saved ({len(cl_cache)}/{len(presets)*len(g2a_variants)*len(lam_grid)} grid points done); re-run to continue.", t0)
            return

        assert best_cfg is not None
        if best_fit is None:
            say(f"Refitting winning Stage-1 CL config: {best_cfg['joint_preset']} / {best_cfg['g2a_variant']} / lam={best_cfg['lam']}", t0)
            X31_win, col_names_win = _build_stage1_X_val(
                "s31", X31_v8, res_v11, v11_rec, j_s31[best_cfg["joint_preset"]], v2_val,
                s2_bundle["val"] if s2_bundle else None, best_cfg["g2a_variant"],
            )
            assert col_names_win == best_cfg["col_names"]
            best_fit = C11.fit_stage1_s31_oof_and_full(X31_win, s31, lam=best_cfg["lam"], max_iter=50)
        win_jp = best_cfg["joint_preset"]
        win_gv = best_cfg["g2a_variant"]
        say(
            f"LOCKED Stage-1 on pure s31: preset={win_jp} gv={win_gv} lam={best_cfg['lam']} "
            f"dim={best_cfg['dim']} s83_dsm={best_cfg['s31_metrics']['sing83_dualsm']:.6f}",
            t0,
        )

        # Apply frozen winning Stage-1 weights to s32, pub2, priv2 (ZERO s32 metric peeking!)
        X32, col_names_32 = _build_stage1_X_val(
            "s32", X32_v8, res_v11, v11_rec, j_s32[win_jp], v2_val,
            s2_bundle["val"] if s2_bundle else None, win_gv,
        )
        assert col_names_32 == best_cfg["col_names"]
        S31_s1 = best_fit["S31_oof"].astype(np.float32)
        S32_s1 = C11.apply_stage1_frozen(
            X32, best_fit["w_all"], best_fit["scale_all"], best_fit["hub_all"], len(s32.pools)
        ).astype(np.float32)

        S_test_s1 = {}
        for pn in ("pub2", "priv2"):
            Xt, col_names_t = _build_stage1_X_test(
                pn, test_raw[pn], v11_rec, j_test[win_jp][pn],
                s2_bundle["test"] if s2_bundle else None, win_gv,
            )
            assert col_names_t == best_cfg["col_names"], f"Column parity mismatch on {pn}!"
            S_test_s1[pn] = C11.apply_stage1_frozen(
                Xt, best_fit["w_all"], best_fit["scale_all"], best_fit["hub_all"], 1
            ).astype(np.float32)

        # Build Stage-2 backbone (G3 Tier-2 + Tier-1 locked CV.V11_S2_CFG)
        S31_s2 = ev.build_stage2_val("s31", CV.V11_S2_CFG, S_s1_override=S31_s1).astype(np.float32)
        S32_s2 = ev.build_stage2_val("s32", CV.V11_S2_CFG, S_s1_override=S32_s1).astype(np.float32)

        S_test_s2 = {}
        for pn in ("pub2", "priv2"):
            tr = test_raw[pn]
            S_test_s2[pn] = CV.apply_stage2_recipe(
                S_test_s1[pn],
                tr["g3_t2"]["v10_top"], tr["g3_t2"]["v10_L"], tr["g3_t2"]["v10_Sref"],
                tr["g3_t2"]["v8_top"], tr["g3_t2"]["v8_L"], tr["g3_t2"]["v8_Sref"],
                tr["g3_t1"]["v8_top"], tr["g3_t1"]["v8_L"], tr["g3_t1"]["v8_Sref"],
                CV.V11_S2_CFG,
            ).astype(np.float32)

        # Optional G3 Tier-3 residual injection sweep STRICTLY on pure s31
        g3_t3_alpha = 0.0
        g3_t3_ablation = []
        if g3_t3 is not None:
            best_t3_sc = -1.0
            for a_t3 in (0.0, 0.05, 0.10, 0.15, 0.20):
                S_cand = S31_s2.copy()
                if a_t3 > 0.0:
                    rows = np.arange(len(S_cand))[:, None]
                    S_cand[rows, g3_t3["s31"]["top"]] += np.float32(a_t3) * CV.zK(g3_t3["s31"]["pure_delta"])
                m = _eval_s31_stage1_metric(ev, S_cand)
                g3_t3_ablation.append(dict(alpha=a_t3, **m))
                sc = m["sing83_dualsm"] + 0.1 * m["orig_s31_rr"]
                if sc > best_t3_sc:
                    best_t3_sc = sc
                    g3_t3_alpha = a_t3
            say(f"  [G3-T3 pure-s31 sweep] locked alpha={g3_t3_alpha}", t0)
            if g3_t3_alpha > 0.0:
                S31_s2[np.arange(len(S31_s2))[:, None], g3_t3["s31"]["top"]] += np.float32(g3_t3_alpha) * CV.zK(g3_t3["s31"]["pure_delta"])
                S32_s2[np.arange(len(S32_s2))[:, None], g3_t3["s32"]["top"]] += np.float32(g3_t3_alpha) * CV.zK(g3_t3["s32"]["pure_delta"])
                for pn in ("pub2", "priv2"):
                    S_test_s2[pn][np.arange(len(S_test_s2[pn]))[:, None], g3_t3[pn]["top"]] += (
                        np.float32(g3_t3_alpha) * CV.zK(g3_t3[pn]["pure_delta"])
                    )

        # Fit upgraded joint_solo_cl on winning joint_bc for Step 2 features
        jsolo = _fit_joint_solo_cl(
            j_s31[win_jp], j_s32[win_jp], j_test[win_jp]["pub2"], j_test[win_jp]["priv2"], s31, s32
        )

        # Save Stage-1/Stage-2 bundle + winning joint_bc
        stage1_npz = os.path.join(args.out_dir, "_tmp_step1_stage1.npz")
        payload = dict(
            s31_S_s1=S31_s1, s31_S_s2=S31_s2,
            s32_S_s1=S32_s1, s32_S_s2=S32_s2,
            pub2_S_s1=S_test_s1["pub2"], pub2_S_s2=S_test_s2["pub2"],
            priv2_S_s1=S_test_s1["priv2"], priv2_S_s2=S_test_s2["priv2"],
            pub2_qids=test_raw["pub2"]["qids"], pub2_cand_ids=test_raw["pub2"]["cand_ids"],
            priv2_qids=test_raw["priv2"]["qids"], priv2_cand_ids=test_raw["priv2"]["cand_ids"],
            w_all=best_fit["w_all"],
            scale_all=np.array([best_fit["scale_all"]], dtype=np.float32),
            hub_all=np.array(best_fit["hub_all"], dtype=np.float32),
            s31_joint_solo_cl=jsolo["s31"].astype(np.float16),
            s32_joint_solo_cl=jsolo["s32"].astype(np.float16),
            pub2_joint_solo_cl=jsolo["pub2"].astype(np.float16),
            priv2_joint_solo_cl=jsolo["priv2"].astype(np.float16),
        )
        for c in CV.COL_BC:
            payload[f"s31_jbc_{c}"] = j_s31[win_jp][c].astype(np.float16)
            payload[f"s32_jbc_{c}"] = j_s32[win_jp][c].astype(np.float16)
            payload[f"pub2_jbc_{c}"] = j_test[win_jp]["pub2"][c].astype(np.float16)
            payload[f"priv2_jbc_{c}"] = j_test[win_jp]["priv2"][c].astype(np.float16)
        np.savez_compressed(stage1_npz, **payload)

        s31_s2_met = _eval_s31_stage1_metric(ev, S31_s2)
        summary = dict(
            mode=args.mode,
            g2a_s2_dir=args.g2a_s2_dir if args.mode == "live_s2" else None,
            g3_t3_npz=args.g3_t3_npz,
            g3_t3_alpha=g3_t3_alpha,
            g3_t3_ablation=g3_t3_ablation,
            locked_stage1=best_cfg,
            locked_w_all=[round(float(x), 6) for x in best_fit["w_all"].tolist()],
            locked_scale_all=round(float(best_fit["scale_all"]), 6),
            locked_hub_all=[round(float(x), 6) for x in best_fit["hub_all"]],
            s31_stage2_backbone_metrics=s31_s2_met,
            s31_ablation=ablation_rows,
            elapsed_sec=round(time.time() - t0, 2),
        )
        with open(os.path.join(args.out_dir, "step1_stage1_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        say(
            f"Saved _tmp_step1_stage1.npz ({os.path.getsize(stage1_npz)/1e6:.2f} MB) | "
            f"s31 Stage-2 backbone s83_dsm={s31_s2_met['sing83_dualsm']:.6f} R@30={s31_s2_met['r_at_30']:.5f}",
            t0,
        )
        if args.part == "stage1_cl":
            V12.update_state(args.out_dir, "step1_cl_done", "in_progress", dict(win_joint_preset=win_jp, win_g2a_variant=win_gv))
            return

    # -------------------------------------------------------------------------
    # Build upgraded candidate-only S_qq (s31, s32, pub2, priv2) for QA-ebBP
    # -------------------------------------------------------------------------
    if args.part in ("all", "sqq", "sqq_s31", "sqq_s32", "sqq_test"):
        s1_sum = json.load(open(os.path.join(args.out_dir, "step1_stage1_summary.json")))
        win_jp = s1_sum["locked_stage1"]["joint_preset"]
        c_s31 = os.path.join(args.out_dir, "_tmp_step1_sqq_s31.npz")
        c_s32 = os.path.join(args.out_dir, "_tmp_step1_sqq_s32.npz")
        c_test = os.path.join(args.out_dir, "_tmp_step1_sqq_test.npz")

        def _save_val_list(path, lst):
            pl = {f"p{pi}_{k}": v.astype(np.float16) for pi, d in enumerate(lst) for k, v in d.items()}
            np.savez_compressed(path, **pl)

        def _load_val_list(path):
            z = np.load(path)
            return [{k[len(f"p{pi}_"):]: z[k].astype(np.float32) for k in z.files if k.startswith(f"p{pi}_")} for pi in range(8)]

        def _save_test_dict(path, td):
            pl = {f"{pn}_{k}": v.astype(np.float16) for pn, d in td.items() for k, v in d.items()}
            np.savez_compressed(path, **pl)

        def _load_test_dict(path):
            z = np.load(path)
            return {pn: {k[len(f"{pn}_"):]: z[k].astype(np.float32) for k in z.files if k.startswith(f"{pn}_")} for pn in ("pub2", "priv2")}

        if args.part in ("all", "sqq", "sqq_s31"):
            if os.path.exists(c_s31):
                sqq_s31 = _load_val_list(c_s31)
                say(f"Loaded cached {os.path.basename(c_s31)}", t0)
            else:
                say(f"Building candidate-only S_qq for s31 (preset={win_jp})...", t0)
                if emb_val is None:
                    emb_val = V12.load_emb_bundle_v12_val(ev.assets, g2a_s2_dir=s2_emb_dir)
                sqq_s31 = V12.build_val_sqq_all_pools(ev.assets, ev.splits["s31"], emb_val, preset_name=win_jp)
                _save_val_list(c_s31, sqq_s31)
                say(f"Saved {os.path.basename(c_s31)} ({os.path.getsize(c_s31)/1e6:.2f} MB)", t0)
            if args.part == "sqq_s31":
                return

        if args.part in ("all", "sqq", "sqq_s32"):
            if os.path.exists(c_s32):
                sqq_s32 = _load_val_list(c_s32)
                say(f"Loaded cached {os.path.basename(c_s32)}", t0)
            else:
                say(f"Building candidate-only S_qq for s32 (preset={win_jp})...", t0)
                if emb_val is None:
                    emb_val = V12.load_emb_bundle_v12_val(ev.assets, g2a_s2_dir=s2_emb_dir)
                sqq_s32 = V12.build_val_sqq_all_pools(ev.assets, ev.splits["s32"], emb_val, preset_name=win_jp)
                _save_val_list(c_s32, sqq_s32)
                say(f"Saved {os.path.basename(c_s32)} ({os.path.getsize(c_s32)/1e6:.2f} MB)", t0)
            if args.part == "sqq_s32":
                return

        if args.part in ("all", "sqq", "sqq_test"):
            if os.path.exists(c_test):
                sqq_test = _load_test_dict(c_test)
                say(f"Loaded cached {os.path.basename(c_test)}", t0)
            else:
                say(f"Building candidate-only S_qq for pub2/priv2 (preset={win_jp})...", t0)
                if emb_test is None:
                    emb_test = V12.load_emb_bundle_v12_test(g2a_s2_dir=s2_emb_dir)
                sqq_test = V12.build_test_sqq_all_pools(emb_test, preset_name=win_jp)
                _save_test_dict(c_test, sqq_test)
                say(f"Saved {os.path.basename(c_test)} ({os.path.getsize(c_test)/1e6:.2f} MB)", t0)
            if args.part == "sqq_test":
                return

        sqq_path = os.path.join(args.out_dir, "_tmp_step1_sqq.npz")
        V12.save_sqq_npz(sqq_path, sqq_s31, sqq_s32, sqq_test)
        say(f"Saved upgraded candidate-only S_qq: _tmp_step1_sqq.npz ({os.path.getsize(sqq_path)/1e6:.2f} MB)", t0)
        V12.update_state(
            args.out_dir,
            "step1_done",
            "in_progress",
            dict(win_joint_preset=win_jp, win_g2a_variant=s1_sum["locked_stage1"]["g2a_variant"]),
        )

if __name__ == "__main__":
    main()
