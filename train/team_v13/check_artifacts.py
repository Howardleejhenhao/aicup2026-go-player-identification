#!/usr/bin/env python3
"""Check the data artifacts the Task-1 chain needs, relative to a repo root
(<root>/.bot/artifacts, <root>/work/.cache, <root>/.worktrees/<wt>/.cache_data).

  python check_artifacts.py --root ROOT [--route A|E|v12|v13|all] [--tar sp_art.tgz] [--json out.json]

Routes (a file can belong to several):
  A    Route A late fusion (late_fuse_hsl3.py, lite evaluator)
  E    the chain's full ValClean600Evaluator() constructor (every v12/v13 step builds one)
  1..5 v12_ultra step1..step5        V   v13 steps (step_fuse_s31 / step_accept_s32 / step_v13_calibrate_and_export)
Status:  req = must exist | auto = rebuilt automatically when missing (note says how costly)
         opt = optional    | prod = written by the chain itself (normally absent from the archive)
With --tar the archive listing is checked instead of the file system (existence + size only).
Derived from the code (np.load / open / read_csv call sites of the 45 modules the steps import), not from docs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import zipfile

from aicup_go.paths import path as _layout_path  # [refactor] default root below $AICUP_GO_ROOT

R = ".worktrees/exp-rerank/.cache_data"
T = ".worktrees/v7-submit/.cache_data/test"
SW = "work/.cache/exp-stylometry-full"
VC = "work/.cache/val_clean600"
B = ".bot/artifacts"
V13 = f"{B}/exp-stylov3-846k"
V12 = f"{B}/exp-v12-ultra"
ALLV = "12345V"

SPEC: list[tuple[str, str, str, str, tuple]] = []


def add(path, routes, status="req", note="", keys=()):
    SPEC.append((path, routes, status, note, tuple(keys)))


# --- ValAssets (harness.py L209-254): every route -------------------------------------------
add(f"{R}/meta.npz", "AE" + ALLV, keys=("player", "color", "hd", "rank"))
add(f"{R}/offs.npy", "AE" + ALLV)
add(f"{R}/emb/seqH_big_v2.npz", "AE" + ALLV, keys=("games", "emb"))
for m in ("f_s0", "f_s1", "f_s2", "f_s3mn"):
    add(f"{R}/emb/{m}.npz", "AE" + ALLV, keys=("games", "emb"))
add(f"{R}/emb/mlp_f2_v2.npz", "AE" + ALLV, keys=("games", "emb"))
add(f"{R}/emb/valemb_A_large.npz", "AE" + ALLV, keys=("games", "emb"))
add(f"{R}/plda_val.npz", "AE" + ALLV, keys=("games", "ZG", "Sw", "Sb", "mu0"))
for s in (31, 32):
    add(f"{R}/cache{s}.npz", "AE" + ALLV, note="E: needed unless split_seed%d.npz exists; Route A only cross-checks ans/sizes" % s,
        keys=("ans", "sizes", "F_D", "F_A", "F_plda_f2", "F_mlp_g2g"))
    add(f"{R}/split_seed{s}.npz", "E" + ALLV, "auto", "rebuilt from cache%d.npz + emb/f_s*.npz (G/P/Cn, a few minutes CPU)" % s)
add(f"{R}/track2_feats.npz", "12V", note="load_val_pillar_scores; also E if val_s1_bundle.npz is missing")
add(f"{R}/val.pkl", "1V", note="load_test_id2_raw (val players for the test PLDA)")
for pn in ("pub2", "priv2"):
    add(f"{R}/sub/sub_d3_alarge_{pn}_score.npy", "1V")
    add(f"{R}/sub/sub_d1_{pn}_score.npy", "1V")
# --- test cache --------------------------------------------------------------------------------
add(f"{T}/test.pkl", "A15V")
add(f"{T}/test_out.npz", "A1V", note="A_large test embeddings (v6_A block)", keys=("emb",))
for m in ("f_s0", "f_s1", "f_s2", "f_s3mn"):
    add(f"{T}/seq_emb/{m}_test_fp32.npz", "A1V", keys=("games", "emb"))
add(f"{T}/gf2_target.npz", "1V", keys=("gidx", "F"))
add(f"{T}/test_gf2.npz", "1V", keys=("gidx", "F"))
# --- stylometry-full work cache --------------------------------------------------------------
add(f"{SW}/stylo_embs_full.npz", "A1V", keys=("val_games", "id2_games", "E_full_val", "E_inv_val", "E_full_test", "E_inv_test"))
for fn in ("scores_sparse_full", "scores_tac_full", "scores_svd_local", "scores_svd_midinv", "scores_svd_joseki", "scores_mlp_full"):
    add(f"{SW}/{fn}.npz", "1V", note="load_all_stylo_scores (val + test)")
add(f"{SW}/test_assets/mlp_f2_v2.pt", "1V")
# --- val_clean600 cache ------------------------------------------------------------------------
for s in ("s31", "s32"):
    add(f"{VC}/clean_sub_{s}.npz", "AE" + ALLV, "auto", "deterministic rebuild from the pools (seconds)")
add(f"{VC}/val_s1_bundle.npz", "E" + ALLV, "auto",
    "rebuild needs work/.cache/exp-v9-fusion/val_stage1_cache.npz, exp-v10-fusion/s31_stage1_cache.npz, exp-g3-tier2/shortlists_v8_v10.npz, g4/ts embs")
add(f"{VC}/l1_refs_cache.npz", "E" + ALLV, "auto", "rebuilt from val_s1_bundle (cheap)")
add(f"{VC}/l2_s31_fit_params.json", "E" + ALLV, "auto", "Layer 2; refit needs track2_feats + stylo scores")
for kind in ("full600", "full520_g4"):
    add(f"{VC}/clean_{kind}.npz", "E" + ALLV, "auto", "Layer-2 pools (loaded by the default constructor; cheap rebuild)")
    for sl in ("sing83", "sing78", "sing100"):
        add(f"{VC}/clean_{kind}_scores_{sl}.npz", "E" + ALLV, "auto",
            "EXPENSIVE rebuild; needs dbg.npz, dbg_Xval.npz, D_fuse_weights.pkl, vec_{tac,local,joseki,midinv}.npz")
# --- upstream experiment artifacts -------------------------------------------------------------
add(f"{B}/exp-v10-fusion/v10_selected_recipe.json", "E" + ALLV)
add(f"{B}/exp-v10-fusion/s31_stage1_summary.json", "E" + ALLV)
add(f"{B}/exp-v9-fusion/g3_modeB_val_logits.npz", "E" + ALLV)
add(f"{B}/exp-g3-tier2/g3_t2_val_logits.npz", "E" + ALLV)
add(f"{B}/exp-v9-fusion/test_g3_logits_v6_and_v8hub.npz", "1V")
add(f"{B}/exp-g3-tier2/g3_t2_test_logits.npz", "1V")
add(f"{B}/exp-stylometry-full/v8_stylo_results.json", "1V")
add(f"{B}/exp-g4-deploy/g4_val_scores.npz", "12V")
add(f"{B}/exp-g4-deploy/g4_test_scores.npz", "1V")
add(f"{B}/exp-g4-deploy/g4_val_embs.npz", "A1V", keys=("games", "emb_s0", "emb_s1", "emb_s2", "emb_lda128"))
add(f"{B}/exp-g4-deploy/g4_test_embs.npz", "A1V", keys=("games", "emb_s0", "emb_s1", "emb_s2", "emb_lda128"))
add(f"{B}/exp-tactical-seq/tactical_seq_scores_f32.npz", "12V")
add(f"{B}/exp-tactical-seq/tactical_seq_embs_f32.npz", "A1V",
    keys=("E_val_conv_tf_d192_s0", "E_val_ecapa_tf_d192_s1", "E_val_conv_tf_inv_d192_s2", "E_test_conv_tf_d192_s0"))
for sp in ("val", "test"):
    add(f"{B}/exp-g2a-scale-s1/g2a_s1_{sp}_scores.npz", "12V" if sp == "val" else "1V")
    add(f"{B}/exp-g2a-scale-s1/g2a_s1_{sp}_embs.npz", "A1V", keys=("games", "full_s0", "mp_s0", "inv_s0", "lda_full_256", "lda_full_128", "lda_mp_256"))
    add(f"{B}/exp-seqnet3/seqnet3_{sp}_scores.npz", "12V" if sp == "val" else "1V")
    add(f"{B}/exp-seqnet3/seqnet3_{sp}_embs.npz", "A1V", keys=("games", "emb_ecapa_conf", "emb_colorinv_grl", "emb_bigru_attn"))
    add(f"{B}/exp-g2a-scale-s2/g2a_s2_{sp}_embs.npz", "A1V", keys=("games", "full_s0", "mp_s0", "inv_s0", "pglu_s0"))
    add(f"{B}/exp-g2a-scale-s2/g2a_s2_{sp}_scores.npz", "12V" if sp == "val" else "1V")
add(f"{B}/exp-stylometry-v2/stylo_v2_embs.npz", "A1V", keys=("val_games", "test_games", "val_dna_comb", "test_dna_comb"))
add(f"{B}/exp-stylometry-v2/stylo_v2_val_scores.npz", "124V")
add(f"{B}/exp-stylometry-v2/stylo_v2_test_scores.npz", "1V")
add(f"{B}/exp-stylometry-v2/s31_selected_recipe.json", "2V")
add(f"{B}/exp-joint-emb/joint_emb_test_scores.npz", "1V", note="ids + joint_bc of load_test_id2_raw")
add(f"{B}/exp-v11-fusion/v11_s1_selected_recipe.json", "12V")
for s in ("s31", "s32"):
    add(f"{B}/exp-v11-fusion/{s}_v11_s1_stage1_score.npy", "2V")
for pn in ("pub2", "priv2"):
    add(f"{B}/exp-v11-fusion/{pn}_v11_s1_stage1_score.npy", "1V")
    add(f"{B}/exp-v11-fusion/{pn}_v11_s1_final.npy", "A5V", "opt", "only for the distribution-health audit")
add(f"{B}/exp-v11-fusion/submission_player_d3_hsl_v11_s1.csv", "A5V", note="id1 rows must equal this file")
add(f"{B}/exp-stage3-uot-bp/sub_v11_plus_slot4.csv", "A5V", note="flip statistics vs online #14")
add(f"{B}/exp-query-aware-ebbp/s31_locked_qa_ebbp.json", "A345V", note="locked_cfg of QA-ebBP")
add(f"{B}/exp-gbdt-rerank/gbdt_rerank_val_logits.npz", "4V", note="s32 anchor parity (king)")
add(f"{B}/exp-set-transformer-rerank/smooth_rerank_val_logits.npz", "4V", note="s32 anchor parity (local best)")
# --- v13 inputs / outputs ------------------------------------------------------------------------
add(f"{V13}/stylo_v3_846k_val_scores.npz", "V")
add(f"{V13}/stylo_v3_846k_test_scores.npz", "V")
add(f"{V13}/stylo_v3_846k_embs.npz", "V")
add("work/.cache/exp-stylometry/data/proc/meta.npz", "V", note="rank for the diagnostic slices")
add(f"{V12}/sub_v12_ultra_slot5.csv", "AV", note="id1 rows + row order are copied from this file (prod by v12 step5)")
add(f"{V13}/stylo_v3_fused_k50a_val_scores.npz", "A", note="pre-Stage-3 s31 (OOF) / s32; prod by v13 rerank lock", keys=("s31_pre_stage3", "s32_pre_stage3"))
add(f"{V13}/stylo_v3_fused_k50a_test_scores.npz", "A", note="pre-Stage-3 pub2 / priv2",
    keys=("pub2_pre_stage3", "priv2_pre_stage3", "pub2_qids", "pub2_cand_ids", "priv2_qids", "priv2_cand_ids"))
add(f"{V13}/rerank_s31_locked_k50a.json", "A", note="s31 parity reference at temp 1.00")
add(f"{V13}/v13_s31_temp_calibration.json", "A", "opt", "locked v13 temp_scale (re-derived with the chain's rule if missing)")
add(f"{V13}/sub_v13_stylov3_slot1.csv", "A", "opt", "v13 CSV reproduction check + flips vs v13")
add(f"{V13}/v13_frozen_s32_acceptance.json", "A", "opt", "reference numbers only")
add(f"{V13}/_tmp_v3_sqq.npz", "A", "opt", "saved S_qq (float16); lets Route A skip the embedding rebuild (--sqq npz:PATH)")
for fn in ("_tmp_step1_stage1.npz", "_tmp_step1_sqq.npz", "_tmp_step2_top30_pack.npz", "_tmp_step3_rerank_scores.npz",
           "step1_stage1_summary.json", "step3_s31_locked_ensemble.json", "step4_frozen_s32_acceptance.json"):
    add(f"{V12}/{fn}", "2345", "prod", "written by v12 steps (the live run deleted _tmp_*)")
for fn in ("_tmp_v3_stage12.npz", "_tmp_v3_sqq.npz", "_tmp_v3_feats_k50a.npz", "stage12_s31_summary.json"):
    if fn != "_tmp_v3_sqq.npz":
        add(f"{V13}/{fn}", "V", "prod", "written by v13 steps")

ANCHORS = (".bot/artifacts/", "work/.cache/", ".worktrees/", ".cache_data/")


def npz_info(path: str) -> dict:
    """{key: (shape, dtype, uncompressed_bytes)} read from the member headers only (cheap)."""
    import numpy.lib.format as fmt
    out = {}
    with zipfile.ZipFile(path) as zf:
        for zi in zf.infolist():
            name = zi.filename[:-4] if zi.filename.endswith(".npy") else zi.filename
            try:
                with zf.open(zi) as f:
                    ver = fmt.read_magic(f)
                    shape, _, dtype = fmt._read_array_header(f, ver)
                out[name] = (tuple(shape), str(dtype), zi.file_size)
            except Exception as e:  # noqa
                out[name] = (None, f"?{type(e).__name__}", zi.file_size)
    return out


def tar_index(tar_path: str) -> dict:
    idx = {}
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf:
            if not m.isfile():
                continue
            n = m.name
            cut = min((n.find(a) for a in ANCHORS if a in n), default=-1)
            idx[n[cut:] if cut >= 0 else n] = m.size
    return idx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=_layout_path("t1fuse_root"))
    ap.add_argument("--route", default="all", help="A | E | v12 | v13 | all")
    ap.add_argument("--tar", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--quiet-ok", action="store_true", help="print only missing / problem files")
    args = ap.parse_args()
    root = os.path.abspath(os.path.expanduser(args.root))
    want = {"A": "A", "E": "E", "v12": "E12345", "v13": "EV", "all": "AE12345V"}[args.route]

    tar = tar_index(args.tar) if args.tar else None
    subs = {}
    sp = os.path.join(root, "LOCAL_SUBSTITUTES.json")
    if tar is None and os.path.exists(sp):
        subs = json.load(open(sp))

    rows, miss = [], {k: [] for k in "AE12345V"}
    auto, opt_missing, bad_keys, total = [], [], [], 0
    for path, routes, status, note, keys in SPEC:
        if not set(routes) & set(want):
            continue
        if tar is not None:
            ok = path in tar
            size = tar.get(path, 0)
        else:
            fp = os.path.join(root, path)
            ok = os.path.exists(fp)
            size = os.path.getsize(fp) if ok else 0
        total += size
        flag = "OK"
        extra = ""
        if ok and path in subs:
            flag = "SUBST"
            extra = f" [local substitute: {subs[path]} - identity with the team file NOT verified]"
        if ok and keys and tar is None and path.endswith(".npz"):
            try:
                info = npz_info(os.path.join(root, path))
                missing_k = [k for k in keys if k not in info]
                if missing_k:
                    flag = "KEYS?"
                    extra += f" missing keys {missing_k}"
                    bad_keys.append((path, missing_k))
                unc = sum(v[2] for v in info.values())
                shp = "; ".join(f"{k}{list(info[k][0]) if info[k][0] is not None else '?'}" for k in keys if k in info)
                extra += f" (uncompressed {unc/1e6:.0f} MB; {shp})"
            except Exception as e:  # noqa
                flag = "UNREADABLE"
                extra += f" {e!r}"
        if not ok:
            flag = {"req": "MISSING", "auto": "auto-rebuild", "opt": "absent(opt)", "prod": "absent(prod)"}[status]
            if status == "req":
                for r in routes:
                    if r in want:
                        miss[r].append(path)
            elif status == "auto":
                auto.append((path, note))
            elif status == "opt":
                opt_missing.append(path)
        rows.append(dict(path=path, routes=routes, status=status, state=flag, size=size, note=note + extra))
        if not (args.quiet_ok and flag == "OK"):
            print(f"{flag:13s} {size/1e6:9.2f} MB  [{routes:8s}] {path}" + (f"   # {note}{extra}" if (note or extra) else ""))

    print("\n=== summary (root=%s%s) ===" % (root, f", tar={args.tar}" if tar is not None else ""))
    print(f"files checked: {len(rows)} | present size: {total/1e9:.2f} GB")
    names = {"A": "Route A late fusion", "E": "full ValClean600Evaluator()", "1": "v12 step1", "2": "v12 step2",
             "3": "v12 step3", "4": "v12 step4", "5": "v12 step5", "V": "v13 steps"}
    for r in "AE12345V":
        if r in want:
            print(f"  {names[r]:30s}: {'READY (no required file missing)' if not miss[r] else str(len(miss[r])) + ' required file(s) MISSING'}")
    if subs:
        print(f"  local substitutes in use: {len(subs)} (see LOCAL_SUBSTITUTES.json; replace by the team files when the archive arrives)")
    if auto:
        print(f"  will be rebuilt automatically: {len(auto)}")
        for p, n in auto:
            print(f"     {p}  <- {n}")
    if opt_missing:
        print(f"  optional and absent: {len(opt_missing)}: " + ", ".join(os.path.basename(p) for p in opt_missing))
    if bad_keys:
        print(f"  files with unexpected key sets: {bad_keys}")
    if tar is not None:
        known = {s[0] for s in SPEC}
        other = sorted(k for k in tar if k not in known)
        print(f"  archive members not in the spec: {len(other)} (first 40)")
        for k in other[:40]:
            print(f"     {tar[k]/1e6:9.2f} MB  {k}")
    if args.json:
        json.dump(dict(root=root, tar=args.tar, rows=rows, missing=miss, auto=[a[0] for a in auto]), open(args.json, "w"), indent=1)
    return 0 if not any(miss[r] for r in want) else 2


if __name__ == "__main__":
    sys.exit(main())
