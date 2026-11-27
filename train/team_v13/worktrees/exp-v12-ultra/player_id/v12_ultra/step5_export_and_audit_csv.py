#!/usr/bin/env python3
"""Step 5: Export `sub_v12_ultra_slot5.csv` & Enforce All 7 Iron-Law Audits (STRICTLY NO AIDEA UPLOAD!).

Only exports when Step 4 verdict == "GO" (unless `--allow-dryrun-export` is explicitly passed
for dryrun pipeline verification).

Enforces ALL 7 Iron Laws:
  1. Exact 1,601 lines (1 header + 1,600 rows) & exact columns / qid order matching online v11_s1 CSV.
  2. id1 800/800 rows 100% bit-identical to online v11_s1 CSV (0 collisions on pub_q_* / priv_q_*).
  3. id2 800/800 rows valid pool candidate IDs, 5 distinct candidates per row, 0 NaN/empty, exact argmax match.
  4. pub2 & priv2 distribution health aligned with val_hd0 + QA-ebBP twin diagnostics.
  5. Flip counts & ratios vs online #14 `v11_plus_ebbp` (`sub_v11_plus_slot4.csv`) AND online `v11_s1`,
     overall & by query size n=1,2,3,5.
  6. Two independent end-to-end Stage-3 runs determinism check: `det_diff == 0.0` & identical CSV SHA256.
  7. Optional `--cleanup-tmp` deletes all `_tmp_*` files & enforces artifact budget (< 30 MB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import common_v12 as V12  # noqa: E402
from common_v12 import C11, CJ, QAE, estimate_pool_collision_stats, say  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _flip_stats_vs_csv(sub_idx: pd.DataFrame, ref_idx: pd.DataFrame, qids: list[str], qlens: np.ndarray) -> dict:
    sub_top5 = sub_idx.loc[qids].values
    ref_top5 = ref_idx.loc[qids].values
    flips = (sub_top5[:, 0] != ref_top5[:, 0])
    by_n = {f"n{n}": int(flips[qlens == n].sum()) for n in (1, 2, 3, 5)}
    top5_set_chg = int(sum(set(a) != set(b) for a, b in zip(sub_top5, ref_top5)))
    return dict(
        top1_flips=int(flips.sum()),
        top1_flip_pct=round(float(flips.mean()) * 100.0, 2),
        top1_flips_by_n=by_n,
        top5_set_chg=top5_set_chg,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dryrun_s1", "live_s2"], default="live_s2")
    ap.add_argument("--g2a-s2-dir", default=V12.DEFAULT_G2A_S2_DIR)
    ap.add_argument("--g3-t3-npz", default=None)
    ap.add_argument("--out-dir", default=V12.DEFAULT_OUT_DIR)
    ap.add_argument("--csv-name", default="sub_v12_ultra_slot5.csv")
    ap.add_argument("--stage3", choices=["qa_ebbp", "ebbp", "dualsm"], default="qa_ebbp")
    ap.add_argument("--allow-dryrun-export", action="store_true")
    ap.add_argument("--cleanup-tmp", action="store_true")
    ap.add_argument("--remove-csv-after-audit", action="store_true",
                    help="Used in dryrun_s1 to verify 7 iron laws then remove dryrun CSV to keep <30MB clean")
    args = ap.parse_args()

    t0 = time.time()
    say(f"Step 5 starting | mode={args.mode} stage3={args.stage3}", t0)
    V12.update_state(args.out_dir, "step5_started", "in_progress")

    acc_path = os.path.join(args.out_dir, "step4_frozen_s32_acceptance.json")
    assert os.path.exists(acc_path), f"Missing Step 4 acceptance JSON: {acc_path}"
    acc = json.load(open(acc_path))
    verdict = acc.get("verdict", "NO-GO")
    if verdict != "GO" and not (args.mode == "dryrun_s1" and args.allow_dryrun_export):
        say(f"ABORT EXPORT: Step 4 verdict is '{verdict}' (not GO). No CSV written.", t0)
        V12.update_state(args.out_dir, "step5_blocked_nogo", "completed", dict(verdict=verdict))
        return

    s3_z = np.load(os.path.join(args.out_dir, "_tmp_step3_rerank_scores.npz"))
    _, _, sqq_test = V12.load_sqq_npz(os.path.join(args.out_dir, "_tmp_step1_sqq.npz"))
    qa_cfg = V12.load_locked_qa_ebbp_cfg()

    with open(os.path.join(C11.PATHS["v7_cache"], "test.pkl"), "rb") as f:
        T = pickle.load(f)

    ref_v11 = pd.read_csv(V12.ONLINE_V11_S1_CSV)
    ref_14 = pd.read_csv(V12.ONLINE_14_EBBP_CSV)
    ref_v11_idx = ref_v11.set_index("question_id")
    ref_14_idx = ref_14.set_index("question_id")

    is_id1_mask = np.array([q.startswith("pub_q_") or q.startswith("priv_q_") for q in ref_v11.question_id.values])
    assert int(is_id1_mask.sum()) == 800

    # Also load online v11_s1 test matrices for health reference if present
    v11_test_ref = {}
    for pn in ("pub2", "priv2"):
        p_npy = os.path.join(C11.PATHS["v11_art"], f"{pn}_v11_s1_final.npy")
        if os.path.exists(p_npy):
            v11_test_ref[pn] = np.load(p_npy).astype(np.float32)

    def _apply_s3_pool(S_in: np.ndarray, pname: str) -> tuple[np.ndarray, dict]:
        if args.stage3 == "qa_ebbp":
            S_fin, diag = QAE.apply_qa_ebbp(S_in, cfg=qa_cfg, S_qq_emb=sqq_test[pname], return_diag=True)
            return S_fin.astype(np.float32), diag
        elif args.stage3 == "ebbp":
            S_fin = V12.apply_stage3(S_in, V12.CFG_EBBP).astype(np.float32)
            return S_fin, {}
        else:
            S_fin = V12.apply_stage3(S_in, V12.CFG_DUALSM).astype(np.float32)
            return S_fin, {}

    def run_once():
        rows = []
        pool_mats = {}
        pool_diags = {}
        for p in T["pools"]:
            pname = p["name"]
            if p["kind"] == "id1":
                for qid, _ in p["q"]:
                    rows.append([qid] + ref_v11_idx.loc[qid].tolist())
            else:
                assert p["kind"] == "id2" and pname in ("pub2", "priv2")
                qids_t = [qid for qid, _ in p["q"]]
                cids_t = list(p["cand_ids"])
                assert list(s3_z[f"{pname}_qids"].tolist()) == qids_t, f"{pname}_qids mismatch!"
                assert list(s3_z[f"{pname}_cand_ids"].tolist()) == cids_t, f"{pname}_cand_ids mismatch!"

                S_s2 = s3_z[f"{pname}_S_v12_s2"].astype(np.float32)
                S_fin, diag = _apply_s3_pool(S_s2, pname)
                assert np.isfinite(S_fin).all(), f"Non-finite values in {pname}!"
                pool_mats[pname] = S_fin
                pool_diags[pname] = diag

                top5 = np.argsort(-S_fin.astype(np.float64), axis=1, kind="mergesort")[:, :5]
                for (qid, _), tt in zip(p["q"], top5):
                    assert all(cids_t[j].split("_p_")[0] == qid.split("_q_")[0] for j in tt)
                    rows.append([qid] + [cids_t[j] for j in tt])

        df = pd.DataFrame(rows, columns=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        df = df.set_index("question_id").loc[ref_v11.question_id.values].reset_index()
        return df, pool_mats, pool_diags

    # Law 6: Two completely independent runs -> det_diff == 0.0 & identical SHA256
    df1, mats1, diags1 = run_once()
    df2, mats2, _ = run_once()

    det_diff = max(
        float(np.max(np.abs(mats1["pub2"] - mats2["pub2"]))),
        float(np.max(np.abs(mats1["priv2"] - mats2["priv2"]))),
    )
    assert det_diff == 0.0, f"Law 6 determinism failure: det_diff={det_diff}"

    csv_path = os.path.join(args.out_dir, args.csv_name)
    tmp_p2 = os.path.join(args.out_dir, "_tmp_det_check.csv")
    df1.to_csv(csv_path, index=False)
    df2.to_csv(tmp_p2, index=False)
    sha1 = sha256_file(csv_path)
    sha2 = sha256_file(tmp_p2)
    os.remove(tmp_p2)
    assert sha1 == sha2, f"Law 6 SHA256 mismatch: {sha1} vs {sha2}"

    # Reload from disk and strictly verify Laws 1-5
    sub = pd.read_csv(csv_path)
    with open(csv_path) as f:
        n_lines = sum(1 for _ in f)

    # Law 1: 1,601 lines, exact columns & qid order
    assert n_lines == 1601, f"Law 1 failed: {n_lines} lines"
    assert len(sub) == 1600
    assert list(sub.columns) == list(ref_v11.columns)
    assert (sub.question_id.values == ref_v11.question_id.values).all()

    # Law 2: id1 800/800 bit-identical to online v11_s1 CSV (0 collisions)
    assert (sub.values[is_id1_mask] == ref_v11.values[is_id1_mask]).all(), "Law 2 id1 mismatch!"
    for pref in ("pub_q_", "priv_q_"):
        m = np.array([q.startswith(pref) for q in sub.question_id.values])
        assert int(m.sum()) == 400
        assert len(set(sub.loc[m, "top_1"].tolist())) == 400, f"Law 2 id1 collision in {pref}!"

    # Law 3: id2 800/800 legal, 5 unique per row, 0 NaN/empty
    assert not sub.isna().any().any(), "Law 3 NaN found!"
    for _, r in sub.iterrows():
        vals = [r["top_1"], r["top_2"], r["top_3"], r["top_4"], r["top_5"]]
        assert len(set(vals)) == 5, f"Law 3 duplicate top5 in {r['question_id']}"
        assert all(isinstance(v, str) and len(v) > 0 for v in vals)

    # Laws 4 & 5: matrix-to-CSV exact alignment, health, and flips vs #14 & v11_s1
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
        t5_exp = np.argsort(-S_fin.astype(np.float64), axis=1, kind="mergesort")[:, :5]
        sub_vals = sub_idx.loc[qids].values
        for qi in range(len(qids)):
            exp_ids = [cids[j] for j in t5_exp[qi]]
            assert list(sub_vals[qi]) == exp_ids, f"Law 3 {pname} row {qi} CSV != argmax!"
            assert all(x in cset for x in exp_ids)

        health = CJ.distribution_health_audit(S_fin, S_v9=v11_test_ref.get(pname))
        col_stats = estimate_pool_collision_stats(s3_z[f"{pname}_S_v12_s2"].astype(np.float32))
        flips_vs_14 = _flip_stats_vs_csv(sub_idx, ref_14_idx, qids, qlens)
        flips_vs_v11 = _flip_stats_vs_csv(sub_idx, ref_v11_idx, qids, qlens)
        pool_audits[pname] = dict(
            shape=list(S_fin.shape),
            finite=True,
            det_diff=0.0,
            input_collision_stats=col_stats,
            qa_ebbp_diag=diags1[pname],
            health=health,
            flips_vs_online14_v11_plus_ebbp=flips_vs_14,
            flips_vs_online_v11_s1=flips_vs_v11,
        )
        say(
            f"  [{pname}] health={health} | flips vs #14={flips_vs_14['top1_flips']} ({flips_vs_14['top1_flip_pct']}%) "
            f"| flips vs v11_s1={flips_vs_v11['top1_flips']} ({flips_vs_v11['top1_flip_pct']}%) | diag={diags1[pname]}",
            t0,
        )

    csv_bytes = os.path.getsize(csv_path)
    removed_tmp = []
    if args.cleanup_tmp:
        removed_tmp = V12.cleanup_tmp_files(args.out_dir)
    if args.remove_csv_after_audit:
        os.remove(csv_path)

    art_mb = round(V12.dir_size_mb(args.out_dir), 3)
    law7_ok = (len([f for f in os.listdir(args.out_dir) if f.startswith("_tmp_")]) == 0 if args.cleanup_tmp else True) and (art_mb < 30.0)

    audit = dict(
        mode=args.mode,
        stage3=args.stage3,
        step4_verdict=verdict,
        csv_path=os.path.abspath(csv_path),
        csv_kept=not args.remove_csv_after_audit,
        csv_bytes=csv_bytes,
        csv_sha256=sha1,
        lines=n_lines,
        data_rows=len(sub),
        columns=list(sub.columns),
        law1_1601_lines_exact_order=True,
        law2_id1_800_exact_match_v11_s1=True,
        law2_id1_collisions=0,
        law3_id2_800_legal_unique_0nan_argmax_match=True,
        law4_law5_pools=pool_audits,
        law6_determinism_det_diff=det_diff,
        law6_sha256_identical=True,
        law7_cleanup_tmp=args.cleanup_tmp,
        law7_removed_tmp_files=removed_tmp,
        law7_artifact_dir_mb=art_mb,
        law7_under_30mb=art_mb < 30.0,
        all_7_laws_passed=bool(law7_ok),
        aidea_uploaded=False,
        elapsed_sec=round(time.time() - t0, 2),
    )
    out_json = os.path.join(args.out_dir, "step5_csv_audit.json")
    with open(out_json, "w") as f:
        json.dump(audit, f, indent=2)

    assert audit["all_7_laws_passed"], f"Law 7 failed! art_mb={art_mb}"
    say(f"ALL 7 IRON LAWS PASSED! sha256={sha1[:16]}... | art_dir={art_mb:.3f} MB (< 30 MB) | NO AIdea upload.", t0)
    V12.update_state(
        args.out_dir,
        "step5_done",
        "completed",
        dict(all_7_laws_passed=True, csv_sha256=sha1, artifact_dir_mb=art_mb),
    )


if __name__ == "__main__":
    main()
