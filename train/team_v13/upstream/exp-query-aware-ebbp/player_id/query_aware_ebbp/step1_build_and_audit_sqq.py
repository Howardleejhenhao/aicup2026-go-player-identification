"""Step 1: Build Strictly Zero-Leakage Candidate-Only S_qq & Audit ROC-AUC (s31) + Unlabeled Parity (s31/s32/pub2/priv2)."""
from __future__ import annotations

import json
import os
import time
import numpy as np

import common_qa as CQA
import common_joint as CJ
import common_v11p as CV
import qa_ebbp as QA


def _roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Fast exact ROC-AUC via ranks (no sklearn overhead)."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties conservatively via average rank if any
    s_sorted = s[order]
    diffs = np.flatnonzero(np.diff(s_sorted) != 0)
    if len(diffs) < len(s) - 1:
        starts = np.concatenate([[0], diffs + 1])
        ends = np.concatenate([diffs + 1, [len(s)]])
        for a, b in zip(starts, ends):
            if b - a > 1:
                avg_r = 0.5 * (a + 1 + b)
                ranks[order[a:b]] = avg_r
    sum_pos = float(ranks[y].sum())
    return (sum_pos - 0.5 * n_pos * (n_pos + 1)) / (float(n_pos) * float(n_neg))


def _eval_sqq_s31(ev, S_val_smooth: np.ndarray, S_qq_pools: list[dict[str, np.ndarray]]) -> dict:
    """Evaluate S_qq channels & combinations strictly on clean_sub_s31 (sing83, sing78, clean_max)."""
    sp = ev.splits["s31"]
    results = {}

    combos = {
        "jplda_llr_raw": (dict(jplda_llr=1.0), False),
        "jplda_llr_snorm": (dict(jplda_llr=1.0), True),
        "jplda_wcos_snorm": (dict(jplda_wcos=1.0), True),
        "jplda_s2s_snorm": (dict(jplda_s2s=1.0), True),
        "stylov2_llr_snorm": (dict(stylov2_llr=1.0), True),
        "stylov2_wcos_snorm": (dict(stylov2_wcos=1.0), True),
        "score_llr_snorm": (dict(score_llr=1.0), True),
        "score_cos_snorm": (dict(score_cos=1.0), True),
        "emb_only_7p_v2": (dict(jplda_llr=0.50, jplda_wcos=0.25, jplda_s2s=0.10, stylov2_llr=0.15), True),
        "fuse_emb70_sc30": (dict(jplda_llr=0.40, jplda_wcos=0.20, stylov2_llr=0.10, score_llr=0.20, score_cos=0.10), True),
        "fuse_emb55_sc45": (dict(jplda_llr=0.35, jplda_wcos=0.15, stylov2_llr=0.05, score_llr=0.30, score_cos=0.15), True),
        "fuse_emb40_sc60": (dict(jplda_llr=0.25, jplda_wcos=0.10, stylov2_llr=0.05, score_llr=0.45, score_cos=0.15), True),
    }

    for sname in ("sing83", "clean_max"):
        sl = ev.l1["s31"][sname]
        offsets, gidx, bpools = sl["offsets"], sl["global_q_idx"], sl["base_pool"]
        n_sub = len(bpools)
        sn_res = {}
        for cname, (w_cfg, use_sn) in combos.items():
            all_y = []
            all_s = []
            # Top-1 precision among queries that have at least one true twin, and overall pair precision at high z
            rep_top1_hits = 0
            rep_total = 0
            all_top1_pos = 0
            all_top1_high4 = 0
            all_top1_high4_hits = 0
            all_top1_high5 = 0
            all_top1_high5_hits = 0
            all_top1_high6 = 0
            all_top1_high6_hits = 0
            for si in range(n_sub):
                a, b = int(offsets[si]), int(offsets[si + 1])
                gi = gidx[a:b]
                bp = int(bpools[si])
                lqi = gi - bp * 500
                S_sub = S_val_smooth[gi]
                emb_sub = {k: v[np.ix_(lqi, lqi)] for k, v in S_qq_pools[bp].items()}
                M = QA.combine_query_affinity(S_sub, emb_sub, weights=w_cfg, tau_s=0.35, use_snorm=use_sn)

                ans = sp.ans[gi]
                nq = len(ans)
                same = (ans[:, None] == ans[None, :])
                np.fill_diagonal(same, False)
                iu = np.triu_indices(nq, k=1)
                all_y.append(same[iu])
                all_s.append(M[iu])

                # Per-query best partner stats
                M_nd = M.copy()
                np.fill_diagonal(M_nd, -1e9)
                best_j = M_nd.argmax(axis=1)
                best_v = M_nd[np.arange(nq), best_j]
                is_hit = same[np.arange(nq), best_j]
                has_twin = same.any(axis=1)
                rep_top1_hits += int(is_hit[has_twin].sum())
                rep_total += int(has_twin.sum())
                all_top1_pos += int(is_hit.sum())
                for thr, acc_n, acc_h in [
                    (4.0, "h4", "hh4"),
                    (5.0, "h5", "hh5"),
                    (6.0, "h6", "hh6"),
                ]:
                    m = best_v >= thr
                    if thr == 4.0:
                        all_top1_high4 += int(m.sum())
                        all_top1_high4_hits += int(is_hit[m].sum())
                    elif thr == 5.0:
                        all_top1_high5 += int(m.sum())
                        all_top1_high5_hits += int(is_hit[m].sum())
                    else:
                        all_top1_high6 += int(m.sum())
                        all_top1_high6_hits += int(is_hit[m].sum())

            y_cat = np.concatenate(all_y)
            s_cat = np.concatenate(all_s)
            auc = _roc_auc_binary(y_cat, s_cat)
            # Precision at top-K pairs where K = #true same pairs
            n_true_pairs = int(y_cat.sum())
            topk_idx = np.argpartition(s_cat, -n_true_pairs)[-n_true_pairs:]
            p_at_r = float(y_cat[topk_idx].mean())
            sn_res[cname] = dict(
                roc_auc=round(auc, 5),
                prec_at_R=round(p_at_r, 4),
                rep_q_top1_recall=round(rep_top1_hits / max(rep_total, 1), 4),
                prec_z4=round(all_top1_high4_hits / max(all_top1_high4, 1), 4),
                n_z4=all_top1_high4,
                prec_z5=round(all_top1_high5_hits / max(all_top1_high5, 1), 4),
                n_z5=all_top1_high5,
                prec_z6=round(all_top1_high6_hits / max(all_top1_high6, 1), 4),
                n_z6=all_top1_high6,
            )
        results[sname] = sn_res
    return results


def _dist_summary(M: np.ndarray) -> dict:
    """Unlabeled distribution summary of off-diagonal entries + row maxes (for parity check)."""
    nq = M.shape[0]
    iu = np.triu_indices(nq, k=1)
    vals = M[iu]
    M_nd = M.copy()
    np.fill_diagonal(M_nd, -1e9)
    rmax = M_nd.max(axis=1)
    return dict(
        mean=round(float(vals.mean()), 4),
        std=round(float(vals.std()), 4),
        p50=round(float(np.percentile(vals, 50)), 4),
        p95=round(float(np.percentile(vals, 95)), 4),
        p99=round(float(np.percentile(vals, 99)), 4),
        p999=round(float(np.percentile(vals, 99.9)), 4),
        rmax_p50=round(float(np.percentile(rmax, 50)), 4),
        rmax_p90=round(float(np.percentile(rmax, 90)), 4),
        rmax_gt4_frac=round(float((rmax >= 4.0).mean()), 4),
        rmax_gt5_frac=round(float((rmax >= 5.0).mean()), 4),
        rmax_gt6_frac=round(float((rmax >= 6.0).mean()), 4),
    )


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    os.makedirs(CQA.OUT_DIR, exist_ok=True)

    say("Loading ValClean600Evaluator, val/test score matrices, and 6P + Stylo-v2 embeddings...")
    ev = CV.ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
    val_mats = CQA.load_val_score_matrices(ev)
    test_mats = CQA.load_test_score_matrices()

    emb_val = CJ.load_pillar_embs_val(ev.assets)
    emb_test = CJ.load_pillar_embs_test()

    # Attach Stylo-v2 dna_comb (192-d) to both val & test embedding bundles
    sv2 = np.load(os.path.join(CQA.STYLO_V2_ART, "stylo_v2_embs.npz"))
    assert np.array_equal(sv2["val_games"], emb_val["games"]), "stylo_v2 val_games mismatch"
    assert np.array_equal(sv2["test_games"], emb_test["games"]), "stylo_v2 test_games mismatch"
    emb_val["blocks"]["stylo_v2_dna"] = CJ._l2(sv2["val_dna_comb"].astype(np.float32))
    emb_test["blocks"]["stylo_v2_dna"] = CJ._l2(sv2["test_dna_comb"].astype(np.float32))
    say("Attached Stylo-v2 dna_comb (192-d) to 6P bundles -> 7-pillar bundle ready!")

    # Build candidate-only S_qq for all 8 base pools of s31 and s32
    sqq_cache = {}
    sqq_by_split = {}
    for sp_name in ("s31", "s32"):
        sp = ev.splits[sp_name]
        pool_list = []
        t_sp = time.time()
        for pi, pool in enumerate(sp.pools):
            cidx_local = np.stack([ev.assets.loc(c) for c in pool["cand"]], axis=0)
            q_local = [ev.assets.loc(q) for q in pool["q"]]
            d_p = QA.build_pool_query_affinity(
                emb_val, cidx_local, q_local,
                joint_dim=384, shrink=0.40, shrink_b=0.25, nap_gamma=0.50, include_s2s=True,
            )
            pool_list.append(d_p)
            for k, v in d_p.items():
                sqq_cache[f"{sp_name}_p{pi}_{k}"] = v.astype(np.float16)
        sqq_by_split[sp_name] = pool_list
        say(f"Built candidate-only S_qq for {sp_name} (8 pools) in {time.time()-t_sp:.1f}s")

    # Build candidate-only S_qq for pub2 (pool_idx=1) and priv2 (pool_idx=3)
    tp = emb_test["tp"]
    id2_games = emb_test["games"]

    def _to_local_test(arr):
        arr = np.asarray(arr, dtype=np.int64)
        pos = np.searchsorted(id2_games, arr)
        assert np.array_equal(id2_games[pos], arr)
        return pos

    sqq_test = {}
    for pk, pidx in (("pub2", 1), ("priv2", 3)):
        t_pk = time.time()
        pl = tp["pools"][pidx]
        cidx_local = np.stack([_to_local_test(c) for c in pl["cand"]], axis=0)
        q_local = [_to_local_test(q[1]) for q in pl["q"]]
        d_p = QA.build_pool_query_affinity(
            emb_test, cidx_local, q_local,
            joint_dim=384, shrink=0.40, shrink_b=0.25, nap_gamma=0.50, include_s2s=True,
        )
        sqq_test[pk] = d_p
        for k, v in d_p.items():
            sqq_cache[f"{pk}_{k}"] = v.astype(np.float16)
        say(f"Built candidate-only S_qq for {pk} (400q x 600c) in {time.time()-t_pk:.1f}s")

    # Save compact _tmp_sqq_cache.npz for fast Step 2 / Step 3 iteration (will be cleaned up after Step 3!)
    cache_path = os.path.join(CQA.OUT_DIR, "_tmp_sqq_cache.npz")
    np.savez_compressed(cache_path, **sqq_cache)
    say(f"Saved compact _tmp_sqq_cache.npz ({os.path.getsize(cache_path)/1e6:.2f} MB)")

    # 1. Evaluate ROC-AUC & Top-1 precision STRICTLY on s31
    say("Evaluating S_qq ROC-AUC & precision strictly on clean_sub_s31...")
    s31_auc = _eval_sqq_s31(ev, val_mats["s31"]["smooth"], sqq_by_split["s31"])
    for sn in ("sing83", "clean_max"):
        say(f"=== s31 {sn} S_qq Discrimination ===")
        for cname, st in s31_auc[sn].items():
            say(
                f"  {cname:20s} | AUC={st['roc_auc']:.5f} P@R={st['prec_at_R']:.4f} "
                f"repTop1={st['rep_q_top1_recall']:.4f} | "
                f"z>=4:{st['prec_z4']:.3f}({st['n_z4']}) z>=5:{st['prec_z5']:.3f}({st['n_z5']}) z>=6:{st['prec_z6']:.3f}({st['n_z6']})"
            )

    # 2. Unlabeled distribution parity check across s31(sing83), s32(sing83), pub2, priv2 (NO s32 labels used!)
    say("Checking UNLABELED S_qq distribution parity across s31, s32, pub2, priv2...")
    w_check = dict(jplda_llr=0.40, jplda_wcos=0.20, stylov2_llr=0.10, score_llr=0.20, score_cos=0.10)
    parity = {}
    for ch_name, w_c, use_sn in [
        ("jplda_llr_snorm", dict(jplda_llr=1.0), True),
        ("score_llr_snorm", dict(score_llr=1.0), True),
        ("fuse_emb70_sc30", w_check, True),
    ]:
        p_ch = {}
        for sp_name in ("s31", "s32"):
            sl = ev.l1[sp_name]["sing83"]
            # Aggregate across first 8 subpools (1 per base pool)
            all_M = []
            for si in range(8):
                a, b = int(sl["offsets"][si]), int(sl["offsets"][si + 1])
                gi = sl["global_q_idx"][a:b]
                bp = int(sl["base_pool"][si])
                lqi = gi - bp * 500
                emb_sub = {k: v[np.ix_(lqi, lqi)] for k, v in sqq_by_split[sp_name][bp].items()}
                M = QA.combine_query_affinity(val_mats[sp_name]["smooth"][gi], emb_sub, weights=w_c, use_snorm=use_sn)
                all_M.append(_dist_summary(M))
            p_ch[f"{sp_name}_sing83"] = {
                k: round(float(np.mean([d[k] for d in all_M])), 4) for k in all_M[0]
            }
        for pk in ("pub2", "priv2"):
            M = QA.combine_query_affinity(test_mats[pk]["smooth"], sqq_test[pk], weights=w_c, use_snorm=use_sn)
            p_ch[pk] = _dist_summary(M)
        parity[ch_name] = p_ch
        say(f"Parity [{ch_name}]:")
        for dom, ds in p_ch.items():
            say(f"  {dom:12s}: std={ds['std']:.3f} p95={ds['p95']:.2f} p99={ds['p99']:.2f} rmax_p90={ds['rmax_p90']:.2f} >4={ds['rmax_gt4_frac']:.3f} >5={ds['rmax_gt5_frac']:.3f} >6={ds['rmax_gt6_frac']:.3f}")

    out = dict(
        s31_sqq_discrimination=s31_auc,
        unlabeled_distribution_parity=parity,
        elapsed_sec=round(time.time() - t0, 2),
    )
    with open(os.path.join(CQA.OUT_DIR, "step1_sqq_audit.json"), "w") as f:
        json.dump(out, f, indent=2)
    CQA.update_state("step1_sqq", "in_progress", {"step1_sqq_ok": True})
    say("Step 1 COMPLETE in %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
