#!/usr/bin/env python3
"""Unified callable evaluator for val_clean600 (Layer 1 + Layer 2 + pub2/priv2 distribution health).

Designed for direct reuse by:
  - v10 leakage-free ablation (this task)
  - SeqNet3 (`exp/seqnet3`)
  - G2-A Stage 1 (`exp/g2a-scale-s1`)
  - Mega-Fusion v11
"""
from __future__ import annotations

import os
import sys
import json
import math
import pickle
import numpy as np
import torch

torch.set_num_threads(2)

from .benchmark import (
    PATHS,
    CACHE_DIR,
    SEQ_MODELS,
    ValAssets,
    load_or_build_split,
    build_or_load_layer1,
    build_or_load_layer2,
    l2norm_f32,
)
from .postproc import (
    apply_stage2_recipe,
    apply_stage3_postproc,
    add_topK_delta_v2,
    distribution_health_audit,
)

from player_id.rerank.harness import rr, zrow
from player_id.rerank.exp1_calib_qmf import apply_hub_fast, compute_observable_meta
from fuse_v8_stylo import load_all_stylo_scores, build_stylo_composites
from common_v10 import build_feature_matrix_val, precompute_pool_graphs_weighted, load_val_embeddings, get_em_spec
import hsl_fuse
import hsl_infer
import hsl_submit_v7 as V7S


def honest_cluster_se(d: np.ndarray, cluster_ids: np.ndarray) -> float:
    """Cluster-robust SE of mean(d) invariant to replicate multiplicity."""
    d = np.asarray(d, dtype=np.float64)
    m = float(d.mean())
    _, inv = np.unique(cluster_ids, return_inverse=True)
    s = np.bincount(inv, weights=(d - m) / len(d))
    return float(math.sqrt(float((s ** 2).sum())))


def paired_stats_honest(r: np.ndarray, ref: np.ndarray, cluster_ids: np.ndarray, pool_ids: np.ndarray | None = None) -> dict:
    """Compute mean RR, paired delta, honest cluster-SE, z-score, and optional per-pool std."""
    r = np.asarray(r, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    d = r - ref
    cse = honest_cluster_se(d, cluster_ids)
    out = dict(
        rr=float(r.mean()),
        ref=float(ref.mean()),
        d=float(d.mean()),
        cse=cse,
        cz=float(d.mean() / (cse + 1e-12)),
    )
    if pool_ids is not None:
        up = np.unique(pool_ids)
        pm = np.array([d[pool_ids == p].mean() for p in up], dtype=np.float64)
        out["pool_std"] = float(pm.std(ddof=1)) if len(pm) > 1 else 0.0
        out["pool_se"] = float(pm.std(ddof=1) / math.sqrt(len(pm))) if len(pm) > 1 else 0.0
    return out


class ValClean600Evaluator:
    """Unified zero-overlap evaluator for Layer 1 (`clean_sub_s31/s32`), Layer 2 (`full520_g4`/`full600`), and `pub2`/`priv2`."""

    def __init__(self, load_layer2: bool = True, load_test: bool = False, say=print):
        self.say = say
        self.assets = ValAssets(PATHS["rerank_cache"])
        self.splits = {
            "s31": load_or_build_split(
                self.assets, "seed31", 31, existing_cache=os.path.join(PATHS["rerank_cache"], "cache31.npz")
            ),
            "s32": load_or_build_split(
                self.assets, "seed32", 32, existing_cache=os.path.join(PATHS["rerank_cache"], "cache32.npz")
            ),
        }
        self.metas = {k: compute_observable_meta(self.assets, sp) for k, sp in self.splits.items()}

        self.l1 = {
            "s31": build_or_load_layer1(self.assets, "s31", self.splits["s31"]),
            "s32": build_or_load_layer1(self.assets, "s32", self.splits["s32"]),
        }

        self._load_v10_val_assets()

        self.l2 = {}
        if load_layer2:
            self.l2["full520_g4"] = build_or_load_layer2(self.assets, "full520_g4", with_scores=True, say=say)
            self.l2["full600"] = build_or_load_layer2(self.assets, "full600", with_scores=True, say=say)

        self._test_loaded = False
        self.test_data = {}
        if load_test:
            self.load_test_assets()

    def _load_v10_val_assets(self):
        v10_dir = PATHS["v10_art"]
        self.v10_recipe = json.load(open(os.path.join(v10_dir, "v10_selected_recipe.json")))
        self.s1_sum = json.load(open(os.path.join(v10_dir, "s31_stage1_summary.json")))
        self.p_v10 = self.s1_sum["stage1"]["A_v10_hub_ref"]
        self.p_H = self.s1_sum["stage1"]["H_g4_tspm_l01"]

        self.g3_t1_val = np.load(os.path.join(PATHS["v9_art"], "g3_modeB_val_logits.npz"))
        self.g3_t2_val = np.load(os.path.join(PATHS["t2_art"], "g3_t2_val_logits.npz"))

        # Fast-cached Stage-1 matrices & EM pool graphs (saves ~45s per startup!)
        bundle_p = os.path.join(CACHE_DIR, "val_s1_bundle.npz")
        if os.path.exists(bundle_p):
            zb = np.load(bundle_p, allow_pickle=False)
            self.val_s1 = {
                sk: {k: zb[f"{sk}_{k}"].astype(np.float32) for k in ("v6", "v8_hub", "v8_em_orig", "v10_hub", "blend_s1")}
                for sk in ("s31", "s32")
            }
            self.graphs_v8 = {
                sk: [
                    dict(C_cent=zb[f"{sk}_g8_C"][pi].astype(np.float32), Q_cent=zb[f"{sk}_g8_Q"][pi].astype(np.float32),
                         q_sizes=zb[f"{sk}_qn"][pi].astype(np.float32), nc=10.0)
                    for pi in range(8)
                ]
                for sk in ("s31", "s32")
            }
            self.graphs_v10 = {
                sk: [
                    dict(C_cent=zb[f"{sk}_g10_C"][pi].astype(np.float32), Q_cent=zb[f"{sk}_g10_Q"][pi].astype(np.float32),
                         q_sizes=zb[f"{sk}_qn"][pi].astype(np.float32), nc=10.0)
                    for pi in range(8)
                ]
                for sk in ("s31", "s32")
            }
        else:
            t2_f = np.load(os.path.join(PATHS["rerank_cache"], "track2_feats.npz"))
            S_raw = load_all_stylo_scores(PATHS["stylo_work"])
            for sn in ("s31", "s32"):
                S_raw[sn].update(build_stylo_composites(S_raw[sn]))
            wp_v8 = json.load(open(os.path.join(PATHS["v8_art"], "v8_stylo_results.json")))["winner_params"]
            skeys_v8 = list(wp_v8["stylo_keys"])

            embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
            g4_vs = np.load(os.path.join(PATHS["g4_art"], "g4_val_scores.npz"))
            g4_ve = np.load(os.path.join(PATHS["g4_art"], "g4_val_embs.npz"))
            ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))
            ts_e = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_embs_f32.npz"))
            s1_cache = np.load(os.path.join(v10_dir, "s31_stage1_cache.npz"))
            s1_v9 = np.load(os.path.join(PATHS["v9_cache"], "val_stage1_cache.npz"))
            sl_z = np.load(os.path.join(PATHS["t2_art"], "shortlists_v8_v10.npz"))

            val_embs = load_val_embeddings(embs_z, g4_ve, ts_e)
            self.graphs_v8 = {
                k: precompute_pool_graphs_weighted(self.assets, sp, *get_em_spec("v8", val_embs))
                for k, sp in self.splits.items()
            }
            self.graphs_v10 = {
                k: precompute_pool_graphs_weighted(self.assets, sp, *get_em_spec("v10", val_embs))
                for k, sp in self.splits.items()
            }

            w_v10 = np.array(self.p_v10["w_all"], np.float32)
            sc_v10 = float(self.p_v10["scale_all"])
            hb_v10 = (float(self.p_v10["hub_all"][0]), float(self.p_v10["hub_all"][1]))
            w_H = np.array(self.p_H["w_all"], np.float32)
            sc_H = float(self.p_H["scale_all"])
            hb_H = (float(self.p_H["hub_all"][0]), float(self.p_H["hub_all"][1]))

            X32_v10 = build_feature_matrix_val(
                "s32", self.splits, t2_f, S_raw, skeys_v8, g4_vs, ts_s, self.p_v10["g4_keys"], self.p_v10["ts_keys"]
            )
            X32_H = build_feature_matrix_val(
                "s32", self.splits, t2_f, S_raw, skeys_v8, g4_vs, ts_s, self.p_H["g4_keys"], self.p_H["ts_keys"]
            )
            S32_v10h = apply_hub_fast(np.einsum("ijk,k->ij", X32_v10, w_v10).astype(np.float32), 8, hb_v10[0], hb_v10[1], sc_v10)
            S32_Hh = apply_hub_fast(np.einsum("ijk,k->ij", X32_H, w_H).astype(np.float32), 8, hb_H[0], hb_H[1], sc_H)

            self.val_s1 = {
                "s31": dict(
                    v6=s1_v9["s31_S_v6"].astype(np.float32),
                    v8_hub=sl_z["s31_v8_hub"].astype(np.float32),
                    v8_em_orig=s1_v9["s31_S_v8em"].astype(np.float32),
                    v10_hub=sl_z["s31_v10_hub"].astype(np.float32),
                    blend_s1=(0.5 * s1_cache["A_v10_hub_ref"].astype(np.float32) + 0.5 * s1_cache["H_g4_tspm_l01"].astype(np.float32)).astype(np.float32),
                ),
                "s32": dict(
                    v6=s1_v9["s32_S_v6"].astype(np.float32),
                    v8_hub=sl_z["s32_v8_hub"].astype(np.float32),
                    v8_em_orig=s1_v9["s32_S_v8em"].astype(np.float32),
                    v10_hub=sl_z["s32_v10_hub"].astype(np.float32),
                    blend_s1=(0.5 * S32_v10h + 0.5 * S32_Hh).astype(np.float32),
                ),
            }
            os.makedirs(CACHE_DIR, exist_ok=True)
            packed = {}
            for sk in ("s31", "s32"):
                for k, arr in self.val_s1[sk].items():
                    packed[f"{sk}_{k}"] = arr.astype(np.float32)
                packed[f"{sk}_g8_C"] = np.stack([g["C_cent"] for g in self.graphs_v8[sk]]).astype(np.float32)
                packed[f"{sk}_g8_Q"] = np.stack([g["Q_cent"] for g in self.graphs_v8[sk]]).astype(np.float32)
                packed[f"{sk}_g10_C"] = np.stack([g["C_cent"] for g in self.graphs_v10[sk]]).astype(np.float32)
                packed[f"{sk}_g10_Q"] = np.stack([g["Q_cent"] for g in self.graphs_v10[sk]]).astype(np.float32)
                packed[f"{sk}_qn"] = np.stack([g["q_sizes"] for g in self.graphs_v8[sk]]).astype(np.float32)
            np.savez_compressed(bundle_p, **packed)

        self.val_pre = {}
        for sk in ("s31", "s32"):
            S_v9_pre = add_topK_delta_v2(
                self.val_s1[sk]["v8_hub"],
                self.g3_t1_val[f"{sk}_v8hub_top20"],
                self.g3_t1_val[f"{sk}_v8hub_logits"],
                self.g3_t1_val[f"{sk}_v8hub_Sv6_20"],
                kind="resid_z", alpha=0.16, beta=1.05,
            )
            S_v10_pre = self.build_stage2_val(sk, self.v10_recipe["winner_stage2"])
            self.val_pre[sk] = dict(v9_pre=S_v9_pre, v10_dual_pre=S_v10_pre)

        refs_p = os.path.join(CACHE_DIR, "l1_refs_cache.npz")
        if os.path.exists(refs_p):
            zr = np.load(refs_p, allow_pickle=False)
            self.l1_refs = {"s31": {}, "s32": {}}
            for k in zr.files:
                sk, sname, mname = k.split("__", 2)
                self.l1_refs[sk].setdefault(sname, {})[mname] = zr[k]
        else:
            self.l1_refs = {"s31": {}, "s32": {}}
            v9_em_cfg = dict(method="em", tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5, n_iters=1)
            v10_em_cfg = dict(method="em", **{k: v for k, v in self.v10_recipe["winner_stage3"].items() if k != "graph"})
            packed_r = {}
            for sk in ("s31", "s32"):
                for sname in self.l1[sk].keys():
                    d = dict(
                        v6=self.eval_layer1_slice(sk, sname, self.val_s1[sk]["v6"], dict(method="none"), graph_key="v8")["rr_vec"],
                        v8_hub=self.eval_layer1_slice(sk, sname, self.val_s1[sk]["v8_hub"], dict(method="none"), graph_key="v8")["rr_vec"],
                        v8_stylo=self.eval_layer1_slice(sk, sname, self.val_s1[sk]["v8_hub"], v9_em_cfg, graph_key="v8")["rr_vec"],
                        v9_pre=self.eval_layer1_slice(sk, sname, self.val_pre[sk]["v9_pre"], dict(method="none"), graph_key="v8")["rr_vec"],
                        v9_stylo_g3=self.eval_layer1_slice(sk, sname, self.val_pre[sk]["v9_pre"], v9_em_cfg, graph_key="v8")["rr_vec"],
                        v10_dual_pre=self.eval_layer1_slice(sk, sname, self.val_pre[sk]["v10_dual_pre"], dict(method="none"), graph_key="v10")["rr_vec"],
                        v10_mega=self.eval_layer1_slice(sk, sname, self.val_pre[sk]["v10_dual_pre"], v10_em_cfg, graph_key="v10")["rr_vec"],
                    )
                    self.l1_refs[sk][sname] = d
                    for mname, arr in d.items():
                        packed_r[f"{sk}__{sname}__{mname}"] = arr
            np.savez(refs_p, **packed_r)

    def verify_exact_parity(self) -> dict:
        out = {}
        for sk in ("s31", "s32"):
            sp = self.splits[sk]
            nq = sp.N // 8
            S_v9 = np.zeros_like(self.val_pre[sk]["v9_pre"])
            S_v10 = np.zeros_like(self.val_pre[sk]["v10_dual_pre"])
            v9_cfg = dict(method="em", tau=0.25, conf_thr=0.65, weight=1.0, gamma=2.5, n_iters=1)
            v10_cfg = dict(method="em", **{k: v for k, v in self.v10_recipe["winner_stage3"].items() if k != "graph"})
            for pi in range(8):
                sl = slice(pi * nq, (pi + 1) * nq)
                g8 = self.graphs_v8[sk][pi]
                g10 = self.graphs_v10[sk][pi]
                S_v9[sl] = apply_stage3_postproc(self.val_pre[sk]["v9_pre"][sl], v9_cfg, g8["C_cent"], g8["Q_cent"], g8["q_sizes"], g8["nc"])
                S_v10[sl] = apply_stage3_postproc(self.val_pre[sk]["v10_dual_pre"][sl], v10_cfg, g10["C_cent"], g10["Q_cent"], g10["q_sizes"], g10["nc"])

            S_v10_saved = np.load(os.path.join(PATHS["v10_art"], f"{sk}_v10_score.npy")).astype(np.float32)
            diff_v10 = float(np.max(np.abs(S_v10 - S_v10_saved)))
            assert diff_v10 < 1e-4, f"{sk} v10_mega parity failed: {diff_v10}"

            rr_v6 = float(rr(self.val_s1[sk]["v6"], sp.ans).mean())
            rr_v8 = float(rr(self.val_s1[sk]["v8_em_orig"], sp.ans).mean())
            rr_v9 = float(rr(S_v9, sp.ans).mean())
            rr_v10 = float(rr(S_v10, sp.ans).mean())
            pg = self.s1_sum["parity_gate"]
            assert abs(rr_v8 - pg["v8_stylo"][sk]) < 1e-5
            assert abs(rr_v9 - pg["v9_stylo_g3"][sk]) < 1e-5
            out[sk] = dict(
                rr_v6=round(rr_v6, 6),
                rr_v8=round(rr_v8, 6),
                rr_v9=round(rr_v9, 6),
                rr_v10_mega=round(rr_v10, 6),
                max_abs_diff_v10_saved=diff_v10,
            )
        return out

    def build_stage2_val(self, split_name: str, s2_cfg: dict, S_s1_override: np.ndarray | None = None) -> np.ndarray:
        S_base = self.val_s1[split_name]["blend_s1"] if S_s1_override is None else S_s1_override
        sk = split_name
        return apply_stage2_recipe(
            S_base,
            self.g3_t2_val[f"{sk}_v10hub_top30"],
            self.g3_t2_val[f"{sk}_v10hub_logits"],
            self.g3_t2_val[f"{sk}_v10hub_Stri_30"],
            self.g3_t2_val[f"{sk}_v8hub_top30"],
            self.g3_t2_val[f"{sk}_v8hub_logits"],
            self.g3_t2_val[f"{sk}_v8hub_Stri_30"],
            self.g3_t1_val[f"{sk}_v8hub_top20"],
            self.g3_t1_val[f"{sk}_v8hub_logits"],
            self.g3_t1_val[f"{sk}_v8hub_Sv6_20"],
            s2_cfg,
        )

    def eval_layer1_slice(
        self,
        split_name: str,
        slice_name: str,
        S_full: np.ndarray,
        stage3_cfg: dict | None = None,
        graph_key: str = "v10",
        fold_mask: np.ndarray | None = None,
        compute_paired: bool = True,
    ) -> dict:
        cfg = dict(method="none") if stage3_cfg is None else stage3_cfg
        sp = self.splits[split_name]
        sl_data = self.l1[split_name][slice_name]
        offsets = sl_data["offsets"]
        gidx = sl_data["global_q_idx"]
        lidx = sl_data["local_q_idx"]
        bpools = sl_data["base_pool"]
        graphs = self.graphs_v10[split_name] if graph_key == "v10" else self.graphs_v8[split_name]

        n_sub = len(bpools)
        rr_all = np.empty(len(gidx), dtype=np.float64)
        t1_all = np.empty(len(gidx), dtype=np.float64)
        bpool_per_q = np.empty(len(gidx), dtype=np.int32)

        for si in range(n_sub):
            a, b = int(offsets[si]), int(offsets[si + 1])
            gi = gidx[a:b]
            li = lidx[a:b]
            pi = int(bpools[si])
            g = graphs[pi]
            if "QC" not in g:
                Q64 = g["Q_cent"].astype(np.float64)
                C64 = g["C_cent"].astype(np.float64)
                g["QC"] = Q64 @ C64.T
                g["QQ"] = Q64 @ Q64.T
            S_sub = S_full[gi]
            S_post = apply_stage3_postproc(
                S_sub, cfg,
                qn=g["q_sizes"][li],
                nc=g["nc"],
                QC=g["QC"][li],
                QQ=g["QQ"][np.ix_(li, li)],
            )
            ans_s = sp.ans[gi]
            rr_all[a:b] = rr(S_post, ans_s)
            t1_all[a:b] = (S_post.argmax(axis=1) == ans_s).astype(np.float64)
            bpool_per_q[a:b] = pi

        ans_pl = sp.ans_player[gidx]
        m = fold_mask[gidx] if fold_mask is not None else np.ones(len(gidx), dtype=bool)
        out = dict(
            rr=float(rr_all[m].mean()),
            top1=float(t1_all[m].mean()),
            n_eval=int(m.sum()),
            rr_vec=rr_all,
            t1_vec=t1_all,
            paired={},
        )
        if compute_paired and slice_name in self.l1_refs.get(split_name, {}):
            for rname, rvec in self.l1_refs[split_name][slice_name].items():
                out["paired"][rname] = paired_stats_honest(rr_all[m], rvec[m], ans_pl[m], bpool_per_q[m])
        return out

    def eval_layer1_all_slices(self, split_name: str, S_full: np.ndarray, stage3_cfg: dict | None = None, graph_key: str = "v10") -> dict:
        return {
            sname: self.eval_layer1_slice(split_name, sname, S_full, stage3_cfg, graph_key)
            for sname in self.l1[split_name].keys()
        }

    def eval_layer2_slice(
        self,
        kind: str,
        slice_name: str,
        S_base: np.ndarray | None = None,
        score_key: str = "S_v10_hub",
        stage3_cfg: dict | None = None,
        graph_key: str = "v10",
    ) -> dict:
        cfg = dict(method="none") if stage3_cfg is None else stage3_cfg
        l2_d = self.l2[kind]
        pools = l2_d["slices"][slice_name]
        sc_d = l2_d["scores"][slice_name]
        if S_base is None:
            S_base = sc_d[score_key].astype(np.float32)

        R = len(pools)
        nq = len(pools[0]["ans"])
        C_arr = sc_d["C_v10" if (graph_key == "v10" and "C_v10" in sc_d) else "C_v8"].astype(np.float32)
        Q_arr = sc_d["Q_v10" if (graph_key == "v10" and "Q_v10" in sc_d) else "Q_v8"].astype(np.float32)
        qn_arr = sc_d["qn"].astype(np.float32)

        rr_l, t1_l, apl_l, pid_l = [], [], [], []
        for pi, p in enumerate(pools):
            sl = slice(pi * nq, (pi + 1) * nq)
            S_post = apply_stage3_postproc(S_base[sl], cfg, C=C_arr[pi], Q=Q_arr[pi], qn=qn_arr[pi], nc=10.0)
            rr_l.append(rr(S_post, p["ans"]))
            t1_l.append((S_post.argmax(axis=1) == p["ans"]).astype(np.float64))
            apl_l.append(p["ans_player"])
            pid_l.append(np.full(nq, pi, dtype=np.int32))

        rr_v = np.concatenate(rr_l)
        t1_v = np.concatenate(t1_l)
        apl_v = np.concatenate(apl_l)
        pid_v = np.concatenate(pid_l)
        return dict(
            rr=float(rr_v.mean()),
            top1=float(t1_v.mean()),
            n_pools=R,
            n_eval=len(rr_v),
            rr_vec=rr_v,
            ans_player=apl_v,
            pool_ids=pid_v,
        )

    def load_test_assets(self):
        if self._test_loaded:
            return
        cache_p = os.path.join(CACHE_DIR, "test_health_bundle.npz")
        g3_t1_t = np.load(os.path.join(PATHS["v9_art"], "test_g3_logits_v6_and_v8hub.npz"))
        g3_t2_t = np.load(os.path.join(PATHS["t2_art"], "g3_t2_test_logits.npz"))

        if os.path.exists(cache_p):
            zt = np.load(cache_p, allow_pickle=False)
            zn = json.loads(str(zt["zero_norm_json"]))
            for pname in ("pub2", "priv2"):
                self.test_data[pname] = dict(
                    S_s1=zt[f"{pname}_S_s1"].astype(np.float32),
                    S_v9_ref=np.load(os.path.join(PATHS["v9_art"], f"{pname}_v9_score.npy")).astype(np.float32),
                    S_v10_ref=np.load(os.path.join(PATHS["v10_art"], f"{pname}_v10_score.npy")).astype(np.float32),
                    top30_v10=g3_t2_t[f"{pname}_v10hub_top30"],
                    L_t2_v10=g3_t2_t[f"{pname}_v10hub_logits"],
                    Stri_v10=g3_t2_t[f"{pname}_v10hub_Stri_30"],
                    top30_v8=g3_t2_t[f"{pname}_v8hub_top30"],
                    L_t2_v8=g3_t2_t[f"{pname}_v8hub_logits"],
                    Stri_v8=g3_t2_t[f"{pname}_v8hub_Stri_30"],
                    top20_v8=g3_t1_t[f"{pname}_v8hub_top20"],
                    L_t1_v8=g3_t1_t[f"{pname}_v8hub_logits"],
                    Sv6_v8=g3_t1_t[f"{pname}_v8hub_Sv6_20"],
                    C_cent=zt[f"{pname}_C_cent"].astype(np.float32),
                    Q_cent=zt[f"{pname}_Q_cent"].astype(np.float32),
                    qn=zt[f"{pname}_qn"].astype(np.float32),
                    nc=10.0,
                    zero_norm_pct=zn[pname],
                )
            self._test_loaded = True
            return

        w_v10 = np.array(self.p_v10["w_all"], np.float32)
        sc_v10 = float(self.p_v10["scale_all"])
        hb_v10 = (float(self.p_v10["hub_all"][0]), float(self.p_v10["hub_all"][1]))
        w_H = np.array(self.p_H["w_all"], np.float32)
        sc_H = float(self.p_H["scale_all"])
        hb_H = (float(self.p_H["hub_all"][0]), float(self.p_H["hub_all"][1]))

        wp_v8 = json.load(open(os.path.join(PATHS["v8_art"], "v8_stylo_results.json")))["winner_params"]
        skeys_v8 = list(wp_v8["stylo_keys"])
        S_raw = load_all_stylo_scores(PATHS["stylo_work"])
        for sn in ("pub2", "priv2"):
            S_raw[sn].update(build_stylo_composites(S_raw[sn]))

        embs_z = np.load(os.path.join(PATHS["stylo_work"], "stylo_embs_full.npz"))
        g4_ts = np.load(os.path.join(PATHS["g4_art"], "g4_test_scores.npz"))
        g4_te = np.load(os.path.join(PATHS["g4_art"], "g4_test_embs.npz"))
        ts_s = np.load(os.path.join(PATHS["ts_art"], "tactical_seq_scores_f32.npz"))

        T = pickle.load(open(os.path.join(PATHS["v7_cache"], "test.pkl"), "rb"))
        n_test = len(T["hd"])
        scol_t = T["scol"].astype(np.int8)
        id2_games = embs_z["id2_games"].astype(np.int64)

        E_seq_test = []
        for m in SEQ_MODELS:
            z = np.load(os.path.join(PATHS["v7_cache"], "seq_emb", f"{m}_test_fp32.npz"))
            E_seq_test.append(hsl_fuse.l2_table(n_test, z["games"].astype(np.int64), z["emb"]))
        ta = np.load(os.path.join(PATHS["v7_cache"], "test_out.npz"))
        E_A_test = l2norm_f32(ta["emb"])

        meta_tr = np.load(os.path.join(PATHS["rerank_cache"], "meta.npz"))
        val_pkl = pickle.load(open(os.path.join(PATHS["rerank_cache"], "val.pkl"), "rb"))
        pl_tr = meta_tr["player"]
        isv = np.zeros(int(pl_tr.max()) + 1, dtype=bool)
        isv[val_pkl["val_players"]] = True
        gf = np.load(os.path.join(PATHS["v7_cache"], "gf2_target.npz"))
        m_tr = gf["gidx"] < len(pl_tr)
        gids, Fm = gf["gidx"][m_tr], gf["F"][m_tr]
        trm = ~isv[pl_tr[gids]]
        plda = hsl_fuse.PLDA(Fm[trm], pl_tr[gids][trm])

        tgf = np.load(os.path.join(PATHS["v7_cache"], "test_gf2.npz"))
        t_ids, Ft = tgf["gidx"].astype(np.int64), tgf["F"].astype(np.float32)
        ZG_test = np.zeros((n_test, Fm.shape[1]), np.float32)
        ZG_test[t_ids] = plda.transform(Ft)
        E_mlp_test = hsl_fuse.l2_table(
            n_test, t_ids, hsl_infer.mlp_embed(os.path.join(PATHS["stylo_work"], "test_assets", "mlp_f2_v2.pt"), Ft)
        )
        E_st_full_tbl = hsl_fuse.l2_table(n_test, id2_games, embs_z["E_full_test"].astype(np.float32))
        E_st_inv_tbl = hsl_fuse.l2_table(n_test, id2_games, embs_z["E_inv_test"].astype(np.float32))
        E_g4_raw = l2norm_f32(
            np.concatenate([g4_te["emb_s0"].astype(np.float32), g4_te["emb_s1"].astype(np.float32), g4_te["emb_s2"].astype(np.float32)], axis=1)
        )
        E_g4_tbl = hsl_fuse.l2_table(n_test, id2_games, E_g4_raw)
        E_list_t = list(E_seq_test) + [E_A_test, E_mlp_test, E_st_full_tbl, E_st_inv_tbl, E_g4_tbl]

        sub_dir = os.path.join(PATHS["rerank_cache"], "sub")
        packed_t = {}
        zn_all = {}
        for p in T["pools"]:
            if p["kind"] != "id2":
                continue
            pname = p["name"]
            q_list = [np.asarray(g, dtype=np.int64) for _, g in p["q"]]
            cidx = np.stack(p["cand"]).astype(np.int64)
            d3 = np.load(os.path.join(sub_dir, f"sub_d3_alarge_{pname}_score.npy")).astype(np.float32)
            Dd = zrow(np.load(os.path.join(sub_dir, f"sub_d1_{pname}_score.npy")).astype(np.float32))
            Aa = (d3 - Dd).astype(np.float32)
            plda_raw = plda.scores(ZG_test, p["cand"], q_list, 10)
            _, v7_inter = V7S.score_id2_pool_v7(
                D_z=Dd, A_z=Aa, plda_z=plda_raw,
                E_seq_list=E_seq_test, E_A=E_A_test, E_mlp=E_mlp_test,
                scol=scol_t, cidx=cidx, q_list=q_list, return_intermediates=True,
            )
            Xs_v8 = np.stack([S_raw[pname][k] for k in skeys_v8], -1).astype(np.float32)
            X_v8 = np.concatenate([v7_inter["X"], Xs_v8], -1).astype(np.float32)
            Xg4_v10 = np.stack([g4_ts[f"{pname}_{gk}"].astype(np.float32) for gk in self.p_v10["g4_keys"]], -1)
            X_v10 = np.concatenate([X_v8, Xg4_v10], -1).astype(np.float32)
            Xg4_H = np.stack([g4_ts[f"{pname}_{gk}"].astype(np.float32) for gk in self.p_H["g4_keys"]], -1)
            Xts_H = np.stack([ts_s[f"{pname}_{tk}"].astype(np.float32) for tk in self.p_H["ts_keys"]], -1)
            X_H = np.concatenate([X_v8, Xg4_H, Xts_H], -1).astype(np.float32)

            S_v10_hub = V7S.apply_hub_single_pool((X_v10 @ w_v10).astype(np.float32), alpha=hb_v10[0], kfrac=hb_v10[1], scale=sc_v10)
            S_H_hub = V7S.apply_hub_single_pool((X_H @ w_H).astype(np.float32), alpha=hb_H[0], kfrac=hb_H[1], scale=sc_H)
            S_s1 = (0.5 * S_v10_hub + 0.5 * S_H_hub).astype(np.float32)

            used = np.unique(np.concatenate([cidx.ravel(), np.concatenate(q_list)]))
            g2loc = np.searchsorted(used, cidx)
            q_loc = [np.searchsorted(used, g) for g in q_list]
            zero_norm_pct = {}
            for idx_e, E in enumerate(E_list_t):
                norms = np.linalg.norm(E[used].astype(np.float32), axis=1)
                zero_norm_pct[f"e{idx_e}"] = float((norms < 1e-6).mean() * 100.0)
            E_cat = l2norm_f32(np.concatenate([l2norm_f32(E[used]) for E in E_list_t], axis=1))
            C_cent = l2norm_f32(E_cat[g2loc].mean(1))
            Q_cent = l2norm_f32(np.stack([E_cat[g].mean(0) for g in q_loc]))
            qn = np.array([len(g) for g in q_loc], dtype=np.float32)

            packed_t[f"{pname}_S_s1"] = S_s1
            packed_t[f"{pname}_C_cent"] = C_cent
            packed_t[f"{pname}_Q_cent"] = Q_cent
            packed_t[f"{pname}_qn"] = qn
            zn_all[pname] = zero_norm_pct

            self.test_data[pname] = dict(
                S_s1=S_s1,
                S_v9_ref=np.load(os.path.join(PATHS["v9_art"], f"{pname}_v9_score.npy")).astype(np.float32),
                S_v10_ref=np.load(os.path.join(PATHS["v10_art"], f"{pname}_v10_score.npy")).astype(np.float32),
                top30_v10=g3_t2_t[f"{pname}_v10hub_top30"],
                L_t2_v10=g3_t2_t[f"{pname}_v10hub_logits"],
                Stri_v10=g3_t2_t[f"{pname}_v10hub_Stri_30"],
                top30_v8=g3_t2_t[f"{pname}_v8hub_top30"],
                L_t2_v8=g3_t2_t[f"{pname}_v8hub_logits"],
                Stri_v8=g3_t2_t[f"{pname}_v8hub_Stri_30"],
                top20_v8=g3_t1_t[f"{pname}_v8hub_top20"],
                L_t1_v8=g3_t1_t[f"{pname}_v8hub_logits"],
                Sv6_v8=g3_t1_t[f"{pname}_v8hub_Sv6_20"],
                C_cent=C_cent,
                Q_cent=Q_cent,
                qn=qn,
                nc=float(cidx.shape[1]),
                zero_norm_pct=zero_norm_pct,
            )
        packed_t["zero_norm_json"] = np.array(json.dumps(zn_all))
        np.savez_compressed(cache_p, **packed_t)
        self._test_loaded = True

    def score_test_pool(self, pname: str, s2_cfg: dict, s3_cfg: dict) -> np.ndarray:
        self.load_test_assets()
        td = self.test_data[pname]
        S_pre = apply_stage2_recipe(
            td["S_s1"],
            td["top30_v10"], td["L_t2_v10"], td["Stri_v10"],
            td["top30_v8"], td["L_t2_v8"], td["Stri_v8"],
            td["top20_v8"], td["L_t1_v8"], td["Sv6_v8"],
            s2_cfg,
        )
        return apply_stage3_postproc(S_pre, s3_cfg, C=td["C_cent"], Q=td["Q_cent"], qn=td["qn"], nc=td["nc"])

    def eval_test_health(self, s2_cfg: dict, s3_cfg: dict) -> dict:
        self.load_test_assets()
        out = {}
        for pname in ("pub2", "priv2"):
            S1 = self.score_test_pool(pname, s2_cfg, s3_cfg)
            S2 = self.score_test_pool(pname, s2_cfg, s3_cfg)
            det = float(np.max(np.abs(S1 - S2)))
            assert det == 0.0 and np.isfinite(S1).all()
            h = distribution_health_audit(S1, S_v9=self.test_data[pname]["S_v9_ref"])
            h["det_diff"] = det
            h["max_zero_norm_pct"] = max(self.test_data[pname]["zero_norm_pct"].values())
            out[pname] = h
        return out
