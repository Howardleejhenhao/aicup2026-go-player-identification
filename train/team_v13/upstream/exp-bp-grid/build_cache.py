#!/usr/bin/env python3
"""exp-bp-grid / step 0: build a compact, read-only score cache for the Stage-3 BP grid search.

Reads (never writes) other experiments' artifacts:
  - exp-stylometry-v2 : stylo_v2_val_scores.npz   (R1_6P+StyloV2 stage-1 OOF (s31) / stage-2 (s32))
  - exp-gbdt-rerank   : gbdt_rerank_val_logits.npz (frozen v11 GBDT/3-family delta on top-30)
  - exp-v11-fusion    : s3x_v11_s1_stage1_score.npy
  - joint-emb pillar embeddings (only for the QA-ebBP candidate-only S_qq)
Writes ONLY into .bot/artifacts/exp-bp-grid/ :
  - cache_scores.npz  : S_king / S_v11gb for s31 & s32 + slice structure + labels (labels only used for eval)
  - cache_sqq.npz     : candidate-only query-query affinities (jplda_llr, stylov2_llr, jplda_wcos) per base pool

"king" == R1_6P + StyloV2 + frozen-GBDT stage-2 matrix == exactly what the 0.879 submission feeds into ebBP.
No network is trained. CPU only (2 threads).
"""
from __future__ import annotations

import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TORCH_NUM_THREADS"] = "2"

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = HERE
WT = os.path.join(REPO, ".worktrees")
sys.path.insert(0, os.path.join(WT, "exp-stage3-uot-bp", "player_id", "stage3_uot_bp"))
sys.path.insert(0, os.path.join(WT, "exp-joint-emb", "player_id", "joint_emb"))
sys.path.insert(0, os.path.join(WT, "exp-query-aware-ebbp", "player_id", "query_aware_ebbp"))

import common_joint as CJ  # noqa: E402
import qa_ebbp as QA  # noqa: E402
from stage3_algos import apply_stage3  # noqa: E402

ART = os.path.join(REPO, ".bot", "artifacts")
t0 = time.time()


def say(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)


ev = CJ.ValClean600Evaluator(load_layer2=False, load_test=False, say=lambda *a: None)
zv = np.load(os.path.join(ART, "exp-stylometry-v2", "stylo_v2_val_scores.npz"))
gb = np.load(os.path.join(ART, "exp-gbdt-rerank", "gbdt_rerank_val_logits.npz"))
rows = np.arange(4000)[:, None]

pack = {}
for sp_name in ("s31", "s32"):
    sp = ev.splits[sp_name]
    if sp_name == "s31":
        S_s1 = zv["s31_primary_s1_oof"].astype(np.float32)
        S_base = ev.build_stage2_val("s31", CJ.V11_S2_CFG, S_s1_override=S_s1).astype(np.float32)
    else:
        S_base = zv["s32_primary_s2"].astype(np.float32)
    tk = gb[f"{sp_name}_top30"].astype(np.int32)
    d = (gb[f"{sp_name}_ens3fam_logits"] - gb[f"{sp_name}_s2_30"]).astype(np.float32)
    S_king = S_base.copy()
    S_king[rows, tk] += d

    S_v11_s1 = np.load(os.path.join(ART, "exp-v11-fusion", f"{sp_name}_v11_s1_stage1_score.npy")).astype(np.float32)
    S_v11_s2 = ev.build_stage2_val(sp_name, CJ.V11_S2_CFG, S_s1_override=S_v11_s1).astype(np.float32)
    S_v11gb = S_v11_s2.copy()
    S_v11gb[rows, tk] += d

    pack[f"{sp_name}_king"] = S_king
    pack[f"{sp_name}_v11gb"] = S_v11gb
    pack[f"{sp_name}_ans"] = sp.ans.astype(np.int32)
    pack[f"{sp_name}_ans_player"] = np.asarray(sp.ans_player)
    pack[f"{sp_name}_sizes"] = np.asarray(sp.sizes).astype(np.int32)
    for sname in ("sing83", "sing78", "sing100", "clean_max"):
        sl = ev.l1[sp_name][sname]
        pack[f"{sp_name}_{sname}_gidx"] = np.asarray(sl["global_q_idx"]).astype(np.int32)
        pack[f"{sp_name}_{sname}_offs"] = np.asarray(sl["offsets"]).astype(np.int32)
        pack[f"{sp_name}_{sname}_bpool"] = np.asarray(sl["base_pool"]).astype(np.int32)
    say(f"built {sp_name}: king {S_king.shape}")

np.savez_compressed(os.path.join(OUT, "cache_scores.npz"), **pack)
say("saved cache_scores.npz")

# --- parity check: locked ebBP on s32/sing83 must reproduce 0.795709 (R1_6P+StyloV2+GBDT, frozen)
LOCK = dict(method="pool_adaptive", base_method="bp_mult", tau=0.25, rho2_min=0.02, rho2_max=0.8,
            coll_gain=1.0, rho3_ratio=1.0, n_iter=12, damp=0.5, gamma=1.0, stat_key="r2_emp")
sl = ev.l1["s32"]["sing83"]
sp = ev.splits["s32"]
r = []
for si in range(len(sl["base_pool"])):
    a, b = int(sl["offsets"][si]), int(sl["offsets"][si + 1])
    gi = sl["global_q_idx"][a:b]
    r.append(CJ.rr(apply_stage3(pack["s32_king"][gi], LOCK), sp.ans[gi]))
v = float(np.concatenate(r).mean())
say(f"PARITY locked ebBP s32/sing83 = {v:.6f} (expected 0.795709)")
assert abs(v - 0.795709) < 2e-6

# --- candidate-only S_qq (needed by QA-ebBP). Independent of S.
emb_val = CJ.load_pillar_embs_val(ev.assets)
sv2 = np.load(os.path.join(ART, "exp-stylometry-v2", "stylo_v2_embs.npz"))
assert np.array_equal(sv2["val_games"], emb_val["games"])
emb_val["blocks"]["stylo_v2_dna"] = CJ._l2(sv2["val_dna_comb"].astype(np.float32))
sq = {}
for sp_name in ("s31", "s32"):
    for pi, pool in enumerate(ev.splits[sp_name].pools):
        cidx_local = np.stack([ev.assets.loc(c) for c in pool["cand"]], axis=0)
        q_local = [ev.assets.loc(q) for q in pool["q"]]
        d_p = QA.build_pool_query_affinity(emb_val, cidx_local, q_local, joint_dim=384, shrink=0.40,
                                           shrink_b=0.25, nap_gamma=0.50, include_s2s=False)
        for k, v_ in d_p.items():
            sq[f"{sp_name}_p{pi}_{k}"] = v_.astype(np.float32)
        say(f"S_qq {sp_name} pool {pi} done")
np.savez_compressed(os.path.join(OUT, "cache_sqq.npz"), **sq)
say("saved cache_sqq.npz; DONE")
