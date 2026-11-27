#!/usr/bin/env python3
"""Shared loaders, schema adapters (S1 dryrun & S2 live), upgraded Joint Space,
candidate-only S_qq builder, optional G3 Tier-3 plug-in, and frozen evaluators for v12_ultra.

Strict invariants:
  - Pure local CPU (OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=2, 0 CCU).
  - Zero leakage: all Joint Space projections, cross-color alignments, NAP/PLDA,
    and Query-to-Query affinities S_qq are fitted STRICTLY pool-locally on candidate games.
  - Read-only access to all upstream worktrees/artifacts; writes ONLY to OUT_DIR.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from datetime import datetime
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))

# Read-only upstream worktree bridges (never modified)
V11_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v11")
V11P_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-v11-plus-rerank")
JOINT_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-joint-emb")
STR_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-set-transformer-rerank")
QA_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-query-aware-ebbp")
STAGE3_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-stage3-uot-bp")
VC600_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-val-clean600")
V10_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-fuse-v10-mega")
RERANK_WT = os.path.join(REPO_ROOT, ".worktrees", "exp-rerank")
V7_WT = os.path.join(REPO_ROOT, ".worktrees", "v7-submit")
V9_WT = os.path.join(REPO_ROOT, ".worktrees", "fuse-v9-stylo-g3")

for _p in (
    WORKTREE,
    QA_WT,
    STR_WT,
    STAGE3_WT,
    VC600_WT,
    os.path.join(QA_WT, "player_id", "query_aware_ebbp"),
    os.path.join(STR_WT, "player_id", "set_transformer_rerank"),
    os.path.join(STAGE3_WT, "player_id", "stage3_uot_bp"),
    os.path.join(V11P_WT, "player_id", "v11_plus_rerank"),
    os.path.join(JOINT_WT, "player_id", "joint_emb"),
    os.path.join(V11_WT, "player_id", "fusion_v11"),
    os.path.join(V10_WT, "player_id", "fusion_v10"),
    os.path.join(REPO_ROOT, "player_id"),
    os.path.join(REPO_ROOT, "player_id", "humansl"),
    RERANK_WT,
    os.path.join(V7_WT, "player_id", "humansl"),
    os.path.join(V9_WT, "player_id", "stylometry"),
    os.path.join(V9_WT, "player_id", "fusion_v9"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common_v11 as C11  # noqa: E402
import common_v11p as CV  # noqa: E402
import common_joint as CJ  # noqa: E402
import common_qa as CQA  # noqa: E402
import qa_ebbp as QAE  # noqa: E402
from stage3_algos import apply_stage3, estimate_pool_collision_stats  # noqa: E402
from features_v11p import build_top30_features_v11p  # noqa: E402
from player_id.set_transformer_rerank.trainer import train_rerank_family, top30_mrr  # noqa: E402
from player_id.set_transformer_rerank.simplex_blend import (  # noqa: E402
    fit_simplex_nll_weights,
    compute_residual_corr_matrix,
)

DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-v12-ultra")
DEFAULT_G2A_S1_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-g2a-scale-s1")
DEFAULT_G2A_S2_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-g2a-scale-s2")
STYLO_V2_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-stylometry-v2")
JOINT_S1_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-joint-emb")
STR_ART_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-set-transformer-rerank")
QA_ART_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-query-aware-ebbp")
STAGE3_ART_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-stage3-uot-bp")
V11_ART_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-v11-fusion")

ONLINE_V11_S1_CSV = os.path.join(V11_ART_DIR, "submission_player_d3_hsl_v11_s1.csv")
ONLINE_14_EBBP_CSV = os.path.join(STAGE3_ART_DIR, "sub_v11_plus_slot4.csv")
QA_LOCKED_JSON = os.path.join(QA_ART_DIR, "s31_locked_qa_ebbp.json")

# Locked Stage-3 configs matching exp-set-transformer-rerank & exp-query-aware-ebbp
CFG_NOPP = dict(method="none")
CFG_DUALSM = dict(method="dual_softmax", temp_c=0.40, beta_c=0.20)
CFG_EBBP = dict(
    method="pool_adaptive",
    base_method="bp_mult",
    tau=0.25,
    rho2_min=0.02,
    rho2_max=0.80,
    coll_gain=1.0,
    rho3_ratio=1.0,
    n_iter=12,
    damp=0.5,
    gamma=1.0,
    stat_key="r2_emp",
)

# Historical frozen s32 reference anchors (verified to 6 decimals)
ANCHOR_ONLINE_14_EBBP_SING83 = 0.795709
ANCHOR_ONLINE_14_EBBP_MEAN3 = 0.800662
ANCHOR_LOCAL_BEST_QAEBBP_SING83 = 0.798746
ANCHOR_LOCAL_BEST_QAEBBP_MEAN3 = 0.802253
ANCHOR_LOCAL_BEST_QAEBBP_SING100 = 0.814732
ANCHOR_LOCAL_BEST_QAEBBP_CMAX = 0.769129
ANCHOR_KING_ORIG_S32_NOEM = 0.782368

# Exact G2-A Stage 1 vs Stage 2 score family specs (audited against score_g2a_s2.py!)
G2A_S1_FAMILIES = ("full5", "mp3", "inv3", "lda3")
G2A_S2_FAMILIES = ("full5", "mp5", "inv5", "pglu3", "lda3")
G2A_PRIMITIVES = ("bal_l2", "sub_both", "cent", "g2g", "pool_plda", "bal_blend", "mix_cb")

# Upgraded Joint Space presets (include Stylo-v2 DNA + S2 5-family blocks)
V12_JOINT_PRESETS: dict[str, dict[str, float]] = {
    # Stage-1 7P baseline (6P_withSeq3 + Stylo-v2 DNA)
    "7P_s1_only": {
        "v6_A": 1.0,
        "v6_seq": 1.1,
        "stylo_full": 1.2,
        "stylo_inv": 0.9,
        "g4": 0.8,
        "g2a_full": 1.3,
        "g2a_mp": 1.5,
        "g2a_inv": 1.2,
        "g2a_lda": 0.7,
        "tacseq": 1.0,
        "seq3": 0.7,
        "stylo_v2_dna": 1.4,
    },
    # Stage-2 replacement (replaces 200k S1 blocks with 846k S2 5-family blocks incl. pglu3)
    "7P_s2_replace": {
        "v6_A": 1.0,
        "v6_seq": 1.1,
        "stylo_full": 1.2,
        "stylo_inv": 0.9,
        "g4": 0.8,
        "g2a_s2_full": 1.4,
        "g2a_s2_mp": 1.6,
        "g2a_s2_inv": 1.3,
        "g2a_s2_pglu": 1.4,
        "g2a_s2_lda": 0.8,
        "tacseq": 1.0,
        "seq3": 0.7,
        "stylo_v2_dna": 1.4,
    },
    # Stage-1 + Stage-2 coexistence (keeps S1 with attenuated weights alongside S2 5-family blocks)
    "8P_s1_s2_coexist": {
        "v6_A": 1.0,
        "v6_seq": 1.1,
        "stylo_full": 1.2,
        "stylo_inv": 0.9,
        "g4": 0.8,
        "g2a_full": 0.5,
        "g2a_mp": 0.6,
        "g2a_inv": 0.5,
        "g2a_lda": 0.3,
        "g2a_s2_full": 1.3,
        "g2a_s2_mp": 1.5,
        "g2a_s2_inv": 1.2,
        "g2a_s2_pglu": 1.4,
        "g2a_s2_lda": 0.8,
        "tacseq": 1.0,
        "seq3": 0.7,
        "stylo_v2_dna": 1.4,
    },
}

DEFAULT_JOINT_HP = dict(
    joint_dim=256,
    shrink=0.45,
    shrink_b=0.30,
    nap_gamma=0.50,
    len_norm=True,
)


def say(msg: str, t0: float | None = None) -> None:
    if t0 is None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    else:
        print(f"[v12_ultra {time.time() - t0:6.1f}s] {msg}", flush=True)


def dir_size_mb(path: str) -> float:
    total = 0
    if not os.path.isdir(path):
        return 0.0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total / 1e6


def cleanup_tmp_files(out_dir: str) -> list[str]:
    removed = []
    if not os.path.isdir(out_dir):
        return removed
    for fn in sorted(os.listdir(out_dir)):
        if fn.startswith("_tmp_"):
            fp = os.path.join(out_dir, fn)
            if os.path.isfile(fp):
                os.remove(fp)
                removed.append(fn)
    return removed


def update_state(out_dir: str, stage: str, status: str = "in_progress", extra: dict | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "state.json")
    st = json.load(open(p)) if os.path.exists(p) else {}
    st["track"] = "exp-v12-ultra"
    st["worktree"] = WORKTREE
    st["branch"] = "exp/v12-ultra"
    st["status"] = status
    st["stage"] = stage
    st["updated_at"] = datetime.now().astimezone().isoformat()
    comp = list(st.get("completed", []))
    if stage not in comp and stage != "init":
        comp.append(stage)
    st["completed"] = comp
    if extra:
        st.update(extra)
    with open(p, "w") as f:
        json.dump(st, f, indent=2)
    return st


def load_locked_qa_ebbp_cfg() -> dict:
    d = json.load(open(QA_LOCKED_JSON))
    return dict(d["locked_cfg"])


def _l2(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return (X / np.maximum(n, 1e-8)).astype(np.float32)


def _assert_finite_dict(d: dict[str, np.ndarray], tag: str) -> None:
    for k, v in d.items():
        if np.issubdtype(v.dtype, np.floating):
            assert np.isfinite(v).all(), f"Non-finite values in {tag}[{k}]!"


# =============================================================================
# 1. G2-A Stage 2 Contract Loaders (strict schema, ID parity, 0 NaN/Inf)
# =============================================================================
def parse_g2a_s2_emb_blocks(z_npz, expected_games: np.ndarray, split_tag: str) -> dict[str, np.ndarray]:
    """Load & verify G2-A Stage 2 (846k, 5 families, 21 keys) game-level embeddings.

    Verified contract from score_g2a_s2.py:
      - games: [41347] (val) or [14200] (test)
      - full_s0..s4, mp_s0..s4, inv_s0..s4, pglu_s0..s2, lda_full_256, lda_mp_256, lda_inv_256
    """
    assert "games" in z_npz.files, f"{split_tag}: missing 'games' key in g2a_s2 embs"
    assert np.array_equal(z_npz["games"].astype(np.int64), expected_games.astype(np.int64)), (
        f"{split_tag}: g2a_s2 games ID parity mismatch!"
    )

    full_keys = sorted([k for k in z_npz.files if k.startswith("full_s")])
    mp_keys = sorted([k for k in z_npz.files if k.startswith("mp_s")])
    inv_keys = sorted([k for k in z_npz.files if k.startswith("inv_s")])
    pglu_keys = sorted([k for k in z_npz.files if k.startswith("pglu_s")])
    lda_keys = [k for k in ("lda_full_256", "lda_mp_256", "lda_inv_256") if k in z_npz.files]

    assert len(full_keys) >= 1, f"{split_tag}: missing full_s* keys in g2a_s2 embs"
    assert len(mp_keys) >= 1, f"{split_tag}: missing mp_s* keys in g2a_s2 embs"
    assert len(inv_keys) >= 1, f"{split_tag}: missing inv_s* keys in g2a_s2 embs"
    assert len(pglu_keys) >= 1, f"{split_tag}: missing pglu_s* keys in g2a_s2 embs"
    assert len(lda_keys) >= 1, f"{split_tag}: missing lda_*_256 keys in g2a_s2 embs"

    def _cat(keys: list[str]) -> np.ndarray:
        parts = []
        for k in keys:
            arr = z_npz[k].astype(np.float32)
            assert arr.shape[0] == len(expected_games), f"{split_tag}[{k}] bad rows {arr.shape}"
            assert np.isfinite(arr).all(), f"{split_tag}[{k}] non-finite values!"
            parts.append(_l2(arr))
        return _l2(np.concatenate(parts, axis=1))

    blocks = dict(
        g2a_s2_full=_cat(full_keys),
        g2a_s2_mp=_cat(mp_keys),
        g2a_s2_inv=_cat(inv_keys),
        g2a_s2_pglu=_cat(pglu_keys),
        g2a_s2_lda=_cat(lda_keys),
    )
    _assert_finite_dict(blocks, f"g2a_s2_embs_{split_tag}")
    return blocks


def load_g2a_s2_scores_verified(
    g2a_s2_dir: str,
    ref_pub2_qids: np.ndarray | None = None,
    ref_pub2_cids: np.ndarray | None = None,
    ref_priv2_qids: np.ndarray | None = None,
    ref_priv2_cids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Load & contract-verify g2a_s2_{val,test}_scores.npz from score_g2a_s2.py."""
    vp = os.path.join(g2a_s2_dir, "g2a_s2_val_scores.npz")
    tp = os.path.join(g2a_s2_dir, "g2a_s2_test_scores.npz")
    assert os.path.exists(vp), f"Missing G2-A S2 val scores: {vp}"
    assert os.path.exists(tp), f"Missing G2-A S2 test scores: {tp}"

    vz = np.load(vp)
    tz = np.load(tp)

    req_fams = G2A_S2_FAMILIES
    req_prims = ("bal_blend", "mix_cb", "bal_l2", "pool_plda")
    req_ens = ("ens_mlp3_bal_blend", "ens_nn4_bal_blend", "ens_all5_bal_blend", "ens_all5_mix_cb")

    for sn in ("s31", "s32"):
        for fn in req_fams:
            for pr in req_prims:
                k = f"{sn}_{fn}_{pr}"
                assert k in vz.files, f"Missing required val key: {k}"
                a = vz[k]
                assert a.shape == (4000, 400), f"Bad val shape {k}: {a.shape}"
                assert np.isfinite(a).all(), f"Non-finite val key: {k}"
        for ek in req_ens:
            k = f"{sn}_{ek}"
            assert k in vz.files, f"Missing required val ens key: {k}"
            assert vz[k].shape == (4000, 400) and np.isfinite(vz[k]).all()

    for pn, rq, rc in (
        ("pub2", ref_pub2_qids, ref_pub2_cids),
        ("priv2", ref_priv2_qids, ref_priv2_cids),
    ):
        assert f"{pn}_qids" in tz.files and f"{pn}_cand_ids" in tz.files, f"Missing IDs in test {pn}"
        if rq is not None:
            assert np.array_equal(tz[f"{pn}_qids"], rq), f"G2-A S2 {pn}_qids mismatch!"
        if rc is not None:
            assert np.array_equal(tz[f"{pn}_cand_ids"], rc), f"G2-A S2 {pn}_cand_ids mismatch!"
        for fn in req_fams:
            for pr in req_prims:
                k = f"{pn}_{fn}_{pr}"
                assert k in tz.files, f"Missing required test key: {k}"
                a = tz[k]
                assert a.shape == (400, 600), f"Bad test shape {k}: {a.shape}"
                assert np.isfinite(a).all(), f"Non-finite test key: {k}"
        for ek in req_ens:
            k = f"{pn}_{ek}"
            assert k in tz.files, f"Missing required test ens key: {k}"
            assert tz[k].shape == (400, 600) and np.isfinite(tz[k]).all()

    return dict(val=vz, test=tz, val_path=vp, test_path=tp)


# =============================================================================
# 2. Optional G3 Tier-3 Plug-in Loader (--g3-t3-npz)
# =============================================================================
def load_g3_t3_optional(
    g3_t3_spec: str | None,
    ref_pub2_qids: np.ndarray | None = None,
    ref_pub2_cids: np.ndarray | None = None,
    ref_priv2_qids: np.ndarray | None = None,
    ref_priv2_cids: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]] | None:
    """Load optional G3 Tier-3 (EvoformerV3) val/test Top-30 logits if provided.

    Accepts either:
      - None / "" -> cleanly skipped (returns None)
      - A directory containing `g3_t3_val_logits.npz` and `g3_t3_test_logits.npz`
      - A comma-separated pair `val_npz,test_npz`
    """
    if not g3_t3_spec:
        return None
    if "," in g3_t3_spec:
        vp, tp = [x.strip() for x in g3_t3_spec.split(",", 1)]
    elif os.path.isdir(g3_t3_spec):
        vp = os.path.join(g3_t3_spec, "g3_t3_val_logits.npz")
        tp = os.path.join(g3_t3_spec, "g3_t3_test_logits.npz")
    else:
        raise ValueError(
            f"--g3-t3-npz must be a directory with g3_t3_{{val,test}}_logits.npz or 'val.npz,test.npz': {g3_t3_spec}"
        )
    assert os.path.exists(vp), f"Missing G3 Tier-3 val npz: {vp}"
    assert os.path.exists(tp), f"Missing G3 Tier-3 test npz: {tp}"
    vz = np.load(vp)
    tz = np.load(tp)

    out: dict[str, dict[str, np.ndarray]] = {}
    for sn in ("s31", "s32"):
        top = vz[f"{sn}_v11hub_top30"].astype(np.int32)
        logits = vz[f"{sn}_v11hub_logits"].astype(np.float32)
        pure_delta = vz[f"{sn}_v11hub_pure_delta"].astype(np.float32)
        spenta = vz[f"{sn}_v11hub_Spenta_30"].astype(np.float32)
        assert top.shape == (4000, 30) and logits.shape == (4000, 30)
        assert np.isfinite(logits).all() and np.isfinite(pure_delta).all() and np.isfinite(spenta).all()
        out[sn] = dict(top=top, logits=logits, pure_delta=pure_delta, spenta=spenta)

    for pn, rq, rc in (
        ("pub2", ref_pub2_qids, ref_pub2_cids),
        ("priv2", ref_priv2_qids, ref_priv2_cids),
    ):
        if rq is not None and f"{pn}_qids" in tz.files:
            assert np.array_equal(tz[f"{pn}_qids"], rq), f"G3-T3 {pn}_qids mismatch!"
        if rc is not None and f"{pn}_cand_ids" in tz.files:
            assert np.array_equal(tz[f"{pn}_cand_ids"], rc), f"G3-T3 {pn}_cand_ids mismatch!"
        top = tz[f"{pn}_v11hub_top30"].astype(np.int32)
        logits = tz[f"{pn}_v11hub_logits"].astype(np.float32)
        pure_delta = tz[f"{pn}_v11hub_pure_delta"].astype(np.float32)
        spenta = tz[f"{pn}_v11hub_Spenta_30"].astype(np.float32)
        assert top.shape == (400, 30) and logits.shape == (400, 30)
        assert np.isfinite(logits).all() and np.isfinite(pure_delta).all() and np.isfinite(spenta).all()
        out[pn] = dict(top=top, logits=logits, pure_delta=pure_delta, spenta=spenta)
    return out


# =============================================================================
# 3. Upgraded Multi-Pillar Embedding Bundles & Joint Space / S_qq Builders
# =============================================================================
def load_emb_bundle_v12_val(assets, g2a_s2_dir: str | None = None) -> dict:
    """Load val game-level embeddings: 6P (CJ) + Stylo-v2 DNA + optional G2-A S2 5-family."""
    bundle = CJ.load_pillar_embs_val(assets)
    vg = bundle["games"]

    # Add Stylo-v2 DNA 192d embedding
    sv2 = np.load(os.path.join(STYLO_V2_DIR, "stylo_v2_embs.npz"))
    assert np.array_equal(sv2["val_games"].astype(np.int64), vg.astype(np.int64)), "stylo_v2 val_games mismatch!"
    bundle["blocks"]["stylo_v2_dna"] = _l2(sv2["val_dna_comb"].astype(np.float32))

    # Optionally attach G2-A Stage 2 (5 families, 21 keys)
    if g2a_s2_dir is not None:
        ep = os.path.join(g2a_s2_dir, "g2a_s2_val_embs.npz")
        assert os.path.exists(ep), f"Missing G2-A S2 val embs: {ep}"
        s2z = np.load(ep)
        s2_blocks = parse_g2a_s2_emb_blocks(s2z, vg, "val")
        bundle["blocks"].update(s2_blocks)
        bundle["has_g2a_s2"] = True
    else:
        bundle["has_g2a_s2"] = False
    return bundle


def load_emb_bundle_v12_test(g2a_s2_dir: str | None = None) -> dict:
    """Load test game-level embeddings (14,200 id2 games): 6P + Stylo-v2 DNA + optional G2-A S2."""
    bundle = CJ.load_pillar_embs_test()
    tg = bundle["games"]

    sv2 = np.load(os.path.join(STYLO_V2_DIR, "stylo_v2_embs.npz"))
    assert np.array_equal(sv2["test_games"].astype(np.int64), tg.astype(np.int64)), "stylo_v2 test_games mismatch!"
    bundle["blocks"]["stylo_v2_dna"] = _l2(sv2["test_dna_comb"].astype(np.float32))

    if g2a_s2_dir is not None:
        ep = os.path.join(g2a_s2_dir, "g2a_s2_test_embs.npz")
        assert os.path.exists(ep), f"Missing G2-A S2 test embs: {ep}"
        s2z = np.load(ep)
        s2_blocks = parse_g2a_s2_emb_blocks(s2z, tg, "test")
        bundle["blocks"].update(s2_blocks)
        bundle["has_g2a_s2"] = True
    else:
        bundle["has_g2a_s2"] = False
    return bundle


def register_v12_joint_presets() -> None:
    """Register v12_ultra joint presets into CJ.PILLAR_PRESETS cleanly (in-memory only)."""
    for k, v in V12_JOINT_PRESETS.items():
        CJ.PILLAR_PRESETS[k] = dict(v)


def score_val_joint_bc_v12(
    assets,
    sp,
    emb_bundle: dict,
    preset_name: str,
    joint_hp: dict | None = None,
) -> dict[str, np.ndarray]:
    """Run candidate-only Joint Space Methods B + C across all 8 pools of a val split."""
    register_v12_joint_presets()
    hp = dict(DEFAULT_JOINT_HP)
    if joint_hp:
        hp.update(joint_hp)
    res = CJ.score_val_split_all_methods(
        assets,
        sp,
        emb_bundle,
        preset_name=preset_name,
        joint_dim=int(hp["joint_dim"]),
        shrink=float(hp["shrink"]),
        shrink_b=float(hp["shrink_b"]),
        nap_gamma=float(hp["nap_gamma"]),
        len_norm=bool(hp["len_norm"]),
        compute_s2s=True,
        fast_only=False,
    )
    out = {c: res[c].astype(np.float32) for c in CV.COL_BC}
    _assert_finite_dict(out, f"joint_bc_val_{preset_name}")
    return out


def score_test_joint_bc_v12(
    emb_bundle_test: dict,
    preset_name: str,
    joint_hp: dict | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Run candidate-only Joint Space Methods B + C on pub2 & priv2 test pools."""
    register_v12_joint_presets()
    hp = dict(DEFAULT_JOINT_HP)
    if joint_hp:
        hp.update(joint_hp)
    tp = emb_bundle_test["tp"]
    out = {}
    for pi, p in enumerate(tp["pools"]):
        if p["kind"] != "id2":
            continue
        pname = p["name"]
        res = CJ.score_test_pool_all_methods(
            emb_bundle_test,
            pool_idx=pi,
            preset_name=preset_name,
            joint_dim=int(hp["joint_dim"]),
            shrink=float(hp["shrink"]),
            shrink_b=float(hp["shrink_b"]),
            nap_gamma=float(hp["nap_gamma"]),
            len_norm=bool(hp["len_norm"]),
            compute_s2s=True,
            fast_only=False,
        )
        out[pname] = {c: res[c].astype(np.float32) for c in CV.COL_BC}
        _assert_finite_dict(out[pname], f"joint_bc_test_{pname}_{preset_name}")
    return out


def build_pool_query_affinity_v12(
    emb_bundle: dict,
    cand_local_idx: np.ndarray,
    q_local_list: list[np.ndarray],
    preset_name: str = "7P_s2_replace",
    joint_dim: int = 384,
    shrink: float = 0.40,
    shrink_b: float = 0.25,
    nap_gamma: float = 0.50,
    include_s2s: bool = False,
) -> dict[str, np.ndarray]:
    """Candidate-only Query-to-Query affinity S_qq upgraded to use v12 preset (incl. G2-A S2 5-family)."""
    weights = V12_JOINT_PRESETS[preset_name]
    nC, nc = cand_local_idx.shape
    c_flat = cand_local_idx.reshape(-1)
    q_flat = np.concatenate(q_local_list) if len(q_local_list) else np.empty(0, np.int64)
    uniq, inv = np.unique(np.concatenate([c_flat, q_flat]), return_inverse=True)
    c_p = inv[: len(c_flat)].reshape(nC, nc)
    q_p_flat = inv[len(c_flat) :]
    q_lens = np.array([len(q) for q in q_local_list], dtype=np.int32)
    q_offs = np.concatenate([[0], np.cumsum(q_lens[:-1])])
    q_p_list = [q_p_flat[o : o + l] for o, l in zip(q_offs, q_lens)]

    M = len(uniq)
    cand_mask = np.zeros(M, dtype=bool)
    cand_mask[c_p.reshape(-1)] = True
    scol_p = emb_bundle["scol"][uniq]
    blocks = emb_bundle["blocks"]
    masks = emb_bundle["masks"]

    parts = []
    for bname, w_b in weights.items():
        if bname not in blocks:
            continue
        Xb = blocks[bname][uniq].astype(np.float32)
        if bname in masks:
            bm = masks[bname][uniq]
            valid_c = cand_mask & bm
            if valid_c.sum() < 10:
                continue
            mu_b = Xb[valid_c].mean(axis=0, keepdims=True)
            Xb = Xb - mu_b
            Xb[~bm] = 0.0
            rms = float(np.sqrt(np.mean(np.sum(Xb[valid_c] ** 2, axis=1)))) + 1e-8
        else:
            mu_b = Xb[cand_mask].mean(axis=0, keepdims=True)
            Xb = Xb - mu_b
            rms = float(np.sqrt(np.mean(np.sum(Xb[cand_mask] ** 2, axis=1)))) + 1e-8
        parts.append(Xb * np.float32(np.sqrt(float(w_b)) / rms))

    X_cat = np.concatenate(parts, axis=1)
    X_joint = CJ._rsvd_project_cand(X_cat, cand_mask, joint_dim, n_iter=2, seed=42)
    X_joint = CJ._l2(X_joint).astype(np.float64)

    X_cc, S_dBW_cc = CJ._apply_cross_color_procrustes(X_joint, c_p, scol_p, mode="center_only")
    mu0, Sw, Sb = QAE._fit_cand_plda_params(
        X_cc, c_p, scol_p,
        shrink=shrink, shrink_b=shrink_b, lam_bal=0.5,
        extra_Sw=S_dBW_cc, extra_Sw_gamma=nap_gamma,
    )
    mq = CJ._color_balanced_query_means(X_cc, q_p_list, scol_p)
    jplda_llr, jplda_wcos = QAE._exact_plda_two_query_llr(mq, q_lens, mu0, Sw, Sb)

    out = dict(
        jplda_llr=jplda_llr.astype(np.float32),
        jplda_wcos=jplda_wcos.astype(np.float32),
    )

    if include_s2s:
        ew, Uw = np.linalg.eigh(0.5 * (Sw + Sw.T))
        ew = np.clip(ew, 1e-8, None)
        Sw_isqrt = (Uw * (1.0 / np.sqrt(ew))) @ Uw.T
        el, Q = np.linalg.eigh(0.5 * (Sw_isqrt @ Sb @ Sw_isqrt + (Sw_isqrt @ Sb @ Sw_isqrt).T))
        el = np.clip(el, 0.0, None)
        W_disc = (Sw_isqrt @ Q) * np.sqrt(el / (el + 1.0))[None, :]
        Z_games = QAE._l2_rows((X_cc - mu0[None, :]) @ W_disc)
        out["jplda_s2s"] = QAE._game_set2set_qq_lse(Z_games, q_p_list, tau=0.20).astype(np.float32)

    if "stylo_v2_dna" in blocks:
        Xv2 = blocks["stylo_v2_dna"][uniq].astype(np.float64)
        mu_v2 = Xv2[cand_mask].mean(axis=0, keepdims=True)
        Xv2 = QAE._l2_rows(Xv2 - mu_v2)
        Xv2_cc, S_dBW_v2 = CJ._apply_cross_color_procrustes(Xv2, c_p, scol_p, mode="center_only")
        mu0_v2, Sw_v2, Sb_v2 = QAE._fit_cand_plda_params(
            Xv2_cc, c_p, scol_p,
            shrink=0.30, shrink_b=0.20, lam_bal=0.5,
            extra_Sw=S_dBW_v2, extra_Sw_gamma=0.50,
        )
        mq_v2 = CJ._color_balanced_query_means(Xv2_cc, q_p_list, scol_p)
        v2_llr, v2_wcos = QAE._exact_plda_two_query_llr(mq_v2, q_lens, mu0_v2, Sw_v2, Sb_v2)
        out["stylov2_llr"] = v2_llr.astype(np.float32)
        out["stylov2_wcos"] = v2_wcos.astype(np.float32)

    _assert_finite_dict(out, f"sqq_{preset_name}")
    return out


def build_val_sqq_all_pools(assets, sp, emb_bundle: dict, preset_name: str) -> list[dict[str, np.ndarray]]:
    """Build candidate-only S_qq dictionaries for all 8 pools of a val split."""
    out = []
    for p in sp.pools:
        cidx = assets.loc(np.stack(p["cand"]))
        q_list = [assets.loc(g) for g in p["q"]]
        out.append(build_pool_query_affinity_v12(emb_bundle, cidx, q_list, preset_name=preset_name, include_s2s=False))
    return out


def build_test_sqq_all_pools(emb_bundle_test: dict, preset_name: str) -> dict[str, dict[str, np.ndarray]]:
    """Build candidate-only S_qq dictionaries for pub2 and priv2."""
    tp = emb_bundle_test["tp"]
    id2_games = emb_bundle_test["games"]
    g2loc = {int(g): i for i, g in enumerate(id2_games.tolist())}
    out = {}
    for p in tp["pools"]:
        if p["kind"] != "id2":
            continue
        pname = p["name"]
        cidx = np.vectorize(g2loc.__getitem__, otypes=[np.int64])(np.stack(p["cand"]))
        q_list = [np.array([g2loc[int(g)] for g in qg], dtype=np.int64) for _, qg in p["q"]]
        out[pname] = build_pool_query_affinity_v12(
            emb_bundle_test, cidx, q_list, preset_name=preset_name, include_s2s=False
        )
    return out


def save_sqq_npz(path: str, s31_list: list[dict], s32_list: list[dict], test_dict: dict[str, dict]) -> None:
    payload = {}
    for sn, lst in (("s31", s31_list), ("s32", s32_list)):
        for pi, d in enumerate(lst):
            for k, v in d.items():
                payload[f"{sn}_p{pi}_{k}"] = v.astype(np.float16)
    for pn, d in test_dict.items():
        for k, v in d.items():
            payload[f"{pn}_{k}"] = v.astype(np.float16)
    np.savez_compressed(path, **payload)


def load_sqq_npz(path: str) -> tuple[list[dict], list[dict], dict[str, dict]]:
    z = np.load(path)
    def _load_val(sn: str) -> list[dict]:
        lst = []
        for pi in range(8):
            pref = f"{sn}_p{pi}_"
            d = {k[len(pref):]: z[k].astype(np.float32) for k in z.files if k.startswith(pref)}
            lst.append(d)
        return lst
    test_d = {}
    for pn in ("pub2", "priv2"):
        pref = f"{pn}_"
        test_d[pn] = {k[len(pref):]: z[k].astype(np.float32) for k in z.files if k.startswith(pref)}
    return _load_val("s31"), _load_val("s32"), test_d


# =============================================================================
# 4. Unified Stage-3 Evaluation Helpers (NoPP / DualSM / ebBP / QA-ebBP)
# =============================================================================
def eval_all_stage3_on_split(
    ev,
    split_name: str,
    S_full: np.ndarray,
    sqq_by_pool: list[dict[str, np.ndarray]],
    qa_cfg: dict,
) -> dict[str, dict]:
    """Evaluate S_full on clean_sub_{s31,s32} across NoPP, DualSM, ebBP, and QA-ebBP."""
    res_nopp = CQA.eval_clean_split_with_fn(
        ev, split_name, S_full, lambda S, ctx: apply_stage3(S, CFG_NOPP)
    )
    res_dsm = CQA.eval_clean_split_with_fn(
        ev, split_name, S_full, lambda S, ctx: apply_stage3(S, CFG_DUALSM)
    )
    res_ebbp = CQA.eval_clean_split_with_fn(
        ev, split_name, S_full, lambda S, ctx: apply_stage3(S, CFG_EBBP)
    )
    res_qa = CQA.eval_clean_split_with_fn(
        ev,
        split_name,
        S_full,
        lambda S, ctx: QAE.apply_qa_ebbp(S, cfg=qa_cfg, S_qq_emb=ctx["S_qq_dict"]),
        S_qq_by_base_pool=sqq_by_pool,
    )
    return dict(nopp=res_nopp, dualsm=res_dsm, ebbp=res_ebbp, qa_ebbp=res_qa)
