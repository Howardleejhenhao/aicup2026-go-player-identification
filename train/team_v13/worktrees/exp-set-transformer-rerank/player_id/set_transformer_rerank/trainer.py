"""Backbone-agnostic 5-fold player-disjoint OOF trainer for smooth neural Stage-2 rerankers.

Strict invariants:
  - Train-fold-only standardization (mean/std on fold training queries ONLY) + clip [-5, 5].
  - Strict fold-val early stopping on listwise cross-entropy (zero test/s32 contact).
  - Supports Listwise Cross-Entropy + optional Pairwise Margin Ranking auxiliary loss.
  - Multi-seed deterministic training and inference (2-thread CPU safe).
  - Fold & seed-level resumable checkpointing (ckpt_path) and fold/seed subset execution.
"""
from __future__ import annotations

import os
import time
from typing import Dict, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import torch
import torch.nn.functional as F

from .models import build_rerank_model

torch.set_num_threads(2)


def fit_base_temp(s_base: np.ndarray, y_pos: np.ndarray) -> float:
    m = y_pos >= 0
    S = s_base[m].astype(np.float64)
    y = y_pos[m].astype(np.int64)
    rows = np.arange(len(y))
    return float(
        minimize_scalar(
            lambda t: float(np.mean(logsumexp(t * S, axis=1) - (t * S)[rows, y])),
            bounds=(0.1, 10.0),
            method="bounded",
        ).x
    )


def top30_mrr(scores: np.ndarray, y_pos: np.ndarray) -> float:
    m = y_pos >= 0
    S = scores[m]
    y = y_pos[m]
    s_true = S[np.arange(len(y)), y][:, None]
    ranks = (S > s_true).sum(axis=1) + 1
    out = np.zeros(len(y_pos), dtype=np.float64)
    out[m] = 1.0 / ranks
    return float(out.mean())


def _pairwise_margin_loss(logits: torch.Tensor, targets: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    """Permutation-invariant pairwise softplus margin loss focusing on hard negatives in Top-K."""
    B, K = logits.shape
    rows = torch.arange(B, device=logits.device)
    s_pos = logits[rows, targets].unsqueeze(1)
    mask = torch.ones((B, K), dtype=torch.bool, device=logits.device)
    mask[rows, targets] = False
    neg_logits = logits.masked_fill(~mask, -1e9)
    neg_w = F.softmax(neg_logits, dim=1) * mask.float()
    diff = margin - (s_pos - logits)
    loss_mat = F.softplus(diff) * neg_w
    return loss_mat.sum(dim=1).mean()


def _normalize_fold_only(
    arr: np.ndarray,
    tr_idx: np.ndarray,
    extra: Dict[str, np.ndarray],
    clip_val: float = 5.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Standardize strictly using training-fold statistics and clip to [-clip_val, clip_val]."""
    tr_flat = arr[tr_idx].reshape(-1, arr.shape[-1])
    mu = tr_flat.mean(axis=0, keepdims=True).astype(np.float32)
    sd = (tr_flat.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    arr_n = np.clip((arr - mu[None, :, :]) / sd[None, :, :], -clip_val, clip_val).astype(np.float32)
    ex_n = {
        k: np.clip((v - mu[None, :, :]) / sd[None, :, :], -clip_val, clip_val).astype(np.float32)
        for k, v in extra.items()
    }
    return arr_n, ex_n


def train_rerank_family(
    X_tr: np.ndarray,
    s_base_tr: np.ndarray,
    y_pos_tr: np.ndarray,
    fold_tr: np.ndarray,
    fidx: np.ndarray,
    arch: str,
    *,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    ff_dim: int = 128,
    hidden: int = 32,
    dropout: float = 0.25,
    lr: float = 1.5e-3,
    wd: float = 2e-2,
    epochs: int = 35,
    batch_size: int = 256,
    patience: int = 6,
    clip_val: float = 5.0,
    margin_weight: float = 0.0,
    margin_val: float = 0.5,
    sig_idx: Optional[np.ndarray] = None,
    ctx_idx: Optional[np.ndarray] = None,
    seeds: Sequence[int] = (42, 102, 202),
    extra_X: Optional[Dict[str, np.ndarray]] = None,
    extra_s_base: Optional[Dict[str, np.ndarray]] = None,
    check_determinism_key: Optional[str] = None,
    ckpt_path: Optional[str] = None,
    run_folds: Optional[Sequence[int]] = None,
    max_seeds_per_call: Optional[int] = None,
    verbose: bool = False,
) -> dict:
    """Train a 5-fold x multi-seed smooth neural reranker family strictly on training OOF folds.

    Saves checkpoint after EVERY seed so interrupted or chunked runs resume cleanly without
    wasting work. Backwards-compatible with fold-only checkpoints.
    """
    N, K, _ = X_tr.shape
    extra_X = extra_X or {}
    extra_s_base = extra_s_base or {}

    n_folds = int(fold_tr.max()) + 1
    n_seeds = len(seeds)
    assert n_folds == 5, f"Expected 5 folds, got {n_folds}"
    valid = y_pos_tr >= 0

    oof_delta = np.zeros((N, K), dtype=np.float64)
    ex_per_fold = {k: np.zeros((n_folds, v.shape[0], K), dtype=np.float64) for k, v in extra_X.items()}
    done_folds = np.zeros(n_folds, dtype=bool)
    done_fs = np.zeros((n_folds, n_seeds), dtype=bool)
    fold_eps = np.zeros((n_folds, n_seeds), dtype=np.float64)
    fold_nll = np.zeros((n_folds, n_seeds), dtype=np.float64)
    det_diff = 0.0

    if ckpt_path and os.path.exists(ckpt_path):
        z = np.load(ckpt_path)
        oof_delta = z["oof_delta"].astype(np.float64)
        done_folds = z["done_folds"].astype(bool)
        if "done_fs" in z.files:
            done_fs = z["done_fs"].astype(bool)
        else:
            for fk in range(n_folds):
                if done_folds[fk]:
                    done_fs[fk, :] = True
        fold_eps = z["fold_eps"].astype(np.float64)
        fold_nll = z["fold_nll"].astype(np.float64)
        det_diff = float(z["det_diff"])
        for k in extra_X.keys():
            ex_per_fold[k] = z[f"ex_{k}"].astype(np.float64)

    X_sel = X_tr[:, :, fidx].astype(np.float32)
    Xe_sel = {k: v[:, :, fidx].astype(np.float32) for k, v in extra_X.items()}

    if arch == "gated_bilinear":
        assert sig_idx is not None and ctx_idx is not None
        Xs_all = X_tr[:, :, sig_idx].astype(np.float32)
        Xc_all = X_tr[:, :, ctx_idx].astype(np.float32)
        Xes_all = {k: v[:, :, sig_idx].astype(np.float32) for k, v in extra_X.items()}
        Xec_all = {k: v[:, :, ctx_idx].astype(np.float32) for k, v in extra_X.items()}

    target_folds = list(range(n_folds)) if run_folds is None else [int(x) for x in run_folds]
    seeds_run = 0

    for fk in target_folds:
        if done_folds[fk]:
            if verbose:
                print(f"    [fold {fk}] already completed in ckpt, skipping", flush=True)
            continue
        if max_seeds_per_call is not None and seeds_run >= max_seeds_per_call:
            break

        tr_q = np.flatnonzero((fold_tr != fk) & valid)
        va_q = np.flatnonzero((fold_tr == fk) & valid)
        te_all = np.flatnonzero(fold_tr == fk)
        tau0 = fit_base_temp(s_base_tr[tr_q], y_pos_tr[tr_q])

        if arch == "gated_bilinear":
            Xs_n, Xes_n = _normalize_fold_only(Xs_all, tr_q, Xes_all, clip_val=clip_val)
            Xc_n, Xec_n = _normalize_fold_only(Xc_all, tr_q, Xec_all, clip_val=clip_val)
        else:
            X_n, Xe_n = _normalize_fold_only(X_sel, tr_q, Xe_sel, clip_val=clip_val)

        sb_va = torch.from_numpy(s_base_tr[va_q])
        y_va = torch.from_numpy(y_pos_tr[va_q].astype(np.int64))

        for si, sd in enumerate(seeds):
            if done_fs[fk, si]:
                continue
            if max_seeds_per_call is not None and seeds_run >= max_seeds_per_call:
                break
            ts0 = time.time()
            torch.manual_seed(sd + fk * 1000)
            rng = np.random.default_rng(sd + fk * 1000)

            model = build_rerank_model(
                arch=arch,
                in_dim=len(fidx),
                sig_dim=len(sig_idx) if sig_idx is not None else None,
                ctx_dim=len(ctx_idx) if ctx_idx is not None else None,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                ff_dim=ff_dim,
                hidden=hidden,
                dropout=dropout,
            )
            with torch.no_grad():
                model.log_tau.fill_(float(np.log(tau0)))

            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

            best_loss = 1e9
            best_state = None
            best_ep = 0
            bad = 0

            for ep in range(epochs):
                model.train()
                perm = rng.permutation(tr_q)
                for i0 in range(0, len(perm), batch_size):
                    bi = perm[i0 : i0 + batch_size]
                    opt.zero_grad(set_to_none=True)
                    sb_b = torch.from_numpy(s_base_tr[bi])
                    y_b = torch.from_numpy(y_pos_tr[bi].astype(np.int64))
                    if arch == "gated_bilinear":
                        logits, _ = model(torch.from_numpy(Xs_n[bi]), torch.from_numpy(Xc_n[bi]), sb_b)
                    else:
                        logits, _ = model(torch.from_numpy(X_n[bi]), sb_b)
                    loss = F.cross_entropy(logits, y_b)
                    if margin_weight > 0.0:
                        loss = loss + margin_weight * _pairwise_margin_loss(logits, y_b, margin=margin_val)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    if arch == "gated_bilinear":
                        vl, _ = model(torch.from_numpy(Xs_n[va_q]), torch.from_numpy(Xc_n[va_q]), sb_va)
                    else:
                        vl, _ = model(torch.from_numpy(X_n[va_q]), sb_va)
                    vloss = float(F.cross_entropy(vl, y_va).item())

                if vloss < best_loss - 1e-5:
                    best_loss = vloss
                    best_ep = ep + 1
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break

            fold_eps[fk, si] = best_ep
            fold_nll[fk, si] = best_loss
            model.load_state_dict(best_state)
            model.eval()

            with torch.no_grad():
                if arch == "gated_bilinear":
                    _, d_te = model(
                        torch.from_numpy(Xs_n[te_all]),
                        torch.from_numpy(Xc_n[te_all]),
                        torch.from_numpy(s_base_tr[te_all]),
                    )
                else:
                    _, d_te = model(torch.from_numpy(X_n[te_all]), torch.from_numpy(s_base_tr[te_all]))
                oof_delta[te_all] += d_te.numpy() / n_seeds

                for ek in extra_X.keys():
                    if arch == "gated_bilinear":
                        _, d_ex = model(
                            torch.from_numpy(Xes_n[ek]),
                            torch.from_numpy(Xec_n[ek]),
                            torch.from_numpy(extra_s_base[ek]),
                        )
                        if check_determinism_key == ek and fk == 0 and si == 0:
                            _, d_ex2 = model(
                                torch.from_numpy(Xes_n[ek]),
                                torch.from_numpy(Xec_n[ek]),
                                torch.from_numpy(extra_s_base[ek]),
                            )
                            det_diff = max(det_diff, float((d_ex - d_ex2).abs().max().item()))
                    else:
                        _, d_ex = model(torch.from_numpy(Xe_n[ek]), torch.from_numpy(extra_s_base[ek]))
                        if check_determinism_key == ek and fk == 0 and si == 0:
                            _, d_ex2 = model(torch.from_numpy(Xe_n[ek]), torch.from_numpy(extra_s_base[ek]))
                            det_diff = max(det_diff, float((d_ex - d_ex2).abs().max().item()))
                    ex_per_fold[ek][fk] += d_ex.numpy() / n_seeds

            done_fs[fk, si] = True
            if done_fs[fk].all():
                done_folds[fk] = True
            seeds_run += 1

            if ckpt_path:
                ckpt_d = dict(
                    oof_delta=oof_delta.astype(np.float32),
                    done_folds=done_folds,
                    done_fs=done_fs,
                    fold_eps=fold_eps,
                    fold_nll=fold_nll,
                    det_diff=np.array(det_diff, dtype=np.float64),
                )
                for ek in extra_X.keys():
                    ckpt_d[f"ex_{ek}"] = ex_per_fold[ek].astype(np.float32)
                np.savez_compressed(ckpt_path, **ckpt_d)

            if verbose:
                print(
                    f"    [fold {fk} seed {sd}] ep={best_ep:2d} nll={best_loss:.4f} in {time.time()-ts0:.1f}s",
                    flush=True,
                )

    all_done = bool(done_folds.all())
    ex_delta = {k: ex_per_fold[k].mean(axis=0) for k in extra_X.keys()}
    oof_delta = oof_delta - oof_delta.mean(axis=1, keepdims=True)
    ex_delta = {k: (v - v.mean(axis=1, keepdims=True)) for k, v in ex_delta.items()}
    oof_logits = (s_base_tr + oof_delta).astype(np.float32)
    ex_logits = {k: (extra_s_base[k] + ex_delta[k]).astype(np.float32) for k in ex_delta}
    return dict(
        completed=all_done,
        done_folds=done_folds.tolist(),
        done_fs=done_fs.tolist(),
        oof_delta=oof_delta.astype(np.float32),
        oof_logits=oof_logits,
        ex_delta={k: v.astype(np.float32) for k, v in ex_delta.items()},
        ex_logits=ex_logits,
        mean_ep=float(fold_eps[done_fs].mean()) if done_fs.any() else 0.0,
        mean_val_nll=float(fold_nll[done_fs].mean()) if done_fs.any() else 0.0,
        oof_mrr=top30_mrr(oof_logits, y_pos_tr) if all_done else 0.0,
        det_diff=det_diff,
    )
