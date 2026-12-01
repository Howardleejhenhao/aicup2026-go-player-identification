#!/usr/bin/env python3
"""Pure PyTorch Residual Shortlist Meta-Ranker runner (ZERO lightgbm import -> zero libomp conflict).

Includes early stopping (patience=8) and incremental checkpointing (--only) for fast 2-thread CPU runs.
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, ".bot", "artifacts", "exp-gbdt-rerank")


def fit_base_temp(s_base: np.ndarray, y_pos: np.ndarray) -> float:
    m = y_pos >= 0
    S = s_base[m].astype(np.float64)
    y = y_pos[m].astype(np.int64)
    rows = np.arange(len(y))
    return float(minimize_scalar(lambda t: float(np.mean(logsumexp(t * S, axis=1) - (t * S)[rows, y])), bounds=(0.1, 10.0), method="bounded").x)


def top30_mrr(scores: np.ndarray, y_pos: np.ndarray) -> float:
    m = y_pos >= 0
    S = scores[m]
    y = y_pos[m]
    s_true = S[np.arange(len(y)), y][:, None]
    ranks = (S > s_true).sum(axis=1) + 1
    out = np.zeros(len(y_pos), dtype=np.float64)
    out[m] = 1.0 / ranks
    return float(out.mean())


class ResidContextMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.35, use_attn: bool = False):
        super().__init__()
        self.use_attn = use_attn
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if use_attn:
            self.attn_ln = nn.LayerNorm(hidden)
            self.attn = nn.MultiheadAttention(hidden, num_heads=4, dropout=dropout, batch_first=True)
            self.ffn = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
            )
        self.ctx_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.log_tau = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, s_base: torch.Tensor):
        h = self.in_proj(x)
        if self.use_attn:
            hn = self.attn_ln(h)
            ah, _ = self.attn(hn, hn, hn, need_weights=False)
            h = h + ah
            h = h + self.ffn(h)
        hc = torch.cat([h, h - h.mean(dim=1, keepdim=True), h - h.max(dim=1, keepdim=True).values], dim=-1)
        delta = self.out(self.ctx_head(hc)).squeeze(-1)
        delta = delta - delta.mean(dim=1, keepdim=True)
        tau = torch.exp(self.log_tau).clamp(0.2, 5.0)
        return tau * s_base + delta, delta / tau


class ContextGatedBilinearRanker(nn.Module):
    def __init__(self, sig_dim: int, ctx_dim: int, rank: int = 4, dropout: float = 0.25):
        super().__init__()
        self.w_lin = nn.Parameter(torch.zeros(sig_dim))
        self.U = nn.Linear(ctx_dim, rank, bias=False)
        self.V = nn.Linear(sig_dim, rank, bias=False)
        nn.init.normal_(self.U.weight, std=0.02)
        nn.init.zeros_(self.V.weight)
        self.drop = nn.Dropout(dropout)
        self.log_tau = nn.Parameter(torch.zeros(1))

    def forward(self, x_sig: torch.Tensor, x_ctx: torch.Tensor, s_base: torch.Tensor):
        xs = self.drop(x_sig)
        lin = torch.einsum("bkf,f->bk", xs, self.w_lin)
        bilin = (self.U(x_ctx) * self.V(xs)).sum(dim=-1)
        delta = lin + bilin
        delta = delta - delta.mean(dim=1, keepdim=True)
        tau = torch.exp(self.log_tau).clamp(0.2, 5.0)
        return tau * s_base + delta, delta / tau


def train_torch_family(
    X31, s2_31, y31, fold31, fidx, arch, hidden, dropout, lr, wd, epochs,
    sig_idx=None, ctx_idx=None, seeds=(42, 102, 202), patience=8, extra_X=None, extra_s2=None,
):
    N, K, _ = X31.shape
    oof_delta = np.zeros((N, K), dtype=np.float64)
    ex_delta = {k: np.zeros((v.shape[0], K), dtype=np.float64) for k, v in (extra_X or {}).items()}
    valid = y31 >= 0
    best_eps = []

    X_sel = X31[:, :, fidx].astype(np.float32)
    Xe_sel = {k: v[:, :, fidx].astype(np.float32) for k, v in (extra_X or {}).items()}
    if arch == "gated_bilinear":
        Xs_all = X31[:, :, sig_idx].astype(np.float32)
        Xc_all = X31[:, :, ctx_idx].astype(np.float32)
        Xes_all = {k: v[:, :, sig_idx].astype(np.float32) for k, v in (extra_X or {}).items()}
        Xec_all = {k: v[:, :, ctx_idx].astype(np.float32) for k, v in (extra_X or {}).items()}

    def norm_arr(a, tr_i, exd):
        mu = a[tr_i].reshape(-1, a.shape[-1]).mean(axis=0, keepdims=True)
        sd = a[tr_i].reshape(-1, a.shape[-1]).std(axis=0, keepdims=True) + 1e-6
        an = np.clip((a - mu[None, :, :]) / sd[None, :, :], -6.0, 6.0).astype(np.float32)
        en = {k: np.clip((v - mu[None, :, :]) / sd[None, :, :], -6.0, 6.0).astype(np.float32) for k, v in exd.items()}
        return an, en

    for fk in range(5):
        tr_q = np.flatnonzero((fold31 != fk) & valid)
        va_q = np.flatnonzero((fold31 == fk) & valid)
        te_all = np.flatnonzero(fold31 == fk)
        tau0 = fit_base_temp(s2_31[tr_q], y31[tr_q])

        if arch == "gated_bilinear":
            Xs_n, Xes_n = norm_arr(Xs_all, tr_q, Xes_all)
            Xc_n, Xec_n = norm_arr(Xc_all, tr_q, Xec_all)
        else:
            X_n, Xe_n = norm_arr(X_sel, tr_q, Xe_sel)

        fold_d = np.zeros((len(te_all), K), dtype=np.float64)
        sb_va = torch.from_numpy(s2_31[va_q])
        y_va = torch.from_numpy(y31[va_q].astype(np.int64))

        for sd in seeds:
            torch.manual_seed(sd + fk * 1000)
            rng = np.random.default_rng(sd + fk * 1000)

            if arch == "ctx_mlp":
                model = ResidContextMLP(len(fidx), hidden=hidden, dropout=dropout, use_attn=False)
            elif arch == "set_attn":
                model = ResidContextMLP(len(fidx), hidden=hidden, dropout=dropout, use_attn=True)
            elif arch == "gated_bilinear":
                model = ContextGatedBilinearRanker(len(sig_idx), len(ctx_idx), rank=hidden, dropout=dropout)
            else:
                raise ValueError(arch)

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
                for i0 in range(0, len(perm), 256):
                    bi = perm[i0:i0 + 256]
                    opt.zero_grad(set_to_none=True)
                    if arch == "gated_bilinear":
                        logits, _ = model(torch.from_numpy(Xs_n[bi]), torch.from_numpy(Xc_n[bi]), torch.from_numpy(s2_31[bi]))
                    else:
                        logits, _ = model(torch.from_numpy(X_n[bi]), torch.from_numpy(s2_31[bi]))
                    loss = F.cross_entropy(logits, torch.from_numpy(y31[bi].astype(np.int64)))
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

            best_eps.append(best_ep)
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                if arch == "gated_bilinear":
                    _, d_te = model(torch.from_numpy(Xs_n[te_all]), torch.from_numpy(Xc_n[te_all]), torch.from_numpy(s2_31[te_all]))
                else:
                    _, d_te = model(torch.from_numpy(X_n[te_all]), torch.from_numpy(s2_31[te_all]))
                fold_d += d_te.numpy() / len(seeds)

                if extra_X:
                    for ek in extra_X.keys():
                        if arch == "gated_bilinear":
                            _, d_ex = model(torch.from_numpy(Xes_n[ek]), torch.from_numpy(Xec_n[ek]), torch.from_numpy(extra_s2[ek]))
                        else:
                            _, d_ex = model(torch.from_numpy(Xe_n[ek]), torch.from_numpy(extra_s2[ek]))
                        ex_delta[ek] += d_ex.numpy() / (5.0 * len(seeds))

        oof_delta[te_all] = fold_d

    oof_logits = (s2_31 + oof_delta).astype(np.float32)
    ex_logits = {k: (extra_s2[k] + ex_delta[k]).astype(np.float32) for k in ex_delta}
    return dict(
        oof_delta=oof_delta.astype(np.float32),
        oof_logits=oof_logits,
        ex_delta={k: v.astype(np.float32) for k, v in ex_delta.items()},
        ex_logits=ex_logits,
        mean_ep=float(np.mean(best_eps)),
        oof_mrr=top30_mrr(oof_logits, y31),
    )


def _load_existing_npz(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fset", default="F0_local")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
    only_set = set(x.strip() for x in args.only.split(",") if x.strip())

    pack = np.load(os.path.join(OUT_DIR, "top30_feature_pack.npz"), allow_pickle=False)
    parity = json.load(open(os.path.join(OUT_DIR, "feature_parity_audit.json")))
    flagged = set(r["name"] for r in parity["flagged"])
    names = [str(x) for x in pack["names"]]
    groups = [str(x) for x in pack["groups"]]

    gmap = {
        "F0_local": ("anchor", "pillars", "g3", "agree", "context"),
        "F1_bgcol": ("anchor", "pillars", "g3", "agree", "context", "col_bg"),
        "F2_tailcol": ("anchor", "pillars", "g3", "agree", "context", "col_bg", "col_tail"),
        "F0_seq3": ("anchor", "pillars", "g3", "agree", "context", "seq3"),
        "F1_seq3": ("anchor", "pillars", "g3", "agree", "context", "col_bg", "seq3"),
    }
    allowed = gmap[args.fset]
    fidx = np.array([i for i, (nm, g) in enumerate(zip(names, groups)) if g in allowed and nm not in flagged], dtype=np.int32)
    sig_idx = np.array([i for i in fidx if groups[i] in ("pillars", "g3", "agree", "col_bg", "col_tail", "seq3")], dtype=np.int32)
    ctx_idx = np.array([i for i in fidx if groups[i] in ("context", "anchor") and ("row_" in names[i] or "ctx_" in names[i] or "rank30" in names[i])], dtype=np.int32)

    X31 = pack["s31_X"].astype(np.float32)
    s2_31 = pack["s31_s2_k"].astype(np.float32)
    y31 = pack["s31_y_pos"].astype(np.int32)
    fold31 = pack["s31_fold"].astype(np.int32)
    extra_X = {k: pack[f"{k}_X"].astype(np.float32) for k in ("s32", "pub2", "priv2")}
    extra_s2 = {k: pack[f"{k}_s2_k"].astype(np.float32) for k in ("s32", "pub2", "priv2")}

    base_mrr = top30_mrr(s2_31, y31)
    say(f"Torch runner on {args.fset} ({len(fidx)}f, sig={len(sig_idx)}, ctx={len(ctx_idx)}), base s31 Top30_MRR={base_mrr:.5f}")

    specs = [
        ("torch_gated_bilinear", "gated_bilinear", 4, 0.25, 3e-3, 5e-2, 35),
        ("torch_resid_ctxmlp", "ctx_mlp", 64, 0.35, 1.5e-3, 5e-2, 25),
        ("torch_resid_ctxmlp_sm", "ctx_mlp", 32, 0.35, 1.2e-3, 8e-2, 35),
        ("torch_resid_setattn", "set_attn", 32, 0.35, 1.2e-3, 6e-2, 22),
    ]

    npz_p = os.path.join(OUT_DIR, "torch_models_preds.npz")
    meta_p = os.path.join(OUT_DIR, "torch_models_meta.json")
    save_d = _load_existing_npz(npz_p)
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else dict(fset=args.fset, n_feats=int(len(fidx)), models={})
    meta["fset"] = args.fset
    meta["n_feats"] = int(len(fidx))

    for mname, arch, hid, dr, lr, wd, eps in specs:
        if only_set and mname not in only_set:
            continue
        ts = time.time()
        r = train_torch_family(
            X31, s2_31, y31, fold31, fidx, arch, hid, dr, lr, wd, eps,
            sig_idx=sig_idx, ctx_idx=ctx_idx, seeds=(42, 102, 202), patience=5, extra_X=extra_X, extra_s2=extra_s2,
        )
        save_d[f"{mname}_s31_delta"] = r["oof_delta"]
        save_d[f"{mname}_s31_logits"] = r["oof_logits"]
        for ek in ("s32", "pub2", "priv2"):
            save_d[f"{mname}_{ek}_delta"] = r["ex_delta"][ek]
            save_d[f"{mname}_{ek}_logits"] = r["ex_logits"][ek]
        meta["models"][mname] = dict(
            arch=arch, hidden=hid, dropout=dr, lr=lr, weight_decay=wd,
            mean_ep=round(r["mean_ep"], 1), s31_oof_mrr=round(r["oof_mrr"], 6), sec=round(time.time() - ts, 1),
        )
        np.savez_compressed(npz_p, **save_d)
        with open(meta_p, "w") as f:
            json.dump(meta, f, indent=2)
        say(f"  [{mname:24s}] ep={r['mean_ep']:4.1f} s31_Top30_MRR={r['oof_mrr']:.5f} ({r['oof_mrr']-base_mrr:+.5f}) in {time.time()-ts:.1f}s")


if __name__ == "__main__":
    main()
