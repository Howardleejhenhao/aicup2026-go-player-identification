#!/usr/bin/env python3
"""Track G2-A Stage 1 Multi-Seed GPU Trainer (Zero-Leakage, runs on Colab L4).

Trains 4 diverse model families STRICTLY on the 200,000 non-val Stage 1 train games
(asserting ZERO overlap with val_players) using (scol, hd>0) 4-bucket standardization:
  1. G2A_Full_ResMLP       (5 seeds, 256d): full_1536 + pol_stats + meta (CosFace + 2x Cross-Color SupCon + Aux Rank)
  2. G2A_MultiPhase_ResMLP (3 seeds, 256d): full_1536 + 3-Phase 2304d Cross-Phase Gated Attention/MLP (same loss)
  3. G2A_Inv_ResMLP        (3 seeds, 256d): Color-Invariant (NO scol input + GRL scol adversary + 2.5x Cross-Color SupCon)
  4. G2A_LDA_PLDA          (closed-form):   Regularized Fisher-LDA (128d & 256d on full_1536 & 256d on full+phase)

Exports verified float16 embeddings for ALL 41,347 val games & ALL 14,200 pub2/priv2 test games:
  - g2a_s1_val_embs.npz
  - g2a_s1_test_embs.npz
  - train_summary.json
"""
import os
import sys
import glob
import json
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_split_shards(shards_dir, prefix):
    files = sorted(glob.glob(os.path.join(shards_dir, f"{prefix}_*.npz")))
    assert files, f"No {prefix}_*.npz shards in {shards_dir}"
    keys = ["gidx", "player", "rank", "hd", "scol", "n_moves_sampled", "phase_counts", "full_1536", "phase_2304", "pol_stats"]
    out = {k: [] for k in keys}
    for f in files:
        z = np.load(f)
        for k in keys:
            out[k].append(z[k])
    return {k: np.concatenate(out[k], axis=0) for k in keys}


def fit_colhd_scaler(X_f16, scol, hd, chunk_cols=256):
    """Fit 4-bucket (scol, hd>0) mean/std strictly on training data (memory-efficient)."""
    N, D = X_f16.shape
    bucket = scol.astype(np.int32) * 2 + (hd > 0).astype(np.int32)
    b_idx = [np.flatnonzero(bucket == b) for b in range(4)]
    means = np.zeros((4, D), np.float32)
    stds = np.ones((4, D), np.float32)
    for b in range(4):
        idx = b_idx[b]
        if len(idx) == 0:
            continue
        for c0 in range(0, D, chunk_cols):
            c1 = min(c0 + chunk_cols, D)
            sub = X_f16[idx, c0:c1].astype(np.float32)
            mu = np.nanmean(sub, axis=0)
            sd = np.nanstd(sub, axis=0) + 1e-5
            means[b, c0:c1] = mu
            stds[b, c0:c1] = sd
    return means, stds


def apply_colhd_scaler_f16(X_f16, scol, hd, means, stds, clip=8.0, chunk_rows=20000):
    N, D = X_f16.shape
    bucket = scol.astype(np.int32) * 2 + (hd > 0).astype(np.int32)
    Z = np.empty((N, D), np.float16)
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        sub = X_f16[r0:r1].astype(np.float32)
        bk = bucket[r0:r1]
        for b in range(4):
            m = (bk == b)
            if m.any():
                v = (sub[m] - means[b]) / stds[b]
                v = np.clip(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip)
                Z[r0:r1][m] = v.astype(np.float16)
    return Z


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


class ResBlock(nn.Module):
    def __init__(self, dim, drop=0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.drop(F.gelu(self.norm2(self.fc1(self.norm1(x)))))
        h = self.drop(self.fc2(h))
        return x + h


class G2AFullResMLP(nn.Module):
    def __init__(self, d_in, hidden=768, emb_dim=256, drop=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.b1 = ResBlock(hidden, drop=drop)
        self.b2 = ResBlock(hidden, drop=drop)
        self.b3 = ResBlock(hidden, drop=drop)
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, emb_dim)
        self.rank_head = nn.Linear(emb_dim, 1)

    def forward(self, x, return_aux=False):
        h = self.in_proj(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        raw = self.out_proj(self.out_norm(h))
        e = F.normalize(raw, dim=-1)
        if return_aux:
            return e, self.rank_head(e).squeeze(-1)
        return e


class G2AMultiPhaseResMLP(nn.Module):
    """Cross-Phase Gated Attention + Residual MLP over Full-game (1536d) + 3-Phase (3x768d) + meta."""
    def __init__(self, d_full_meta, phase_d=768, tok_d=384, hidden=768, emb_dim=256, drop=0.25):
        super().__init__()
        self.full_enc = nn.Sequential(
            nn.Linear(d_full_meta, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.phase_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(phase_d, tok_d), nn.LayerNorm(tok_d), nn.GELU())
            for _ in range(3)
        ])
        self.phase_pos = nn.Parameter(torch.randn(1, 3, tok_d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=tok_d, nhead=6, dim_feedforward=tok_d * 2, dropout=0.15,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.phase_attn = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.phase_gate = nn.Linear(tok_d + 1, 1)
        self.phase_to_h = nn.Sequential(
            nn.Linear(tok_d * 4, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.fuse_gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.b1 = ResBlock(hidden, drop=drop)
        self.b2 = ResBlock(hidden, drop=drop)
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, emb_dim)
        self.rank_head = nn.Linear(emb_dim, 1)

    def forward(self, x_full_meta, x_phase, phase_fracs, return_aux=False):
        B = x_full_meta.shape[0]
        hf = self.full_enc(x_full_meta)
        toks = torch.stack([
            self.phase_projs[i](x_phase[:, i * 768 : (i + 1) * 768]) for i in range(3)
        ], dim=1) + self.phase_pos  # [B, 3, tok_d]
        toks = self.phase_attn(toks)
        g_in = torch.cat([toks, phase_fracs.unsqueeze(-1)], dim=-1)
        w = torch.softmax(self.phase_gate(g_in).squeeze(-1), dim=1)  # [B, 3]
        pooled = (toks * w.unsqueeze(-1)).sum(dim=1)  # [B, tok_d]
        hp = self.phase_to_h(torch.cat([pooled, toks[:, 0], toks[:, 1], toks[:, 2]], dim=-1))
        alpha = self.fuse_gate(torch.cat([hf, hp], dim=-1))
        h = hf + alpha * hp
        h = self.b1(h)
        h = self.b2(h)
        e = F.normalize(self.out_proj(self.out_norm(h)), dim=-1)
        if return_aux:
            return e, self.rank_head(e).squeeze(-1)
        return e


class G2AInvResMLP(nn.Module):
    """Color-Invariant ResMLP (ZERO scol input) + GRL adversarial color discriminator."""
    def __init__(self, d_in, hidden=768, emb_dim=256, drop=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.b1 = ResBlock(hidden, drop=drop)
        self.b2 = ResBlock(hidden, drop=drop)
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, emb_dim)
        self.rank_head = nn.Linear(emb_dim, 1)
        self.col_adv = nn.Sequential(
            nn.Linear(emb_dim, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )

    def forward(self, x, grl_lam=0.0, return_aux=False):
        h = self.in_proj(x)
        h = self.b1(h)
        h = self.b2(h)
        e = F.normalize(self.out_proj(self.out_norm(h)), dim=-1)
        if return_aux:
            r = self.rank_head(e).squeeze(-1)
            c_logit = self.col_adv(GradReverse.apply(e, grl_lam)).squeeze(-1)
            return e, r, c_logit
        return e


def cross_color_supcon_loss(emb, y, col, tau=0.07, cross_w=2.0):
    B = emb.shape[0]
    sim = (emb @ emb.T) / tau
    eye = torch.eye(B, device=emb.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    log_prob = F.log_softmax(sim, dim=1)
    same_y = (y[:, None] == y[None, :]) & (~eye)
    diff_c = (col[:, None] != col[None, :])
    w = torch.where(same_y, torch.where(diff_c, cross_w, 1.0), 0.0)
    w_sum = w.sum(dim=1)
    valid = w_sum > 0
    if not valid.any():
        return emb.sum() * 0.0
    return (-(w * log_prob).sum(dim=1)[valid] / w_sum[valid]).mean()


class CrossColorPKSampler:
    """Samples P players x K=4 games/player (2 Black + 2 White when available)."""
    def __init__(self, y_np, col_np, P=256, K=4, seed=0):
        self.P = P
        self.K = K
        self.rng = np.random.default_rng(seed)
        self.ncls = int(y_np.max()) + 1
        self.by_all = [None] * self.ncls
        self.by_b = [None] * self.ncls
        self.by_w = [None] * self.ncls
        o = np.argsort(y_np, kind="stable")
        ys, cs = y_np[o], col_np[o]
        uc, st, cnt = np.unique(ys, return_index=True, return_counts=True)
        for cid, s, n in zip(uc, st, cnt):
            idxs = o[s : s + n].astype(np.int32)
            cc = cs[s : s + n]
            self.by_all[cid] = idxs
            b = idxs[cc == 0]
            w = idxs[cc == 1]
            self.by_b[cid] = b if len(b) > 0 else None
            self.by_w[cid] = w if len(w) > 0 else None
        self.has_both = np.array([(self.by_b[c] is not None) and (self.by_w[c] is not None) for c in range(self.ncls)], bool)

    def sample_epoch_batches(self, n_steps):
        cls_pool = np.arange(self.ncls, dtype=np.int32)
        for _ in range(n_steps):
            chosen = self.rng.choice(cls_pool, size=self.P, replace=False)
            out = np.empty(self.P * self.K, dtype=np.int32)
            pos = 0
            for cid in chosen:
                if self.has_both[cid]:
                    b, w = self.by_b[cid], self.by_w[cid]
                    nb, nw = len(b), len(w)
                    out[pos] = b[self.rng.integers(0, nb)]
                    out[pos + 1] = b[self.rng.integers(0, nb)]
                    out[pos + 2] = w[self.rng.integers(0, nw)]
                    out[pos + 3] = w[self.rng.integers(0, nw)]
                else:
                    a = self.by_all[cid]
                    na = len(a)
                    for j in range(self.K):
                        out[pos + j] = a[self.rng.integers(0, na)]
                pos += self.K
            yield out


def fit_fisher_lda(Xtr_f16, ytr, Xva_f16, Xte_f16, pca_dim=512, lda_dims=(256, 128), reg=0.25):
    """Memory-safe PCA -> Regularized Fisher-LDA fitted strictly on train games."""
    t0 = time.time()
    N, D = Xtr_f16.shape
    # Compute covariance in chunks in float64
    mu = np.zeros(D, np.float64)
    for r0 in range(0, N, 25000):
        mu += Xtr_f16[r0:r0+25000].astype(np.float64).sum(0)
    mu /= N
    cov = np.zeros((D, D), np.float64)
    for r0 in range(0, N, 25000):
        c = Xtr_f16[r0:r0+25000].astype(np.float64) - mu
        cov += c.T @ c
    cov /= max(N - 1, 1)
    w, V = np.linalg.eigh(cov)
    k_p = min(pca_dim, D)
    P = V[:, np.argsort(w)[::-1][:k_p]].astype(np.float64)

    # Project train
    Ztr = np.empty((N, k_p), np.float64)
    for r0 in range(0, N, 25000):
        Ztr[r0:r0+25000] = (Xtr_f16[r0:r0+25000].astype(np.float64) - mu) @ P

    o = np.argsort(ytr, kind="stable")
    Zs, ys = Ztr[o], ytr[o]
    _, st, cnt = np.unique(ys, return_index=True, return_counts=True)
    cm = np.add.reduceat(Zs, st, axis=0) / cnt[:, None]
    W_mat = Zs - np.repeat(cm, cnt, axis=0)
    Sw = (W_mat.T @ W_mat) / len(Zs)
    Sb = np.cov(cm.T)
    Sw_r = Sw + reg * (np.trace(Sw) / k_p) * np.eye(k_p)
    L_c = np.linalg.cholesky(Sw_r)
    Li = np.linalg.inv(L_c)
    M = 0.5 * (Li @ Sb @ Li.T + (Li @ Sb @ Li.T).T)
    eigv, U = np.linalg.eigh(M)
    order_e = np.argsort(eigv)[::-1]
    max_d = max(lda_dims)
    W_full = (P @ (Li.T @ U[:, order_e[:max_d]])).astype(np.float32)

    def proj(X_f16, d):
        Wd = W_full[:, :d]
        out = np.empty((len(X_f16), d), np.float32)
        mu32 = mu.astype(np.float32)
        for r0 in range(0, len(X_f16), 10000):
            e = (X_f16[r0:r0+10000].astype(np.float32) - mu32) @ Wd
            e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
            out[r0:r0+10000] = e
        return out.astype(np.float16)

    res = {}
    for d in lda_dims:
        res[d] = (proj(Xva_f16, d), proj(Xte_f16, d))
    print(f"  [LDA D={D}->PCA{k_p}->{lda_dims}] top5 eig={np.round(eigv[order_e[:5]], 3).tolist()} ({time.time()-t0:.1f}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--full_seeds", type=int, default=5)
    ap.add_argument("--mp_seeds", type=int, default=3)
    ap.add_argument("--inv_seeds", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.time()
    device = torch.device("cuda")

    print("=== Loading Stage 1 shards (val, test, train_s1) ===", flush=True)
    va = load_split_shards(args.shards_dir, "val")
    te = load_split_shards(args.shards_dir, "test")
    tr = load_split_shards(args.shards_dir, "tr_s1")

    # STRICT ZERO-LEAKAGE ASSERTION
    overlap = np.intersect1d(tr["player"], va["player"])
    assert len(overlap) == 0, f"LEAKAGE DETECTED: {len(overlap)} overlapping players!"
    up, ytr = np.unique(tr["player"], return_inverse=True)
    ytr = ytr.astype(np.int64)
    ncls = len(up)
    rtr = tr["rank"].astype(np.float32)
    r_mu, r_sd = float(rtr.mean()), float(rtr.std()) + 1e-6
    rtr_z = ((rtr - r_mu) / r_sd).astype(np.float32)
    print(f"Loaded: train={len(ytr)} ({ncls} pl), val={len(va['gidx'])} ({len(np.unique(va['player']))} pl), test={len(te['gidx'])} | ZERO overlap verified!", flush=True)

    # Fit (scol, hd>0) 4-bucket scalers strictly on train_s1
    print("=== Fitting (scol, hd>0) 4-bucket scalers strictly on train_s1 ===", flush=True)
    mu_f, sd_f = fit_colhd_scaler(tr["full_1536"], tr["scol"], tr["hd"])
    Zf_tr = apply_colhd_scaler_f16(tr["full_1536"], tr["scol"], tr["hd"], mu_f, sd_f)
    Zf_va = apply_colhd_scaler_f16(va["full_1536"], va["scol"], va["hd"], mu_f, sd_f)
    Zf_te = apply_colhd_scaler_f16(te["full_1536"], te["scol"], te["hd"], mu_f, sd_f)

    mu_p, sd_p = fit_colhd_scaler(tr["phase_2304"], tr["scol"], tr["hd"])
    Zp_tr = apply_colhd_scaler_f16(tr["phase_2304"], tr["scol"], tr["hd"], mu_p, sd_p)
    Zp_va = apply_colhd_scaler_f16(va["phase_2304"], va["scol"], va["hd"], mu_p, sd_p)
    Zp_te = apply_colhd_scaler_f16(te["phase_2304"], te["scol"], te["hd"], mu_p, sd_p)

    mu_po, sd_po = fit_colhd_scaler(tr["pol_stats"], tr["scol"], tr["hd"])
    Zpo_tr = apply_colhd_scaler_f16(tr["pol_stats"], tr["scol"], tr["hd"], mu_po, sd_po)
    Zpo_va = apply_colhd_scaler_f16(va["pol_stats"], va["scol"], va["hd"], mu_po, sd_po)
    Zpo_te = apply_colhd_scaler_f16(te["pol_stats"], te["scol"], te["hd"], mu_po, sd_po)

    def make_meta(d, include_scol=True):
        nm = np.log1p(d["n_moves_sampled"].astype(np.float32)) / 5.0
        pf = d["phase_counts"].astype(np.float32) / np.maximum(d["n_moves_sampled"].astype(np.float32)[:, None], 1.0)
        hd_b = (d["hd"] > 0).astype(np.float32)
        if include_scol:
            sc = d["scol"].astype(np.float32) * 2.0 - 1.0
            meta = np.column_stack([sc, hd_b, nm, pf]).astype(np.float16)
        else:
            meta = np.column_stack([hd_b, nm, pf]).astype(np.float16)
        return meta, pf.astype(np.float16)

    M_tr, PF_tr = make_meta(tr, True)
    M_va, PF_va = make_meta(va, True)
    M_te, PF_te = make_meta(te, True)
    Mi_tr, _ = make_meta(tr, False)
    Mi_va, _ = make_meta(va, False)
    Mi_te, _ = make_meta(te, False)

    # Free raw arrays
    tr_scol = tr["scol"].astype(np.int64)
    va_gidx = va["gidx"].astype(np.int32)
    te_gidx = te["gidx"].astype(np.int32)
    del tr, va, te

    Xfull_tr = np.concatenate([Zf_tr, Zpo_tr, M_tr], axis=1)
    Xfull_va = np.concatenate([Zf_va, Zpo_va, M_va], axis=1)
    Xfull_te = np.concatenate([Zf_te, Zpo_te, M_te], axis=1)

    Xinv_tr = np.concatenate([Zf_tr, Zp_tr, Zpo_tr, Mi_tr], axis=1)
    Xinv_va = np.concatenate([Zf_va, Zp_va, Zpo_va, Mi_va], axis=1)
    Xinv_te = np.concatenate([Zf_te, Zp_te, Zpo_te, Mi_te], axis=1)

    val_embs = {"games": va_gidx}
    test_embs = {"games": te_gidx}
    summary = {
        "train_games": int(len(ytr)),
        "train_players": int(ncls),
        "val_games": int(len(va_gidx)),
        "test_games": int(len(te_gidx)),
        "zero_val_player_overlap_verified": True,
        "models": {},
    }

    # --- Family 4 first (fast CPU/BLAS closed-form Fisher-LDA) ---
    print("=== Family 4: Closed-Form Regularized Fisher-LDA ===", flush=True)
    lda_f = fit_fisher_lda(Zf_tr, ytr, Zf_va, Zf_te, pca_dim=512, lda_dims=(256, 128), reg=0.25)
    val_embs["lda_full_256"], test_embs["lda_full_256"] = lda_f[256]
    val_embs["lda_full_128"], test_embs["lda_full_128"] = lda_f[128]
    Zfp_tr = np.concatenate([Zf_tr, Zp_tr], axis=1)
    Zfp_va = np.concatenate([Zf_va, Zp_va], axis=1)
    Zfp_te = np.concatenate([Zf_te, Zp_te], axis=1)
    lda_mp = fit_fisher_lda(Zfp_tr, ytr, Zfp_va, Zfp_te, pca_dim=512, lda_dims=(256,), reg=0.30)
    val_embs["lda_mp_256"], test_embs["lda_mp_256"] = lda_mp[256]
    del Zfp_tr, Zfp_va, Zfp_te

    steps_per_ep = max(200, len(ytr) // (256 * 4))  # ~195 -> 200 steps/epoch (204,800 samples/ep)

    def infer_mlp(model, X_f16):
        model.eval()
        out = np.empty((len(X_f16), 256), np.float16)
        with torch.inference_mode():
            for i in range(0, len(X_f16), 4096):
                xb = torch.from_numpy(X_f16[i:i+4096]).to(device, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = model(xb)
                out[i:i+4096] = e.float().cpu().numpy().astype(np.float16)
        return out

    def infer_mp(model, Xf_f16, Xp_f16, PF_f16):
        model.eval()
        out = np.empty((len(Xf_f16), 256), np.float16)
        with torch.inference_mode():
            for i in range(0, len(Xf_f16), 2048):
                xf = torch.from_numpy(Xf_f16[i:i+2048]).to(device, dtype=torch.float32)
                xp = torch.from_numpy(Xp_f16[i:i+2048]).to(device, dtype=torch.float32)
                pf = torch.from_numpy(PF_f16[i:i+2048]).to(device, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = model(xf, xp, pf)
                out[i:i+2048] = e.float().cpu().numpy().astype(np.float16)
        return out

    # --- Family 1: 5-seed G2A_Full_ResMLP ---
    print(f"=== Family 1: {args.full_seeds}-seed G2A_Full_ResMLP (d_in={Xfull_tr.shape[1]}, ep={args.epochs}) ===", flush=True)
    for sd in range(args.full_seeds):
        t0 = time.time()
        torch.manual_seed(1000 + sd)
        model = G2AFullResMLP(Xfull_tr.shape[1], hidden=768, emb_dim=256, drop=0.25).to(device)
        W_cls = nn.Parameter(torch.randn(ncls, 256, device=device) * 0.05)
        opt = torch.optim.AdamW(list(model.parameters()) + [W_cls], lr=2.0e-3, weight_decay=2.0e-2)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.0e-3, total_steps=args.epochs * steps_per_ep, pct_start=0.1)
        sampler = CrossColorPKSampler(ytr, tr_scol, P=256, K=4, seed=1000 + sd * 97)
        for ep in range(args.epochs):
            model.train()
            t_cf = t_sc = t_rk = 0.0
            for idx in sampler.sample_epoch_batches(steps_per_ep):
                xb = torch.from_numpy(Xfull_tr[idx]).to(device, dtype=torch.float32, non_blocking=True)
                yb = torch.from_numpy(ytr[idx]).to(device, dtype=torch.long, non_blocking=True)
                cb = torch.from_numpy(tr_scol[idx]).to(device, dtype=torch.long, non_blocking=True)
                rb = torch.from_numpy(rtr_z[idx]).to(device, dtype=torch.float32, non_blocking=True)
                xb = xb + 0.08 * torch.randn_like(xb)
                xb = xb * (torch.rand_like(xb) > 0.05).to(xb.dtype)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e, r_pred = model(xb, return_aux=True)
                    cos = e @ F.normalize(W_cls, dim=-1).T
                logits = cos.float()
                logits[torch.arange(len(yb), device=device), yb] -= 0.15
                loss_cf = F.cross_entropy(24.0 * logits, yb)
                loss_sc = cross_color_supcon_loss(e.float(), yb, cb, tau=0.07, cross_w=2.0)
                loss_rk = F.smooth_l1_loss(r_pred.float(), rb)
                loss = loss_cf + 0.5 * loss_sc + 0.1 * loss_rk
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [W_cls], 5.0)
                opt.step()
                sch.step()
                t_cf += float(loss_cf.item()); t_sc += float(loss_sc.item()); t_rk += float(loss_rk.item())
            if (ep + 1) in (1, args.epochs // 2, args.epochs):
                print(f"  [Full s{sd}] ep={ep+1:2d}/{args.epochs} cf={t_cf/steps_per_ep:.3f} sc={t_sc/steps_per_ep:.3f} rk={t_rk/steps_per_ep:.3f} ({time.time()-t0:.1f}s)", flush=True)
        val_embs[f"full_s{sd}"] = infer_mlp(model, Xfull_va)
        test_embs[f"full_s{sd}"] = infer_mlp(model, Xfull_te)
        summary["models"][f"full_s{sd}"] = dict(cf=round(t_cf/steps_per_ep, 4), sc=round(t_sc/steps_per_ep, 4), elapsed_s=round(time.time()-t0, 1))
        del model, W_cls, opt, sch
        torch.cuda.empty_cache()

    # --- Family 2: 3-seed G2A_MultiPhase_ResMLP ---
    print(f"=== Family 2: {args.mp_seeds}-seed G2A_MultiPhase_ResMLP (full={Xfull_tr.shape[1]} + 3x768 phase, ep={args.epochs}) ===", flush=True)
    for sd in range(args.mp_seeds):
        t0 = time.time()
        torch.manual_seed(2000 + sd)
        model = G2AMultiPhaseResMLP(Xfull_tr.shape[1], phase_d=768, tok_d=384, hidden=768, emb_dim=256, drop=0.25).to(device)
        W_cls = nn.Parameter(torch.randn(ncls, 256, device=device) * 0.05)
        opt = torch.optim.AdamW(list(model.parameters()) + [W_cls], lr=1.8e-3, weight_decay=2.5e-2)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=args.epochs * steps_per_ep, pct_start=0.1)
        sampler = CrossColorPKSampler(ytr, tr_scol, P=256, K=4, seed=2000 + sd * 97)
        for ep in range(args.epochs):
            model.train()
            t_cf = t_sc = 0.0
            for idx in sampler.sample_epoch_batches(steps_per_ep):
                xf = torch.from_numpy(Xfull_tr[idx]).to(device, dtype=torch.float32, non_blocking=True)
                xp = torch.from_numpy(Zp_tr[idx]).to(device, dtype=torch.float32, non_blocking=True)
                pf = torch.from_numpy(PF_tr[idx]).to(device, dtype=torch.float32, non_blocking=True)
                yb = torch.from_numpy(ytr[idx]).to(device, dtype=torch.long, non_blocking=True)
                cb = torch.from_numpy(tr_scol[idx]).to(device, dtype=torch.long, non_blocking=True)
                rb = torch.from_numpy(rtr_z[idx]).to(device, dtype=torch.float32, non_blocking=True)
                xf = (xf + 0.08 * torch.randn_like(xf)) * (torch.rand_like(xf) > 0.05).to(xf.dtype)
                xp = (xp + 0.08 * torch.randn_like(xp)) * (torch.rand_like(xp) > 0.08).to(xp.dtype)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e, r_pred = model(xf, xp, pf, return_aux=True)
                    cos = e @ F.normalize(W_cls, dim=-1).T
                logits = cos.float()
                logits[torch.arange(len(yb), device=device), yb] -= 0.15
                loss_cf = F.cross_entropy(24.0 * logits, yb)
                loss_sc = cross_color_supcon_loss(e.float(), yb, cb, tau=0.07, cross_w=2.0)
                loss_rk = F.smooth_l1_loss(r_pred.float(), rb)
                loss = loss_cf + 0.5 * loss_sc + 0.1 * loss_rk
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [W_cls], 5.0)
                opt.step()
                sch.step()
                t_cf += float(loss_cf.item()); t_sc += float(loss_sc.item())
            if (ep + 1) in (1, args.epochs // 2, args.epochs):
                print(f"  [MultiPhase s{sd}] ep={ep+1:2d}/{args.epochs} cf={t_cf/steps_per_ep:.3f} sc={t_sc/steps_per_ep:.3f} ({time.time()-t0:.1f}s)", flush=True)
        val_embs[f"mp_s{sd}"] = infer_mp(model, Xfull_va, Zp_va, PF_va)
        test_embs[f"mp_s{sd}"] = infer_mp(model, Xfull_te, Zp_te, PF_te)
        summary["models"][f"mp_s{sd}"] = dict(cf=round(t_cf/steps_per_ep, 4), sc=round(t_sc/steps_per_ep, 4), elapsed_s=round(time.time()-t0, 1))
        del model, W_cls, opt, sch
        torch.cuda.empty_cache()

    # --- Family 3: 3-seed Color-Invariant G2A_Inv_ResMLP (NO scol + GRL) ---
    print(f"=== Family 3: {args.inv_seeds}-seed G2A_Inv_ResMLP (d_in={Xinv_tr.shape[1]}, NO scol + GRL, ep={args.epochs}) ===", flush=True)
    for sd in range(args.inv_seeds):
        t0 = time.time()
        torch.manual_seed(3000 + sd)
        model = G2AInvResMLP(Xinv_tr.shape[1], hidden=768, emb_dim=256, drop=0.25).to(device)
        W_cls = nn.Parameter(torch.randn(ncls, 256, device=device) * 0.05)
        opt = torch.optim.AdamW(list(model.parameters()) + [W_cls], lr=1.8e-3, weight_decay=2.5e-2)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=args.epochs * steps_per_ep, pct_start=0.1)
        sampler = CrossColorPKSampler(ytr, tr_scol, P=256, K=4, seed=3000 + sd * 97)
        for ep in range(args.epochs):
            model.train()
            grl_lam = 0.25 * (2.0 / (1.0 + math.exp(-5.0 * (ep + 1) / args.epochs)) - 1.0)
            t_cf = t_sc = t_adv = 0.0
            for idx in sampler.sample_epoch_batches(steps_per_ep):
                xb = torch.from_numpy(Xinv_tr[idx]).to(device, dtype=torch.float32, non_blocking=True)
                yb = torch.from_numpy(ytr[idx]).to(device, dtype=torch.long, non_blocking=True)
                cb = torch.from_numpy(tr_scol[idx]).to(device, dtype=torch.long, non_blocking=True)
                rb = torch.from_numpy(rtr_z[idx]).to(device, dtype=torch.float32, non_blocking=True)
                xb = (xb + 0.08 * torch.randn_like(xb)) * (torch.rand_like(xb) > 0.08).to(xb.dtype)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e, r_pred, c_logit = model(xb, grl_lam=grl_lam, return_aux=True)
                    cos = e @ F.normalize(W_cls, dim=-1).T
                logits = cos.float()
                logits[torch.arange(len(yb), device=device), yb] -= 0.15
                loss_cf = F.cross_entropy(24.0 * logits, yb)
                loss_sc = cross_color_supcon_loss(e.float(), yb, cb, tau=0.07, cross_w=2.5)
                loss_rk = F.smooth_l1_loss(r_pred.float(), rb)
                loss_adv = F.binary_cross_entropy_with_logits(c_logit.float(), cb.float())
                loss = loss_cf + 0.6 * loss_sc + 0.1 * loss_rk + 0.2 * loss_adv
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [W_cls], 5.0)
                opt.step()
                sch.step()
                t_cf += float(loss_cf.item()); t_sc += float(loss_sc.item()); t_adv += float(loss_adv.item())
            if (ep + 1) in (1, args.epochs // 2, args.epochs):
                print(f"  [InvGRL s{sd}] ep={ep+1:2d}/{args.epochs} cf={t_cf/steps_per_ep:.3f} sc={t_sc/steps_per_ep:.3f} adv={t_adv/steps_per_ep:.3f} ({time.time()-t0:.1f}s)", flush=True)
        val_embs[f"inv_s{sd}"] = infer_mlp(model, Xinv_va)
        test_embs[f"inv_s{sd}"] = infer_mlp(model, Xinv_te)
        summary["models"][f"inv_s{sd}"] = dict(cf=round(t_cf/steps_per_ep, 4), sc=round(t_sc/steps_per_ep, 4), adv=round(t_adv/steps_per_ep, 4), elapsed_s=round(time.time()-t0, 1))
        del model, W_cls, opt, sch
        torch.cuda.empty_cache()

    # Verify 0 NaN/Inf on all exported embeddings
    for k, v in val_embs.items():
        if k != "games":
            assert np.isfinite(v).all(), f"NaN/Inf in val_embs[{k}]!"
    for k, v in test_embs.items():
        if k != "games":
            assert np.isfinite(v).all(), f"NaN/Inf in test_embs[{k}]!"

    vp = os.path.join(args.out_dir, "g2a_s1_val_embs.npz")
    tp = os.path.join(args.out_dir, "g2a_s1_test_embs.npz")
    sp = os.path.join(args.out_dir, "train_summary.json")
    np.savez(vp, **val_embs)
    np.savez(tp, **test_embs)
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)
    summary["val_embs_keys"] = sorted(val_embs.keys())
    summary["test_embs_keys"] = sorted(test_embs.keys())
    json.dump(summary, open(sp, "w"), indent=2)
    print(f"ALL G2-A STAGE 1 TRAINING COMPLETE in {(time.time()-t_all)/60:.2f}m | val={os.path.getsize(vp)/1e6:.1f}MB test={os.path.getsize(tp)/1e6:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
