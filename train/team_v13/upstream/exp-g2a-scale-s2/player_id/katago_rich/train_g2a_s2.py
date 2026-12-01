#!/usr/bin/env python3
"""Track G2-A Stage 2 Full-Scale Multi-Family GPU Trainer (Zero-Leakage, 845,946 games).

Trains 5 heterogeneous model families STRICTLY on ALL 845,946 non-val training games
(Stage 1 `tr_s1_00..19` [200,000] + Stage 2 `tr_s2_00..64` [645,946], asserting
ZERO overlap with 800 val_players and ZERO duplicate gids):
  1. G2A_Full_ResMLP       (5 seeds, 256d): full_1536 + pol_stats + meta (CosFace + 2x Cross-Color SupCon + Aux Rank)
  2. G2A_MultiPhase_ResMLP (5 seeds, 256d): full_1536 + 3-Phase 2304d Cross-Phase Transformer + Gated Fusion
  3. G2A_Inv_ResMLP        (5 seeds, 256d): Strict NO scol input + GRL color adversary + 2.5x Cross-Color SupCon
  4. G2A_PhaseAttn_GLU     (3 seeds, 256d): Learnable Phase-Attention (Perceiver/PMA over global+3 phases) +
                                            RMSNorm SwiGLU residual stack + random color/phase dropout
  5. Closed-Form Fisher-LDA (full 846k):    lda_full_256, lda_mp_256, lda_inv_256 (color-subspace neutralized)

Memory-safe OOM-proof design:
  - Streams all 85 shards directly into pre-allocated float16 arrays (~6.5 GB total RAM;
    optional `--memmap_dir` for disk-backed memmaps on low-RAM VMs).
  - Applies 4-bucket (scol, hd>0) standardization IN-PLACE (zero full-dataset copies).
  - Background prefetch thread overlaps CPU indexing with GPU bf16 compute.
  - Resumable per-model checkpointing in `<out_dir>/ckpt_embs/` to survive preemption.

Exports verified float16 embeddings for ALL 41,347 val & 14,200 pub2/priv2 test games:
  - g2a_s2_val_embs.npz
  - g2a_s2_test_embs.npz
  - train_summary.json
"""
import os
import sys
import glob
import json
import math
import time
import queue
import argparse
import threading
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_shard_games(files):
    counts = []
    for f in files:
        z = np.load(f)
        counts.append(len(z["gidx"]))
    return counts


def stream_load_shards(files, memmap_dir=None, tag="split"):
    """Stream-load NPZ shards into pre-allocated float16 arrays (zero concatenation peak RAM)."""
    assert files, f"No shard files provided for {tag}"
    counts = count_shard_games(files)
    N = int(sum(counts))

    def alloc(name, shape, dtype):
        if memmap_dir:
            os.makedirs(memmap_dir, exist_ok=True)
            p = os.path.join(memmap_dir, f"{tag}_{name}.mmap")
            return np.memmap(p, mode="w+", dtype=dtype, shape=shape)
        return np.empty(shape, dtype=dtype)

    out = {
        "gidx": np.empty(N, dtype=np.int32),
        "player": np.empty(N, dtype=np.int32),
        "rank": np.empty(N, dtype=np.int8),
        "hd": np.empty(N, dtype=np.int8),
        "scol": np.empty(N, dtype=np.int8),
        "n_moves_sampled": np.empty(N, dtype=np.int16),
        "phase_counts": np.empty((N, 3), dtype=np.int16),
        "full_1536": alloc("full_1536", (N, 1536), np.float16),
        "phase_2304": alloc("phase_2304", (N, 2304), np.float16),
        "pol_stats": np.empty((N, 8), dtype=np.float16),
    }
    pos = 0
    for f, n in zip(files, counts):
        z = np.load(f)
        sl = slice(pos, pos + n)
        for k in out:
            out[k][sl] = z[k]
        pos += n
    assert pos == N
    return out


def fit_colhd_scaler_streaming(X_f16, scol, hd, chunk_rows=50000):
    """Exact 4-bucket (scol, hd>0) mean/std computed in float64 streaming chunks (zero peak copy)."""
    N, D = X_f16.shape
    bucket = scol.astype(np.int32) * 2 + (hd > 0).astype(np.int32)
    cnt = np.zeros(4, dtype=np.int64)
    s1 = np.zeros((4, D), dtype=np.float64)
    s2 = np.zeros((4, D), dtype=np.float64)
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        sub = X_f16[r0:r1].astype(np.float64)
        bk = bucket[r0:r1]
        for b in range(4):
            m = (bk == b)
            if m.any():
                xb = sub[m]
                cnt[b] += xb.shape[0]
                s1[b] += xb.sum(axis=0)
                s2[b] += (xb * xb).sum(axis=0)
    means = np.zeros((4, D), dtype=np.float32)
    stds = np.ones((4, D), dtype=np.float32)
    for b in range(4):
        if cnt[b] > 0:
            mu = s1[b] / cnt[b]
            var = np.maximum(s2[b] / cnt[b] - mu * mu, 0.0)
            means[b] = mu.astype(np.float32)
            stds[b] = (np.sqrt(var) + 1e-5).astype(np.float32)
    return means, stds


def apply_colhd_scaler_inplace(X_f16, scol, hd, means, stds, clip=8.0, chunk_rows=50000):
    """Standardize X_f16 IN-PLACE in chunks (zero extra full-array RAM)."""
    N = X_f16.shape[0]
    bucket = scol.astype(np.int32) * 2 + (hd > 0).astype(np.int32)
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        sub = X_f16[r0:r1].astype(np.float32)
        bk = bucket[r0:r1]
        for b in range(4):
            m = (bk == b)
            if m.any():
                v = (sub[m] - means[b]) / stds[b]
                v = np.clip(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip)
                sub[m] = v
        X_f16[r0:r1] = sub.astype(np.float16)
    return X_f16


def make_meta(n_moves, phase_counts, hd, scol):
    nm = np.log1p(n_moves.astype(np.float32)) / 5.0
    pf = phase_counts.astype(np.float32) / np.maximum(n_moves.astype(np.float32)[:, None], 1.0)
    hd_b = (hd > 0).astype(np.float32)
    sc = scol.astype(np.float32) * 2.0 - 1.0
    meta_with_scol = np.column_stack([sc, hd_b, nm, pf]).astype(np.float16)   # 6 dims
    meta_no_scol = np.column_stack([hd_b, nm, pf]).astype(np.float16)         # 5 dims
    return meta_with_scol, meta_no_scol, pf.astype(np.float16)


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


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLUResBlock(nn.Module):
    def __init__(self, dim, mult=2.0, drop=0.20):
        super().__init__()
        inner = int(dim * mult)
        self.norm = RMSNorm(dim)
        self.w_gate_val = nn.Linear(dim, inner * 2, bias=False)
        self.w_out = nn.Linear(inner, dim, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.norm(x)
        g, v = self.w_gate_val(h).chunk(2, dim=-1)
        h = self.drop(F.silu(g) * v)
        return x + self.drop(self.w_out(h))


class G2AFullResMLP(nn.Module):
    """Family 1: Global full_1536 + pol_stats + meta Residual MLP."""
    def __init__(self, d_in, hidden=896, emb_dim=256, drop=0.25):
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
        e = F.normalize(self.out_proj(self.out_norm(h)), dim=-1)
        if return_aux:
            return e, self.rank_head(e).squeeze(-1)
        return e


class G2AMultiPhaseResMLP(nn.Module):
    """Family 2: Cross-Phase Transformer + Gated Residual MLP over Full + 3-Phase."""
    def __init__(self, d_full_meta, phase_d=768, tok_d=384, hidden=896, emb_dim=256, drop=0.25):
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
        hf = self.full_enc(x_full_meta)
        toks = torch.stack([
            self.phase_projs[i](x_phase[:, i * 768 : (i + 1) * 768]) for i in range(3)
        ], dim=1) + self.phase_pos
        toks = self.phase_attn(toks)
        g_in = torch.cat([toks, phase_fracs.unsqueeze(-1)], dim=-1)
        w = torch.softmax(self.phase_gate(g_in).squeeze(-1), dim=1)
        pooled = (toks * w.unsqueeze(-1)).sum(dim=1)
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
    """Family 3: Color-Invariant ResMLP (STRICT ZERO scol input) + GRL color adversary."""
    def __init__(self, d_in, hidden=896, emb_dim=256, drop=0.25):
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
        self.col_adv = nn.Sequential(
            nn.Linear(emb_dim, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )

    def forward(self, x, grl_lam=0.0, return_aux=False):
        h = self.in_proj(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        e = F.normalize(self.out_proj(self.out_norm(h)), dim=-1)
        if return_aux:
            r = self.rank_head(e).squeeze(-1)
            c_logit = self.col_adv(GradReverse.apply(e, grl_lam)).squeeze(-1)
            return e, r, c_logit
        return e


class G2APhaseAttnGLU(nn.Module):
    """Family 4 (NEW): Learnable Multi-Query Phase-Attention + Pre-RMSNorm SwiGLU Stack.

    Provides cross-architecture orthogonality via:
      - 4-token sequence: [global_loc_mean/std, open_768, mid_768, end_768] + phase fraction emb
      - Learnable 4-query PMA (Pooling by Multihead Attention) across global & 3 phases
      - Random phase-token dropout (p=0.15) & random color-feature blindout (p=0.5) during training
      - 3x Pre-RMSNorm SwiGLU residual blocks + mild GRL adversary
    """
    def __init__(self, d_full_meta, phase_d=768, tok_d=384, n_queries=4, hidden=768, emb_dim=256, drop=0.20):
        super().__init__()
        self.global_tok = nn.Sequential(
            nn.Linear(d_full_meta, tok_d), RMSNorm(tok_d), nn.SiLU(), nn.Dropout(drop)
        )
        self.phase_toks = nn.ModuleList([
            nn.Sequential(nn.Linear(phase_d + 1, tok_d), RMSNorm(tok_d), nn.SiLU(), nn.Dropout(drop))
            for _ in range(3)
        ])
        self.tok_pos = nn.Parameter(torch.randn(1, 4, tok_d) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, n_queries, tok_d) * 0.02)
        self.cross_attn = nn.MultiheadAttention(tok_d, num_heads=6, dropout=0.15, batch_first=True)
        self.q_norm = RMSNorm(tok_d)
        self.kv_norm = RMSNorm(tok_d)
        self.fuse_proj = nn.Sequential(
            nn.Linear(tok_d * (n_queries + 1), hidden),
            RMSNorm(hidden),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.glu1 = SwiGLUResBlock(hidden, mult=2.0, drop=drop)
        self.glu2 = SwiGLUResBlock(hidden, mult=2.0, drop=drop)
        self.glu3 = SwiGLUResBlock(hidden, mult=2.0, drop=drop)
        self.out_norm = RMSNorm(hidden)
        self.out_proj = nn.Linear(hidden, emb_dim)
        self.rank_head = nn.Linear(emb_dim, 1)
        self.col_adv = nn.Sequential(
            nn.Linear(emb_dim, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )

    def forward(self, x_full_meta, x_phase, phase_fracs, phase_mask=None, grl_lam=0.0, return_aux=False):
        B = x_full_meta.shape[0]
        tg = self.global_tok(x_full_meta)  # [B, tok_d]
        tp = [
            self.phase_toks[i](torch.cat([x_phase[:, i * 768 : (i + 1) * 768], phase_fracs[:, i:i+1]], dim=-1))
            for i in range(3)
        ]
        kv = torch.stack([tg, tp[0], tp[1], tp[2]], dim=1) + self.tok_pos  # [B, 4, tok_d]
        q = self.queries.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(
            self.q_norm(q), self.kv_norm(kv), self.kv_norm(kv),
            key_padding_mask=phase_mask, need_weights=False,
        )
        pooled = attn_out.reshape(B, -1)  # [B, n_queries * tok_d]
        h = self.fuse_proj(torch.cat([tg, pooled], dim=-1))
        h = self.glu1(h)
        h = self.glu2(h)
        h = self.glu3(h)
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

    def sample_epoch_indices(self, n_steps):
        cls_pool = np.arange(self.ncls, dtype=np.int32)
        batches = []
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
            batches.append(out)
        return batches


def iter_prefetched_batches(indices_list, fetch_fn, maxsize=4):
    """Overlap CPU fp16 indexing with GPU compute using a 1-thread prefetch queue."""
    q = queue.Queue(maxsize=maxsize)
    err = []

    def worker():
        try:
            for idx in indices_list:
                q.put(fetch_fn(idx))
        except Exception as ex:
            err.append(ex)
        finally:
            q.put(None)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is None:
            break
        yield item
    th.join()
    if err:
        raise err[0]


@torch.no_grad()
def fit_fisher_lda_cuda(arrays_tr, ytr, arrays_va, arrays_te, device, pca_dim=512, lda_dim=256, reg=0.25,
                        color_inv=False, scol_tr=None, chunk_rows=32768):
    """GPU-accelerated streaming PCA -> Regularized Fisher-LDA (zero full-dataset copy).

    When color_inv=True:
      1. Computes within-player color shift direction in PCA space (mean of player_white - player_black)
         and removes top color-discriminative subspace (Sw_col) via generalized neutralization,
         producing a strictly color-invariant Fisher-LDA projection (`lda_inv_256`).
    """
    t0 = time.time()
    N = arrays_tr[0].shape[0]
    D = sum(a.shape[1] for a in arrays_tr)

    def get_chunk(arrs, r0, r1):
        if len(arrs) == 1:
            return torch.from_numpy(arrs[0][r0:r1]).to(device, dtype=torch.float64)
        return torch.cat([torch.from_numpy(a[r0:r1]).to(device, dtype=torch.float64) for a in arrs], dim=1)

    mu = torch.zeros(D, device=device, dtype=torch.float64)
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        mu += get_chunk(arrays_tr, r0, r1).sum(dim=0)
    mu /= N

    cov = torch.zeros((D, D), device=device, dtype=torch.float64)
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        c = get_chunk(arrays_tr, r0, r1) - mu
        cov.addmm_(c.T, c)
    cov /= max(N - 1, 1)
    eigv_p, V_p = torch.linalg.eigh(cov)
    k_p = min(pca_dim, D)
    P = V_p[:, torch.argsort(eigv_p, descending=True)[:k_p]].contiguous()  # [D, k_p]
    del cov, V_p, eigv_p
    torch.cuda.empty_cache()

    # Project train in PCA space on CPU float32/float64 (846k x 512 x 4B = 1.7 GB!)
    Ztr = np.empty((N, k_p), dtype=np.float32)
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        c = get_chunk(arrays_tr, r0, r1) - mu
        Ztr[r0:r1] = (c @ P).float().cpu().numpy()

    # Compute class means & within-class scatter on GPU in float64
    ncls = int(ytr.max()) + 1
    cls_sum = np.zeros((ncls, k_p), dtype=np.float64)
    cls_cnt = np.bincount(ytr, minlength=ncls).astype(np.float64)
    np.add.at(cls_sum, ytr, Ztr.astype(np.float64))
    cm = cls_sum / np.maximum(cls_cnt[:, None], 1.0)  # [ncls, k_p]

    cm_t = torch.from_numpy(cm).to(device, dtype=torch.float64)
    Sw = torch.zeros((k_p, k_p), device=device, dtype=torch.float64)
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        zb = torch.from_numpy(Ztr[r0:r1]).to(device, dtype=torch.float64)
        yb = torch.from_numpy(ytr[r0:r1]).to(device, dtype=torch.long)
        w = zb - cm_t[yb]
        Sw.addmm_(w.T, w)
    Sw /= N

    if color_inv:
        # Penalize within-player Black-vs-White shift directions inside Sw!
        assert scol_tr is not None
        sum_b = np.zeros((ncls, k_p), dtype=np.float64)
        sum_w = np.zeros((ncls, k_p), dtype=np.float64)
        cnt_b = np.zeros(ncls, dtype=np.float64)
        cnt_w = np.zeros(ncls, dtype=np.float64)
        mb = (scol_tr == 0)
        mw = (scol_tr == 1)
        np.add.at(sum_b, ytr[mb], Ztr[mb].astype(np.float64))
        np.add.at(sum_w, ytr[mw], Ztr[mw].astype(np.float64))
        np.add.at(cnt_b, ytr[mb], 1.0)
        np.add.at(cnt_w, ytr[mw], 1.0)
        both = (cnt_b > 0) & (cnt_w > 0)
        diff_bw = (sum_w[both] / cnt_w[both, None]) - (sum_b[both] / cnt_b[both, None])
        diff_t = torch.from_numpy(diff_bw).to(device, dtype=torch.float64)
        S_col = (diff_t.T @ diff_t) / max(len(diff_bw), 1)
        # Boost color-difference scatter in Sw so Fisher-LDA strongly suppresses color-sensitive axes
        Sw = Sw + 2.0 * S_col
        del diff_t, S_col

    cm_c = cm_t - cm_t.mean(dim=0, keepdim=True)
    Sb = (cm_c.T @ cm_c) / max(ncls - 1, 1)

    Sw_r = Sw + reg * (torch.trace(Sw) / k_p) * torch.eye(k_p, device=device, dtype=torch.float64)
    L_c = torch.linalg.cholesky(Sw_r)
    Li = torch.linalg.inv(L_c)
    M = Li @ Sb @ Li.T
    M = 0.5 * (M + M.T)
    eigv, U = torch.linalg.eigh(M)
    order_e = torch.argsort(eigv, descending=True)
    W_full = (P @ (Li.T @ U[:, order_e[:lda_dim]])).float()  # [D, lda_dim]
    mu_f32 = mu.float()

    def proj(arrs):
        n_s = arrs[0].shape[0]
        out = np.empty((n_s, lda_dim), dtype=np.float16)
        for r0 in range(0, n_s, 8192):
            r1 = min(r0 + 8192, n_s)
            if len(arrs) == 1:
                x = torch.from_numpy(arrs[0][r0:r1]).to(device, dtype=torch.float32)
            else:
                x = torch.cat([torch.from_numpy(a[r0:r1]).to(device, dtype=torch.float32) for a in arrs], dim=1)
            e = (x - mu_f32) @ W_full
            e = F.normalize(e, dim=-1)
            out[r0:r1] = e.cpu().numpy().astype(np.float16)
        return out

    ev, et = proj(arrays_va), proj(arrays_te)
    top5 = [round(float(x), 3) for x in eigv[order_e[:5]].cpu().tolist()]
    print(f"  [LDA D={D}->PCA{k_p}->d{lda_dim} color_inv={color_inv}] top5_eig={top5} ({time.time()-t0:.1f}s)", flush=True)
    del Ztr, P, W_full, Sw, Sb, Sw_r, L_c, Li, M, cm_t
    torch.cuda.empty_cache()
    return ev, et, top5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1_shards_dir", required=True, help="Directory with val_*, test_*, tr_s1_* shards")
    ap.add_argument("--s2_shards_dir", required=True, help="Directory with tr_s2_00..64 shards")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--memmap_dir", default="", help="Optional disk-backed memmap dir if RAM is tight")
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--steps_per_ep", type=int, default=450)
    ap.add_argument("--full_seeds", type=int, default=5)
    ap.add_argument("--mp_seeds", type=int, default=5)
    ap.add_argument("--inv_seeds", type=int, default=5)
    ap.add_argument("--pglu_seeds", type=int, default=3)
    ap.add_argument("--smoke_test", action="store_true", help="Fast 1-epoch smoke verification")
    args = ap.parse_args()

    if args.smoke_test:
        args.epochs = 1
        args.steps_per_ep = 10
        args.full_seeds = args.mp_seeds = args.inv_seeds = args.pglu_seeds = 1

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "ckpt_embs")
    os.makedirs(ckpt_dir, exist_ok=True)

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    val_files = sorted(glob.glob(os.path.join(args.s1_shards_dir, "val_*.npz")))
    test_files = sorted(glob.glob(os.path.join(args.s1_shards_dir, "test_*.npz")))
    tr_s1_files = sorted(glob.glob(os.path.join(args.s1_shards_dir, "tr_s1_*.npz")))
    tr_s2_files = sorted(glob.glob(os.path.join(args.s2_shards_dir, "tr_s2_*.npz")))
    if not args.smoke_test:
        assert len(val_files) == 5, f"Expected 5 val shards, got {len(val_files)}"
        assert len(test_files) == 2, f"Expected 2 test shards, got {len(test_files)}"
        assert len(tr_s1_files) == 20, f"Expected 20 tr_s1 shards, got {len(tr_s1_files)}"
        assert len(tr_s2_files) == 65, f"Expected 65 tr_s2 shards, got {len(tr_s2_files)}"

    print(
        f"=== Stream-loading ALL shards: val={len(val_files)}, test={len(test_files)}, "
        f"tr_s1={len(tr_s1_files)}, tr_s2={len(tr_s2_files)} ===",
        flush=True,
    )
    mm_dir = args.memmap_dir if args.memmap_dir else None
    va = stream_load_shards(val_files, memmap_dir=None, tag="val")
    te = stream_load_shards(test_files, memmap_dir=None, tag="test")
    tr = stream_load_shards(tr_s1_files + tr_s2_files, memmap_dir=mm_dir, tag="train_all")

    # STRICT ZERO-LEAKAGE & EXACT UNION ASSERTIONS
    overlap = np.intersect1d(tr["player"], va["player"])
    assert len(overlap) == 0, f"LEAKAGE DETECTED: {len(overlap)} overlapping players!"
    assert len(np.unique(tr["gidx"])) == len(tr["gidx"]), "Duplicate gids in combined train!"
    if not args.smoke_test:
        assert len(tr["gidx"]) == 845946, f"Expected 845946 train games, got {len(tr['gidx'])}"
        assert len(va["gidx"]) == 41347, f"Expected 41347 val games, got {len(va['gidx'])}"
        assert len(te["gidx"]) == 14200, f"Expected 14200 test games, got {len(te['gidx'])}"

    up, ytr = np.unique(tr["player"], return_inverse=True)
    ytr = ytr.astype(np.int64)
    ncls = len(up)
    rtr = tr["rank"].astype(np.float32)
    r_mu, r_sd = float(rtr.mean()), float(rtr.std()) + 1e-6
    rtr_z = ((rtr - r_mu) / r_sd).astype(np.float32)
    tr_scol = tr["scol"].astype(np.int64)
    va_gidx = va["gidx"].astype(np.int32)
    te_gidx = te["gidx"].astype(np.int32)
    print(
        f"Loaded & audited in {time.time()-t_all:.1f}s: train={len(ytr)} ({ncls} pl), "
        f"val={len(va_gidx)} ({len(np.unique(va['player']))} pl), test={len(te_gidx)} | ZERO overlap verified!",
        flush=True,
    )

    # Compute meta before in-place scaling
    M_tr, Mi_tr, PF_tr = make_meta(tr["n_moves_sampled"], tr["phase_counts"], tr["hd"], tr["scol"])
    M_va, Mi_va, PF_va = make_meta(va["n_moves_sampled"], va["phase_counts"], va["hd"], va["scol"])
    M_te, Mi_te, PF_te = make_meta(te["n_moves_sampled"], te["phase_counts"], te["hd"], te["scol"])

    # Fit & apply 4-bucket (scol, hd>0) scalers strictly on train, IN-PLACE (zero extra copies!)
    t_sc = time.time()
    print("=== Fitting & applying 4-bucket (scol, hd>0) scalers IN-PLACE strictly on train ===", flush=True)
    for feat_key in ("full_1536", "phase_2304", "pol_stats"):
        mu, sd = fit_colhd_scaler_streaming(tr[feat_key], tr["scol"], tr["hd"])
        apply_colhd_scaler_inplace(tr[feat_key], tr["scol"], tr["hd"], mu, sd)
        apply_colhd_scaler_inplace(va[feat_key], va["scol"], va["hd"], mu, sd)
        apply_colhd_scaler_inplace(te[feat_key], te["scol"], te["hd"], mu, sd)
    print(f"In-place scaling done in {time.time()-t_sc:.1f}s", flush=True)

    Zf_tr, Zp_tr, Zpo_tr = tr["full_1536"], tr["phase_2304"], tr["pol_stats"]
    Zf_va, Zp_va, Zpo_va = va["full_1536"], va["phase_2304"], va["pol_stats"]
    Zf_te, Zp_te, Zpo_te = te["full_1536"], te["phase_2304"], te["pol_stats"]

    val_embs = {"games": va_gidx}
    test_embs = {"games": te_gidx}
    summary = {
        "train_games": int(len(ytr)),
        "train_players": int(ncls),
        "val_games": int(len(va_gidx)),
        "test_games": int(len(te_gidx)),
        "epochs": int(args.epochs),
        "steps_per_ep": int(args.steps_per_ep),
        "zero_val_player_overlap_verified": True,
        "models": {},
    }

    def save_or_load_ckpt(key, compute_fn):
        cp = os.path.join(ckpt_dir, f"{key}.npz")
        if os.path.exists(cp):
            z = np.load(cp)
            val_embs[key] = z["val"]
            test_embs[key] = z["test"]
            meta_j = json.loads(str(z["meta_json"])) if "meta_json" in z else {"resumed": True}
            summary["models"][key] = meta_j
            print(f"  [RESUME SKIP] {key} loaded from {cp}", flush=True)
            return
        ev, et, meta_j = compute_fn()
        assert np.isfinite(ev).all() and np.isfinite(et).all(), f"NaN/Inf in {key}!"
        tmp = cp + ".tmp.npz"
        np.savez(tmp, val=ev, test=et, meta_json=json.dumps(meta_j))
        os.replace(tmp, cp)
        val_embs[key] = ev
        test_embs[key] = et
        summary["models"][key] = meta_j

    # --- Family 5: Closed-Form Regularized Fisher-LDA (full 846k on GPU) ---
    print("=== Family 5: Closed-Form Regularized Fisher-LDA (lda_full_256, lda_mp_256, lda_inv_256) ===", flush=True)
    save_or_load_ckpt(
        "lda_full_256",
        lambda: (lambda r: (r[0], r[1], dict(top5_eig=r[2])))(
            fit_fisher_lda_cuda([Zf_tr], ytr, [Zf_va], [Zf_te], device, pca_dim=512, lda_dim=256, reg=0.25, color_inv=False)
        ),
    )
    save_or_load_ckpt(
        "lda_mp_256",
        lambda: (lambda r: (r[0], r[1], dict(top5_eig=r[2])))(
            fit_fisher_lda_cuda([Zf_tr, Zp_tr], ytr, [Zf_va, Zp_va], [Zf_te, Zp_te], device, pca_dim=512, lda_dim=256, reg=0.30, color_inv=False)
        ),
    )
    save_or_load_ckpt(
        "lda_inv_256",
        lambda: (lambda r: (r[0], r[1], dict(top5_eig=r[2], color_inv=True)))(
            fit_fisher_lda_cuda([Zf_tr, Zp_tr], ytr, [Zf_va, Zp_va], [Zf_te, Zp_te], device, pca_dim=512, lda_dim=256, reg=0.30, color_inv=True, scol_tr=tr_scol)
        ),
    )

    steps_per_ep = args.steps_per_ep
    d_full_meta = 1536 + 8 + 6   # 1550
    d_inv_in = 1536 + 2304 + 8 + 5  # 3853

    # Helper inference functions (on-the-fly concatenation per mini-batch -> 0 extra RAM)
    def infer_full(model, Zf, Zpo, M):
        model.eval()
        out = np.empty((len(Zf), 256), np.float16)
        with torch.inference_mode():
            for i in range(0, len(Zf), 4096):
                xb = torch.from_numpy(np.concatenate([Zf[i:i+4096], Zpo[i:i+4096], M[i:i+4096]], axis=1)).to(device, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = model(xb)
                out[i:i+4096] = e.float().cpu().numpy().astype(np.float16)
        return out

    def infer_mp_or_pglu(model, Zf, Zp, Zpo, M, PF):
        model.eval()
        out = np.empty((len(Zf), 256), np.float16)
        with torch.inference_mode():
            for i in range(0, len(Zf), 2048):
                xf = torch.from_numpy(np.concatenate([Zf[i:i+2048], Zpo[i:i+2048], M[i:i+2048]], axis=1)).to(device, dtype=torch.float32)
                xp = torch.from_numpy(Zp[i:i+2048]).to(device, dtype=torch.float32)
                pf = torch.from_numpy(PF[i:i+2048]).to(device, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = model(xf, xp, pf)
                out[i:i+2048] = e.float().cpu().numpy().astype(np.float16)
        return out

    def infer_inv(model, Zf, Zp, Zpo, Mi):
        model.eval()
        out = np.empty((len(Zf), 256), np.float16)
        with torch.inference_mode():
            for i in range(0, len(Zf), 2048):
                xb = torch.from_numpy(np.concatenate([Zf[i:i+2048], Zp[i:i+2048], Zpo[i:i+2048], Mi[i:i+2048]], axis=1)).to(device, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = model(xb)
                out[i:i+2048] = e.float().cpu().numpy().astype(np.float16)
        return out

    # --- Family 1: 5-seed G2A_Full_ResMLP ---
    print(f"=== Family 1: {args.full_seeds}-seed G2A_Full_ResMLP (d_in={d_full_meta}, ep={args.epochs}x{steps_per_ep}) ===", flush=True)
    for sd in range(args.full_seeds):
        def _run_full(sd=sd):
            t0 = time.time()
            torch.manual_seed(1100 + sd)
            model = G2AFullResMLP(d_full_meta, hidden=896, emb_dim=256, drop=0.25).to(device)
            W_cls = nn.Parameter(torch.randn(ncls, 256, device=device) * 0.05)
            opt = torch.optim.AdamW(list(model.parameters()) + [W_cls], lr=2.0e-3, weight_decay=2.0e-2)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.0e-3, total_steps=args.epochs * steps_per_ep, pct_start=0.1)
            sampler = CrossColorPKSampler(ytr, tr_scol, P=256, K=4, seed=1100 + sd * 97)

            def fetch(idx):
                return (
                    np.concatenate([Zf_tr[idx], Zpo_tr[idx], M_tr[idx]], axis=1),
                    ytr[idx], tr_scol[idx], rtr_z[idx],
                )

            t_cf = t_sc = t_rk = 0.0
            for ep in range(args.epochs):
                model.train()
                t_cf = t_sc = t_rk = 0.0
                idx_list = sampler.sample_epoch_indices(steps_per_ep)
                for xb_np, yb_np, cb_np, rb_np in iter_prefetched_batches(idx_list, fetch):
                    xb = torch.from_numpy(xb_np).to(device, dtype=torch.float32, non_blocking=True)
                    yb = torch.from_numpy(yb_np).to(device, dtype=torch.long, non_blocking=True)
                    cb = torch.from_numpy(cb_np).to(device, dtype=torch.long, non_blocking=True)
                    rb = torch.from_numpy(rb_np).to(device, dtype=torch.float32, non_blocking=True)
                    xb = (xb + 0.08 * torch.randn_like(xb)) * (torch.rand_like(xb) > 0.05).to(xb.dtype)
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
            ev = infer_full(model, Zf_va, Zpo_va, M_va)
            et = infer_full(model, Zf_te, Zpo_te, M_te)
            meta_j = dict(cf=round(t_cf/steps_per_ep, 4), sc=round(t_sc/steps_per_ep, 4), elapsed_s=round(time.time()-t0, 1))
            del model, W_cls, opt, sch
            torch.cuda.empty_cache()
            return ev, et, meta_j

        save_or_load_ckpt(f"full_s{sd}", _run_full)

    # --- Family 2: 5-seed G2A_MultiPhase_ResMLP ---
    print(f"=== Family 2: {args.mp_seeds}-seed G2A_MultiPhase_ResMLP (ep={args.epochs}x{steps_per_ep}) ===", flush=True)
    for sd in range(args.mp_seeds):
        def _run_mp(sd=sd):
            t0 = time.time()
            torch.manual_seed(2100 + sd)
            model = G2AMultiPhaseResMLP(d_full_meta, phase_d=768, tok_d=384, hidden=896, emb_dim=256, drop=0.25).to(device)
            W_cls = nn.Parameter(torch.randn(ncls, 256, device=device) * 0.05)
            opt = torch.optim.AdamW(list(model.parameters()) + [W_cls], lr=1.8e-3, weight_decay=2.5e-2)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=args.epochs * steps_per_ep, pct_start=0.1)
            sampler = CrossColorPKSampler(ytr, tr_scol, P=256, K=4, seed=2100 + sd * 97)

            def fetch(idx):
                return (
                    np.concatenate([Zf_tr[idx], Zpo_tr[idx], M_tr[idx]], axis=1),
                    Zp_tr[idx], PF_tr[idx], ytr[idx], tr_scol[idx], rtr_z[idx],
                )

            t_cf = t_sc = 0.0
            for ep in range(args.epochs):
                model.train()
                t_cf = t_sc = 0.0
                idx_list = sampler.sample_epoch_indices(steps_per_ep)
                for xf_np, xp_np, pf_np, yb_np, cb_np, rb_np in iter_prefetched_batches(idx_list, fetch):
                    xf = torch.from_numpy(xf_np).to(device, dtype=torch.float32, non_blocking=True)
                    xp = torch.from_numpy(xp_np).to(device, dtype=torch.float32, non_blocking=True)
                    pf = torch.from_numpy(pf_np).to(device, dtype=torch.float32, non_blocking=True)
                    yb = torch.from_numpy(yb_np).to(device, dtype=torch.long, non_blocking=True)
                    cb = torch.from_numpy(cb_np).to(device, dtype=torch.long, non_blocking=True)
                    rb = torch.from_numpy(rb_np).to(device, dtype=torch.float32, non_blocking=True)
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
            ev = infer_mp_or_pglu(model, Zf_va, Zp_va, Zpo_va, M_va, PF_va)
            et = infer_mp_or_pglu(model, Zf_te, Zp_te, Zpo_te, M_te, PF_te)
            meta_j = dict(cf=round(t_cf/steps_per_ep, 4), sc=round(t_sc/steps_per_ep, 4), elapsed_s=round(time.time()-t0, 1))
            del model, W_cls, opt, sch
            torch.cuda.empty_cache()
            return ev, et, meta_j

        save_or_load_ckpt(f"mp_s{sd}", _run_mp)

    # --- Family 3: 5-seed Color-Invariant G2A_Inv_ResMLP (STRICT NO scol + GRL) ---
    print(f"=== Family 3: {args.inv_seeds}-seed G2A_Inv_ResMLP (d_in={d_inv_in}, NO scol + GRL, ep={args.epochs}x{steps_per_ep}) ===", flush=True)
    for sd in range(args.inv_seeds):
        def _run_inv(sd=sd):
            t0 = time.time()
            torch.manual_seed(3100 + sd)
            model = G2AInvResMLP(d_inv_in, hidden=896, emb_dim=256, drop=0.25).to(device)
            W_cls = nn.Parameter(torch.randn(ncls, 256, device=device) * 0.05)
            opt = torch.optim.AdamW(list(model.parameters()) + [W_cls], lr=1.8e-3, weight_decay=2.5e-2)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=args.epochs * steps_per_ep, pct_start=0.1)
            sampler = CrossColorPKSampler(ytr, tr_scol, P=256, K=4, seed=3100 + sd * 97)

            def fetch(idx):
                return (
                    np.concatenate([Zf_tr[idx], Zp_tr[idx], Zpo_tr[idx], Mi_tr[idx]], axis=1),
                    ytr[idx], tr_scol[idx], rtr_z[idx],
                )

            t_cf = t_sc = t_adv = 0.0
            for ep in range(args.epochs):
                model.train()
                grl_lam = 0.25 * (2.0 / (1.0 + math.exp(-5.0 * (ep + 1) / args.epochs)) - 1.0)
                t_cf = t_sc = t_adv = 0.0
                idx_list = sampler.sample_epoch_indices(steps_per_ep)
                for xb_np, yb_np, cb_np, rb_np in iter_prefetched_batches(idx_list, fetch):
                    xb = torch.from_numpy(xb_np).to(device, dtype=torch.float32, non_blocking=True)
                    yb = torch.from_numpy(yb_np).to(device, dtype=torch.long, non_blocking=True)
                    cb = torch.from_numpy(cb_np).to(device, dtype=torch.long, non_blocking=True)
                    rb = torch.from_numpy(rb_np).to(device, dtype=torch.float32, non_blocking=True)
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
            ev = infer_inv(model, Zf_va, Zp_va, Zpo_va, Mi_va)
            et = infer_inv(model, Zf_te, Zp_te, Zpo_te, Mi_te)
            meta_j = dict(cf=round(t_cf/steps_per_ep, 4), sc=round(t_sc/steps_per_ep, 4), adv=round(t_adv/steps_per_ep, 4), elapsed_s=round(time.time()-t0, 1))
            del model, W_cls, opt, sch
            torch.cuda.empty_cache()
            return ev, et, meta_j

        save_or_load_ckpt(f"inv_s{sd}", _run_inv)

    # --- Family 4 (NEW): 3-seed G2A_PhaseAttn_GLU (PMA Phase-Attention + SwiGLU + Color/Phase Dropout) ---
    print(f"=== Family 4: {args.pglu_seeds}-seed G2A_PhaseAttn_GLU (ep={args.epochs}x{steps_per_ep}) ===", flush=True)
    for sd in range(args.pglu_seeds):
        def _run_pglu(sd=sd):
            t0 = time.time()
            torch.manual_seed(4100 + sd)
            model = G2APhaseAttnGLU(d_full_meta, phase_d=768, tok_d=384, n_queries=4, hidden=768, emb_dim=256, drop=0.20).to(device)
            W_cls = nn.Parameter(torch.randn(ncls, 256, device=device) * 0.05)
            opt = torch.optim.AdamW(list(model.parameters()) + [W_cls], lr=1.6e-3, weight_decay=2.5e-2)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.6e-3, total_steps=args.epochs * steps_per_ep, pct_start=0.1)
            sampler = CrossColorPKSampler(ytr, tr_scol, P=256, K=4, seed=4100 + sd * 97)

            def fetch(idx):
                return (
                    np.concatenate([Zf_tr[idx], Zpo_tr[idx], M_tr[idx]], axis=1),
                    Zp_tr[idx], PF_tr[idx], ytr[idx], tr_scol[idx], rtr_z[idx],
                )

            t_cf = t_sc = t_adv = 0.0
            for ep in range(args.epochs):
                model.train()
                grl_lam = 0.15 * (2.0 / (1.0 + math.exp(-5.0 * (ep + 1) / args.epochs)) - 1.0)
                t_cf = t_sc = t_adv = 0.0
                idx_list = sampler.sample_epoch_indices(steps_per_ep)
                for xf_np, xp_np, pf_np, yb_np, cb_np, rb_np in iter_prefetched_batches(idx_list, fetch):
                    xf = torch.from_numpy(xf_np).to(device, dtype=torch.float32, non_blocking=True)
                    xp = torch.from_numpy(xp_np).to(device, dtype=torch.float32, non_blocking=True)
                    pf = torch.from_numpy(pf_np).to(device, dtype=torch.float32, non_blocking=True)
                    yb = torch.from_numpy(yb_np).to(device, dtype=torch.long, non_blocking=True)
                    cb = torch.from_numpy(cb_np).to(device, dtype=torch.long, non_blocking=True)
                    rb = torch.from_numpy(rb_np).to(device, dtype=torch.float32, non_blocking=True)
                    # Random color-blind dropout: zero out scol column (col index 1544) for 50% of samples
                    col_drop = (torch.rand(len(yb), device=device) < 0.5)
                    xf[col_drop, 1544] = 0.0
                    xf = (xf + 0.08 * torch.randn_like(xf)) * (torch.rand_like(xf) > 0.06).to(xf.dtype)
                    xp = (xp + 0.08 * torch.randn_like(xp)) * (torch.rand_like(xp) > 0.08).to(xp.dtype)
                    # Random phase-token dropout: mask 1 of 3 phase tokens for 20% of samples (never mask global token 0)
                    pmask = torch.zeros((len(yb), 4), device=device, dtype=torch.bool)
                    do_pdrop = (torch.rand(len(yb), device=device) < 0.20)
                    if do_pdrop.any():
                        drop_col = torch.randint(1, 4, (int(do_pdrop.sum()),), device=device)
                        pmask[do_pdrop, drop_col] = True
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        e, r_pred, c_logit = model(xf, xp, pf, phase_mask=pmask, grl_lam=grl_lam, return_aux=True)
                        cos = e @ F.normalize(W_cls, dim=-1).T
                    logits = cos.float()
                    logits[torch.arange(len(yb), device=device), yb] -= 0.18
                    loss_cf = F.cross_entropy(24.0 * logits, yb)
                    loss_sc = cross_color_supcon_loss(e.float(), yb, cb, tau=0.07, cross_w=2.5)
                    loss_rk = F.smooth_l1_loss(r_pred.float(), rb)
                    loss_adv = F.binary_cross_entropy_with_logits(c_logit.float(), cb.float())
                    loss = loss_cf + 0.55 * loss_sc + 0.1 * loss_rk + 0.15 * loss_adv
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [W_cls], 5.0)
                    opt.step()
                    sch.step()
                    t_cf += float(loss_cf.item()); t_sc += float(loss_sc.item()); t_adv += float(loss_adv.item())
                if (ep + 1) in (1, args.epochs // 2, args.epochs):
                    print(f"  [PhaseAttnGLU s{sd}] ep={ep+1:2d}/{args.epochs} cf={t_cf/steps_per_ep:.3f} sc={t_sc/steps_per_ep:.3f} adv={t_adv/steps_per_ep:.3f} ({time.time()-t0:.1f}s)", flush=True)
            ev = infer_mp_or_pglu(model, Zf_va, Zp_va, Zpo_va, M_va, PF_va)
            et = infer_mp_or_pglu(model, Zf_te, Zp_te, Zpo_te, M_te, PF_te)
            meta_j = dict(cf=round(t_cf/steps_per_ep, 4), sc=round(t_sc/steps_per_ep, 4), adv=round(t_adv/steps_per_ep, 4), elapsed_s=round(time.time()-t0, 1))
            del model, W_cls, opt, sch
            torch.cuda.empty_cache()
            return ev, et, meta_j

        save_or_load_ckpt(f"pglu_s{sd}", _run_pglu)

    # Final verification & export
    for k, v in val_embs.items():
        if k != "games":
            assert np.isfinite(v).all(), f"NaN/Inf in val_embs[{k}]!"
    for k, v in test_embs.items():
        if k != "games":
            assert np.isfinite(v).all(), f"NaN/Inf in test_embs[{k}]!"

    vp = os.path.join(args.out_dir, "g2a_s2_val_embs.npz")
    tp = os.path.join(args.out_dir, "g2a_s2_test_embs.npz")
    sp = os.path.join(args.out_dir, "train_summary.json")
    np.savez(vp, **val_embs)
    np.savez(tp, **test_embs)
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)
    summary["val_embs_keys"] = sorted(val_embs.keys())
    summary["test_embs_keys"] = sorted(test_embs.keys())
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"ALL G2-A STAGE 2 TRAINING COMPLETE in {(time.time()-t_all)/60:.2f}m | "
        f"val={os.path.getsize(vp)/1e6:.1f}MB ({len(val_embs)-1} models) "
        f"test={os.path.getsize(tp)/1e6:.1f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
