#!/usr/bin/env python3
"""Track G3 Tier-1 Neural Architectures:
  1. ListwiseOnlyReranker      (Ablation 1: Cross-Candidate Transformer on X_cand)
  2. PairwiseListwiseReranker  (Ablation 2: n x 10 Pairwise Encoder + Color-Masked Pooling + Listwise Transformer)
  3. SetToSetListwiseReranker  (Full Tier-1: Evoformer Pair-Biased Bidirectional Set-to-Set Cross-Attention
                                + Multi-Scale Color-Masked Pairwise Pooling + Cross-Candidate Listwise Transformer)

All models are strictly permutation-equivariant across the K=20 candidates.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossCandidateBlock(nn.Module):
    def __init__(self, d_model=192, n_heads=6, ff_mult=2, dropout=0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(a)
        x = x + self.ff(self.norm2(x))
        return x


class PairwiseGridEncoder(nn.Module):
    """Encodes [B, K, n, M, F_pair] into pair hidden H_pair [B, K, n, M, d_p]
    and computes color-masked multi-scale pooled candidate summaries [B, K, d_out]."""

    def __init__(self, f_pair=28, d_p=64, d_out=192, dropout=0.2):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(f_pair, d_p),
            nn.LayerNorm(d_p),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_p, d_p),
            nn.LayerNorm(d_p),
            nn.GELU(),
        )
        # 7 pools over M=10 (all_mean, all_max, top2_mean, all_std, same_mean, same_max, diff_mean)
        # x 2 pools over valid query games n (mean, max) = 14 * d_p
        self.proj = nn.Sequential(
            nn.Linear(14 * d_p, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, p_pair, q_mask):
        # p_pair: [B, K, n, M, F_pair], q_mask: [B, n] bool
        # channel 17 is same_color indicator (1.0 if same color else 0.0)
        same_col = (p_pair[..., 17] > 0.5)  # [B, K, n, M]
        h = self.enc(p_pair)  # [B, K, n, M, d_p]

        # All-game pools over M
        all_mean = h.mean(dim=3)
        all_max = h.max(dim=3).values
        top2 = torch.topk(h, k=2, dim=3).values.mean(dim=3)
        all_std = h.var(dim=3, unbiased=False).clamp(min=1e-6).sqrt()

        # Color-masked pools over M
        sm = same_col.unsqueeze(-1).to(h.dtype)
        dm = (~same_col).unsqueeze(-1).to(h.dtype)
        sm_cnt = sm.sum(dim=3).clamp(min=1.0)
        dm_cnt = dm.sum(dim=3).clamp(min=1.0)
        same_mean = (h * sm).sum(dim=3) / sm_cnt
        diff_mean = (h * dm).sum(dim=3) / dm_cnt

        neg_inf = -1e4
        same_has = (same_col.any(dim=3)).unsqueeze(-1)
        same_max = torch.where(same_col.unsqueeze(-1), h, torch.full_like(h, neg_inf)).max(dim=3).values
        same_max = torch.where(same_has, same_max, torch.zeros_like(same_max))

        # [B, K, n, 7 * d_p]
        q_feats = torch.cat([all_mean, all_max, top2, all_std, same_mean, same_max, diff_mean], dim=-1)

        # Masked mean & max over valid query games n
        qm = q_mask[:, None, :, None]  # [B, 1, n, 1]
        qm_f = qm.to(q_feats.dtype)
        q_cnt = qm_f.sum(dim=2).clamp(min=1.0)
        pool_mean = (q_feats * qm_f).sum(dim=2) / q_cnt
        pool_max = torch.where(qm, q_feats, torch.full_like(q_feats, neg_inf)).max(dim=2).values
        cand_pair_emb = self.proj(torch.cat([pool_mean, pool_max], dim=-1))  # [B, K, d_out]
        return h, cand_pair_emb


class PairBiasedCrossAttnLayer(nn.Module):
    """Evoformer-style bidirectional Set-to-Set Cross-Attention (Q_games <-> C_games)
    with explicit multi-head additive attention bias from H_pair [B, K, n, M, d_p]."""

    def __init__(self, d_g=96, d_p=64, n_heads=4, dropout=0.2):
        super().__init__()
        assert d_g % n_heads == 0
        self.d_g = d_g
        self.n_heads = n_heads
        self.d_h = d_g // n_heads
        self.scale = self.d_h ** -0.5

        # Q -> C
        self.nq1 = nn.LayerNorm(d_g)
        self.nc1 = nn.LayerNorm(d_g)
        self.q_proj = nn.Linear(d_g, d_g)
        self.k_proj = nn.Linear(d_g, d_g)
        self.v_proj = nn.Linear(d_g, d_g)
        self.bias_q2c = nn.Linear(d_p, n_heads)
        self.out_q = nn.Linear(d_g, d_g)

        # C -> Q
        self.nc2 = nn.LayerNorm(d_g)
        self.nq2 = nn.LayerNorm(d_g)
        self.cq_proj = nn.Linear(d_g, d_g)
        self.ck_proj = nn.Linear(d_g, d_g)
        self.cv_proj = nn.Linear(d_g, d_g)
        self.bias_c2q = nn.Linear(d_p, n_heads)
        self.out_c = nn.Linear(d_g, d_g)

        self.drop = nn.Dropout(dropout)
        self.ff_q = nn.Sequential(
            nn.LayerNorm(d_g), nn.Linear(d_g, d_g * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_g * 2, d_g), nn.Dropout(dropout)
        )
        self.ff_c = nn.Sequential(
            nn.LayerNorm(d_g), nn.Linear(d_g, d_g * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_g * 2, d_g), nn.Dropout(dropout)
        )

    def forward(self, g_q, g_c, h_pair, q_mask):
        # g_q: [B, K, n, d_g], g_c: [B, K, M, d_g], h_pair: [B, K, n, M, d_p], q_mask: [B, n]
        B, K, n, _ = g_q.shape
        M = g_c.shape[2]
        H, dh = self.n_heads, self.d_h

        # 1) Q -> C cross-attention with pair bias
        q = self.q_proj(self.nq1(g_q)).view(B, K, n, H, dh).transpose(2, 3)  # [B, K, H, n, dh]
        k = self.k_proj(self.nc1(g_c)).view(B, K, M, H, dh).transpose(2, 3)  # [B, K, H, M, dh]
        v = self.v_proj(self.nc1(g_c)).view(B, K, M, H, dh).transpose(2, 3)
        b_q2c = self.bias_q2c(h_pair).permute(0, 1, 4, 2, 3)  # [B, K, H, n, M]
        logits_q2c = torch.matmul(q, k.transpose(-2, -1)) * self.scale + b_q2c
        attn_q2c = F.softmax(logits_q2c, dim=-1)
        attn_q2c_d = self.drop(attn_q2c)
        ctx_q = torch.matmul(attn_q2c_d, v).transpose(2, 3).contiguous().view(B, K, n, self.d_g)
        g_q = g_q + self.drop(self.out_q(ctx_q))
        g_q = g_q + self.ff_q(g_q)

        # 2) C -> Q cross-attention with pair bias (masked by q_mask)
        cq = self.cq_proj(self.nc2(g_c)).view(B, K, M, H, dh).transpose(2, 3)  # [B, K, H, M, dh]
        ck = self.ck_proj(self.nq2(g_q)).view(B, K, n, H, dh).transpose(2, 3)  # [B, K, H, n, dh]
        cv = self.cv_proj(self.nq2(g_q)).view(B, K, n, H, dh).transpose(2, 3)
        b_c2q = self.bias_c2q(h_pair).permute(0, 1, 4, 3, 2)  # [B, K, H, M, n]
        logits_c2q = torch.matmul(cq, ck.transpose(-2, -1)) * self.scale + b_c2q
        qm = q_mask[:, None, None, None, :]  # [B, 1, 1, 1, n]
        logits_c2q = logits_c2q.masked_fill(~qm, -1e4)
        attn_c2q = self.drop(F.softmax(logits_c2q, dim=-1))
        ctx_c = torch.matmul(attn_c2q, cv).transpose(2, 3).contiguous().view(B, K, M, self.d_g)
        g_c = g_c + self.drop(self.out_c(ctx_c))
        g_c = g_c + self.ff_c(g_c)

        # Return mean-head attention weights [B, K, n, M] for downstream matched comparison
        return g_q, g_c, attn_q2c.mean(dim=2)


class ListwiseOnlyReranker(nn.Module):
    """Ablation 1: Cross-Candidate Listwise Transformer over candidate-level features X_cand."""

    def __init__(self, f_cand, d_model=192, n_layers=3, n_heads=6, dropout=0.25, **kwargs):
        super().__init__()
        self.in_norm = nn.LayerNorm(f_cand)
        self.in_proj = nn.Sequential(
            nn.Linear(f_cand, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([CrossCandidateBlock(d_model, n_heads, 2, dropout) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.res_alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, x_cand, p_pair=None, g_q=None, g_c=None, q_mask=None, sv6_20=None):
        h = self.in_proj(self.in_norm(x_cand))
        for blk in self.blocks:
            h = blk(h)
        delta = self.head(self.out_norm(h)).squeeze(-1)
        if sv6_20 is not None:
            sv6_z = (sv6_20 - sv6_20.mean(dim=-1, keepdim=True)) / (sv6_20.std(dim=-1, keepdim=True) + 1e-6)
            return self.res_alpha * sv6_z + delta
        return delta


class PairwiseListwiseReranker(nn.Module):
    """Ablation 2: n x 10 Pairwise Interaction Encoder + Color-Masked Multi-Scale Pooling + Listwise Transformer."""

    def __init__(self, f_cand, f_pair=28, d_p=64, d_model=192, n_layers=3, n_heads=6, dropout=0.25, **kwargs):
        super().__init__()
        self.in_norm = nn.LayerNorm(f_cand)
        self.cand_proj = nn.Sequential(
            nn.Linear(f_cand, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pair_enc = PairwiseGridEncoder(f_pair, d_p, d_model, dropout=dropout * 0.8)
        self.fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([CrossCandidateBlock(d_model, n_heads, 2, dropout) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.res_alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, x_cand, p_pair, g_q=None, g_c=None, q_mask=None, sv6_20=None):
        h_c = self.cand_proj(self.in_norm(x_cand))
        _, h_p = self.pair_enc(p_pair, q_mask)
        h = self.fuse(torch.cat([h_c, h_p], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        delta = self.head(self.out_norm(h)).squeeze(-1)
        if sv6_20 is not None:
            sv6_z = (sv6_20 - sv6_20.mean(dim=-1, keepdim=True)) / (sv6_20.std(dim=-1, keepdim=True) + 1e-6)
            return self.res_alpha * sv6_z + delta
        return delta


class SetToSetListwiseReranker(nn.Module):
    """Full Track G3 Tier-1 Architecture:
      1. Pairwise n x 10 Interaction Encoder + Color-Masked Multi-Scale Pooling
      2. 2-layer Evoformer-Style Bidirectional Set-to-Set Cross-Attention over (Q_games, C_games) with pair bias
      3. 3-layer Cross-Candidate Listwise Transformer over all K=20 candidates simultaneously
    """

    def __init__(
        self,
        f_cand,
        f_pair=28,
        d_game_in=200,
        d_p=64,
        d_g=96,
        d_model=192,
        n_cross_layers=2,
        n_list_layers=3,
        n_heads=6,
        dropout=0.25,
    ):
        super().__init__()
        self.in_norm = nn.LayerNorm(f_cand)
        self.cand_proj = nn.Sequential(
            nn.Linear(f_cand, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pair_enc = PairwiseGridEncoder(f_pair, d_p, d_model, dropout=dropout * 0.8)

        # Shared semantic game token encoder (fixed-basis 196-d HumanSL gf2 + 4 metadata dims)
        self.game_proj = nn.Sequential(
            nn.LayerNorm(d_game_in),
            nn.Linear(d_game_in, d_g),
            nn.LayerNorm(d_g),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
        )
        self.cross_layers = nn.ModuleList(
            [PairBiasedCrossAttnLayer(d_g=d_g, d_p=d_p, n_heads=4, dropout=dropout * 0.8) for _ in range(n_cross_layers)]
        )
        # Matched comparison pooling: [g_q, g_c_match, |g_q - g_c_match|, g_q * g_c_match] -> mean & max over n
        self.cross_out = nn.Sequential(
            nn.Linear(8 * d_g, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Fuse all 3 streams into Cross-Candidate Listwise Transformer
        self.fuse = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.list_blocks = nn.ModuleList([CrossCandidateBlock(d_model, n_heads, 2, dropout) for _ in range(n_list_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.res_alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, x_cand, p_pair, g_q, g_c, q_mask, sv6_20=None):
        # x_cand: [B, K, F_cand], p_pair: [B, K, n, M, F_pair]
        # g_q: [B, n, D_g], g_c: [B, K, M, D_g], q_mask: [B, n] bool
        B, K = x_cand.shape[:2]
        h_cand = self.cand_proj(self.in_norm(x_cand))
        h_pair, h_pair_pool = self.pair_enc(p_pair, q_mask)

        # Encode semantic game tokens and broadcast g_q across K candidates
        eq = self.game_proj(g_q).unsqueeze(1).expand(B, K, -1, -1).contiguous()  # [B, K, n, d_g]
        ec = self.game_proj(g_c)  # [B, K, M, d_g]
        attn_last = None
        for clayer in self.cross_layers:
            eq, ec, attn_last = clayer(eq, ec, h_pair, q_mask)

        # Match each query game to its attention-weighted candidate games
        ec_match = torch.matmul(attn_last, ec)  # [B, K, n, d_g]
        comp = torch.cat([eq, ec_match, torch.abs(eq - ec_match), eq * ec_match], dim=-1)  # [B, K, n, 4*d_g]

        qm = q_mask[:, None, :, None]
        qm_f = qm.to(comp.dtype)
        q_cnt = qm_f.sum(dim=2).clamp(min=1.0)
        comp_mean = (comp * qm_f).sum(dim=2) / q_cnt
        neg_inf = -1e4
        comp_max = torch.where(qm, comp, torch.full_like(comp, neg_inf)).max(dim=2).values
        h_cross = self.cross_out(torch.cat([comp_mean, comp_max], dim=-1))  # [B, K, d_model]

        # Cross-Candidate Listwise Transformer
        h = self.fuse(torch.cat([h_cand, h_pair_pool, h_cross], dim=-1))
        for blk in self.list_blocks:
            h = blk(h)
        delta = self.head(self.out_norm(h)).squeeze(-1)
        if sv6_20 is not None:
            sv6_z = (sv6_20 - sv6_20.mean(dim=-1, keepdim=True)) / (sv6_20.std(dim=-1, keepdim=True) + 1e-6)
            return self.res_alpha * sv6_z + delta
        return delta


def listwise_metric_loss(logits, target, label_smoothing=0.03, pair_weight=0.35):
    """Combined Listwise Cross-Entropy + Hard-Negative-Weighted Pairwise Margin Loss."""
    ce = F.cross_entropy(logits, target, label_smoothing=label_smoothing)
    if pair_weight <= 0.0:
        return ce
    B, K = logits.shape
    pos = logits[torch.arange(B, device=logits.device), target].unsqueeze(1)  # [B, 1]
    neg_mask = F.one_hot(target, K).bool()
    neg_logits = logits.masked_fill(neg_mask, -1e4)
    # Focus strongly on the hardest negatives (Top-5 rivals!)
    w_neg = F.softmax(neg_logits.detach() * 1.5, dim=-1)
    pair_loss = (w_neg * F.softplus(-(pos - logits))).sum(dim=-1).mean()
    return ce + pair_weight * pair_loss
