#!/usr/bin/env python3
"""Track G3 Tier-2 Neural Architecture: SetToSetEvoformerV2

Upgrades over G3 Tier-1 (SetToSetListwiseReranker):
  1. Multi-modal pairwise game-to-game grid (F_pair=44: v6 5-modal + Full Stylometry + G4 base35
     + cross-modal pair consensus/std/min/max + explicit B-B/W-W/B-W/W-B + hd/len) with 8-way
     color-masked pooling (all_mean, all_max, top2, all_std, same_mean, same_max, diff_mean, diff_max).
  2. Dual-stream fixed-basis semantic game encoder (196d HumanSL gf2 + 196d Stylometry Dense Tactical Zt
     + 4d metadata = 396d, zero rotational basis drift across folds/val/test) fed into 2-layer
     Evoformer Pair-Biased Bidirectional Set-to-Set Cross-Attention.
  3. 3-layer Pair-Biased Cross-Candidate Evoformer Transformer: injects rotation-invariant KxK
     Candidate-to-Candidate multi-modal similarity matrix C2C [B, K, K, F_c2c] as multi-head
     attention bias so the reranker directly resolves twin-player confusion among Top-30 hard negatives!
  4. Strictly Permutation-Equivariant across any candidate pool size K (e.g. K=20, 24, 30)
     and adaptive to variable query game counts n in {1, 2, 3, 5}.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PairBiasedCrossCandidateBlock(nn.Module):
    """Permutation-equivariant Cross-Candidate Transformer block with KxK C2C similarity bias."""

    def __init__(self, d_model=224, n_heads=8, f_c2c=8, ff_mult=2, dropout=0.25):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_h = d_model // n_heads
        self.scale = self.d_h ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.c2c_bias = nn.Sequential(
            nn.Linear(f_c2c, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, c2c_sim=None):
        # x: [B, K, D], c2c_sim: [B, K, K, F_c2c] or None
        B, K, D = x.shape
        H, dh = self.n_heads, self.d_h
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, K, 3, H, dh)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, K, K]
        if c2c_sim is not None:
            bias = self.c2c_bias(c2c_sim).permute(0, 3, 1, 2)  # [B, H, K, K]
            logits = logits + bias
        attn = self.drop(F.softmax(logits, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, D)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.ff(self.norm2(x))
        return x


class MultiModalPairwiseGridEncoder(nn.Module):
    """Encodes [B, K, n, M, F_pair] -> H_pair [B, K, n, M, d_p] and
    8-way color-masked multi-scale pooled candidate summaries [B, K, d_out]."""

    def __init__(self, f_pair=44, same_col_ch=33, d_p=80, d_out=224, dropout=0.20):
        super().__init__()
        self.same_col_ch = same_col_ch
        self.enc = nn.Sequential(
            nn.Linear(f_pair, d_p),
            nn.LayerNorm(d_p),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_p, d_p),
            nn.LayerNorm(d_p),
            nn.GELU(),
        )
        # 8 pools over M=10: all_mean, all_max, top2_mean, all_std, same_mean, same_max, diff_mean, diff_max
        # x 2 pools over valid query games n: mean, max => 16 * d_p
        self.proj = nn.Sequential(
            nn.Linear(16 * d_p, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, p_pair, q_mask):
        same_col = p_pair[..., self.same_col_ch] > 0.5  # [B, K, n, M]
        h = self.enc(p_pair)  # [B, K, n, M, d_p]

        all_mean = h.mean(dim=3)
        all_max = h.max(dim=3).values
        top2 = torch.topk(h, k=2, dim=3).values.mean(dim=3)
        all_std = h.var(dim=3, unbiased=False).clamp(min=1e-6).sqrt()

        sm = same_col.unsqueeze(-1).to(h.dtype)
        dm = (~same_col).unsqueeze(-1).to(h.dtype)
        sm_cnt = sm.sum(dim=3).clamp(min=1.0)
        dm_cnt = dm.sum(dim=3).clamp(min=1.0)
        same_mean = (h * sm).sum(dim=3) / sm_cnt
        diff_mean = (h * dm).sum(dim=3) / dm_cnt

        neg_inf = -1e4
        same_has = same_col.any(dim=3).unsqueeze(-1)
        diff_has = (~same_col).any(dim=3).unsqueeze(-1)
        same_max = torch.where(same_col.unsqueeze(-1), h, torch.full_like(h, neg_inf)).max(dim=3).values
        same_max = torch.where(same_has, same_max, torch.zeros_like(same_max))
        diff_max = torch.where((~same_col).unsqueeze(-1), h, torch.full_like(h, neg_inf)).max(dim=3).values
        diff_max = torch.where(diff_has, diff_max, torch.zeros_like(diff_max))

        q_feats = torch.cat(
            [all_mean, all_max, top2, all_std, same_mean, same_max, diff_mean, diff_max],
            dim=-1,
        )  # [B, K, n, 8 * d_p]

        qm = q_mask[:, None, :, None]  # [B, 1, n, 1]
        qm_f = qm.to(q_feats.dtype)
        q_cnt = qm_f.sum(dim=2).clamp(min=1.0)
        pool_mean = (q_feats * qm_f).sum(dim=2) / q_cnt
        pool_max = torch.where(qm, q_feats, torch.full_like(q_feats, neg_inf)).max(dim=2).values
        cand_pair_emb = self.proj(torch.cat([pool_mean, pool_max], dim=-1))
        return h, cand_pair_emb


class PairBiasedCrossAttnLayer(nn.Module):
    """Evoformer-style bidirectional Set-to-Set Cross-Attention (Q_games <-> C_games) with H_pair bias."""

    def __init__(self, d_g=112, d_p=80, n_heads=4, dropout=0.20):
        super().__init__()
        assert d_g % n_heads == 0
        self.d_g = d_g
        self.n_heads = n_heads
        self.d_h = d_g // n_heads
        self.scale = self.d_h ** -0.5

        self.nq1 = nn.LayerNorm(d_g)
        self.nc1 = nn.LayerNorm(d_g)
        self.q_proj = nn.Linear(d_g, d_g)
        self.k_proj = nn.Linear(d_g, d_g)
        self.v_proj = nn.Linear(d_g, d_g)
        self.bias_q2c = nn.Linear(d_p, n_heads)
        self.out_q = nn.Linear(d_g, d_g)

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
        B, K, n, _ = g_q.shape
        M = g_c.shape[2]
        H, dh = self.n_heads, self.d_h

        q = self.q_proj(self.nq1(g_q)).view(B, K, n, H, dh).transpose(2, 3)
        k = self.k_proj(self.nc1(g_c)).view(B, K, M, H, dh).transpose(2, 3)
        v = self.v_proj(self.nc1(g_c)).view(B, K, M, H, dh).transpose(2, 3)
        b_q2c = self.bias_q2c(h_pair).permute(0, 1, 4, 2, 3)
        attn_q2c = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale + b_q2c, dim=-1)
        ctx_q = torch.matmul(self.drop(attn_q2c), v).transpose(2, 3).contiguous().view(B, K, n, self.d_g)
        g_q = g_q + self.drop(self.out_q(ctx_q))
        g_q = g_q + self.ff_q(g_q)

        cq = self.cq_proj(self.nc2(g_c)).view(B, K, M, H, dh).transpose(2, 3)
        ck = self.ck_proj(self.nq2(g_q)).view(B, K, n, H, dh).transpose(2, 3)
        cv = self.cv_proj(self.nq2(g_q)).view(B, K, n, H, dh).transpose(2, 3)
        b_c2q = self.bias_c2q(h_pair).permute(0, 1, 4, 3, 2)
        logits_c2q = torch.matmul(cq, ck.transpose(-2, -1)) * self.scale + b_c2q
        qm = q_mask[:, None, None, None, :]
        logits_c2q = logits_c2q.masked_fill(~qm, -1e4)
        attn_c2q = self.drop(F.softmax(logits_c2q, dim=-1))
        ctx_c = torch.matmul(attn_c2q, cv).transpose(2, 3).contiguous().view(B, K, M, self.d_g)
        g_c = g_c + self.drop(self.out_c(ctx_c))
        g_c = g_c + self.ff_c(g_c)

        return g_q, g_c, attn_q2c.mean(dim=2)


class DualStreamGameEncoder(nn.Module):
    """Encodes fixed-basis [196d gf2 | 196d Stylo Zt | 4d meta] with separate norms & gated fusion."""

    def __init__(self, d_gf2=196, d_zt=196, d_meta=4, d_g=112, dropout=0.20):
        super().__init__()
        self.d_gf2 = d_gf2
        self.d_zt = d_zt
        self.gf2_enc = nn.Sequential(nn.LayerNorm(d_gf2), nn.Linear(d_gf2, d_g), nn.GELU(), nn.Dropout(dropout))
        self.zt_enc = nn.Sequential(nn.LayerNorm(d_zt), nn.Linear(d_zt, d_g), nn.GELU(), nn.Dropout(dropout))
        self.meta_enc = nn.Sequential(nn.Linear(d_meta, d_g), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Linear(d_g * 3, d_g),
            nn.LayerNorm(d_g),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, g_tok):
        x_gf2 = g_tok[..., : self.d_gf2]
        x_zt = g_tok[..., self.d_gf2 : self.d_gf2 + self.d_zt]
        x_meta = g_tok[..., self.d_gf2 + self.d_zt :]
        h1 = self.gf2_enc(x_gf2)
        h2 = self.zt_enc(x_zt)
        h3 = self.meta_enc(x_meta)
        return self.fuse(torch.cat([h1, h2, h3], dim=-1))


class SetToSetEvoformerV2(nn.Module):
    """Full Track G3 Tier-2 Multi-Modal & Hard-Negative Set-to-Set Evoformer Reranker."""

    def __init__(
        self,
        f_cand,
        f_pair=44,
        same_col_ch=33,
        f_c2c=8,
        d_gf2=196,
        d_zt=196,
        d_meta=4,
        d_p=80,
        d_g=112,
        d_model=224,
        n_cross_layers=2,
        n_list_layers=3,
        n_heads=8,
        dropout=0.25,
    ):
        super().__init__()
        self.in_norm = nn.LayerNorm(f_cand)
        self.cand_proj = nn.Sequential(
            nn.Linear(f_cand, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pair_enc = MultiModalPairwiseGridEncoder(
            f_pair=f_pair, same_col_ch=same_col_ch, d_p=d_p, d_out=d_model, dropout=dropout * 0.8
        )
        self.game_enc = DualStreamGameEncoder(d_gf2=d_gf2, d_zt=d_zt, d_meta=d_meta, d_g=d_g, dropout=dropout * 0.8)
        self.cross_layers = nn.ModuleList(
            [PairBiasedCrossAttnLayer(d_g=d_g, d_p=d_p, n_heads=4, dropout=dropout * 0.8) for _ in range(n_cross_layers)]
        )
        self.cross_out = nn.Sequential(
            nn.Linear(8 * d_g, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.list_blocks = nn.ModuleList(
            [PairBiasedCrossCandidateBlock(d_model=d_model, n_heads=n_heads, f_c2c=f_c2c, ff_mult=2, dropout=dropout) for _ in range(n_list_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.res_alpha = nn.Parameter(torch.tensor(0.8))

    def forward(self, x_cand, p_pair, g_q, g_c, q_mask, c2c_sim=None, s_base=None):
        B, K = x_cand.shape[:2]
        h_cand = self.cand_proj(self.in_norm(x_cand))
        h_pair, h_pair_pool = self.pair_enc(p_pair, q_mask)

        eq = self.game_enc(g_q).unsqueeze(1).expand(B, K, -1, -1).contiguous()
        ec = self.game_enc(g_c)
        attn_last = None
        for clayer in self.cross_layers:
            eq, ec, attn_last = clayer(eq, ec, h_pair, q_mask)

        ec_match = torch.matmul(attn_last, ec)
        comp = torch.cat([eq, ec_match, torch.abs(eq - ec_match), eq * ec_match], dim=-1)
        qm = q_mask[:, None, :, None]
        qm_f = qm.to(comp.dtype)
        q_cnt = qm_f.sum(dim=2).clamp(min=1.0)
        comp_mean = (comp * qm_f).sum(dim=2) / q_cnt
        comp_max = torch.where(qm, comp, torch.full_like(comp, -1e4)).max(dim=2).values
        h_cross = self.cross_out(torch.cat([comp_mean, comp_max], dim=-1))

        h = self.fuse(torch.cat([h_cand, h_pair_pool, h_cross], dim=-1))
        for blk in self.list_blocks:
            h = blk(h, c2c_sim=c2c_sim)
        delta = self.head(self.out_norm(h)).squeeze(-1)
        if s_base is not None:
            sb_z = (s_base - s_base.mean(dim=-1, keepdim=True)) / (s_base.std(dim=-1, keepdim=True) + 1e-6)
            return self.res_alpha * sb_z + delta
        return delta


def listwise_hardneg_loss(logits, target, label_smoothing=0.03, pair_weight=0.40):
    """Listwise Cross-Entropy + Hard-Negative-Weighted Pairwise Margin Loss."""
    ce = F.cross_entropy(logits, target, label_smoothing=label_smoothing)
    if pair_weight <= 0.0:
        return ce
    B, K = logits.shape
    pos = logits[torch.arange(B, device=logits.device), target].unsqueeze(1)
    neg_mask = F.one_hot(target, K).bool()
    neg_logits = logits.masked_fill(neg_mask, -1e4)
    w_neg = F.softmax(neg_logits.detach() * 1.5, dim=-1)
    pair_loss = (w_neg * F.softplus(-(pos - logits))).sum(dim=-1).mean()
    return ce + pair_weight * pair_loss
