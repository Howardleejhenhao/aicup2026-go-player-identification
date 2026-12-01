#!/usr/bin/env python3
"""Board-State-Enriched Move-Sequence Neural Architectures (TacticalSeqNet) for Apple M4 MPS.

Key architectural breakthroughs discovered via controlled A/B probes on Apple M4 MPS:
  - Pure FP32 (avoids MPS fp16 underflow in sparse 30k shape-token embedding tables!)
  - Zero-Init Multi-Head Attentive Stats Pooling (starts as exact masked mean+std at step 0, smoothly sharpens!)
  - Per-Branch LayerNorm + Learnable Gate on deep Transformer branch (prevents early random-layer drowning!)
  - Two genuinely diverse neural backbones:
      1. TacticalConvTransformer ('conv_tf' & 'conv_tf_inv'):
         Direct Token Skip + Multi-Scale 1D Conv (k=3,5,7 + dilated k=3 d=2) at full L=144
         + Stride-4 2-Layer Pre-Norm SDPA Transformer (L=36) + 3-Phase Means + Aux 10-Class Rank Head.
      2. TacticalECAPAConformer ('ecapa_tf', Color-Invariant):
         No scol input, coord dropout=0.40, random opening prefix crop=0.25, GRL color adversary
         + 3-Layer Dilated SE-ECAPA-TDNN (dil=1,2,4 at L=144) with MFA + 2L SDPA Transformer (L=36).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import extract_seq as ES


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


def grad_reverse(x, lam=0.20):
    return _GradReverse.apply(x, lam)


class ZeroInitAttStatsPool(nn.Module):
    """Multi-head attentive weighted mean+std pooling with zero-initialized attention logits.
    Starts as exact uniform masked mean+std at step 0 (zero noise!), then learns to focus on key tactical moves.
    """
    def __init__(self, d, heads=4):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.lin = nn.Linear(d, heads)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x, mask):
        B, L, D = x.shape
        logits = self.lin(x).masked_fill(~mask.unsqueeze(-1), -1e9)
        w = F.softmax(logits, dim=1)
        xh = x.view(B, L, self.heads, self.hd)
        mu = (xh * w.unsqueeze(-1)).sum(dim=1)
        sd = torch.sqrt(((xh - mu.unsqueeze(1)).pow(2) * w.unsqueeze(-1)).sum(dim=1).clamp(min=1e-5))
        return torch.cat([mu.reshape(B, D), sd.reshape(B, D)], dim=-1)


class SDPABlock(nn.Module):
    def __init__(self, d, heads=6, mlp_ratio=2.0, drop=0.10):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.n2 = nn.LayerNorm(d)
        h = int(d * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(d, h),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h, d),
            nn.Dropout(drop),
        )

    def forward(self, x, attn_mask=None):
        B, L, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=0.0)
        a = a.transpose(1, 2).reshape(B, L, D)
        x = x + self.drop(self.o(a))
        x = x + self.ff(self.n2(x))
        return x


class TacticalInputEncoder(nn.Module):
    """Unpacks compact uint16/uint8 sequence tensors into crisp per-move representations."""
    def __init__(self, d_model=192, use_scol=True, drop_coord_p=0.15, prefix_crop_p=0.0):
        super().__init__()
        self.use_scol = use_scol
        self.drop_coord_p = drop_coord_p
        self.prefix_crop_p = prefix_crop_p

        self.e0 = nn.Embedding(ES.VOC_P3_EXACT, 40, padding_idx=0)
        self.e1 = nn.Embedding(ES.VOC_P3_LIB, 40, padding_idx=0)
        self.e2 = nn.Embedding(ES.VOC_P3_LAST, 32, padding_idx=0)
        self.e3 = nn.Embedding(ES.VOC_P5, 40, padding_idx=0)
        self.e4 = nn.Embedding(ES.VOC_COORD, 24, padding_idx=0)
        self.e5 = nn.Embedding(ES.VOC_DELTA, 24, padding_idx=0)
        self.e6 = nn.Embedding(ES.VOC_DELTA, 20, padding_idx=0)

        n_cont = 14 + 16 + 1 + (1 if use_scol else 0)
        self.in_proj = nn.Linear(220 + n_cont, d_model)
        self.register_buffer("bits", torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8), persistent=False)

    def _unpack_cont(self, u8, scol, hd_flag):
        B, L, _ = u8.shape
        ca, ag, l3 = u8[:, :, 8], u8[:, :, 9], u8[:, :, 10]
        parts = [
            torch.stack([
                u8[:, :, 2].float() / 255.0,
                u8[:, :, 3].float() / 10.0,
                u8[:, :, 4].float() / 19.0,
                u8[:, :, 5].float() / 19.0,
                u8[:, :, 6].float() / 16.0,
                u8[:, :, 7].float() / 32.0,
                (ca >> 4).float() / 15.0,
                (ca & 15).float() / 4.0,
                (ag >> 4).float() / 4.0,
                (ag & 15).float() / 4.0,
                (l3 >> 4).float() / 8.0,
                (l3 & 15).float() / 8.0,
                u8[:, :, 11].float() / 24.0,
                u8[:, :, 12].float() / 24.0,
            ], dim=-1),
            ((u8[:, :, 13:14] & self.bits) > 0).float(),
            ((u8[:, :, 14:15] & self.bits) > 0).float(),
            hd_flag.view(B, 1, 1).expand(B, L, 1),
        ]
        if self.use_scol:
            parts.append(scol.float().view(B, 1, 1).expand(B, L, 1))
        return torch.cat(parts, dim=-1)

    def forward(self, u16, u8, vlen, scol, hd_flag):
        B, L, _ = u16.shape
        dev = u16.device
        pos = torch.arange(L, device=dev).unsqueeze(0)
        mask = pos < vlen.unsqueeze(1).clamp(min=1)

        if self.training:
            if self.prefix_crop_p > 0.0:
                crop_flag = torch.rand(B, device=dev) < self.prefix_crop_p
                crop_k = torch.randint(8, 22, (B,), device=dev)
                crop_k = torch.where(crop_flag & (vlen > 45), crop_k, torch.zeros_like(crop_k))
                mask = mask & (pos >= crop_k.unsqueeze(1))
            # Mild 1-span SpecAugment time masking (len 4..10)
            span_len = torch.randint(4, 11, (B, 1), device=dev)
            span_st = torch.randint(0, max(1, L - 12), (B, 1), device=dev)
            in_span = (pos >= span_st) & (pos < span_st + span_len)
            cand = mask & (~in_span)
            mask = torch.where(cand.any(dim=1, keepdim=True), cand, mask)

        coord_ids = u16[:, :, 4]
        if self.training and self.drop_coord_p > 0.0:
            drop_m = torch.rand(B, 1, device=dev) < self.drop_coord_p
            coord_ids = torch.where(drop_m, torch.zeros_like(coord_ids), coord_ids)

        ed = torch.cat([
            self.e0(u16[:, :, 0]),
            self.e1(u16[:, :, 1]),
            self.e2(u16[:, :, 2]),
            self.e3(u16[:, :, 3]),
            self.e4(coord_ids),
            self.e5(u8[:, :, 0].long()),
            self.e6(u8[:, :, 1].long()),
        ], dim=-1)
        cont = self._unpack_cont(u8, scol, hd_flag)
        x = self.in_proj(torch.cat([ed, cont], dim=-1))
        return x, mask


class TacticalConvTransformer(nn.Module):
    """Direct Token Skip + Multi-Scale Dilated 1D-Conv Stem (L=144) + 2L SDPA Transformer (L=36) + Phase Means."""
    def __init__(self, d_model=192, emb_dim=256, n_tf=2, use_scol=True, drop_coord_p=0.15, prefix_crop_p=0.0):
        super().__init__()
        self.inp = TacticalInputEncoder(d_model=d_model, use_scol=use_scol, drop_coord_p=drop_coord_p, prefix_crop_p=prefix_crop_p)

        # Multi-Scale 1D Conv Stem (captures 3-7 move tactical motifs & joseki rhythms)
        self.c3 = nn.Conv1d(d_model, d_model, 3, padding=1, groups=8)
        self.c5 = nn.Conv1d(d_model, d_model, 5, padding=2, groups=8)
        self.c7 = nn.Conv1d(d_model, d_model, 7, padding=3, groups=d_model)
        self.cd2 = nn.Conv1d(d_model, d_model, 3, padding=2, dilation=2, groups=8)
        self.pool_loc = ZeroInitAttStatsPool(d_model, heads=4)

        # Stride-4 Downsample (144 -> 36) + Pre-Norm SDPA Transformer
        self.down4 = nn.Conv1d(d_model, d_model, 5, stride=4, padding=2)
        self.pos36 = nn.Parameter(torch.randn(1, ES.SEQ_LEN // 4, d_model) * 0.02)
        heads = 6 if d_model % 6 == 0 else 8
        self.tf_blocks = nn.ModuleList([SDPABlock(d_model, heads=heads, mlp_ratio=2.0, drop=0.10) for _ in range(n_tf)])
        self.tf_norm = nn.LayerNorm(d_model)
        self.pool_glob = ZeroInitAttStatsPool(d_model, heads=4)

        # Per-branch LayerNorm + learnable scale on deep TF+Phase branch
        self.ln_skip = nn.LayerNorm(2 * d_model)
        self.ln_loc = nn.LayerNorm(2 * d_model)
        self.ln_glob = nn.LayerNorm(5 * d_model)
        self.glob_scale = nn.Parameter(torch.tensor(0.35))

        self.pre_head = nn.Sequential(
            nn.Linear(9 * d_model, 512),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.emb_head = nn.Linear(512, emb_dim)
        self.rank_head = nn.Linear(512, 10)

    def forward(self, u16, u8, vlen, scol, hd_flag, return_aux=False):
        x, mask = self.inp(u16, u8, vlen, scol, hd_flag)
        m = mask.float()
        den = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu0 = (x * m.unsqueeze(-1)).sum(dim=1) / den
        sd0 = torch.sqrt(((x - mu0.unsqueeze(1)).pow(2) * m.unsqueeze(-1)).sum(dim=1) / den + 1e-5)
        p_skip = self.ln_skip(torch.cat([mu0, sd0], dim=-1))

        h = x.transpose(1, 2) * m.unsqueeze(1)
        h = F.gelu(self.c3(h) + self.c5(h) + self.c7(h)) * m.unsqueeze(1)
        h = (h + F.gelu(self.cd2(h))) * m.unsqueeze(1)
        p_loc = self.ln_loc(self.pool_loc(h.transpose(1, 2), mask))

        z = F.gelu(self.down4(h)).transpose(1, 2) + self.pos36[:, :ES.SEQ_LEN // 4, :]
        m4 = mask.view(mask.shape[0], -1, 4).any(dim=-1)
        attn_mask = torch.zeros((z.shape[0], 1, 1, z.shape[1]), device=z.device, dtype=z.dtype)
        attn_mask = attn_mask.masked_fill(~m4[:, None, None, :], -1e4)
        for blk in self.tf_blocks:
            z = blk(z, attn_mask=attn_mask)
        z = self.tf_norm(z)
        p_tf = self.pool_glob(z, m4)

        m4f = m4.float().unsqueeze(-1)
        ph_vecs = []
        for s0, s1 in ((0, 7), (7, 22), (22, 36)):
            ms = m4f[:, s0:s1, :]
            ph_vecs.append((z[:, s0:s1, :] * ms).sum(dim=1) / ms.sum(dim=1).clamp(min=1.0))
        p_glob = self.glob_scale * self.ln_glob(torch.cat([p_tf] + ph_vecs, dim=-1))

        feat = self.pre_head(torch.cat([p_skip, p_loc, p_glob], dim=-1))
        emb = F.normalize(self.emb_head(feat), dim=-1)
        if return_aux:
            return emb, self.rank_head(feat), None
        return emb


class TacticalECAPAConformer(nn.Module):
    """Color-Invariant Direct Skip + 3L Multi-Scale Dilated SE-ECAPA-TDNN + 2L SDPA Transformer + GRL Color Adversary."""
    def __init__(self, d_model=192, emb_dim=256, use_scol=False, drop_coord_p=0.40, prefix_crop_p=0.25):
        super().__init__()
        self.inp = TacticalInputEncoder(d_model=d_model, use_scol=use_scol, drop_coord_p=drop_coord_p, prefix_crop_p=prefix_crop_p)

        self.d1 = nn.Conv1d(d_model, d_model, 3, padding=1, dilation=1, groups=8)
        self.d2 = nn.Conv1d(d_model, d_model, 3, padding=2, dilation=2, groups=8)
        self.d4 = nn.Conv1d(d_model, d_model, 3, padding=4, dilation=4, groups=8)
        self.se = nn.Sequential(
            nn.Conv1d(d_model, d_model // 4, 1),
            nn.GELU(),
            nn.Conv1d(d_model // 4, d_model, 1),
            nn.Sigmoid(),
        )
        self.mfa = nn.Conv1d(3 * d_model, d_model, 1)
        self.pool_mfa = ZeroInitAttStatsPool(d_model, heads=4)

        self.down4 = nn.Conv1d(d_model, d_model, 5, stride=4, padding=2)
        self.pos36 = nn.Parameter(torch.randn(1, ES.SEQ_LEN // 4, d_model) * 0.02)
        heads = 6 if d_model % 6 == 0 else 8
        self.tf_blocks = nn.ModuleList([SDPABlock(d_model, heads=heads, mlp_ratio=2.0, drop=0.10) for _ in range(2)])
        self.tf_norm = nn.LayerNorm(d_model)
        self.pool_glob = ZeroInitAttStatsPool(d_model, heads=4)

        self.ln_skip = nn.LayerNorm(2 * d_model)
        self.ln_mfa = nn.LayerNorm(2 * d_model)
        self.ln_glob = nn.LayerNorm(2 * d_model)
        self.glob_scale = nn.Parameter(torch.tensor(0.35))

        self.pre_head = nn.Sequential(
            nn.Linear(6 * d_model, 512),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.emb_head = nn.Linear(512, emb_dim)
        self.rank_head = nn.Linear(512, 10)
        self.color_adv = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, u16, u8, vlen, scol, hd_flag, return_aux=False):
        x, mask = self.inp(u16, u8, vlen, scol, hd_flag)
        m = mask.float()
        den = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu0 = (x * m.unsqueeze(-1)).sum(dim=1) / den
        sd0 = torch.sqrt(((x - mu0.unsqueeze(1)).pow(2) * m.unsqueeze(-1)).sum(dim=1) / den + 1e-5)
        p_skip = self.ln_skip(torch.cat([mu0, sd0], dim=-1))

        mf = m.unsqueeze(1)
        h0 = x.transpose(1, 2) * mf
        h1 = F.gelu(self.d1(h0)) * mf
        h2 = (h1 + F.gelu(self.d2(h1))) * mf
        h3 = (h2 + F.gelu(self.d4(h2))) * mf
        mfa = F.gelu(self.mfa(torch.cat([h1, h2, h3], dim=1))) * mf
        s = mfa.sum(dim=-1, keepdim=True) / mf.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mfa = mfa * self.se(s) * mf
        p_mfa = self.ln_mfa(self.pool_mfa(mfa.transpose(1, 2), mask))

        z = F.gelu(self.down4(mfa)).transpose(1, 2) + self.pos36[:, :ES.SEQ_LEN // 4, :]
        m4 = mask.view(mask.shape[0], -1, 4).any(dim=-1)
        attn_mask = torch.zeros((z.shape[0], 1, 1, z.shape[1]), device=z.device, dtype=z.dtype)
        attn_mask = attn_mask.masked_fill(~m4[:, None, None, :], -1e4)
        for blk in self.tf_blocks:
            z = blk(z, attn_mask=attn_mask)
        z = self.tf_norm(z)
        p_glob = self.glob_scale * self.ln_glob(self.pool_glob(z, m4))

        feat = self.pre_head(torch.cat([p_skip, p_mfa, p_glob], dim=-1))
        emb = F.normalize(self.emb_head(feat), dim=-1)
        if return_aux:
            col_logits = self.color_adv(grad_reverse(emb, 0.20))
            return emb, self.rank_head(feat), col_logits
        return emb


def build_model(arch="conv_tf", d_model=192, emb_dim=256, use_scol=True):
    if arch == "conv_tf":
        return TacticalConvTransformer(d_model=d_model, emb_dim=emb_dim, n_tf=2, use_scol=use_scol, drop_coord_p=0.15, prefix_crop_p=0.0)
    elif arch == "conv_tf_inv":
        return TacticalConvTransformer(d_model=d_model, emb_dim=emb_dim, n_tf=2, use_scol=False, drop_coord_p=0.40, prefix_crop_p=0.25)
    elif arch == "ecapa_tf":
        return TacticalECAPAConformer(d_model=d_model, emb_dim=emb_dim, use_scol=False, drop_coord_p=0.40, prefix_crop_p=0.25)
    else:
        raise ValueError(f"Unknown arch: {arch}")
