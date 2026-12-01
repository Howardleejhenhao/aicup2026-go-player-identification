#!/usr/bin/env python3
"""Track SeqNet3: Three Diverse Next-Gen HumanSL Move-Sequence Neural Architectures.

Core upgrades over legacy SeqNet2:
  1. On-the-fly FP32 GPU Derived Feature Builder (100% from existing HumanSL caches, 0 new annotation):
     - Cross-profile structure: log(max) sharpness (10d), profile mean/std/slope/top1/blunder (14d)
     - 1st-order temporal deltas & opponent-response: d_lp (10d), d_lr (10d), d_val (10d),
       opponent mistake (relu(d_val_m)), my blunder (relu(-d_val_m)), punish_resp, tilt_resp, d_lm, d_lr_m (8d)
     - Strictly masked local 5-move rolling mean & std (6d)
     - Spatial board geometry & tenuki/local-fight rhythm from action (10d) + D4-canonical point embedding (56 vocab)
     - Parity-invariant turn index & soft 3-phase indicators (5d)
  2. Strict Padding Mask Invariance (< 1e-6) across all conv, rolling, attention, and BiGRU layers.
  3. Zero-Init Multi-Head Attentive Stats Pooling + 3-Phase Pooling (Opening / Midgame / Endgame).
  4. Three genuinely diverse neural backbones:
     - ecapa_conf   : Multi-Scale Dilated SE-Res2Net ECAPA-TDNN + 2L Pre-Norm Conformer (Full Color-Balanced)
     - colorinv_grl : Color-Blind (no scol/hd, centered val, parity-free turn_idx, prefix crop, GRL adversary)
                      + Multi-Scale Conv1D + 4L Pre-Norm Transformer
     - bigru_attn   : Multi-Scale Conv1D + 2L Packed BiGRU + Attentive Stats & 3-Phase Pooling
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


def grad_reverse(x, lam=0.30):
    return _GradReverse.apply(x, lam)


def _make_d4_lut():
    """Map action 0..362 -> D4-symmetry canonical point 0..54 (55 = pass/pad)."""
    lut = [55] * 363
    for act in range(361):
        r, c = divmod(act, 19)
        a = min(r, 18 - r)
        b = min(c, 18 - c)
        lo, hi = (a, b) if a <= b else (b, a)
        lut[act] = lo * (21 - lo) // 2 + (hi - lo)
    return torch.tensor(lut, dtype=torch.long)


class Seq3FeatureBuilder(nn.Module):
    """On-the-fly pure FP32 enriched feature extractor with exact padding mask invariance."""

    def __init__(self, color_inv=False):
        super().__init__()
        self.color_inv = bool(color_inv)
        self.n_cont = 113 if self.color_inv else 115
        self.register_buffer("d4_lut", _make_d4_lut(), persistent=False)
        self.register_buffer("roll_k", torch.ones(1, 1, 5, dtype=torch.float32), persistent=False)
        self.register_buffer("mu", torch.zeros(self.n_cont, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(self.n_cont, dtype=torch.float32))

    def set_norm(self, mu, sd):
        self.mu.copy_(torch.as_tensor(mu, dtype=torch.float32, device=self.mu.device))
        self.sd.copy_(torch.as_tensor(sd, dtype=torch.float32, device=self.sd.device))

    def _masked_roll5(self, u, m_f):
        """Strictly masked 5-move centered rolling mean & std over [B, L]."""
        u_m = (u * m_f).unsqueeze(1)
        m1 = m_f.unsqueeze(1)
        cnt = F.conv1d(m1, self.roll_k, padding=2).clamp(min=1.0)
        mean = F.conv1d(u_m, self.roll_k, padding=2) / cnt
        sq = F.conv1d(u_m * u_m, self.roll_k, padding=2) / cnt
        std = torch.sqrt((sq - mean * mean).clamp(min=1e-5))
        return (mean.squeeze(1) * m_f), (std.squeeze(1) * m_f)

    def extract_raw(self, x30, act, mn, scol, hd, mask):
        """Compute unnormalized continuous features [B, L, n_cont] + discrete ids, strictly zeroed on ~mask."""
        with torch.amp.autocast("cuda", enabled=False):
            B, L, _ = x30.shape
            dev = x30.device
            m_f = mask.float()
            m_3 = m_f.unsqueeze(-1)

            x = x30.float() * m_3
            act_c = torch.where(mask, act.long().clamp(0, 362), torch.full_like(act, 362, dtype=torch.long))
            mn_c = torch.where(mask, mn.long().clamp(0, 511), torch.zeros_like(mn, dtype=torch.long))

            lp = x[:, :, 0:10]
            lr = x[:, :, 10:20]
            val = x[:, :, 20:30]
            lm = (lp - lr) * m_3

            if self.color_inv:
                cnt_g = m_f.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
                val_mean_g = (val * m_3).sum(dim=1, keepdim=True) / cnt_g
                val_feat = (val - val_mean_g) * m_3
            else:
                val_feat = val

            # Cross-profile summary stats (14d)
            lp_m = lp.mean(-1)
            lp_s = lp.std(-1, unbiased=False)
            lp_sl = lp[:, :, 5:].mean(-1) - lp[:, :, :5].mean(-1)
            lp_hl = lp[:, :, 9] - lp[:, :, 0]

            lr_m = lr.mean(-1)
            lr_s = lr.std(-1, unbiased=False)
            lr_sl = lr[:, :, 5:].mean(-1) - lr[:, :, :5].mean(-1)

            lm_m = lm.mean(-1)
            lm_s = lm.std(-1, unbiased=False)
            lm_sl = lm[:, :, 5:].mean(-1) - lm[:, :, :5].mean(-1)

            val_s = val.std(-1, unbiased=False)
            val_sl = val[:, :, 5:].mean(-1) - val[:, :, :5].mean(-1)

            top1_f = (lr > -0.05).float().mean(-1)
            blun_f = (lr < -3.0).float().mean(-1)

            # 1st-order temporal deltas (strictly valid only when both t and t-1 are valid)
            prev_mask = torch.zeros_like(mask)
            prev_mask[:, 1:] = mask[:, :-1]
            has_prev = (mask & prev_mask).float()
            hp3 = has_prev.unsqueeze(-1)

            dlp = torch.zeros_like(lp)
            dlp[:, 1:] = lp[:, 1:] - lp[:, :-1]
            dlp = dlp * hp3

            dlr = torch.zeros_like(lr)
            dlr[:, 1:] = lr[:, 1:] - lr[:, :-1]
            dlr = dlr * hp3

            dval = torch.zeros_like(val)
            dval[:, 1:] = val[:, 1:] - val[:, :-1]
            dval = dval * hp3

            dval_m = dval.mean(-1)
            abs_dval_m = dval_m.abs()
            opp_mistake = F.relu(dval_m)
            my_blunder = F.relu(-dval_m)
            punish_resp = opp_mistake * lr_m
            prev_blunder = torch.zeros_like(my_blunder)
            prev_blunder[:, 1:] = my_blunder[:, :-1]
            tilt_resp = prev_blunder * lr_m * has_prev

            dlm_m = torch.zeros_like(lm_m)
            dlm_m[:, 1:] = (lm_m[:, 1:] - lm_m[:, :-1]) * has_prev[:, 1:]
            dlr_m = torch.zeros_like(lr_m)
            dlr_m[:, 1:] = (lr_m[:, 1:] - lr_m[:, :-1]) * has_prev[:, 1:]

            # Local 5-move masked rolling mean & std (6d)
            r_lr_m, r_lr_s = self._masked_roll5(lr_m, m_f)
            r_dv_m, r_dv_s = self._masked_roll5(dval_m, m_f)
            r_lm_m, r_lm_s = self._masked_roll5(lm_m, m_f)

            # Spatial geometry & tenuki rhythm (10d)
            is_board = mask & (act_c < 361)
            ib_f = is_board.float()
            act_safe = act_c.clamp(0, 360)
            r = (act_safe // 19).float()
            c = (act_safe % 19).float()
            de = torch.minimum(torch.minimum(r, 18.0 - r), torch.minimum(c, 18.0 - c)) / 9.0 * ib_f
            dc_cor = (torch.minimum(r, 18.0 - r) + torch.minimum(c, 18.0 - c)) / 18.0 * ib_f
            is_pass = (mask & (act_c == 361)).float()

            prev_board = torch.zeros_like(is_board)
            prev_board[:, 1:] = is_board[:, :-1]
            both_b = (is_board & prev_board).float()
            dr_abs = torch.zeros_like(r)
            dc_abs = torch.zeros_like(c)
            dr_abs[:, 1:] = (r[:, 1:] - r[:, :-1]).abs() * both_b[:, 1:]
            dc_abs[:, 1:] = (c[:, 1:] - c[:, :-1]).abs() * both_b[:, 1:]
            dr_n = dr_abs / 18.0
            dc_n = dc_abs / 18.0
            l1_j = 0.5 * (dr_n + dc_n)
            l2_j = torch.sqrt(dr_n * dr_n + dc_n * dc_n + 1e-6) * both_b
            is_local = ((dr_abs <= 3.0) & (dc_abs <= 3.0)).float() * both_b
            is_tenuki = (torch.maximum(dr_abs, dc_abs) >= 6.0).float() * both_b

            mn_gap = torch.zeros_like(m_f)
            mn_gap[:, 1:] = ((mn_c[:, 1:] - mn_c[:, :-1] - 2).float().clamp(-4.0, 10.0) / 10.0) * has_prev[:, 1:]

            # Parity-invariant turn index & game phase (5d)
            turn_idx = ((mn_c - 1).clamp(min=0) // 2)
            turn_norm = (turn_idx.float() / 160.0) * m_f
            ar = torch.arange(L, device=dev, dtype=torch.float32).unsqueeze(0)
            vlen_f = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            rel_pos = (ar / vlen_f).clamp(0.0, 1.0) * m_f
            is_open = (turn_idx < 25).float() * m_f
            is_mid = ((turn_idx >= 25) & (turn_idx < 85)).float() * m_f
            is_end = (turn_idx >= 85).float() * m_f

            scalars = torch.stack([
                lp_m, lp_s, lp_sl, lp_hl,
                lr_m, lr_s, lr_sl,
                lm_m, lm_s, lm_sl,
                val_s, val_sl, top1_f, blun_f,
                dval_m, abs_dval_m, opp_mistake, my_blunder,
                punish_resp, tilt_resp, dlm_m, dlr_m,
                r_lr_m, r_lr_s, r_dv_m, r_dv_s, r_lm_m, r_lm_s,
                de, dc_cor, is_pass, dr_n, dc_n, l1_j, l2_j, is_local, is_tenuki, mn_gap,
                turn_norm, rel_pos, is_open, is_mid, is_end,
            ], dim=-1)  # 43d

            parts = [lp, lr, val_feat, lm, dlp, dlr, dval, scalars]  # 70 + 43 = 113d
            if not self.color_inv:
                sc_f = scol.float().view(B, 1, 1).expand(B, L, 1) * m_3
                hd_f = hd.float().view(B, 1, 1).expand(B, L, 1) * m_3
                parts.extend([sc_f, hd_f])

            cont = torch.cat(parts, dim=-1) * m_3
            d4_id = self.d4_lut[act_c]
            turn_id = torch.where(mask, turn_idx.clamp(0, 254), torch.full_like(turn_idx, 255))
            return cont, act_c, d4_id, turn_id, turn_idx

    def forward(self, x30, act, mn, scol, hd, mask):
        with torch.amp.autocast("cuda", enabled=False):
            cont, act_c, d4_id, turn_id, turn_idx = self.extract_raw(x30, act, mn, scol, hd, mask)
            m_3 = mask.float().unsqueeze(-1)
            cont_n = ((cont - self.mu) / self.sd).clamp(-10.0, 10.0) * m_3
            return cont_n, act_c, d4_id, turn_id, turn_idx


class ZeroInitAttStatsPool(nn.Module):
    """Multi-head attentive weighted mean+std pooling with zero-initialized attention logits."""

    def __init__(self, d, heads=8):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.lin = nn.Linear(d, heads)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x, mask):
        with torch.amp.autocast("cuda", enabled=False):
            B, L, D = x.shape
            xf = x.float()
            logits = self.lin(xf).masked_fill(~mask.unsqueeze(-1), -1e9)
            w = F.softmax(logits, dim=1)
            xh = xf.view(B, L, self.heads, self.hd)
            mu = (xh * w.unsqueeze(-1)).sum(dim=1)
            sd = torch.sqrt(((xh - mu.unsqueeze(1)).pow(2) * w.unsqueeze(-1)).sum(dim=1).clamp(min=1e-5))
            return torch.cat([mu.reshape(B, D), sd.reshape(B, D)], dim=-1)


class PhasePool3(nn.Module):
    """Opening / Midgame / Endgame masked mean pooling with smooth fallback to full-game mean."""

    def forward(self, x, mask, turn_idx):
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            m_f = mask.float().unsqueeze(-1)
            full_mean = (xf * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
            outs = []
            for pm in (
                mask & (turn_idx < 25),
                mask & (turn_idx >= 25) & (turn_idx < 85),
                mask & (turn_idx >= 85),
            ):
                pm_f = pm.float().unsqueeze(-1)
                cnt = pm_f.sum(dim=1)
                p_mean = (xf * pm_f).sum(dim=1) / cnt.clamp(min=1.0)
                outs.append(torch.where(cnt > 0.5, p_mean, full_mean))
            return torch.cat(outs, dim=-1)


class MaskedSEBlock(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc1 = nn.Linear(c, max(16, c // r))
        self.fc2 = nn.Linear(max(16, c // r), c)

    def forward(self, x, m_3):
        g = (x * m_3).sum(dim=1) / m_3.sum(dim=1).clamp(min=1.0)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(g)))).unsqueeze(1)
        return x * w * m_3


class SERes2NetBlock(nn.Module):
    """ECAPA-TDNN style Dilated SE-Res2Net block with strict temporal padding masking."""

    def __init__(self, d, dilation=1, scale=4, drop=0.10):
        super().__init__()
        assert d % scale == 0
        self.scale = scale
        self.w = d // scale
        self.n1 = nn.LayerNorm(d)
        self.p1 = nn.Linear(d, d)
        self.convs = nn.ModuleList([
            nn.Conv1d(self.w, self.w, kernel_size=3, padding=dilation, dilation=dilation)
            for _ in range(scale - 1)
        ])
        self.n2 = nn.LayerNorm(d)
        self.p2 = nn.Linear(d, d)
        self.se = MaskedSEBlock(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, m_3):
        h = F.gelu(self.p1(self.n1(x))) * m_3
        chunks = torch.split(h, self.w, dim=-1)
        m_1d = m_3.transpose(1, 2)
        ys = [chunks[0]]
        for i in range(1, self.scale):
            inp = chunks[i] if i == 1 else (chunks[i] + ys[-1])
            c_in = (inp * m_3).transpose(1, 2)
            y = F.gelu(self.convs[i - 1](c_in) * m_1d).transpose(1, 2)
            ys.append(y)
        h = torch.cat(ys, dim=-1)
        h = self.drop(self.p2(self.n2(h))) * m_3
        h = self.se(h, m_3)
        return (x + h) * m_3


class MaskedConformerBlock(nn.Module):
    """Pre-Norm Conformer block (Macaron FFN + MHSA + Masked Depthwise Conv + Macaron FFN)."""

    def __init__(self, d, heads=8, ff_mult=2.0, conv_k=7, drop=0.10):
        super().__init__()
        h = int(d * ff_mult)
        self.ff1_n = nn.LayerNorm(d)
        self.ff1 = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, d), nn.Dropout(drop))

        self.attn_n = nn.LayerNorm(d)
        self.heads = heads
        self.hd = d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d)
        self.attn_drop = nn.Dropout(drop)

        self.conv_n = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, kernel_size=conv_k, padding=conv_k // 2, groups=d)
        self.conv_ln = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.conv_drop = nn.Dropout(drop)

        self.ff2_n = nn.LayerNorm(d)
        self.ff2 = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, d), nn.Dropout(drop))
        self.out_n = nn.LayerNorm(d)

    def forward(self, x, mask, m_3, attn_mask):
        B, L, D = x.shape
        x = (x + 0.5 * self.ff1(self.ff1_n(x))) * m_3

        qkv = self.qkv(self.attn_n(x)).view(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=0.0)
        a = a.transpose(1, 2).reshape(B, L, D)
        x = (x + self.attn_drop(self.o(a))) * m_3

        c = F.glu(self.pw1(self.conv_n(x)), dim=-1) * m_3
        c = self.dw(c.transpose(1, 2)).transpose(1, 2) * m_3
        c = self.conv_drop(self.pw2(F.silu(self.conv_ln(c)))) * m_3
        x = (x + c) * m_3

        x = (x + 0.5 * self.ff2(self.ff2_n(x))) * m_3
        return self.out_n(x) * m_3


class MaskedTransformerBlock(nn.Module):
    def __init__(self, d, heads=8, ff_mult=2.5, drop=0.10):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.n2 = nn.LayerNorm(d)
        h = int(d * ff_mult)
        self.ff = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, d), nn.Dropout(drop))

    def forward(self, x, m_3, attn_mask):
        B, L, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=0.0)
        a = a.transpose(1, 2).reshape(B, L, D)
        x = (x + self.drop(self.o(a))) * m_3
        x = (x + self.ff(self.n2(x))) * m_3
        return x


class Seq3InputStem(nn.Module):
    """Shared input stem with training-time augmentations (moves_drop, prefix_crop, SpecAugment, act_drop, noise)."""

    def __init__(
        self, d_model, color_inv=False,
        drop_act_p=0.05, moves_drop=0.08, prefix_crop_p=0.0, span_drop_p=0.50, noise_std=0.03,
    ):
        super().__init__()
        self.fb = Seq3FeatureBuilder(color_inv=color_inv)
        self.color_inv = bool(color_inv)
        self.drop_act_p = float(drop_act_p)
        self.moves_drop = float(moves_drop)
        self.prefix_crop_p = float(prefix_crop_p)
        self.span_drop_p = float(span_drop_p)
        self.noise_std = float(noise_std)

        self.act_emb = nn.Embedding(363, 32, padding_idx=362)
        self.d4_emb = nn.Embedding(56, 20, padding_idx=55)
        self.turn_emb = nn.Embedding(256, 24, padding_idx=255)
        self.proj = nn.Linear(self.fb.n_cont + 32 + 20 + 24, d_model)
        self.norm = nn.LayerNorm(d_model)

    def make_mask(self, L, vlen, training):
        B = vlen.shape[0]
        dev = vlen.device
        pos = torch.arange(L, device=dev).unsqueeze(0)
        base_mask = pos < vlen.unsqueeze(1).clamp(min=1)
        if not training:
            return base_mask
        mask = base_mask
        if self.prefix_crop_p > 0.0:
            crop_flag = torch.rand(B, device=dev) < self.prefix_crop_p
            crop_k = torch.randint(8, 26, (B,), device=dev)
            crop_k = torch.where(crop_flag & (vlen > 45), crop_k, torch.zeros_like(crop_k))
            mask = mask & (pos >= crop_k.unsqueeze(1))
        if self.span_drop_p > 0.0:
            sp_flag = torch.rand(B, device=dev) < self.span_drop_p
            sp_len = torch.randint(4, 14, (B, 1), device=dev)
            sp_st = torch.randint(0, max(1, L - 16), (B, 1), device=dev)
            in_sp = sp_flag.unsqueeze(1) & (pos >= sp_st) & (pos < sp_st + sp_len)
            cand = mask & (~in_sp)
            mask = torch.where(cand.any(dim=1, keepdim=True), cand, mask)
        if self.moves_drop > 0.0:
            keep_m = torch.rand(B, L, device=dev) > self.moves_drop
            cand = mask & keep_m
            mask = torch.where(cand.any(dim=1, keepdim=True), cand, mask)
        return mask

    def forward(self, x30, act, mn, vlen, scol, hd):
        B, L, _ = x30.shape
        mask = self.make_mask(L, vlen, self.training)
        cont, act_c, d4_id, turn_id, turn_idx = self.fb(x30, act, mn, scol, hd, mask)
        m_3 = mask.float().unsqueeze(-1)
        if self.training and self.noise_std > 0.0:
            cont = (cont + self.noise_std * torch.randn_like(cont)) * m_3

        ea = self.act_emb(act_c)
        ed4 = self.d4_emb(d4_id)
        et = self.turn_emb(turn_id)
        if self.training and self.drop_act_p > 0.0:
            keep_a = (torch.rand(B, L, 1, device=x30.device) > self.drop_act_p).float()
            ea = ea * keep_a
            ed4 = ed4 * keep_a

        h = torch.cat([cont, ea, ed4, et], dim=-1)
        h = F.gelu(self.norm(self.proj(h))) * m_3
        return h, mask, m_3, turn_idx


class SeqNet3ECAPAConformer(nn.Module):
    """Model 1: Multi-Scale Dilated SE-Res2Net ECAPA-TDNN + 2L Pre-Norm Conformer (Full Color-Balanced)."""

    def __init__(self, d_model=256, emb_dim=256, drop=0.10):
        super().__init__()
        self.stem = Seq3InputStem(
            d_model=d_model, color_inv=False,
            drop_act_p=0.05, moves_drop=0.08, prefix_crop_p=0.08, span_drop_p=0.50, noise_std=0.03,
        )
        self.ecapa1 = SERes2NetBlock(d_model, dilation=1, scale=4, drop=drop)
        self.ecapa2 = SERes2NetBlock(d_model, dilation=2, scale=4, drop=drop)
        self.ecapa3 = SERes2NetBlock(d_model, dilation=4, scale=4, drop=drop)
        self.mfa_proj = nn.Linear(3 * d_model, d_model)
        self.mfa_norm = nn.LayerNorm(d_model)

        self.conf_blocks = nn.ModuleList([
            MaskedConformerBlock(d_model, heads=8, ff_mult=2.0, conv_k=7, drop=drop)
            for _ in range(2)
        ])
        self.conf_gate = nn.Parameter(torch.tensor(0.25))

        self.att_pool = ZeroInitAttStatsPool(d_model, heads=8)
        self.phase_pool = PhasePool3()
        in_head = 2 * d_model + 3 * d_model + d_model
        self.head_norm = nn.LayerNorm(in_head)
        self.head = nn.Sequential(
            nn.Linear(in_head, 512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, emb_dim),
        )
        self.rank_head = nn.Linear(emb_dim, 10)
        self.grl_lam = 0.0

    def forward(self, x30, act, mn, vlen, scol, hd, return_aux=False):
        h0, mask, m_3, turn_idx = self.stem(x30, act, mn, vlen, scol, hd)
        m_3c = m_3.to(h0.dtype)
        e1 = self.ecapa1(h0, m_3c)
        e2 = self.ecapa2(e1, m_3c)
        e3 = self.ecapa3(e2, m_3c)
        mfa = F.gelu(self.mfa_norm(self.mfa_proj(torch.cat([e1, e2, e3], dim=-1)))) * m_3c

        attn_mask = torch.zeros(mask.shape[0], 1, 1, mask.shape[1], device=x30.device, dtype=mfa.dtype)
        attn_mask = attn_mask.masked_fill(~mask[:, None, None, :], -1e4)
        hc = mfa
        for blk in self.conf_blocks:
            hc = blk(hc, mask, m_3c, attn_mask)
        h = (mfa + self.conf_gate * hc) * m_3c

        p_att = self.att_pool(h, mask)
        p_ph = self.phase_pool(h, mask, turn_idx)
        p_mfa = (mfa.float() * m_3).sum(dim=1) / m_3.sum(dim=1).clamp(min=1.0)
        with torch.amp.autocast("cuda", enabled=False):
            feat = self.head_norm(torch.cat([p_att, p_ph, p_mfa], dim=-1))
            z = self.head(feat)
            emb = F.normalize(z, dim=-1)
            if not return_aux:
                return emb
            return emb, self.rank_head(z), None


class SeqNet3ColorInvGRL(nn.Module):
    """Model 2: Color-Blind + GRL Color Adversary + Prefix Crop + Multi-Scale Conv + 4L Transformer."""

    def __init__(self, d_model=224, emb_dim=256, drop=0.10, grl_lam=0.35):
        super().__init__()
        self.grl_lam = float(grl_lam)
        self.stem = Seq3InputStem(
            d_model=d_model, color_inv=True,
            drop_act_p=0.25, moves_drop=0.10, prefix_crop_p=0.30, span_drop_p=0.50, noise_std=0.04,
        )
        c_branch = d_model // 4
        self.c3 = nn.Conv1d(d_model, c_branch, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(d_model, c_branch, kernel_size=5, padding=2)
        self.c7 = nn.Conv1d(d_model, c_branch, kernel_size=7, padding=3)
        self.cd = nn.Conv1d(d_model, c_branch, kernel_size=3, padding=2, dilation=2)
        self.c_norm = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList([
            MaskedTransformerBlock(d_model, heads=8, ff_mult=2.5, drop=drop)
            for _ in range(4)
        ])
        self.tf_gate = nn.Parameter(torch.tensor(0.25))
        self.out_norm = nn.LayerNorm(d_model)

        self.att_pool = ZeroInitAttStatsPool(d_model, heads=8)
        self.phase_pool = PhasePool3()
        in_head = 2 * d_model + 3 * d_model + d_model
        self.head_norm = nn.LayerNorm(in_head)
        self.head = nn.Sequential(
            nn.Linear(in_head, 512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, emb_dim),
        )
        self.rank_head = nn.Linear(emb_dim, 10)
        self.col_adv = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

    def forward(self, x30, act, mn, vlen, scol, hd, return_aux=False):
        h0, mask, m_3, turn_idx = self.stem(x30, act, mn, vlen, scol, hd)
        m_3c = m_3.to(h0.dtype)
        m_1d = m_3c.transpose(1, 2)
        ht = h0.transpose(1, 2)
        hc = torch.cat([
            F.gelu(self.c3(ht)),
            F.gelu(self.c5(ht)),
            F.gelu(self.c7(ht)),
            F.gelu(self.cd(ht)),
        ], dim=1) * m_1d
        hm = (h0 + self.c_norm(hc.transpose(1, 2))) * m_3c

        attn_mask = torch.zeros(mask.shape[0], 1, 1, mask.shape[1], device=x30.device, dtype=hm.dtype)
        attn_mask = attn_mask.masked_fill(~mask[:, None, None, :], -1e4)
        htf = hm
        for blk in self.blocks:
            htf = blk(htf, m_3c, attn_mask)
        h = self.out_norm(hm + self.tf_gate * htf) * m_3c

        p_att = self.att_pool(h, mask)
        p_ph = self.phase_pool(h, mask, turn_idx)
        p_c = (hm.float() * m_3).sum(dim=1) / m_3.sum(dim=1).clamp(min=1.0)
        with torch.amp.autocast("cuda", enabled=False):
            feat = self.head_norm(torch.cat([p_att, p_ph, p_c], dim=-1))
            z = self.head(feat)
            emb = F.normalize(z, dim=-1)
            if not return_aux:
                return emb
            col_lg = self.col_adv(grad_reverse(z, self.grl_lam))
            return emb, self.rank_head(z), col_lg


class SeqNet3BiGRUAttn(nn.Module):
    """Model 3: Multi-Scale Conv1D Frontend + 2L Packed BiGRU + Attentive Stats & 3-Phase Pooling."""

    def __init__(self, d_model=256, emb_dim=256, drop=0.10, grl_lam=0.12):
        super().__init__()
        self.grl_lam = float(grl_lam)
        self.stem = Seq3InputStem(
            d_model=d_model, color_inv=False,
            drop_act_p=0.10, moves_drop=0.08, prefix_crop_p=0.12, span_drop_p=0.45, noise_std=0.03,
        )
        half = d_model // 2
        self.c3 = nn.Conv1d(d_model, half, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(d_model, half, kernel_size=5, padding=2)
        self.c_norm = nn.LayerNorm(d_model)

        self.gru = nn.GRU(
            input_size=d_model, hidden_size=d_model, num_layers=2,
            batch_first=True, bidirectional=True, dropout=drop,
        )
        self.gru_proj = nn.Linear(2 * d_model, d_model)
        self.gru_norm = nn.LayerNorm(d_model)

        self.att_pool = ZeroInitAttStatsPool(d_model, heads=8)
        self.phase_pool = PhasePool3()
        in_head = 2 * d_model + 3 * d_model + d_model
        self.head_norm = nn.LayerNorm(in_head)
        self.head = nn.Sequential(
            nn.Linear(in_head, 512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, emb_dim),
        )
        self.rank_head = nn.Linear(emb_dim, 10)
        self.col_adv = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

    def forward(self, x30, act, mn, vlen, scol, hd, return_aux=False):
        B, L, _ = x30.shape
        h0, mask, m_3, turn_idx = self.stem(x30, act, mn, vlen, scol, hd)
        m_3c = m_3.to(h0.dtype)
        m_1d = m_3c.transpose(1, 2)
        ht = h0.transpose(1, 2)
        hc = torch.cat([F.gelu(self.c3(ht)), F.gelu(self.c5(ht))], dim=1) * m_1d
        hm = (h0 + self.c_norm(hc.transpose(1, 2))) * m_3c

        lengths = vlen.clamp(min=1, max=L).detach().cpu()
        packed = nn.utils.rnn.pack_padded_sequence(hm, lengths, batch_first=True, enforce_sorted=False)
        out_p, _ = self.gru(packed)
        out_g, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=L)
        hg = self.gru_norm(self.gru_proj(out_g)) * m_3c
        h = (hm + hg) * m_3c

        p_att = self.att_pool(h, mask)
        p_ph = self.phase_pool(h, mask, turn_idx)
        p_c = (hm.float() * m_3).sum(dim=1) / m_3.sum(dim=1).clamp(min=1.0)
        with torch.amp.autocast("cuda", enabled=False):
            feat = self.head_norm(torch.cat([p_att, p_ph, p_c], dim=-1))
            z = self.head(feat)
            emb = F.normalize(z, dim=-1)
            if not return_aux:
                return emb
            col_lg = self.col_adv(grad_reverse(z, self.grl_lam))
            return emb, self.rank_head(z), col_lg


def build_model(arch, d_model=None, emb_dim=256, drop=0.10):
    if arch == "ecapa_conf":
        return SeqNet3ECAPAConformer(d_model=d_model or 256, emb_dim=emb_dim, drop=drop)
    if arch == "colorinv_grl":
        return SeqNet3ColorInvGRL(d_model=d_model or 224, emb_dim=emb_dim, drop=drop)
    if arch == "bigru_attn":
        return SeqNet3BiGRUAttn(d_model=d_model or 256, emb_dim=emb_dim, drop=drop)
    raise ValueError(f"Unknown arch: {arch}")
