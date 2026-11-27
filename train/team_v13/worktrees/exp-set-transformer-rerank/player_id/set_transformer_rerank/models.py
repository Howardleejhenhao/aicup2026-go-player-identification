"""Permutation-equivariant Stage-2 Top-K neural reranker architectures.

All models operate on candidate sets of shape (B, K, F) + base score (B, K),
produce zero-mean residual score adjustments delta in base-score units, and
are strictly permutation-equivariant across the K candidates (no positional encodings).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _PreLNSetAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + FFN block over K candidates (permutation-equivariant)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, ff_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout_p = float(dropout)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.resid_drop1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, K, D = h.shape
        x = self.ln1(h)
        qkv = self.qkv(x).view(B, K, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, K, D)
        h = h + self.resid_drop1(self.proj(out))
        h = h + self.ff(self.ln2(h))
        return h


class SetTransformerReranker(nn.Module):
    """Lightweight permutation-equivariant Top-K Cross-Candidate Set-Transformer."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [_PreLNSetAttentionBlock(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.resid_scale = nn.Parameter(torch.tensor(1.0))
        self.log_tau = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, s_base: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, attn_bias=None)
        delta_raw = self.resid_scale * self.head(self.final_ln(h)).squeeze(-1)
        delta_raw = delta_raw - delta_raw.mean(dim=1, keepdim=True)
        tau = torch.exp(self.log_tau).clamp(0.2, 5.0)
        return tau * s_base + delta_raw, delta_raw / tau


class SetTransformerPairBiasReranker(nn.Module):
    """Permutation-equivariant Top-K Set-Transformer with pairwise score-gap attention bias."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pair_bias_net = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, n_heads),
        )
        nn.init.zeros_(self.pair_bias_net[2].weight)
        nn.init.zeros_(self.pair_bias_net[2].bias)

        self.blocks = nn.ModuleList(
            [_PreLNSetAttentionBlock(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.resid_scale = nn.Parameter(torch.tensor(1.0))
        self.log_tau = nn.Parameter(torch.zeros(1))

    def _compute_pair_bias(self, s_base: torch.Tensor) -> torch.Tensor:
        B, K = s_base.shape
        s_std = s_base.std(dim=1, keepdim=True).clamp_min(1e-4)
        s_norm = (s_base - s_base.mean(dim=1, keepdim=True)) / s_std
        diff = (s_norm.unsqueeze(2) - s_norm.unsqueeze(1)).clamp(-5.0, 5.0)
        adiff = diff.abs()
        eye = torch.eye(K, device=s_base.device, dtype=s_base.dtype).unsqueeze(0).expand(B, K, K)
        edge = torch.stack([diff, adiff, eye], dim=-1)
        bias = self.pair_bias_net(edge).permute(0, 3, 1, 2).contiguous()
        return bias

    def forward(self, x: torch.Tensor, s_base: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_bias = self._compute_pair_bias(s_base)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, attn_bias=attn_bias)
        delta_raw = self.resid_scale * self.head(self.final_ln(h)).squeeze(-1)
        delta_raw = delta_raw - delta_raw.mean(dim=1, keepdim=True)
        tau = torch.exp(self.log_tau).clamp(0.2, 5.0)
        return tau * s_base + delta_raw, delta_raw / tau


class ContextGatedBilinearRanker(nn.Module):
    """Low-rank context-gated bilinear residual listwise ranker (permutation-equivariant)."""

    def __init__(self, sig_dim: int, ctx_dim: int, rank: int = 4, dropout: float = 0.25):
        super().__init__()
        self.w_lin = nn.Parameter(torch.zeros(sig_dim))
        self.U = nn.Linear(ctx_dim, rank, bias=False)
        self.V = nn.Linear(sig_dim, rank, bias=False)
        nn.init.normal_(self.U.weight, std=0.02)
        nn.init.zeros_(self.V.weight)
        self.drop = nn.Dropout(dropout)
        self.log_tau = nn.Parameter(torch.zeros(1))

    def forward(
        self, x_sig: torch.Tensor, x_ctx: torch.Tensor, s_base: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = self.drop(x_sig)
        lin = torch.einsum("bkf,f->bk", xs, self.w_lin)
        bilin = (self.U(x_ctx) * self.V(xs)).sum(dim=-1)
        delta_raw = lin + bilin
        delta_raw = delta_raw - delta_raw.mean(dim=1, keepdim=True)
        tau = torch.exp(self.log_tau).clamp(0.2, 5.0)
        return tau * s_base + delta_raw, delta_raw / tau


class ResidLinearListNet(nn.Module):
    """Strong L2-regularized residual linear ListNet anchor (permutation-equivariant)."""

    def __init__(self, in_dim: int, dropout: float = 0.25):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(in_dim))
        self.drop = nn.Dropout(dropout)
        self.log_tau = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, s_base: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        delta_raw = torch.einsum("bkf,f->bk", self.drop(x), self.w)
        delta_raw = delta_raw - delta_raw.mean(dim=1, keepdim=True)
        tau = torch.exp(self.log_tau).clamp(0.2, 5.0)
        return tau * s_base + delta_raw, delta_raw / tau


class ResidContextMLP(nn.Module):
    """Set-context residual MLP using permutation-invariant mean/max pooling."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.35):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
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

    def forward(self, x: torch.Tensor, s_base: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        hc = torch.cat([h, h - h.mean(dim=1, keepdim=True), h - h.max(dim=1, keepdim=True).values], dim=-1)
        delta_raw = self.out(self.ctx_head(hc)).squeeze(-1)
        delta_raw = delta_raw - delta_raw.mean(dim=1, keepdim=True)
        tau = torch.exp(self.log_tau).clamp(0.2, 5.0)
        return tau * s_base + delta_raw, delta_raw / tau


def build_rerank_model(
    arch: str,
    in_dim: int,
    sig_dim: Optional[int] = None,
    ctx_dim: Optional[int] = None,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    ff_dim: int = 128,
    hidden: int = 32,
    dropout: float = 0.25,
) -> nn.Module:
    if arch == "set_transformer":
        return SetTransformerReranker(
            in_dim=in_dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers, ff_dim=ff_dim, dropout=dropout
        )
    if arch == "set_transformer_pairbias":
        return SetTransformerPairBiasReranker(
            in_dim=in_dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers, ff_dim=ff_dim, dropout=dropout
        )
    if arch == "gated_bilinear":
        assert sig_dim is not None and ctx_dim is not None
        return ContextGatedBilinearRanker(sig_dim=sig_dim, ctx_dim=ctx_dim, rank=hidden, dropout=dropout)
    if arch == "linear_listnet":
        return ResidLinearListNet(in_dim=in_dim, dropout=dropout)
    if arch == "ctx_mlp":
        return ResidContextMLP(in_dim=in_dim, hidden=hidden, dropout=dropout)
    raise ValueError(f"Unknown rerank arch: {arch}")


def verify_permutation_equivariance(
    model: nn.Module,
    arch: str,
    B: int = 8,
    K: int = 30,
    in_dim: int = 263,
    sig_dim: int = 200,
    ctx_dim: int = 20,
    n_trials: int = 5,
    tol: float = 1e-5,
    seed: int = 12345,
) -> float:
    """Verify strict permutation equivariance across Top-K candidates."""
    import copy

    m = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            if p.numel() > 1 and float(p.abs().max().item()) == 0.0:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.05)
    m.eval()

    max_diff = 0.0
    with torch.no_grad():
        s_base = torch.randn((B, K), generator=g)
        if arch == "gated_bilinear":
            x_sig = torch.randn((B, K, sig_dim), generator=g)
            x_ctx = torch.randn((B, K, ctx_dim), generator=g)
            logits_ref, delta_ref = m(x_sig, x_ctx, s_base)
        else:
            x = torch.randn((B, K, in_dim), generator=g)
            logits_ref, delta_ref = m(x, s_base)

        for _ in range(n_trials):
            perms = torch.stack([torch.randperm(K, generator=g) for _ in range(B)], dim=0)
            inv_perms = torch.argsort(perms, dim=1)
            row_idx = torch.arange(B).unsqueeze(1)

            s_perm = s_base[row_idx, perms]
            if arch == "gated_bilinear":
                xs_p = x_sig[row_idx, perms]
                xc_p = x_ctx[row_idx, perms]
                logits_p, delta_p = m(xs_p, xc_p, s_perm)
            else:
                x_p = x[row_idx, perms]
                logits_p, delta_p = m(x_p, s_perm)

            logits_unp = logits_p[row_idx, inv_perms]
            delta_unp = delta_p[row_idx, inv_perms]
            d1 = float((logits_unp - logits_ref).abs().max().item())
            d2 = float((delta_unp - delta_ref).abs().max().item())
            max_diff = max(max_diff, d1, d2)

    assert max_diff < tol, f"Permutation equivariance failed for {arch}: max_diff={max_diff:.3e} >= {tol}"
    return max_diff
