"""Architecture A network, fast variant of model_a.py (same parameters / state_dict, same maths).

Only change: forward(..., nopad=True) skips the `bool(valid.all())` host sync when the caller already knows the batch has
no padding (train_a3.py cuts every training batch to its shortest game). That sync forced a GPU->CPU round trip each
step and broke torch.compile graphs. Used by train_a3.py."""
import torch, torch.nn as nn, torch.nn.functional as F


class Block(nn.Module):
    def __init__(s, d, h, drop=0.0):
        super().__init__()
        s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d); s.h = h; s.drop = nn.Dropout(drop)
        s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x, mask):
        B, T, C = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + s.drop(s.o(a.transpose(1, 2).reshape(B, T, C)))
        return x + s.drop(s.ff(s.n2(x)))


class Net(nn.Module):
    def __init__(s, d, layers, heads, L, emb, n_cls, drop=0.0):
        super().__init__()
        s.pt = nn.Embedding(512, d); s.role = nn.Embedding(2, d); s.pos = nn.Embedding(L + 1, d)
        s.dxy = nn.Embedding(37 * 37 + 1, d); s.dxy2 = nn.Embedding(37 * 37 + 1, d)
        s.cls = nn.Parameter(torch.zeros(d)); s.pcol = nn.Embedding(2, d); s.hd = nn.Embedding(10, d)
        s.n0 = nn.LayerNorm(d)
        s.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        s.nf = nn.LayerNorm(d)
        s.proj = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU())
        s.rank = nn.Linear(512, 10); s.emb = nn.Linear(512, emb)
        s.W = nn.Parameter(torch.randn(n_cls, emb) * 0.01)

    @staticmethod
    def delta(pt, k, valid):
        y, x = pt // 19, pt % 19
        dy = y[:, k:] - y[:, :-k] + 18; dx = x[:, k:] - x[:, :-k] + 18
        idx = dy * 37 + dx
        idx = torch.where(valid[:, k:] & valid[:, :-k], idx, torch.full_like(idx, 37 * 37))
        return F.pad(idx, (k, 0), value=37 * 37)

    def forward(s, seq, pcol, hd, nopad: bool = False):
        seq = seq.long() & 0xFFFF
        pad = seq == 1023
        pt = (seq & 511).clamp(max=361); col = (seq >> 9) & 1
        role = (col == pcol[:, None]).long()
        valid = ~pad
        T = seq.shape[1]
        x = s.pt(pt) + s.role(role) + s.pos(torch.arange(1, T + 1, device=seq.device))[None] \
            + s.dxy(s.delta(pt, 1, valid)) + s.dxy2(s.delta(pt, 2, valid))
        c = (s.cls + s.pcol(pcol) + s.hd(hd) + s.pos.weight[0])[:, None]
        x = s.n0(torch.cat([c, x], 1))
        keep = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
        mask = None if (nopad or bool(valid.all())) else keep[:, None, None, :]
        for b in s.blocks:
            x = b(x, mask)
        x = s.nf(x)
        own = (valid & (role == 1)).unsqueeze(-1).to(x.dtype)
        mean = (x[:, 1:] * own).sum(1) / own.sum(1).clamp(min=1)
        h = s.proj(torch.cat([x[:, 0], mean], -1))
        return s.rank(h), F.normalize(s.emb(h).float(), dim=-1)
