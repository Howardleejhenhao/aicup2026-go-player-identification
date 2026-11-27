"""HSL3 network: a per-move pre-norm Transformer that maps one side's moves of a game to an L2-normalised game embedding + 10 rank logits.

Token of move t (all terms are summed into one d-dimensional vector):
  pos(t) + act(point) + mn(turn)                                        always
  + inp((hsl - mu) / sd)                                                 HumanSL numbers [30] (only when nohsl = 0)
  + p3(pat3) + p12(pat12) + tc(tact) + otc(opponent tact) + d1(delta to opponent's previous move) + d2(delta to own previous move)
  + col(colour) + hd(min(handicap, 2))                                   per game
  + gf(per-game feature vector)                                          optional (gdim > 0: the 805 Leela Zero statistics of the LZ family)
Then layers x Block, final LayerNorm, masked mean over the valid moves -> out (emb) and rank (10).

The module attribute names are those of the competition checkpoints (state_dict keys), so every saved checkpoint loads unchanged.
Model config (dict, also accepted as the ``args`` dict stored in old checkpoints): d, layers, heads, ff, dropout, emb, L, nohsl, gdim.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_HSL = 30            # HumanSL numbers per move (aicup_go external/humansl caches)
N_POINT_IDS = 363     # 0..360 board points, 361 pass, 362 unused
N_TURN_IDS = 401      # turn clipped to 400
N_PAT12 = 8192
N_TACT = 64
N_DELTA = 1370        # 37 x 37 displacements + 1 "none"


def model_config(A: dict) -> dict:
    """Model hyper-parameters from a trainer args dict (new or competition checkpoint).  The competition models all used the
    shape / colour inputs (extras = 1, colin = 1); other values are rejected because this module only implements that variant."""
    assert int(A.get("extras", 1)) == 1 and int(A.get("colin", 1)) == 1, "only extras=1, colin=1 models are supported"
    return dict(d=int(A["d"]), layers=int(A["layers"]), heads=int(A["heads"]), ff=float(A["ff"]), dropout=float(A["dropout"]),
                emb=int(A["emb"]), L=int(A["L"]), nohsl=bool(A.get("nohsl")), gdim=int(A.get("gdim", 0) or 0))


class Block(nn.Module):
    """Pre-norm Transformer block: x + attn(LN(x)) then x + MLP(LN(x)); boolean key mask [B, 1, 1, T]."""

    def __init__(s, d, h, ff, drop):
        super().__init__(); s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d); s.h = h; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.drop = nn.Dropout(drop)
        s.ff = nn.Sequential(nn.Linear(d, int(ff * d)), nn.GELU(), nn.Linear(int(ff * d), d))

    def forward(s, x, mask):
        B, T_, C_ = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, T_, 3, s.h, C_ // s.h).permute(2, 0, 3, 1, 4)
        x = x + s.drop(s.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, T_, C_)))
        return x + s.drop(s.ff(s.n2(x)))


class HSL3Net(nn.Module):
    """Inputs of forward (B games, T <= L moves):
      x [B, T, 30] HumanSL numbers (any placeholder when nohsl), I [B, T, >= 8] integer row features (data.row_feats),
      valid [B, T] bool, col [B] colour, hd [B] min(handicap, 2), gf [B, gdim] or None.
    Returns (emb [B, emb] float32 L2-normalised, rank logits [B, 10] float32)."""

    def __init__(s, cfg: dict, mu, sd, npat3: int):
        super().__init__(); d = cfg["d"]; s.cfg = cfg
        s.inp = nn.Linear(N_HSL, d); s.act = nn.Embedding(N_POINT_IDS, d); s.pos = nn.Embedding(cfg["L"], d); s.mn = nn.Embedding(N_TURN_IDS, d)
        s.p3 = nn.Embedding(npat3 + 1, d); s.p12 = nn.Embedding(N_PAT12, d); s.tc = nn.Embedding(N_TACT, d); s.otc = nn.Embedding(N_TACT + 1, d)
        s.d1 = nn.Embedding(N_DELTA, d); s.d2 = nn.Embedding(N_DELTA, d)
        s.col = nn.Embedding(2, d); s.hd = nn.Embedding(3, d)
        s.n0 = nn.LayerNorm(d); s.blocks = nn.ModuleList([Block(d, cfg["heads"], cfg["ff"], cfg["dropout"]) for _ in range(cfg["layers"])]); s.nf = nn.LayerNorm(d)
        s.out = nn.Linear(d, cfg["emb"]); s.rank = nn.Linear(d, 10)
        s.register_buffer("mu", torch.from_numpy(np.asarray(mu, np.float32))); s.register_buffer("sd", torch.from_numpy(np.asarray(sd, np.float32)))
        s.gdim = cfg["gdim"]
        if s.gdim:   # zero-initialised output layer: training starts from the model without game features
            s.gf = nn.Sequential(nn.Linear(s.gdim, d), nn.GELU(), nn.Linear(d, d)); nn.init.zeros_(s.gf[2].weight); nn.init.zeros_(s.gf[2].bias)

    def forward(s, x, I, valid, col, hd, gf=None):
        I = I.long(); Lb = x.shape[1]; h = s.pos.weight[:Lb][None] + s.act(I[..., 0]) + s.mn(I[..., 1])
        if not s.cfg["nohsl"]: h = h + s.inp((x.float() - s.mu) / s.sd)
        h = h + s.p3(I[..., 2]) + s.p12(I[..., 3]) + s.tc(I[..., 4]) + s.otc(I[..., 5]) + s.d1(I[..., 6]) + s.d2(I[..., 7])
        h = h + (s.col(col) + s.hd(hd))[:, None]
        if s.gdim:
            assert gf is not None and gf.shape[-1] == s.gdim, "this model needs the per-game feature vector"
            h = h + s.gf(gf.float())[:, None].to(h.dtype)
        h = s.n0(h); mask = valid[:, None, None, :]
        for b in s.blocks: h = b(h, mask)
        h = s.nf(h); mk = valid[..., None].to(h.dtype); p = (h * mk).sum(1) / mk.sum(1).clamp(min=1)
        return F.normalize(s.out(p).float(), dim=-1), s.rank(p).float()
