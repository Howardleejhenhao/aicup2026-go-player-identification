#!/usr/bin/env python3
"""Shared pieces of the v5 per-move HumanSL sequence model (seq_h2.py trains it, seqx_eval.py / hsl_submit2.py use it).
Same input features as seq_h.py (per move: log p of the played move under the 10 profiles, log(p/max), one-step winrate = 30 numbers, played point),
plus optional extras (--mn: absolute move-number embedding, --pool attn: attention pooling, wider feed-forward / dropout).
seq_h.py / hsl_infer.py are untouched (the v4 models still load through them)."""
import os, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from multiprocessing import Pool

MNMAX = 511


def parts_of(d): return sorted(glob.glob(os.path.join(d, "part_*.npz")))


def _load_part(arg):
    path, L = arg; z = np.load(path); g = z["gidx"]; b = np.flatnonzero(np.diff(g)) + 1; out = []
    lp = np.clip(np.log(z["actual"] + 1e-6), -14, 0); lr = np.clip(lp - np.log(z["maximum"] + 1e-6), -14, 2)
    X = np.concatenate([lp, lr, z["value"]], 1).astype(np.float16); act = z["action"].astype(np.int16); mn = np.minimum(z["move_number"], MNMAX).astype(np.int16)
    for s, e in zip(np.r_[0, b], np.r_[b, len(g)]): out.append((int(g[s]), X[s:min(e, s + L)], act[s:min(e, s + L)], mn[s:min(e, s + L)]))
    return out


def load_dir(d, L, games=None, nproc=16):
    """-> gid [N] (ascending), lens [N], X [N, L, 30] float16, A [N, L] int16 (362 = pad), M [N, L] int16 move numbers (0 = pad)."""
    with Pool(nproc) as p: parts = p.map(_load_part, [(f, L) for f in parts_of(d)], chunksize=16)
    rows = sorted((r for pp in parts for r in pp), key=lambda r: r[0]); del parts
    if games is not None: keep = set(int(g) for g in games); rows = [r for r in rows if r[0] in keep]
    N = len(rows); gid = np.array([r[0] for r in rows]); lens = np.array([len(r[1]) for r in rows])
    X = np.zeros((N, L, 30), np.float16); A = np.full((N, L), 362, np.int16); M = np.zeros((N, L), np.int16)
    for i, (g, x, ac, m) in enumerate(rows): X[i, :len(x)] = x; A[i, :len(x)] = ac; M[i, :len(x)] = m
    return gid, lens, X, A, M


class SeqNet2(nn.Module):
    def __init__(s, a, mu, sd):
        super().__init__(); d = a["d"]; s.L = a["L"]; s.noact = a.get("noact", False); s.use_mn = a.get("mn", False); s.pool = a.get("pool", "mean")
        s.inp = nn.Linear(30, d); s.act = nn.Embedding(363, d); s.pos = nn.Embedding(s.L, d)
        if s.use_mn: s.mnemb = nn.Embedding(MNMAX + 1, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, a["heads"], int(a.get("ff", 2) * d), a.get("dropout", 0.1), batch_first=True, norm_first=True, activation="gelu"), a["layers"], enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d); s.out = nn.Linear(d, a["emb"])
        if s.pool == "attn": s.q = nn.Parameter(torch.randn(d) * 0.02)
        s.register_buffer("mu", torch.from_numpy(np.asarray(mu, np.float32)), persistent=False); s.register_buffer("sd", torch.from_numpy(np.asarray(sd, np.float32)), persistent=False)
        s.noise = 0.0

    def forward(s, x, ac, mn, valid):
        ar = torch.arange(s.L, device=x.device)[None]; xin = (x.float() - s.mu) / s.sd
        if s.training and s.noise > 0: xin = xin + s.noise * torch.randn_like(xin)
        h = s.inp(xin) + s.pos(ar)
        if not s.noact: h = h + s.act(ac.long())
        if s.use_mn: h = h + s.mnemb(mn.long())
        h = s.enc(h, src_key_padding_mask=~valid); h = s.norm(h)
        if s.pool == "attn":
            w = (h @ s.q / h.shape[-1] ** 0.5).masked_fill(~valid, -1e4).softmax(1)[..., None]; h = (h * w).sum(1)
        else:
            m = valid.float()[..., None]; h = (h * m).sum(1) / m.sum(1)
        return F.normalize(s.out(h), dim=-1)


def embed(net, X, A, M, lens, dev, bs=512):
    net.eval(); N = len(lens); out = np.zeros((N, net.out.out_features), np.float16); L = net.L; ar = torch.arange(L)[None]
    with torch.no_grad():
        for i in range(0, N, bs):
            x, ac, mn = (torch.from_numpy(v[i:i + bs]).to(dev) for v in (X, A, M)); valid = (ar < torch.from_numpy(lens[i:i + bs])[:, None]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")): out[i:i + bs] = net(x, ac, mn, valid).float().cpu().numpy()
    return out


def seq2_embed(ckpt, d, games=None, nproc=16, dev=None):
    """Inference on a directory of shared-layout shards (same role as hsl_infer.seq_embed)."""
    c = torch.load(ckpt, map_location="cpu", weights_only=False); a = c["args"]; dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    gid, lens, X, A, M = load_dir(d, a["L"], games, nproc)
    net = SeqNet2(a, c["mu"], c["sd"]).to(dev); net.load_state_dict(c["model"]); return gid, embed(net, X, A, M, lens, dev)
