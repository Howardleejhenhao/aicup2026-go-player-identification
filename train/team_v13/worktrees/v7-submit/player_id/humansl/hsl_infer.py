#!/usr/bin/env python3
"""Inference side of the HumanSL models (trained with seq_h.py --save / mlp_emb.py --save) and the per-game feature step; works on any directory of
shared-layout shards (part_*.npz: gidx, move_number, action, actual, maximum, value), i.e. the shared training shards or to_shards.py output for test games.
  hsl_infer.py gf   PARTS_DIR OUT.npz                    -> gidx, F  (gfeat2.py 196-d per-game features of every game in the shards)
  hsl_infer.py mlp  CKPT FEAT.npz OUT.npz [--games G.npy] -> games, emb (float16, L2-normalised)
  hsl_infer.py seq  CKPT PARTS_DIR OUT.npz [--games G.npy] -> games, emb (float16, L2-normalised)
The networks below repeat the definitions in seq_h.py / mlp_emb.py (parameter names must match the saved state dicts); hsl_val_check.py checks
that this path reproduces the training-time validation embeddings."""
import os, sys, glob, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parts_of(d): return sorted(glob.glob(os.path.join(d, "part_*.npz")))


def gf_dir(d, nproc=16):
    import gfeat2
    with Pool(nproc) as p: res = p.map(gfeat2.work, parts_of(d), chunksize=4)
    ids = np.concatenate([r[0] for r in res]); Fm = np.concatenate([r[1] for r in res]); o = np.argsort(ids); return ids[o], Fm[o]


def mlp_embed(ckpt, Fm):
    c = torch.load(ckpt, map_location="cpu", weights_only=False); a = c["args"]; d = Fm.shape[1]
    Z = ((Fm - c["mu"]) / c["sd"]).astype(np.float32)
    net = nn.Sequential(nn.Linear(d, a["hid"]), nn.GELU(), nn.Dropout(a["drop"]), nn.Linear(a["hid"], a["hid"]), nn.GELU(), nn.Dropout(a["drop"]), nn.Linear(a["hid"], a["emb"]))
    net.load_state_dict(c["net"]); net.eval()
    with torch.no_grad(): return F.normalize(net(torch.from_numpy(Z)), dim=-1).numpy().astype(np.float16)


def _load_part(arg):
    path, L = arg; z = np.load(path); g = z["gidx"]; b = np.flatnonzero(np.diff(g)) + 1; out = []     # same as seq_h.load
    lp = np.clip(np.log(z["actual"] + 1e-6), -14, 0); lr = np.clip(lp - np.log(z["maximum"] + 1e-6), -14, 2)
    X = np.concatenate([lp, lr, z["value"]], 1).astype(np.float16); act = z["action"].astype(np.int16)
    for s, e in zip(np.r_[0, b], np.r_[b, len(g)]): out.append((int(g[s]), X[s:min(e, s + L)], act[s:min(e, s + L)]))
    return out


class SeqNet(nn.Module):
    def __init__(s, a, mu, sd):
        super().__init__(); d = a["d"]; s.L = a["L"]; s.noact = a["noact"]; s.inp = nn.Linear(30, d); s.act = nn.Embedding(363, d); s.pos = nn.Embedding(s.L, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, a["heads"], 2 * d, 0.1, batch_first=True, norm_first=True, activation="gelu"), a["layers"])
        s.norm = nn.LayerNorm(d); s.out = nn.Linear(d, a["emb"]); s.register_buffer("mu", torch.from_numpy(mu), persistent=False); s.register_buffer("sd", torch.from_numpy(sd), persistent=False)

    def forward(s, x, ac, n):
        ar = torch.arange(s.L, device=x.device)[None]; valid = ar < n[:, None]
        h = s.inp((x.float() - s.mu) / s.sd) + s.pos(ar)
        if not s.noact: h = h + s.act(ac.long())
        h = s.enc(h, src_key_padding_mask=~valid); m = valid.float()[..., None]; h = s.norm((h * m).sum(1) / m.sum(1)); return F.normalize(s.out(h), dim=-1)


def seq_embed(ckpt, d, games=None, nproc=16, dev=None):
    c = torch.load(ckpt, map_location="cpu", weights_only=False); a = c["args"]; L = a["L"]; dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    with Pool(nproc) as p: parts = p.map(_load_part, [(f, L) for f in parts_of(d)], chunksize=4)
    rows = sorted((r for pp in parts for r in pp), key=lambda r: r[0]); del parts
    if games is not None: keep = set(int(g) for g in games); rows = [r for r in rows if r[0] in keep]
    N = len(rows); gid = np.array([r[0] for r in rows]); lens = np.array([len(r[1]) for r in rows]); Xa = np.zeros((N, L, 30), np.float16); Aa = np.full((N, L), 362, np.int16)
    for i, (g, x, ac) in enumerate(rows): Xa[i, :len(x)] = x; Aa[i, :len(x)] = ac
    net = SeqNet(a, c["mu"], c["sd"]).to(dev); net.load_state_dict(c["model"]); net.eval(); out = np.zeros((N, a["emb"]), np.float16)
    with torch.no_grad():
        for i in range(0, N, 512):
            x, ac, n = (torch.from_numpy(v[i:i + 512]).to(dev) for v in (Xa, Aa, lens))
            with torch.autocast(dev, dtype=torch.bfloat16): out[i:i + 512] = net(x, ac, n).float().cpu().numpy()
    return gid, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["gf", "mlp", "seq"]); ap.add_argument("src"); ap.add_argument("inp"); ap.add_argument("out", nargs="?"); ap.add_argument("--games", default="")
    a = ap.parse_args(); games = np.load(a.games) if a.games else None
    if a.mode == "gf": ids, Fm = gf_dir(a.src); np.savez(a.inp, gidx=ids, F=Fm); print("gf", Fm.shape, "nan", int(np.isnan(Fm).sum()))
    elif a.mode == "mlp":
        z = np.load(a.inp); ids, Fm = z["gidx"], z["F"]
        if games is not None: m = np.isin(ids, games); ids, Fm = ids[m], Fm[m]
        np.savez(a.out, games=ids, emb=mlp_embed(a.src, Fm)); print("mlp", len(ids))
    else:
        g, e = seq_embed(a.src, a.inp, games); np.savez(a.out, games=g, emb=e); print("seq", e.shape)
