#!/usr/bin/env python3
"""Per-move model on HumanSL features: small Transformer over the target player's moves (inputs per move: log p of the played move under the
10 profiles, log(p/max) per profile, one-step winrate per profile, played point, move index) -> L2-normalised game embedding, trained with
a cosine-softmax player-classification loss on NON-validation players only (needs GPU).  Writes embeddings of every covered validation-player game.
Usage (work root, AICUP_GO_ROOT + PLAYER_ID_SRC set): seq_h.py OUT.npz [--d 128 --layers 4 --epochs 12 --noact --L 120 --seed 0 --vram 1.5 --moves_drop 0.1]"""
import os, sys, glob, argparse, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from multiprocessing import Pool
sys.path.insert(0, os.environ["PLAYER_ID_SRC"])
from common import ROOT, load_train, load_val
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--emb", type=int, default=128); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--L", type=int, default=120); ap.add_argument("--noact", action="store_true")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--vram", type=float, default=1.5); ap.add_argument("--moves_drop", type=float, default=0.1); ap.add_argument("--minp", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--scale", type=float, default=24.0); ap.add_argument("--frac", type=float, default=1.0, help="random fraction of the training games kept (data-scaling check)")
ap.add_argument("--save", default="", help="also save the trained weights + input normalisation here (for hsl_infer.py)")
a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.cuda.set_per_process_memory_fraction(a.vram * 2**30 / torch.cuda.get_device_properties(0).total_memory)
SH = os.path.join(ROOT, "ext/strength_predict-artifacts/humansl10_target/shard0"); L = a.L


def load(path):
    z = np.load(path); g = z["gidx"]; b = np.flatnonzero(np.diff(g)) + 1; out = []
    lp = np.clip(np.log(z["actual"] + 1e-6), -14, 0); lr = np.clip(lp - np.log(z["maximum"] + 1e-6), -14, 2); val = z["value"]
    X = np.concatenate([lp, lr, val], 1).astype(np.float16); act = z["action"].astype(np.int16)
    for s, e in zip(np.r_[0, b], np.r_[b, len(g)]): out.append((int(g[s]), X[s:min(e, s + L)], act[s:min(e, s + L)]))
    return out


t0 = time.time()
with Pool(24) as p: parts = p.map(load, sorted(glob.glob(os.path.join(SH, "part_*.npz"))), chunksize=16)
rows = [r for pp in parts for r in pp]; rows.sort(key=lambda r: r[0]); N = len(rows)
gid = np.array([r[0] for r in rows]); lens = np.array([len(r[1]) for r in rows]); Xa = np.zeros((N, L, 30), np.float16); Aa = np.full((N, L), 362, np.int16)
for i, (g, x, ac) in enumerate(rows): Xa[i, :len(x)] = x; Aa[i, :len(x)] = ac
del rows, parts; print("loaded", N, "games", round(time.time() - t0), "s; mem GB", round(Xa.nbytes / 2**30, 2), flush=True)
D = load_train(); V = load_val(); n_all = len(D["rank"]); keep = gid < n_all; pl = D["player"][np.minimum(gid, n_all - 1)]
isv = np.zeros(D["player"].max() + 1, bool); isv[V["val_players"]] = True; tr = keep & ~isv[pl]
up, inv, cnt = np.unique(pl[tr], return_inverse=True, return_counts=True); ok = cnt[inv] >= a.minp
tri = np.flatnonzero(tr)[ok]; tri = tri[np.random.default_rng(123).random(len(tri)) < a.frac] if a.frac < 1 else tri; ytr = torch.from_numpy(np.unique(inv[ok], return_inverse=True)[1].astype(np.int64))
if a.frac < 1: ytr = ytr[torch.from_numpy(np.random.default_rng(123).random(int(ok.sum())) < a.frac)]
ncls = int(ytr.max()) + 1
mu = Xa[tri[:20000]].astype(np.float32).reshape(-1, 30)[(np.arange(L)[None] < lens[tri[:20000], None]).reshape(-1)].mean(0); sd = Xa[tri[:20000]].astype(np.float32).reshape(-1, 30)[(np.arange(L)[None] < lens[tri[:20000], None]).reshape(-1)].std(0) + 1e-3
mu_t = torch.from_numpy(mu).cuda(); sd_t = torch.from_numpy(sd).cuda(); print("train games", len(tri), "players", ncls, flush=True)


class Net(nn.Module):
    def __init__(s):
        super().__init__(); d = a.d; s.inp = nn.Linear(30, d); s.act = nn.Embedding(363, d); s.pos = nn.Embedding(L, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, a.heads, 2 * d, 0.1, batch_first=True, norm_first=True, activation="gelu"), a.layers)
        s.norm = nn.LayerNorm(d); s.out = nn.Linear(d, a.emb)

    def forward(s, x, ac, n, drop=0.0):
        B = x.shape[0]; ar = torch.arange(L, device=x.device)[None]; valid = ar < n[:, None]
        if drop > 0: valid = valid & (torch.rand(B, L, device=x.device) > drop) | (ar == 0)
        h = s.inp((x.float() - mu_t) / sd_t) + s.pos(ar)
        if not a.noact: h = h + s.act(ac.long())
        h = s.enc(h, src_key_padding_mask=~valid); m = valid.float()[..., None]; h = s.norm((h * m).sum(1) / m.sum(1)); return F.normalize(s.out(h), dim=-1)


net = Net().cuda(); W = nn.Parameter(torch.randn(ncls, a.emb, device="cuda") * 0.05)
opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=a.lr, weight_decay=0.01); steps = a.epochs * (len(tri) // a.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
Xt = torch.from_numpy(Xa); At = torch.from_numpy(Aa); Lt = torch.from_numpy(lens)
for ep in range(a.epochs):
    perm = torch.randperm(len(tri)); tot = 0; acc = 0; nb = 0
    for i in range(0, len(tri) - a.bs + 1, a.bs):
        idx = perm[i:i + a.bs]; gi = torch.from_numpy(tri)[idx]; y = ytr[idx].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = net(Xt[gi].cuda(), At[gi].cuda(), Lt[gi].cuda(), a.moves_drop)
        lg = a.scale * e.float() @ F.normalize(W, dim=-1).T; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item(); acc += (lg.argmax(1) == y).float().mean().item(); nb += 1
    print(f"epoch {ep} loss {tot / nb:.3f} train-acc {acc / nb:.3f} {time.time() - t0:.0f}s", flush=True)
net.eval()
if a.save: torch.save(dict(model=net.state_dict(), mu=mu, sd=sd, args=vars(a)), a.save)
vi = np.flatnonzero(keep & isv[pl]); out = np.zeros((len(vi), a.emb), np.float16)
with torch.no_grad():
    for i in range(0, len(vi), 512):
        gi = torch.from_numpy(vi[i:i + 512])
        with torch.autocast("cuda", dtype=torch.bfloat16): out[i:i + 512] = net(Xt[gi].cuda(), At[gi].cuda(), Lt[gi].cuda()).float().cpu().numpy()
np.savez(a.out, games=gid[vi], emb=out); print("saved", out.shape, "peak VRAM GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
