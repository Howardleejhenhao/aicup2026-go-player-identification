#!/usr/bin/env python3
"""Metric-learning MLP on per-game HumanSL features (cosine softmax over non-validation players, CPU).
Usage (work root): mlp_emb.py GF.npz OUT.npz [--emb 64] [--hid 512] [--epochs 20] [--seed 0]
Writes embeddings of every covered game of the validation players (games, emb) - validation players never enter training."""
import os, sys, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.environ["PLAYER_ID_SRC"])
from common import ROOT, load_train, load_val
ap = argparse.ArgumentParser(); ap.add_argument("gf"); ap.add_argument("out"); ap.add_argument("--emb", type=int, default=64); ap.add_argument("--hid", type=int, default=512)
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--drop", type=float, default=0.2); ap.add_argument("--minp", type=int, default=3)
ap.add_argument("--save", default="", help="also save the trained weights + feature normalisation here (for hsl_infer.py)")
a = ap.parse_args(); torch.manual_seed(a.seed); torch.set_num_threads(16)
D = load_train(); V = load_val(); n_all = len(D["rank"]); player = D["player"]
gf = np.load(os.path.join(ROOT, "runs/HSL_feats", a.gf)); g = gf["gidx"]; m = g < n_all; g = g[m]; X = gf["F"][m]
isv = np.zeros(player.max() + 1, bool); isv[V["val_players"]] = True
tr = ~isv[player[g]]; mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6; Z = ((X - mu) / sd).astype(np.float32)
pl = player[g]; up, inv, cnt = np.unique(pl[tr], return_inverse=True, return_counts=True)
ok = cnt[inv] >= a.minp; Xt = torch.from_numpy(Z[tr][ok]); yt = torch.from_numpy(np.unique(inv[ok], return_inverse=True)[1].astype(np.int64)); ncls = int(yt.max()) + 1
print("train games", len(yt), "players", ncls, flush=True)
net = nn.Sequential(nn.Linear(Z.shape[1], a.hid), nn.GELU(), nn.Dropout(a.drop), nn.Linear(a.hid, a.hid), nn.GELU(), nn.Dropout(a.drop), nn.Linear(a.hid, a.emb))
W = nn.Parameter(torch.randn(ncls, a.emb) * 0.05); opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=2e-3, weight_decay=1e-2)
steps = a.epochs * (len(yt) // 512); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
for ep in range(a.epochs):
    perm = torch.randperm(len(yt)); tot = 0
    for i in range(0, len(yt) - 511, 512):
        idx = perm[i:i + 512]; x = Xt[idx] + 0.1 * torch.randn(512, Xt.shape[1])
        e = F.normalize(net(x), dim=-1); loss = F.cross_entropy(20 * e @ F.normalize(W, dim=-1).T, yt[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
    print("epoch", ep, "loss", round(tot / (len(yt) // 512), 3), flush=True)
net.eval(); vm = isv[pl]
if a.save: torch.save(dict(net=net.state_dict(), mu=mu, sd=sd, args=vars(a)), a.save)
with torch.no_grad(): e = F.normalize(net(torch.from_numpy(Z[vm])), dim=-1).numpy()
np.savez(a.out, games=g[vm], emb=e.astype(np.float16)); print("saved", e.shape)
