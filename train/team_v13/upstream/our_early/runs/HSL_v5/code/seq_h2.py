#!/usr/bin/env python3
"""v5 trainer for the per-move HumanSL sequence model (successor of seq_h.py; seq_h.py is unchanged).  Needs a CUDA GPU.
Trains on NON-validation players only.  New options (all default to the seq_h.py behaviour except where noted):
  --margin m      CosFace margin on the target logit            --kset K     batches made of groups of K games of the SAME player (K=1: plain)
  --setw w        loss weight of the classification of the mean of the K game embeddings (needs K>1)   --supcon w   in-batch supervised-contrastive weight (needs K>1)
  --crop p        probability of masking everything outside a random window of 40-100% of the game (positions keep their absolute index)
  --noise s       gaussian noise on the normalised input features    --mn  absolute move-number embedding    --pool attn   attention pooling
  --ff f          feed-forward width = f * d    --dropout    --L  moves kept per game
  --dev N         hold out N extra non-validation players (>= 15 annotated games, fixed seed) for hyper-parameter selection: they are not trained on and their games are embedded too
                  (dev_games / dev_emb in OUT.npz); seqx_eval.py dev scores them.  Final models are trained with --dev 0.
Writes OUT.npz (games, emb of every annotated validation-player game [+ dev_games, dev_emb]) and, with --save, a checkpoint for seq_net.seq2_embed.
Usage (work root, AICUP_GO_ROOT + PLAYER_ID_SRC set): seq_h2.py OUT.npz [--d 192 --layers 6 --heads 6 --emb 192 --epochs 20 ...]"""
import os, sys, argparse, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.environ["PLAYER_ID_SRC"]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_val
import seq_net
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--d", type=int, default=192); ap.add_argument("--layers", type=int, default=6); ap.add_argument("--heads", type=int, default=6)
ap.add_argument("--emb", type=int, default=192); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--L", type=int, default=120); ap.add_argument("--ff", type=float, default=2.0)
ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--vram", type=float, default=4.0); ap.add_argument("--moves_drop", type=float, default=0.1)
ap.add_argument("--minp", type=int, default=3); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--scale", type=float, default=24.0)
ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--margin", type=float, default=0.0); ap.add_argument("--kset", type=int, default=1); ap.add_argument("--setw", type=float, default=0.0)
ap.add_argument("--supcon", type=float, default=0.0); ap.add_argument("--crop", type=float, default=0.0); ap.add_argument("--noise", type=float, default=0.0); ap.add_argument("--mn", action="store_true")
ap.add_argument("--pool", default="mean", choices=["mean", "attn"]); ap.add_argument("--noact", action="store_true"); ap.add_argument("--dev", type=int, default=0)
ap.add_argument("--save", default=""); ap.add_argument("--time_limit", type=float, default=0, help="stop (and still save / embed) after this many minutes")
a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); L = a.L
torch.cuda.set_per_process_memory_fraction(a.vram * 2**30 / torch.cuda.get_device_properties(0).total_memory)
SH = os.path.join(ROOT, "ext/strength_predict-artifacts/humansl10_target/shard0"); t0 = time.time()
gid, lens, Xa, Aa, Ma = seq_net.load_dir(SH, L, nproc=24); N = len(gid); print("loaded", N, "games", round(time.time() - t0), "s; mem GB", round(Xa.nbytes / 2**30, 2), flush=True)
m = np.load(os.path.join(ROOT, "data/proc/meta.npz")); player = m["player"]; n_all = len(m["rank"]); V = load_val()
keep = gid < n_all; pl = player[np.minimum(gid, n_all - 1)]; isv = np.zeros(player.max() + 1, bool); isv[V["val_players"]] = True
isdev = np.zeros_like(isv)
if a.dev:
    cnt = np.bincount(pl[keep & ~isv[pl]], minlength=len(isv)); pool_ = np.flatnonzero((cnt >= 15) & ~isv); isdev[np.random.default_rng(777).choice(pool_, a.dev, replace=False)] = True
tr = keep & ~isv[pl] & ~isdev[pl]
up, inv, cnt = np.unique(pl[tr], return_inverse=True, return_counts=True); ok = cnt[inv] >= a.minp
tri = np.flatnonzero(tr)[ok]; ytr = np.unique(inv[ok], return_inverse=True)[1].astype(np.int64); ncls = int(ytr.max()) + 1
assert not isv[pl[tri]].any() and not isdev[pl[tri]].any(), "validation / dev players must not be trained on"
sel = tri[:20000]; msk = (np.arange(L)[None] < lens[sel, None]).reshape(-1); xs = Xa[sel].astype(np.float32).reshape(-1, 30)[msk]; mu = xs.mean(0); sd = xs.std(0) + 1e-3
print("train games", len(tri), "players", ncls, "dev players", int(isdev.sum()), flush=True)
args = vars(a); dev = "cuda"; net = seq_net.SeqNet2(args, mu, sd).to(dev); net.noise = a.noise; W = nn.Parameter(torch.randn(ncls, a.emb, device=dev) * 0.05)
print("params M", round(sum(p.numel() for p in net.parameters()) / 1e6, 2), flush=True)
K = a.kset
Xt = torch.from_numpy(Xa); At = torch.from_numpy(Aa); Mt = torch.from_numpy(Ma); Lt = torch.from_numpy(lens); tri_t = torch.from_numpy(tri); y_t = torch.from_numpy(ytr)
by_pl = np.split(np.argsort(ytr, kind="stable"), np.cumsum(np.bincount(ytr))[:-1])      # positions (into tri) of each player's games
spe = len(tri) // a.bs if K == 1 else sum(math.ceil(len(g) / K) for g in by_pl) // (a.bs // K); steps = a.epochs * spe


opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=a.lr, weight_decay=a.wd); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)


def batches(rng):
    if K == 1:
        perm = rng.permutation(len(tri))
        for i in range(spe): yield perm[i * a.bs:(i + 1) * a.bs]
        return
    groups = []
    for g in by_pl:
        g = rng.permutation(g); ng = math.ceil(len(g) / K); pad = np.concatenate([g, rng.choice(g, ng * K - len(g))]) if ng * K > len(g) else g; groups.append(pad.reshape(ng, K))
    groups = np.concatenate(groups); groups = groups[rng.permutation(len(groups))]; gb = a.bs // K
    for i in range(len(groups) // gb): yield groups[i * gb:(i + 1) * gb].reshape(-1)


def make_valid(n):
    B = len(n); ar = torch.arange(L, device=dev)[None]; valid = ar < n[:, None]
    if a.moves_drop > 0: valid = (valid & (torch.rand(B, L, device=dev) > a.moves_drop)) | (ar == 0)
    if a.crop > 0:
        use = torch.rand(B, device=dev) < a.crop; frac = 0.4 + 0.6 * torch.rand(B, device=dev); w = (frac * n).clamp(min=8); st = torch.rand(B, device=dev) * (n - w).clamp(min=0)
        inwin = (ar >= st[:, None]) & (ar < (st + w)[:, None]); valid = valid & (inwin | ~use[:, None]) | (ar == 0)
    return valid


rng = np.random.default_rng(a.seed); stop = False; step = 0
for ep in range(a.epochs):
    tot = acc = nb = 0; net.train()
    for pos in batches(rng):
        pos_t = torch.from_numpy(pos); gi = tri_t[pos_t]; y = y_t[pos_t].to(dev); n = Lt[gi].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): e = net(Xt[gi].to(dev), At[gi].to(dev), Mt[gi].to(dev), make_valid(n))
        e = e.float(); Wn = F.normalize(W, dim=-1); cos = e @ Wn.T; lg = a.scale * cos
        if a.margin: lg = lg - a.scale * a.margin * F.one_hot(y, ncls).float()
        loss = F.cross_entropy(lg, y)
        if K > 1 and a.setw > 0:
            es = F.normalize(e.view(-1, K, a.emb).mean(1), dim=-1); ls = a.scale * es @ Wn.T; ys = y.view(-1, K)[:, 0]
            if a.margin: ls = ls - a.scale * a.margin * F.one_hot(ys, ncls).float()
            loss = loss + a.setw * F.cross_entropy(ls, ys)
        if K > 1 and a.supcon > 0:
            s = e @ e.T * 20.0; eye = torch.eye(len(y), device=dev, dtype=torch.bool); pm = (y[:, None] == y[None]) & ~eye; s = s.masked_fill(eye, -1e4)
            lp = s.log_softmax(1); loss = loss + a.supcon * (-(lp * pm).sum(1) / pm.sum(1).clamp(min=1))[pm.any(1)].mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step() if step < steps - 1 else None; step += 1
        tot += loss.item(); acc += (cos.argmax(1) == y).float().mean().item(); nb += 1
    print(f"epoch {ep} loss {tot / nb:.3f} train-acc {acc / nb:.3f} {time.time() - t0:.0f}s", flush=True)
    if a.time_limit and (time.time() - t0) / 60 > a.time_limit: print("time limit reached, stopping early", flush=True); break
net.eval()
if a.save: torch.save(dict(model=net.state_dict(), mu=mu, sd=sd, args=args), a.save)
res = {}
vi = np.flatnonzero(keep & isv[pl]); res.update(games=gid[vi], emb=seq_net.embed(net, Xa[vi], Aa[vi], Ma[vi], lens[vi], dev))
if a.dev: di = np.flatnonzero(keep & isdev[pl]); res.update(dev_games=gid[di], dev_emb=seq_net.embed(net, Xa[di], Aa[di], Ma[di], lens[di], dev))
np.savez(a.out, **res); print("saved", {k: v.shape for k, v in res.items()}, "peak VRAM GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), "total", round(time.time() - t0), "s")
