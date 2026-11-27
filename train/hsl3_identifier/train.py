"""Train one HSL3 player identifier (both tasks; one program for every family of the final submissions).

Objective: cosine-softmax classification of the labelled training players (scale 24) on the L2-normalised game embedding, plus a 10-way
rank head (weight 0.2).  One game = one side's moves (cache rows) of one training game.

Families (configs/task1_models.csv, configs/task2_identifiers.json):
  --optim adamw                      AdamW on everything (Task 2 va..ve; the older Task 1 models)
  --optim muon                       Muon on the 2-D weights inside the Transformer blocks and on `out`, AdamW on the rest
  --gfeat runs/HSL3/cache/lz         + per-game Leela Zero vector (PREFIX_own.npy / PREFIX_opp.npy, [1e6, 805] float16)
  --pseudo runs/T2X/pseudo_nmp.npz   + opponent-side training games labelled by an identifier ensemble (p1 >= 0.5; Task 2 vw)
Classes: training players with >= 3 games, minus the 800 validation players unless --all_players 1; --nfold K --fold k also leaves out
the games of game fold k (Task 2: those games are later read by this model to vote on their opponents).

Outputs: --save CKPT (every epoch; model, W, optimizer, scheduler, mu, sd, args, cls_players, npat3) and OUT.npz with the embeddings
(games, emb float16, rank_logp float16) of every validation-player game of the caches (empty file when --all_players 1).
usage: python -m train.hsl3_identifier.train OUT.npz --shards shard0,shard1 [options]      (paths relative to AICUP_GO_ROOT)
GPU training is not bit-reproducible (cuDNN, TF32, bf16 autocast); --device cpu runs the same code deterministically (tests).
"""
import argparse
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aicup_go.games import N_TRAIN_GAMES, game_fold, load_meta, load_val, sgf_color
from aicup_go.paths import ensure_parent, path, resolve
from aicup_go.shapes import NPAT3

from .data import GameRows, autocast, cap_vram, embed_rows, load_shape_codes, load_training_cache, row_feats
from .model import HSL3Net, model_config
from .muon import Both, Muon

MUON_MOMENTUM = 0.95
PCT_START = 0.08          # OneCycle warm-up share
LOG_EVERY = 50            # batches between the loss / accuracy samples of the epoch line


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("--shards", default="shard0", help="comma list of runs/HSL3/cache names")
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=8); ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--emb", type=int, default=256); ap.add_argument("--ff", type=float, default=2.0); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--L", type=int, default=160, help="moves per game (first L)")
    ap.add_argument("--epochs", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--scale", type=float, default=24.0); ap.add_argument("--rankw", type=float, default=0.2)
    ap.add_argument("--moves_drop", type=float, default=0.1, help="training-time share of masked moves (the first move is always kept)")
    ap.add_argument("--minp", type=int, default=3, help="minimum games of a class player")
    ap.add_argument("--nohsl", type=int, default=0, help="1: ignore the HumanSL numbers (moves / shapes only; any game and side)")
    ap.add_argument("--all_players", type=int, default=0, help="1: the validation players are classes too")
    ap.add_argument("--nfold", type=int, default=0); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--optim", default="adamw", choices=["adamw", "muon"]); ap.add_argument("--muon_lr", type=float, default=0.02)
    ap.add_argument("--gfeat", default="", help="per-game feature prefix (PREFIX_own.npy / PREFIX_opp.npy)")
    ap.add_argument("--pseudo", default="", help="pseudo-label file of train/rank_identifier_votes/pseudo_labels.py")
    ap.add_argument("--pseudo_min", type=float, default=0.5); ap.add_argument("--pseudo_cache", default="nh_opp")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--save", default=""); ap.add_argument("--resume", default="")
    ap.add_argument("--vram", type=float, default=6.0, help="GPU memory cap in GB"); ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def build_rows(a, m, L):
    """All training rows (own side of the caches [+ pseudo-labelled opponent sides]) and their per-game labels."""
    player, rank, color, hd = m["player"], m["rank"], m["color"], m["hd"]; scol = sgf_color(color, hd)
    gid, cnt, T, X = load_training_cache(a.shards.split(","), bool(a.nohsl))
    moves = np.load(path("moves"), mmap_mode="r"); moffs = np.load(path("offs")); EX, npat3 = load_shape_codes("train"); assert npat3 == NPAT3
    I, mover = row_feats(gid, cnt, T, moves, moffs, EX); off = np.r_[0, np.cumsum(cnt)]
    side_ok = mover[off[:-1]] == scol[gid]; del mover          # the annotated side is the labelled player (false for most HD>=2 games)
    pcol = scol[gid].astype(np.int64); prk = rank[gid].astype(np.int64); plab = player[gid].astype(np.int64); n_own = len(gid)
    if a.pseudo:
        assert a.nohsl, "pseudo-labelled opponent-side games have no HumanSL numbers"
        Zp = np.load(resolve(a.pseudo)); lab = np.full(N_TRAIN_GAMES, -1, np.int64); kz = Zp["p1"] >= a.pseudo_min; lab[Zp["games"][kz].astype(np.int64)] = Zp["player"][kz]
        pre = path("hsl3_cache", name=a.pseudo_cache)
        go = np.load(pre + "_g.npy").astype(np.int64); co = np.diff(np.load(pre + "_off.npy")).astype(np.int64); ko = go < N_TRAIN_GAMES; ko[ko] = lab[go[ko]] >= 0
        if a.nfold > 1: ko &= game_fold(go, a.nfold) != a.fold
        To = np.load(pre + "_t.npy")[np.repeat(ko, co)]; go = go[ko]; co = co[ko]; Io, mo = row_feats(go, co, To, moves, moffs, EX); del To
        so = mo[np.r_[0, np.cumsum(co)][:-1]] == (1 - scol[go]); prank_ = np.zeros(int(player.max()) + 1, np.int64); prank_[player] = rank
        assert (lab[go] != player[go]).all(), "a pseudo label equals the game's own player"
        gid = np.concatenate([gid, go]); cnt = np.concatenate([cnt, co]); I = np.concatenate([I, Io]); del Io; X = np.zeros((len(I), 1), np.float16)
        off = np.r_[0, np.cumsum(cnt)]; side_ok = np.concatenate([side_ok, so])
        pcol = np.concatenate([pcol, (1 - scol[go]).astype(np.int64)]); prk = np.concatenate([prk, prank_[lab[go]]]); plab = np.concatenate([plab, lab[go]])
        print("pseudo games", len(go), "of", int(kz.sum()), "labelled (held-out fold removed) | side_ok", round(float(so.mean()), 4), "| players", len(np.unique(lab[go])), "| rows now", len(I), flush=True)
    del EX
    gf = None
    if a.gfeat:
        gpre = resolve(a.gfeat); gfa = np.load(gpre + "_own.npy", mmap_mode="r")[gid[:n_own]]
        if len(gid) > n_own: gfa = np.concatenate([gfa, np.load(gpre + "_opp.npy", mmap_mode="r")[gid[n_own:]]])
        gf = torch.from_numpy(np.ascontiguousarray(gfa)); del gfa
        print("per-game features", tuple(gf.shape), "own-side games", n_own, "opponent-side (pseudo) games", len(gid) - n_own, flush=True)
    lens = np.minimum(cnt, L)
    rows = GameRows(X, I, off[:-1], lens, pcol, np.minimum(hd[gid], 2).astype(np.int64), L, gf)
    return rows, X, gid, off, lens, side_ok, plab, prk


def select_classes(a, gid, side_ok, plab, hd):
    """Training games and their class index.  -> (tri positions, ytr int64, cls_players, isv bool per player)."""
    V = load_val(); isv = np.zeros(int(load_meta()["player"].max()) + 1, bool); isv[V["val_players"]] = True
    if a.all_players: isv[:] = False                      # rank task: every labelled player is a class
    tr = ~isv[plab] & side_ok & ((hd[gid] <= 1) | bool(a.nohsl))
    if a.nfold > 1:
        infold = game_fold(gid, a.nfold) == a.fold; tr &= ~infold; print("game fold", a.fold, "of", a.nfold, "excluded:", int(infold.sum()), flush=True)
    up, inv, c_ = np.unique(plab[tr], return_inverse=True, return_counts=True); ok = c_[inv] >= a.minp
    tri = np.flatnonzero(tr)[ok]; ytr = np.unique(inv[ok], return_inverse=True)[1].astype(np.int64); cls_players = np.unique(plab[tri])
    assert not isv[plab[tri]].any()
    return tri, ytr, cls_players, isv


def hsl_normaliser(X, tri, off, lens):
    """mu / sd [30] of the HumanSL numbers over the rows of the first 4000 training games (zeros / ones without HumanSL numbers)."""
    if X.shape[1] != 30: return np.zeros(30, np.float32), np.ones(30, np.float32)
    rows = np.concatenate([np.arange(off[g], off[g] + lens[g]) for g in tri[:4000]]); xs = X[np.sort(rows)].astype(np.float32)
    return xs.mean(0), xs.std(0) + 1e-3


def make_optimizer(a, net, W, steps):
    """AdamW (lr, wd) on all parameters, or Muon on the 2-D block weights + out.weight (q / k / v orthogonalised separately) with AdamW on the
    rest; OneCycle schedules (Muon: no momentum cycling).  Muon weight decay = wd * lr / muon_lr (same per-step decay as AdamW)."""
    if a.optim == "adamw":
        opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=a.lr, weight_decay=a.wd)
        return opt, torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=PCT_START)
    MU = [p for n_, p in net.named_parameters() if p.ndim == 2 and (n_.startswith("blocks.") or n_ == "out.weight")]
    for n_, p in net.named_parameters():
        if n_.endswith("qkv.weight"): p._mu_split = 3
    ids = {id(p) for p in MU}; AD = [p for p in net.parameters() if id(p) not in ids] + [W]; mwd = a.wd * a.lr / a.muon_lr
    oa = torch.optim.AdamW(AD, lr=a.lr, weight_decay=a.wd); om = Muon(MU, lr=a.muon_lr, momentum=MUON_MOMENTUM, weight_decay=mwd)
    sch = Both(torch.optim.lr_scheduler.OneCycleLR(oa, a.lr, total_steps=steps, pct_start=PCT_START),
               torch.optim.lr_scheduler.OneCycleLR(om, a.muon_lr, total_steps=steps, pct_start=PCT_START, cycle_momentum=False))
    print("optim muon: Muon", len(MU), "tensors", round(sum(p.numel() for p in MU) / 1e6, 2), "M | AdamW", len(AD), "tensors",
          round(sum(p.numel() for p in AD) / 1e6, 2), "M | muon lr", a.muon_lr, "wd", round(mwd, 6), "mom", MUON_MOMENTUM, flush=True)
    return Both(oa, om), sch


def main(argv=None):
    a = parse_args(argv); torch.manual_seed(a.seed); L = a.L; t0 = time.time(); dev = a.device; cuda = torch.device(dev).type == "cuda"
    cap_vram(dev, a.vram)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.set_num_threads(a.threads)
    m = load_meta(); hd = m["hd"]
    rows, X, gid, off, lens, side_ok, plab, prk = build_rows(a, m, L)
    print("games", len(gid), "rows", rows.R, "side_ok", round(float(side_ok.mean()), 4), "load s", round(time.time() - t0), flush=True)
    tri, ytr, cls_players, isv = select_classes(a, gid, side_ok, plab, hd); ncls = len(cls_players)
    mu, sd = hsl_normaliser(X, tri, off, lens)
    print("train games", len(tri), "players", ncls, flush=True)
    rank_g = torch.from_numpy(prk)

    A = vars(a); A.update(gdim=int(rows.gf.shape[1]) if rows.gf is not None else 0, extras=1, colin=1)   # stored in the checkpoint
    net = HSL3Net(model_config(A), mu, sd, NPAT3).to(dev); W = nn.Parameter(torch.randn(ncls, a.emb, device=dev) * 0.05)
    print("params M", round(sum(p.numel() for p in net.parameters()) / 1e6, 2), flush=True)
    spe = len(tri) // a.bs; steps = a.epochs * spe
    opt, sch = make_optimizer(a, net, W, steps)
    ep0 = 0
    if a.resume and os.path.exists(resolve(a.resume)):
        ck = torch.load(resolve(a.resume), map_location="cpu", weights_only=False)
        if ck.get("opt") is not None and ck.get("ncls") == ncls:
            net.load_state_dict(ck["model"]); W.data.copy_(ck["W"].to(dev)); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"]); ep0 = ck["epoch"]; print("resumed at epoch", ep0, flush=True)
    tri_t = torch.from_numpy(tri); y_t = torch.from_numpy(ytr); use_gf = rows.gf is not None

    def valid_mask(n, Lb):
        v = torch.arange(Lb, device=dev)[None] < n[:, None]
        if a.moves_drop > 0: v = (v & (torch.rand(len(n), Lb, device=dev) > a.moves_drop)) | (torch.arange(Lb, device=dev)[None] == 0)
        return v

    def producer(q, perm):      # CPU gather of the batches of one epoch in a background thread
        for i in range(spe):
            pos = perm[i * a.bs:(i + 1) * a.bs]; gi = tri_t[pos]; x, I_, n, c, h, gf = rows.fetch(gi)
            if cuda: x, I_ = x.pin_memory(), I_.pin_memory()
            q.put((x, I_, n, c, h, y_t[pos], rank_g[gi]) + ((gf,) if use_gf else ()))
        q.put(None)

    def save(ep):
        if a.save:
            sp = ensure_parent(resolve(a.save))
            torch.save(dict(model=net.state_dict(), W=W.detach().cpu(), opt=opt.state_dict(), sch=sch.state_dict(), epoch=ep, mu=mu, sd=sd, args=A, ncls=ncls,
                            cls_players=cls_players, npat3=NPAT3), sp + ".tmp"); os.replace(sp + ".tmp", sp)

    for ep in range(ep0, a.epochs):
        net.train(); perm = torch.from_numpy(np.random.default_rng(a.seed * 1000 + ep).permutation(len(tri))); q = queue.Queue(maxsize=8)
        th = threading.Thread(target=producer, args=(q, perm), daemon=True); th.start()
        tot = acc = racc = nb = 0
        while True:
            b = q.get()
            if b is None: break
            b = [v.to(dev, non_blocking=True) for v in b]; x, I_, n, c, h, y, yr = b[:7]; gf = b[7] if use_gf else None
            with autocast(dev): e, r = net(x, I_, valid_mask(n, x.shape[1]), c, h, gf)
            cos = e @ F.normalize(W, dim=-1).T
            loss = F.cross_entropy(a.scale * cos, y) + a.rankw * F.cross_entropy(r, yr)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            if sch.last_epoch < steps - 1: sch.step()
            nb += 1
            if ep == ep0 and nb in (100, 500, 1500): print(f"  step {nb} loss {loss.item():.3f}", flush=True)
            if nb % LOG_EVERY == 0: tot += loss.item(); acc += (cos.argmax(1) == y).float().mean().item(); racc += (r.argmax(1) == yr).float().mean().item()
        k = max(nb // LOG_EVERY, 1); print(f"epoch {ep} loss {tot / k:.3f} id-acc {acc / k:.3f} rank-acc {racc / k:.3f} {time.time() - t0:.0f}s", flush=True); save(ep + 1)

    res = {}; vi = np.flatnonzero(isv[plab])
    if len(vi): E, RL = embed_rows(net, rows, vi, dev, a.emb); res.update(games=gid[vi], emb=E, rank_logp=RL)
    np.savez(ensure_parent(resolve(a.out)), **res)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else 0.0
    print("saved", {k: v.shape for k, v in res.items()}, "peak VRAM GB", peak, "total", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
