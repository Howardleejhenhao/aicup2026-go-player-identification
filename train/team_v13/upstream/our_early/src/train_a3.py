#!/usr/bin/env python3
"""Architecture A, large-scale version -- throughput-optimised copy of train_a2.py (same model, objective, sampling, schedule,
checkpoint format; resumes train_a2 checkpoints and vice versa).

Changes vs train_a2.py (speed only):
  * model_a_fast.Net with nopad=True for training batches (they are cut to their shortest game, so never padded): removes a
    GPU->CPU sync per step.
  * torch.compile(dynamic=True) of forward + loss (--compile 1); evaluation keeps the eager module (padded batches + mask).
  * fused AdamW (--fused 1); the optimizer state of an old checkpoint is converted on load.
  * pinned host memory + non_blocking copies for the per-step batch tensors.
  * torch.set_num_threads(--threads) to keep the CPU share bounded (run_a_large_fast.sh also pins cores with taskset).
"""
import argparse, os, time, math, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import load_train, load_val, padded, evaluate, Logger, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="A_large"); ap.add_argument("--minutes", type=float, default=55)
ap.add_argument("--d", type=int, default=320); ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--heads", type=int, default=8); ap.add_argument("--L", type=int, default=300)
ap.add_argument("--bs", type=int, default=192); ap.add_argument("--lr", type=float, default=6e-4)
ap.add_argument("--eval_every", type=float, default=15); ap.add_argument("--emb", type=int, default=256)
ap.add_argument("--all", action="store_true", help="train on all players (no validation hold-out)")
ap.add_argument("--drop", type=float, default=0.1); ap.add_argument("--supcon", type=float, default=0.5); ap.add_argument("--tau", type=float, default=0.07)
ap.add_argument("--vram_gb", type=float, default=4.5, help="hard cap; exceeding it raises OOM instead of spilling into system RAM")
ap.add_argument("--compile", type=int, default=1); ap.add_argument("--fused", type=int, default=1); ap.add_argument("--threads", type=int, default=16)
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.cuda.set_per_process_memory_fraction(args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dev = "cuda"; log = Logger(args.run)

D = load_train(); V = load_val()
train_games = np.arange(len(D["rank"])) if args.all else V["train_games"]
val_games = V["val_games"]
seq_tr = torch.from_numpy(padded(D["moves"], D["offs"], train_games, args.L).astype(np.int16))
seq_va = torch.from_numpy(padded(D["moves"], D["offs"], val_games, args.L).astype(np.int16))
pl_tr = D["player"][train_games]; uniq, pl_idx = np.unique(pl_tr, return_inverse=True)
n_cls = len(uniq)
meta = lambda g: (torch.from_numpy(D["scol"][g].astype(np.int64)), torch.from_numpy(np.clip(D["hd"][g], 0, 9).astype(np.int64)))
col_tr, hd_tr = meta(train_games); col_va, hd_va = meta(val_games)
y_rank = torch.from_numpy(D["rank"][train_games].astype(np.int64)); y_pl = torch.from_numpy(pl_idx.astype(np.int64))
cnt = np.bincount(pl_idx)
# batches are built from pairs: pick a player (prob ~ sqrt(#games), needs >= 2 games), then two of that player's games
gorder = torch.from_numpy(np.argsort(pl_idx, kind="stable")); gstart = torch.from_numpy(np.concatenate([[0], np.cumsum(cnt)]))
tcnt = torch.from_numpy(cnt); wp = torch.from_numpy(np.where(cnt >= 2, cnt ** 0.5, 0.0).astype(np.float32))
len_tr = torch.from_numpy(np.minimum(np.diff(D["offs"])[train_games], args.L).astype(np.int64))
queue = []
print("train games", len(train_games), "players", n_cls, "val games", len(val_games), flush=True)


from model_a_fast import Net


net = Net(args.d, args.layers, args.heads, args.L, args.emb, n_cls, args.drop).to(dev)
print("params M", sum(p.numel() for p in net.parameters()) / 1e6, flush=True)
dec = [p for n, p in net.named_parameters() if p.ndim >= 2 and n != "W"]; nodec = [p for n, p in net.named_parameters() if p.ndim < 2 or n == "W"]
opt = torch.optim.AdamW([{"params": dec, "weight_decay": 0.05}, {"params": nodec, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98),
                        **({"fused": True} if args.fused else {}))


def opt_to_fused():
    """load_state_dict copies the saved param_group flags (fused=None from train_a2); re-enable fused and move 'step' to GPU."""
    if not args.fused:
        return
    for g in opt.param_groups:
        g["fused"] = True; g["foreach"] = None
    for st in opt.state.values():
        if "step" in st:
            st["step"] = st["step"].to(dev, torch.float32)
S, M = 32.0, 0.25


@torch.no_grad()
def run_eval():
    net.eval(); lp, em = [], []
    for i in range(0, len(val_games), 256):
        sl = slice(i, i + 256)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r, e = net(seq_va[sl].to(dev), col_va[sl].to(dev), hd_va[sl].to(dev))
        lp.append(F.log_softmax(r.float(), -1).cpu().numpy()); em.append(e.cpu().numpy())
    net.train()
    lp, em = np.concatenate(lp), np.concatenate(em)
    gidx = {int(g): i for i, g in enumerate(val_games)}
    return evaluate(V, gidx, lp, em), lp, em


budget = args.minutes * 60; step = 0; next_eval = args.eval_every * 60; done = 0.0
ema = None; CK = os.path.join(log.dir, "ckpt.pt")
if os.path.exists(CK):                       # resume after an interruption
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); opt_to_fused(); step = ck["step"]; done = ck["elapsed"]
    next_eval = (done // (args.eval_every * 60) + 1) * args.eval_every * 60
    print("resumed at step", step, "elapsed min", round(done / 60, 1), flush=True)
t0 = time.time() - done


def losses(seq, pc, hd, yr, yp):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        r, e = net(seq, pc, hd, nopad=True)
    cos = e @ F.normalize(net.W, dim=-1).t()
    logits = S * (cos - M * F.one_hot(yp, n_cls))
    l_rank = F.cross_entropy(r.float(), yr, label_smoothing=0.05); l_id = F.cross_entropy(logits, yp)
    sim = e @ e.t() / args.tau; sim.fill_diagonal_(-1e4)
    same = (yp[:, None] == yp[None, :]); same.fill_diagonal_(False)
    l_sc = -(torch.log_softmax(sim, 1) * same).sum(1).div(same.sum(1).clamp(min=1)).mean()
    return l_rank + l_id + args.supcon * l_sc, l_rank, l_id, l_sc


step_losses = torch.compile(losses, dynamic=True) if args.compile else losses


def save_ckpt():
    osd = opt.state_dict()
    for g in osd["param_groups"]:          # store plain-AdamW flags so train_a2.py can still resume this checkpoint
        g["fused"] = None; g["foreach"] = None
    torch.save({"model": net.state_dict(), "opt": osd, "step": step, "elapsed": time.time() - t0}, CK + ".tmp"); os.replace(CK + ".tmp", CK)
    torch.save({"model": net.state_dict(), "args": vars(args), "players": uniq}, os.path.join(log.dir, "model.pt"))
while True:
    el = time.time() - t0
    if el >= budget:
        break
    lr = args.lr * min(1.0, (step + 1) / 500) * (0.5 * (1 + math.cos(math.pi * min(1.0, el / budget))) * 0.98 + 0.02)
    for g in opt.param_groups:
        g["lr"] = lr
    if not queue:  # length-bucketed batches: draw 8 batches, sort by game length, split
        pp = torch.multinomial(wp, args.bs * 8, replacement=True)                      # one player per pair
        r1 = (torch.rand(len(pp)) * tcnt[pp]).long(); r2 = (r1 + 1 + (torch.rand(len(pp)) * (tcnt[pp] - 1)).long()) % tcnt[pp]
        g1 = gorder[gstart[pp] + r1]; g2 = gorder[gstart[pp] + r2]
        o = torch.argsort(torch.minimum(len_tr[g1], len_tr[g2]))                         # bucket pairs by length
        half = args.bs // 2
        queue = [torch.cat([g1[o[i * half:(i + 1) * half]], g2[o[i * half:(i + 1) * half]]]) for i in torch.randperm(16).tolist()]
    idx = queue.pop()
    # cut the batch to its shortest game: no padding, so attention needs no mask (fast, low memory)
    seq, pc, hd, yr, yp = (x.pin_memory().to(dev, non_blocking=True)
                           for x in (seq_tr[idx][:, :int(len_tr[idx].min())], col_tr[idx], hd_tr[idx], y_rank[idx], y_pl[idx]))
    loss, l_rank, l_id, l_sc = step_losses(seq, pc, hd, yr, yp)
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    v = np.array([l_rank.item(), l_id.item(), l_sc.item()]) if step % 20 == 0 or ema is None else None
    if v is not None:
        ema = v if ema is None else 0.9 * ema + 0.1 * v
    if step % 1000 == 0 or step in (20, 100, 200):
        log.log(step=step, lr=lr, l_rank=float(ema[0]), l_id=float(ema[1]), l_sc=float(ema[2]), games_seen=step * args.bs,
                mem_gb=torch.cuda.max_memory_allocated() / 2**30, resv_gb=torch.cuda.memory_reserved() / 2**30)
    if time.time() - t0 >= next_eval and not args.all:
        te = time.time(); res, _, _ = run_eval(); log.log(step=step, eval=1, **res); next_eval += args.eval_every * 60
        t0 += time.time() - te; save_ckpt()   # evaluation time is not charged to the training budget
if not args.all:
    res, lp, em = run_eval(); log.log(step=step, eval=1, final=1, **res)
    np.savez_compressed(os.path.join(log.dir, "val_out.npz"), logp=lp, emb=em.astype(np.float16), games=val_games)
torch.save({"model": net.state_dict(), "args": vars(args), "players": uniq}, os.path.join(log.dir, "model.pt"))
print("DONE", flush=True)
