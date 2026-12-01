#!/usr/bin/env python3
"""Two-Phase CUDA Trainer & Deterministic Val/Test Exporter for Track SeqNet3 (RTX 5060).

Features:
  - Zero-leakage training strictly on non-validation players (hard assert val_player_overlap == 0).
  - Phase 1: Pure 2x Cross-Color PK SupCon + Aux 10-Class Go Rank (+ GRL color adversary).
  - Warm-Start: Exact L2-normalized player-centroid prototypes W[p] computed across up to 10 games/player.
  - Phase 2: CosFace (s=24, m=0.18 ramped) + Set-Prototype CosFace + 2x Cross-Color PK SupCon + Aux Rank + EMA.
  - Strictly s31-only 2-pool monitoring (NEVER touches s32!).
  - Exports deterministic FP32 -> float16 embeddings for ALL 41,347 val games and ALL 14,200 pub2/priv2 test games.
  - Respects RTX 5060 safety limits (VRAM < 5.5 GiB, OMP_NUM_THREADS=2, compact /tmp/seqnet3/ < 0.3 GiB).
"""
import os
import sys
import copy
import time
import math
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "2")
torch.set_num_threads(2)
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import features_seq3 as F3
import models_seq3 as M


def l2_rows(E):
    n = np.linalg.norm(E, axis=-1, keepdims=True)
    return E / np.maximum(n, 1e-9)


def zrow(S):
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    return (S - mu) / np.maximum(sd, 1e-6)


def quick_rr(S, ans):
    row = S[np.arange(len(ans)), ans]
    rk = (S > row[:, None]).sum(axis=1) + 1
    return float((1.0 / rk).mean())


def build_s31_monitor_pools(val_games, player_all, n_pools=2):
    """Build deterministic seed=31 validation pseudo-pools for checkpoint selection (NEVER touches s32!)."""
    rng = np.random.default_rng(31)
    by = {}
    for g in val_games:
        by.setdefault(int(player_all[g]), []).append(int(g))
    pls = sorted([p for p, gs in by.items() if len(gs) >= 15])
    pools = []
    for _ in range(n_pools):
        sel = rng.choice(pls, min(400, len(pls)), replace=False)
        cand, extra = [], []
        for p in sel:
            gs = rng.permutation(by[p])
            cand.append(gs[:10])
            extra.append(gs[10:])
        q_list, ans_list = [], []
        for _q in range(500):
            ci = int(rng.integers(0, len(sel)))
            ex = extra[ci]
            sz = int(rng.choice([1, 2, 3, 5], p=[0.40, 0.25, 0.20, 0.15]))
            sz = min(sz, len(ex))
            q_list.append(rng.choice(ex, sz, replace=False))
            ans_list.append(ci)
        pools.append(dict(cand=cand, q=q_list, ans=np.array(ans_list, dtype=np.int32)))
    return pools


def build_pk_tables(ptr, tr_scol, min_games=4):
    up, inv, cnt = np.unique(ptr, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= min_games
    idx_ok = np.flatnonzero(ok)
    y_all = np.unique(inv[ok], return_inverse=True)[1].astype(np.int64)
    ncls = int(y_all.max()) + 1

    def _flat(mask_sel):
        sel_pos = idx_ok[mask_sel]
        sel_y = y_all[mask_sel]
        o = np.argsort(sel_y, kind="stable")
        pos_s = sel_pos[o].astype(np.int64)
        y_s = sel_y[o]
        st = np.zeros(ncls, dtype=np.int64)
        cn = np.zeros(ncls, dtype=np.int64)
        if len(y_s) > 0:
            u, s_i, c_i = np.unique(y_s, return_index=True, return_counts=True)
            st[u] = s_i
            cn[u] = c_i
        return pos_s, st, cn

    c_ok = tr_scol[idx_ok]
    B_pos, B_st, B_cn = _flat(c_ok == 0)
    W_pos, W_st, W_cn = _flat(c_ok == 1)
    A_pos, A_st, A_cn = _flat(np.ones(len(idx_ok), dtype=bool))
    has_both = (B_cn > 0) & (W_cn > 0)
    return dict(
        ncls=ncls, idx_ok=idx_ok, y_all=y_all,
        B_pos=B_pos, B_st=B_st, B_cn_safe=np.maximum(B_cn, 1),
        W_pos=W_pos, W_st=W_st, W_cn_safe=np.maximum(W_cn, 1),
        A_pos=A_pos, A_st=A_st, A_cn=A_cn, has_both=has_both,
    )


def sample_pk_batch(tbl, rng, P, K):
    ps = rng.choice(tbl["ncls"], P, replace=False)
    r = rng.integers(0, 1 << 30, size=(P, K))
    kb = K // 2
    gi_b = tbl["B_pos"][tbl["B_st"][ps, None] + (r[:, :kb] % tbl["B_cn_safe"][ps, None])]
    gi_w = tbl["W_pos"][tbl["W_st"][ps, None] + (r[:, kb:] % tbl["W_cn_safe"][ps, None])]
    gi_bw = np.concatenate([gi_b, gi_w], axis=1)
    gi_a = tbl["A_pos"][tbl["A_st"][ps, None] + (r % tbl["A_cn"][ps, None])]
    gi = np.where(tbl["has_both"][ps, None], gi_bw, gi_a).reshape(-1)
    yb = np.repeat(ps, K).astype(np.int64)
    return gi, yb


@torch.no_grad()
def fit_feature_norm(net, Xa, Aa, Ma, lens, scol, hd, tri, dev, max_games=25000, bs=512):
    """Compute exact per-channel mean & std on non-val training games only."""
    net.eval()
    rng = np.random.default_rng(12345)
    sel = rng.choice(tri, min(max_games, len(tri)), replace=False)
    n_c = net.stem.fb.n_cont
    s1 = torch.zeros(n_c, dtype=torch.float64, device=dev)
    s2 = torch.zeros(n_c, dtype=torch.float64, device=dev)
    tot = 0
    L = Xa.shape[1]
    pos = torch.arange(L, device=dev).unsqueeze(0)
    for i in range(0, len(sel), bs):
        idx = sel[i:i + bs]
        tx = torch.from_numpy(Xa[idx]).to(dev, non_blocking=True)
        ta = torch.from_numpy(Aa[idx]).to(dev, non_blocking=True)
        tm = torch.from_numpy(Ma[idx]).to(dev, non_blocking=True)
        tv = torch.from_numpy(lens[idx].astype(np.int64)).to(dev, non_blocking=True)
        ts = torch.from_numpy(scol[idx].astype(np.int64)).to(dev, non_blocking=True)
        th = torch.from_numpy((hd[idx] > 0).astype(np.float32)).to(dev, non_blocking=True)
        mask = pos < tv.unsqueeze(1).clamp(min=1)
        cont, *_ = net.stem.fb.extract_raw(tx, ta, tm, ts, th, mask)
        valid_c = cont[mask].double()
        s1 += valid_c.sum(dim=0)
        s2 += (valid_c * valid_c).sum(dim=0)
        tot += int(valid_c.shape[0])
    mu = (s1 / max(1, tot)).float()
    var = (s2 / max(1, tot) - mu.double().pow(2)).clamp(min=1e-6)
    sd = torch.sqrt(var).float().clamp(min=1e-3)
    net.stem.fb.set_norm(mu, sd)
    return mu.cpu().numpy(), sd.cpu().numpy()


@torch.no_grad()
def embed_rows(net, Xa, Aa, Ma, lens, scol, hd, rows, dev, bs=512, use_bf16=False):
    net.eval()
    N = len(rows)
    out = np.empty((N, 256), dtype=np.float32)
    for i in range(0, N, bs):
        idx = rows[i:i + bs]
        tx = torch.from_numpy(Xa[idx]).to(dev, non_blocking=True)
        ta = torch.from_numpy(Aa[idx]).to(dev, non_blocking=True)
        tm = torch.from_numpy(Ma[idx]).to(dev, non_blocking=True)
        tv = torch.from_numpy(lens[idx].astype(np.int64)).to(dev, non_blocking=True)
        ts = torch.from_numpy(scol[idx].astype(np.int64)).to(dev, non_blocking=True)
        th = torch.from_numpy((hd[idx] > 0).astype(np.float32)).to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            e = net(tx, ta, tm, tv, ts, th)
        out[i:i + len(idx)] = e.float().cpu().numpy()
    return out


@torch.no_grad()
def warmstart_centroids(net, tbl, tri, Xa, Aa, Ma, lens, scol, hd, dev, max_per_cls=10):
    ncls = tbl["ncls"]
    sel_pos, sel_y = [], []
    for p in range(ncls):
        st = tbl["A_st"][p]
        cn = int(tbl["A_cn"][p])
        take = min(cn, max_per_cls)
        if cn <= max_per_cls:
            gs = tbl["A_pos"][st:st + cn]
        else:
            step = cn / take
            gs = tbl["A_pos"][st + (np.arange(take) * step).astype(np.int64)]
        sel_pos.append(tri[gs])
        sel_y.append(np.full(len(gs), p, dtype=np.int64))
    sel_rows = np.concatenate(sel_pos)
    sel_y = np.concatenate(sel_y)
    E = embed_rows(net, Xa, Aa, Ma, lens, scol, hd, sel_rows, dev, bs=512, use_bf16=True)
    W_sum = np.zeros((ncls, 256), dtype=np.float32)
    np.add.at(W_sum, sel_y, E)
    W_norm = l2_rows(W_sum)
    return torch.from_numpy(W_norm).to(dev)


def quick_eval_s31(E_val, val_scol, pools_s31, g2r_val):
    E = l2_rows(E_val)
    r_c, r_b = [], []
    lam = 0.5
    for p in pools_s31:
        cidx = np.stack([g2r_val[c] for c in p["cand"]])
        q_r = [g2r_val[q] for q in p["q"]]
        Eg_c = E[cidx]
        c_scol = val_scol[cidx]
        qg = np.concatenate(q_r)
        cnt = np.array([len(x) for x in q_r], dtype=np.int32)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        Eq = E[qg]
        mu_e = Eg_c.mean(1)
        cent = l2_rows(mu_e)
        Sc = zrow(np.add.reduceat(Eq @ cent.T, off, axis=0) / cnt[:, None])
        r_c.append(quick_rr(Sc, p["ans"]))

        sub_c = {}
        for col in (0, 1):
            m = (c_scol == col).astype(np.float32)
            n_col = m.sum(1, keepdims=True)
            s_col = (Eg_c * m[:, :, None]).sum(1)
            sub_c[col] = l2_rows((s_col + lam * mu_e) / (n_col + lam))
        cent_bal = l2_rows(0.5 * sub_c[0] + 0.5 * sub_c[1])
        Sb = zrow(np.add.reduceat(Eq @ cent_bal.T, off, axis=0) / cnt[:, None])
        r_b.append(quick_rr(Sb, p["ans"]))
    return float(np.mean(r_c)), float(np.mean(r_b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["ecapa_conf", "colorinv_grl", "bigru_attn"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_dir", default="/tmp/seqnet3/out")
    ap.add_argument("--root", default=os.environ.get("AICUP_GO_ROOT", "."))
    ap.add_argument("--L", type=int, default=176)
    ap.add_argument("--d_model", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--phase1_ep", type=int, default=4)
    ap.add_argument("--steps_per_ep", type=int, default=750)
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--wd", type=float, default=1.5e-2)
    ap.add_argument("--scale", type=float, default=24.0)
    ap.add_argument("--margin", type=float, default=0.18)
    ap.add_argument("--cross_w", type=float, default=2.0)
    ap.add_argument("--adv_w", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vram_gb", type=float, default=5.5)
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="Fast 1-epoch smoke benchmark")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s] [{args.tag}]", *a, flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 101)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        tot_mem = torch.cuda.get_device_properties(0).total_memory
        frac = min(0.85, (args.vram_gb * (2 ** 30)) / tot_mem)
        torch.cuda.set_per_process_memory_fraction(frac)
        say(f"GPU: {torch.cuda.get_device_name(0)} | VRAM cap={args.vram_gb:.1f} GiB (frac={frac:.2f})")

    sys.path.insert(0, os.path.join(args.root, "src"))
    os.environ["AICUP_GO_ROOT"] = args.root
    from common import load_val, sgf_color
    from testdata import load_test

    sh_dir = os.path.join(args.root, "ext/strength_predict-artifacts/humansl10_target/shard0")
    say(f"Loading HumanSL shard0 (L={args.L})...")
    gid, lens, Xa, Aa, Ma = F3.load_dir(sh_dir, L=args.L, nproc=args.nproc)
    say(f"Loaded shard0: N={len(gid)}, Xa={Xa.shape} ({Xa.nbytes/2**30:.2f} GB)")

    meta = np.load(os.path.join(args.root, "data/proc/meta.npz"))
    player_all = meta["player"]
    rank_all = meta["rank"]
    scol_all = sgf_color(meta["color"], meta["hd"])
    hd_all = meta["hd"]
    n_all = len(rank_all)

    V = load_val()
    isv = np.zeros(int(player_all.max()) + 1, dtype=bool)
    isv[V["val_players"]] = True

    keep = gid < n_all
    pl = player_all[np.minimum(gid, n_all - 1)]
    rk = rank_all[np.minimum(gid, n_all - 1)].astype(np.int64)
    scol = scol_all[np.minimum(gid, n_all - 1)].astype(np.int64)
    hd = hd_all[np.minimum(gid, n_all - 1)].astype(np.int64)

    tr_mask = keep & (~isv[pl])
    vi = np.flatnonzero(keep & isv[pl])
    tri = np.flatnonzero(tr_mask)

    # HARD RED LINE: Zero val-player overlap!
    val_p_set = set(np.unique(V["val_players"]).tolist())
    tr_p_set = set(np.unique(pl[tri]).tolist())
    assert len(val_p_set & tr_p_set) == 0, "LEAKAGE DETECTED: val player in train!"
    assert len(vi) == 41347, f"Expected 41347 val games in shard0, got {len(vi)}"

    tbl = build_pk_tables(pl[tri], scol[tri], min_games=4)
    ncls = tbl["ncls"]
    say(f"Zero-leakage split verified (overlap=0): train_games={len(tri)}, val_games={len(vi)}, "
        f"PK_players={ncls} (both_colors={int(tbl['has_both'].sum())}/{ncls})")

    # Build s31-only monitor pools
    val_games = gid[vi]
    val_scol = scol[vi]
    g2r_val = np.full(n_all, -1, dtype=np.int32)
    g2r_val[val_games] = np.arange(len(val_games), dtype=np.int32)
    pools_s31 = build_s31_monitor_pools(val_games, player_all, n_pools=2)
    mon_g = np.unique(np.concatenate([np.concatenate(p["cand"] + p["q"]) for p in pools_s31]))
    mon_local = g2r_val[mon_g]
    mon_rows_all = vi[mon_local]

    d_arg = args.d_model if args.d_model > 0 else None
    net = M.build_model(args.arch, d_model=d_arg, emb_dim=256, drop=0.10).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    say(f"Built {args.arch}: {n_params/1e6:.2f}M params | n_cont={net.stem.fb.n_cont}")

    mu_np, sd_np = fit_feature_norm(net, Xa, Aa, Ma, lens, scol, hd, tri, dev)
    say(f"Fitted non-val feature norm ({len(mu_np)}d): mu range [{mu_np.min():.2f}, {mu_np.max():.2f}], "
        f"sd range [{sd_np.min():.3f}, {sd_np.max():.2f}]")

    if args.smoke:
        args.epochs = 2
        args.phase1_ep = 1
        args.steps_per_ep = 20

    W = nn.Parameter(torch.zeros(ncls, 256, device=dev))
    dec_p, nodec_p = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name:
            dec_p.append(p)
        else:
            nodec_p.append(p)

    opt = torch.optim.AdamW([
        {"params": dec_p, "lr": args.lr, "weight_decay": args.wd},
        {"params": nodec_p, "lr": args.lr, "weight_decay": 0.0},
    ], betas=(0.9, 0.98))
    opt_W = None

    total_steps = args.epochs * args.steps_per_ep
    warmup_steps = min(200, max(10, total_steps // 20))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    ema_decay = 0.994

    eye = torch.eye(args.P * args.K, device=dev, dtype=torch.bool)
    best_bal = -1.0
    best_ep = -1
    best_state = None
    history = []
    gstep = 0

    for ep in range(1, args.epochs + 1):
        if ep == args.phase1_ep + 1:
            t_ws = time.time()
            W_init = warmstart_centroids(net, tbl, tri, Xa, Aa, Ma, lens, scol, hd, dev, max_per_cls=10)
            with torch.no_grad():
                W.copy_(W_init)
            opt_W = torch.optim.Adam([W], lr=opt.param_groups[0]["lr"] * 1.5)
            say(f"  [WARM-START] Exact player-centroid W[{ncls}, 256] initialized in {time.time()-t_ws:.1f}s!")

        net.train()
        ep_t0 = time.time()
        in_p2 = ep > args.phase1_ep
        cur_margin = (args.margin * min(1.0, (ep - args.phase1_ep) / 2.0)) if in_p2 else 0.0
        l_sc_s = l_rk_s = l_cf_s = l_set_s = l_adv_s = 0.0

        for _ in range(args.steps_per_ep):
            gi_local, yb_np = sample_pk_batch(tbl, rng, args.P, args.K)
            rows = tri[gi_local]
            tx = torch.from_numpy(Xa[rows]).to(dev, non_blocking=True)
            ta = torch.from_numpy(Aa[rows]).to(dev, non_blocking=True)
            tm = torch.from_numpy(Ma[rows]).to(dev, non_blocking=True)
            tv = torch.from_numpy(lens[rows].astype(np.int64)).to(dev, non_blocking=True)
            ts = torch.from_numpy(scol[rows]).to(dev, non_blocking=True)
            th = torch.from_numpy((hd[rows] > 0).astype(np.float32)).to(dev, non_blocking=True)
            yb = torch.from_numpy(yb_np).to(dev, non_blocking=True)
            yr = torch.from_numpy(rk[rows]).to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                e, rk_lg, col_lg = net(tx, ta, tm, tv, ts, th, return_aux=True)

            # Pure FP32 metric losses
            e = e.float()
            sim = (e @ e.T) * 16.0
            sim = sim.masked_fill(eye, -1e4)
            lp = sim.log_softmax(dim=1)
            same_p = (yb[:, None] == yb[None, :]) & (~eye)
            diff_c = ts[:, None] != ts[None, :]
            wt = torch.where(same_p & diff_c, args.cross_w, torch.where(same_p, 1.0, 0.0))
            valid_q = wt.sum(1) > 0
            loss_sc = (-(lp * wt).sum(1) / wt.sum(1).clamp(min=1e-6))[valid_q].mean()
            loss_rk = F.cross_entropy(rk_lg.float(), yr, label_smoothing=0.05)

            if in_p2:
                Wn = F.normalize(W, dim=-1)
                cos = e @ Wn.T
                lg = args.scale * (cos - cur_margin * F.one_hot(yb, ncls).float())
                loss_cf = F.cross_entropy(lg, yb)

                es = F.normalize(e.view(args.P, args.K, 256).mean(dim=1), dim=-1)
                ys = yb.view(args.P, args.K)[:, 0]
                cos_s = es @ Wn.T
                ls = args.scale * (cos_s - cur_margin * F.one_hot(ys, ncls).float())
                loss_set = F.cross_entropy(ls, ys)

                loss = 1.20 * loss_sc + 0.35 * loss_rk + 0.70 * loss_cf + 0.35 * loss_set
                l_cf_s += float(loss_cf.item())
                l_set_s += float(loss_set.item())
            else:
                loss = 1.50 * loss_sc + 0.35 * loss_rk

            if col_lg is not None:
                loss_adv = F.cross_entropy(col_lg.float(), ts)
                loss = loss + args.adv_w * loss_adv
                l_adv_s += float(loss_adv.item())

            opt.zero_grad(set_to_none=True)
            if opt_W is not None:
                opt_W.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            if opt_W is not None:
                for pg in opt_W.param_groups:
                    pg["lr"] = opt.param_groups[0]["lr"] * 1.5
                opt_W.step()
            sch.step()
            gstep += 1

            if gstep >= 150:
                d_cur = min(ema_decay, 1.0 - 1.0 / (gstep - 120))
                with torch.no_grad():
                    for pe, p in zip(ema_net.parameters(), net.parameters()):
                        pe.lerp_(p, 1.0 - d_cur)
                    for be, b in zip(ema_net.buffers(), net.buffers()):
                        be.copy_(b)
            elif gstep == 149:
                ema_net.load_state_dict(net.state_dict())

            l_sc_s += float(loss_sc.item())
            l_rk_s += float(loss_rk.item())

        ep_dt = time.time() - ep_t0
        n_st = float(args.steps_per_ep)
        vram_gb = (torch.cuda.max_memory_allocated() / (2 ** 30)) if dev == "cuda" else 0.0
        msg = f"[ep {ep:2d}/{args.epochs} {'P2' if in_p2 else 'P1'}] sc={l_sc_s/n_st:.3f} rk={l_rk_s/n_st:.3f}"
        if in_p2:
            msg += f" cf={l_cf_s/n_st:.3f} set={l_set_s/n_st:.3f} m={cur_margin:.2f}"
        if l_adv_s > 0:
            msg += f" adv={l_adv_s/n_st:.3f}"
        msg += f" lr={opt.param_groups[0]['lr']:.2e} vram={vram_gb:.2f}G ({ep_dt:.1f}s)"

        rec = dict(ep=ep, phase=(2 if in_p2 else 1), sc=l_sc_s/n_st, rk=l_rk_s/n_st, cf=l_cf_s/n_st, dt=ep_dt, vram_gb=vram_gb)
        if ep % 2 == 0 or ep == 1 or ep == args.phase1_ep or ep == args.epochs:
            eval_m = ema_net if gstep >= 150 else net
            E_sub = embed_rows(eval_m, Xa, Aa, Ma, lens, scol, hd, mon_rows_all, dev, bs=512, use_bf16=True)
            E_val_tmp = np.zeros((len(vi), 256), dtype=np.float32)
            E_val_tmp[mon_local] = E_sub
            rc, rb = quick_eval_s31(E_val_tmp, val_scol, pools_s31, g2r_val)
            msg += f" | s31(2p): cent={rc:.4f} bal_l2={rb:.4f}"
            rec["s31_cent"] = rc
            rec["s31_bal"] = rb
            if rb > best_bal:
                best_bal = rb
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
                torch.save(
                    dict(state_dict=best_state, args=vars(args), best_ep=best_ep, s31_bal_2p=best_bal),
                    os.path.join(args.out_dir, f"{args.tag}.pt"),
                )
                msg += " *BEST*"
        say(msg)
        history.append(rec)

    assert best_state is not None
    ema_net.load_state_dict(best_state)
    torch.backends.cudnn.benchmark = False
    ema_net.to(dev).eval()

    # Deterministic pure-FP32 Val inference (all 41,347 val games)
    say(f"Exporting deterministic FP32 val embeddings from best_ep={best_ep} (s31_2p bal_l2={best_bal:.4f})...")
    E_val = embed_rows(ema_net, Xa, Aa, Ma, lens, scol, hd, vi, dev, bs=512, use_bf16=False)
    assert np.isfinite(E_val).all(), "NaN/Inf in E_val!"
    nrm_err_v = float(np.abs(np.linalg.norm(E_val, axis=1) - 1.0).max())
    assert nrm_err_v < 1e-4, f"Val norm err {nrm_err_v}"
    val_path = os.path.join(args.out_dir, f"{args.tag}_val_emb.npz")
    np.savez(val_path, games=val_games.astype(np.int32), emb=E_val.astype(np.float16))
    say(f"Saved {val_path}: {E_val.shape} (norm_err={nrm_err_v:.2e})")

    # Free shard0 RAM before loading test_parts
    del Xa, Aa, Ma, lens, gid

    # Deterministic pure-FP32 Test inference (all 14,200 pub2/priv2 games)
    T = load_test()
    id2 = [p for p in T["pools"] if p["kind"] == "id2"]
    need = np.unique(np.concatenate([np.concatenate([g for _, g in p["q"]] + p["cand"]) for p in id2]))
    test_parts_dir = os.path.join(args.root, "runs/HSL_final/test_parts")
    tgid, tlens, tX, tA, tM = F3.load_dir(test_parts_dir, L=args.L, games=need, nproc=args.nproc)
    assert len(tgid) == len(need) and np.array_equal(tgid, need), f"Test coverage mismatch: {len(tgid)} vs {len(need)}"
    tscol = T["scol"][tgid].astype(np.int64)
    thd = T["hd"][tgid].astype(np.int64)
    E_test = embed_rows(ema_net, tX, tA, tM, tlens, tscol, thd, np.arange(len(tgid)), dev, bs=512, use_bf16=False)
    assert np.isfinite(E_test).all(), "NaN/Inf in E_test!"
    nrm_err_t = float(np.abs(np.linalg.norm(E_test, axis=1) - 1.0).max())
    assert nrm_err_t < 1e-4, f"Test norm err {nrm_err_t}"
    test_path = os.path.join(args.out_dir, f"{args.tag}_test_emb.npz")
    np.savez(test_path, games=tgid.astype(np.int32), emb=E_test.astype(np.float16))
    say(f"Saved {test_path}: {E_test.shape} (norm_err={nrm_err_t:.2e})")

    meta_out = dict(
        tag=args.tag, arch=args.arch, best_ep=best_ep, s31_bal_2p=best_bal,
        n_params=n_params, total_sec=round(time.time() - t0, 1),
        peak_vram_gb=round((torch.cuda.max_memory_allocated() / (2 ** 30)) if dev == "cuda" else 0.0, 2),
        val_games=int(len(val_games)), test_games=int(len(tgid)),
        history=history,
    )
    with open(os.path.join(args.out_dir, f"{args.tag}_meta.json"), "w") as f:
        json.dump(meta_out, f, indent=2)
    say(f"DONE {args.tag}! total={meta_out['total_sec']}s peak_vram={meta_out['peak_vram_gb']}G")


if __name__ == "__main__":
    main()
