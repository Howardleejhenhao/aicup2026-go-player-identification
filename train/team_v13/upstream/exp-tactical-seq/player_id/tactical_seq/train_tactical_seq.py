#!/usr/bin/env python3
"""Two-Phase Apple M4 MPS Trainer for TacticalSeqNet (Pure FP32, Exact Centroid W Warm-Start, EMA).

Phase 1 (epochs 1..phase1_ep):
  - Pure 2x Cross-Color PK SupCon + Set-SupCon + Aux 10-Class Go Rank (zero random-W destruction!).
  - Rapidly builds a crisp, color-invariant metric manifold!
Centroid Warm-Start (after phase1_ep):
  - Computes exact normalized player-centroid prototypes W[p] from up to 8 games/player (~55k games, ~12s on MPS!).
Phase 2 (epochs phase1_ep+1..epochs):
  - CosFace (s=24, m=0.15) + Set-Prototype CosFace + 2x Cross-Color PK SupCon + Aux Rank + EMA!
  - Immediately sharpens inter-player margins on top of the exact warm-started prototypes!
"""
import os
import sys
import copy
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(WORKTREE, "..", ".."))

for p in (
    os.path.join(WORKTREE, "player_id"),
    os.path.join(WORKTREE, "player_id", "stylometry"),
    THIS_DIR,
):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_seq as ES
import model_tactical_seq as M
import scorers as SC
from scale_full import build_pools_custom, _quick_rr


def _build_pk_tables(ptr, tr_scol):
    up, inv, cnt = np.unique(ptr, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 4
    idx_ok = np.flatnonzero(ok)
    y_all = np.unique(inv[ok], return_inverse=True)[1].astype(np.int64)
    ncls = int(y_all.max()) + 1

    def _flat(mask_sel):
        sel_pos = idx_ok[mask_sel]
        sel_y = y_all[mask_sel]
        o = np.argsort(sel_y, kind="stable")
        pos_s = sel_pos[o].astype(np.int64)
        y_s = sel_y[o]
        st = np.zeros(ncls, np.int64)
        cn = np.zeros(ncls, np.int64)
        if len(y_s) > 0:
            u, s_i, c_i = np.unique(y_s, return_index=True, return_counts=True)
            st[u] = s_i
            cn[u] = c_i
        return pos_s, st, cn

    c_ok = tr_scol[idx_ok]
    B_pos, B_st, B_cn = _flat(c_ok == 0)
    W_pos, W_st, W_cn = _flat(c_ok == 1)
    A_pos, A_st, A_cn = _flat(np.ones(len(idx_ok), bool))
    has_both = (B_cn > 0) & (W_cn > 0)
    return dict(
        ncls=ncls,
        idx_ok=idx_ok,
        y_all=y_all,
        B_pos=B_pos, B_st=B_st, B_cn_safe=np.maximum(B_cn, 1),
        W_pos=W_pos, W_st=W_st, W_cn_safe=np.maximum(W_cn, 1),
        A_pos=A_pos, A_st=A_st, A_cn=A_cn,
        has_both=has_both,
    )


def _sample_pk_batch(tbl, rng, P, K):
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
def embed_dataset(net, u16, u8, vlen, scol, hd, dev, batch_size=512):
    net.eval()
    N = len(vlen)
    out = np.empty((N, 256), np.float32)
    hd_f = (hd > 0).astype(np.float32)
    for i in range(0, N, batch_size):
        j = min(i + batch_size, N)
        tu16 = torch.from_numpy(u16[i:j].astype(np.int32)).to(dev)
        tu8 = torch.from_numpy(u8[i:j]).to(dev)
        tvl = torch.from_numpy(vlen[i:j].astype(np.int64)).to(dev)
        tsc = torch.from_numpy(scol[i:j].astype(np.int64)).to(dev)
        thd = torch.from_numpy(hd_f[i:j]).to(dev)
        e = net(tu16, tu8, tvl, tsc, thd)
        out[i:j] = e.float().cpu().numpy()
    return out


@torch.no_grad()
def warmstart_class_centroids(net, tbl, tr_u16, tr_u8, tr_vlen, tr_scol, tr_hd, dev, max_per_cls=8):
    """Compute exact L2-normalized player centroid W[p] for all ncls players (~12s on MPS)."""
    ncls = tbl["ncls"]
    sel_idx = []
    sel_y = []
    for p in range(ncls):
        st = tbl["A_st"][p]
        cn = int(tbl["A_cn"][p])
        take = min(cn, max_per_cls)
        if cn <= max_per_cls:
            gs = tbl["A_pos"][st:st + cn]
        else:
            step = cn / take
            gs = tbl["A_pos"][st + (np.arange(take) * step).astype(np.int64)]
        sel_idx.append(gs)
        sel_y.append(np.full(len(gs), p, np.int64))
    sel_idx = np.concatenate(sel_idx)
    sel_y = np.concatenate(sel_y)

    E = embed_dataset(
        net, tr_u16[sel_idx], tr_u8[sel_idx], tr_vlen[sel_idx],
        tr_scol[sel_idx], tr_hd[sel_idx], dev, batch_size=512,
    )
    W_sum = np.zeros((ncls, 256), np.float32)
    np.add.at(W_sum, sel_y, E)
    nrm = np.linalg.norm(W_sum, axis=1, keepdims=True)
    W_norm = W_sum / np.maximum(nrm, 1e-6)
    return torch.from_numpy(W_norm).to(dev)


def quick_eval_s31(E_val, val_scol, pools_s31, g2r_val, n_pools=2):
    E = SC.l2_rows_dense(E_val)
    r_c, r_b = [], []
    lam = 0.5
    for p in pools_s31[:n_pools]:
        cidx = np.stack([g2r_val[c] for c in p["cand"]])
        q_r = [g2r_val[q] for q in p["q"]]
        Eg_c = E[cidx]
        c_scol = val_scol[cidx]
        qg = np.concatenate(q_r)
        cnt = np.array([len(x) for x in q_r], np.int32)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        Eq = E[qg]
        mu_e = Eg_c.mean(1)
        cent = SC.l2_rows_dense(mu_e)
        Sc = SC.zrow(np.add.reduceat(Eq @ cent.T, off, axis=0) / cnt[:, None])
        r_c.append(_quick_rr(Sc, p["ans"]))

        sub_c = {}
        for col in (0, 1):
            m = (c_scol == col).astype(np.float32)
            n_col = m.sum(1, keepdims=True)
            s_col = (Eg_c * m[:, :, None]).sum(1)
            sub_c[col] = SC.l2_rows_dense((s_col + lam * mu_e) / (n_col + lam))
        cent_bal = SC.l2_rows_dense(0.5 * sub_c[0] + 0.5 * sub_c[1])
        Sb = SC.zrow(np.add.reduceat(Eq @ cent_bal.T, off, axis=0) / cnt[:, None])
        r_b.append(_quick_rr(Sb, p["ans"]))
    return float(np.mean(r_c)), float(np.mean(r_b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="conv_tf", choices=["conv_tf", "conv_tf_inv", "ecapa_tf"])
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--phase1_ep", type=int, default=5)
    ap.add_argument("--steps_per_ep", type=int, default=150)
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--cross_w", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--scale", type=float, default=24.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume_ckpt", default="", help="Optional .pt checkpoint to resume weights into Phase 2")
    ap.add_argument("--cache_dir", default=os.path.join(REPO_ROOT, "work/.cache/exp-tactical-seq"))
    ap.add_argument("--proc_dir", default=os.path.join(REPO_ROOT, "work/.cache/exp-stylometry/data/proc"))
    args = ap.parse_args()

    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

    tag = args.tag or f"{args.arch}_d{args.d_model}_s{args.seed}"
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    say(f"Loading sequence caches for {tag} on {dev} (Pure FP32)...")
    tr_u16 = np.load(os.path.join(args.cache_dir, "tr_u16.npy"))
    tr_u8 = np.load(os.path.join(args.cache_dir, "tr_u8.npy"))
    tr_meta = np.load(os.path.join(args.cache_dir, "tr_meta.npz"))
    tr_games = tr_meta["tr_games"]
    tr_vlen = tr_meta["vlen"]
    tr_player = tr_meta["player"]
    tr_scol = tr_meta["scol"]
    tr_hd = tr_meta["hd"]
    tr_hd_f = (tr_hd > 0).astype(np.float32)

    meta_all = np.load(os.path.join(args.proc_dir, "meta.npz"))
    player_all = meta_all["player"]
    tr_rank = meta_all["rank"][tr_games].astype(np.int64)

    val_u16 = np.load(os.path.join(args.cache_dir, "val_u16.npy"))
    val_u8 = np.load(os.path.join(args.cache_dir, "val_u8.npy"))
    val_meta = np.load(os.path.join(args.cache_dir, "val_meta.npz"))
    val_games = val_meta["val_games"]
    val_vlen = val_meta["vlen"]
    val_scol = val_meta["scol"]
    val_hd = val_meta["hd"]

    test_u16 = np.load(os.path.join(args.cache_dir, "test_u16.npy"))
    test_u8 = np.load(os.path.join(args.cache_dir, "test_u8.npy"))
    test_meta = np.load(os.path.join(args.cache_dir, "test_meta.npz"))
    test_vlen = test_meta["vlen"]
    test_scol = test_meta["scol"]
    test_hd = test_meta["hd"]

    g2r_val = np.full(len(player_all), -1, np.int32)
    g2r_val[val_games] = np.arange(len(val_games), dtype=np.int32)
    pools_s31 = build_pools_custom(val_games, player_all, 31, reps=8, nq=500, maxcand=400, max_mult=0)
    mon_games = np.unique(np.concatenate([np.concatenate(p["cand"] + p["q"]) for p in pools_s31[:2]]))
    mon_rows = g2r_val[mon_games]

    assert len(set(val_meta["player"].tolist()) & set(tr_player.tolist())) == 0, "LEAKAGE!"
    assert int(tr_u16[:, :, 0].max()) < ES.VOC_P3_EXACT, "OOB p3_exact!"

    tbl = _build_pk_tables(tr_player, tr_scol)
    ncls = tbl["ncls"]
    say(f"PK tables ready: N_tr={len(tr_vlen)}, ncls={ncls} (>=4 games), both_colors={tbl['has_both'].sum()}/{ncls}")

    use_scol = (args.arch == "conv_tf")
    net = M.build_model(arch=args.arch, d_model=args.d_model, emb_dim=256, use_scol=use_scol).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    say(f"Built {args.arch} (d={args.d_model}, use_scol={use_scol}): {n_params/1e6:.2f}M params")

    W = nn.Parameter(torch.zeros(ncls, 256, device=dev))

    emb_params, dec_params, nodec_params = [], [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("inp.e"):
            emb_params.append(p)
        elif p.ndim >= 2:
            dec_params.append(p)
        else:
            nodec_params.append(p)

    opt = torch.optim.AdamW([
        {"params": emb_params, "lr": args.lr * 1.2, "weight_decay": 0.0},
        {"params": dec_params, "lr": args.lr, "weight_decay": 1.5e-2},
        {"params": nodec_params, "lr": args.lr, "weight_decay": 0.0},
    ], betas=(0.9, 0.98))
    opt_W = None

    total_steps = args.epochs * args.steps_per_ep
    warmup_steps = 80

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    if args.resume_ckpt:
        ck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"], strict=True)
        say(f"Resumed weights from {args.resume_ckpt} (prev best_ep={ck.get('best_ep')}, s31_bal={ck.get('s31_bal', ck.get('s31_bal_2p'))})")

    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    ema_decay = 0.992

    ckpt_dir = os.path.join(args.cache_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_bal = -1.0
    best_ep = -1
    best_state = None
    history = []

    eye = torch.eye(args.P * args.K, device=dev, dtype=torch.bool)
    gstep = 0

    for ep in range(1, args.epochs + 1):
        # Exact centroid warm-start of W right before Phase 2!
        if ep == args.phase1_ep + 1:
            t_ws = time.time()
            W_init = warmstart_class_centroids(net, tbl, tr_u16, tr_u8, tr_vlen, tr_scol, tr_hd, dev, max_per_cls=8)
            with torch.no_grad():
                W.copy_(W_init)
            opt_W = torch.optim.Adam([W], lr=args.lr * 1.5)
            say(f"  [WARM-START] Exact player-centroid W[{ncls}, 256] initialized in {time.time()-t_ws:.1f}s! Starting Phase 2 (CosFace + 2x Cross-Color SupCon)...")

        net.train()
        ep_t0 = time.time()
        l_cf_sum = l_sc_sum = l_set_sum = l_rk_sum = l_adv_sum = 0.0
        in_p2 = ep > args.phase1_ep
        cur_margin = (args.margin if args.resume_ckpt else args.margin * min(1.0, (ep - args.phase1_ep) / 2.0)) if in_p2 else 0.0

        for _ in range(args.steps_per_ep):
            gi, yb_np = _sample_pk_batch(tbl, rng, args.P, args.K)
            tu16 = torch.from_numpy(tr_u16[gi].astype(np.int32)).to(dev)
            tu8 = torch.from_numpy(tr_u8[gi]).to(dev)
            tvl = torch.from_numpy(tr_vlen[gi].astype(np.int64)).to(dev)
            tsc = torch.from_numpy(tr_scol[gi].astype(np.int64)).to(dev)
            thd = torch.from_numpy(tr_hd_f[gi]).to(dev)
            yb = torch.from_numpy(yb_np).to(dev)
            yr = torch.from_numpy(tr_rank[gi]).to(dev)

            e, rank_lg, col_lg = net(tu16, tu8, tvl, tsc, thd, return_aux=True)

            # Loss 1: 2x Cross-Color PK SupCon (active every step!)
            sim = (e @ e.T) * 16.0
            sim = sim.masked_fill(eye, -1e4)
            lp = sim.log_softmax(dim=1)
            same_p = (yb[:, None] == yb[None, :]) & (~eye)
            diff_c = tsc[:, None] != tsc[None, :]
            wt = torch.where(same_p & diff_c, args.cross_w, torch.where(same_p, 1.0, 0.0))
            denom = wt.sum(1).clamp(min=1e-6)
            valid = wt.sum(1) > 0
            loss_sc = (-(lp * wt).sum(1) / denom)[valid].mean()

            # Loss 2: Auxiliary 10-Class Go Rank CE
            loss_rk = F.cross_entropy(rank_lg, yr, label_smoothing=0.05)

            loss = 1.5 * loss_sc + 0.5 * loss_rk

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

                loss = loss + 0.65 * loss_cf + 0.35 * loss_set
                l_cf_sum += float(loss_cf.item())
                l_set_sum += float(loss_set.item())

            if col_lg is not None:
                loss_adv = F.cross_entropy(col_lg, tsc)
                loss = loss + 0.20 * loss_adv
                l_adv_sum += float(loss_adv.item())

            opt.zero_grad(set_to_none=True)
            if opt_W is not None:
                opt_W.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            if opt_W is not None:
                # Sync W lr decay with backbone schedule
                for pg in opt_W.param_groups:
                    pg["lr"] = opt.param_groups[1]["lr"] * 1.5
                opt_W.step()
            sch.step()
            gstep += 1

            if args.resume_ckpt or gstep >= 150:
                d_cur = ema_decay if args.resume_ckpt else min(ema_decay, 1.0 - 1.0 / (gstep - 120))
                with torch.no_grad():
                    for pe, p in zip(ema_net.parameters(), net.parameters()):
                        pe.lerp_(p, 1.0 - d_cur)
                    for be, b in zip(ema_net.buffers(), net.buffers()):
                        be.copy_(b)
            elif gstep == 149:
                ema_net.load_state_dict(net.state_dict())

            l_sc_sum += float(loss_sc.item())
            l_rk_sum += float(loss_rk.item())

        ep_dt = time.time() - ep_t0
        n_st = float(args.steps_per_ep)
        msg = f"[ep {ep:2d}/{args.epochs} {'P2' if in_p2 else 'P1'}] sc={l_sc_sum/n_st:.3f} rk={l_rk_sum/n_st:.3f}"
        if in_p2:
            msg += f" cf={l_cf_sum/n_st:.3f} set={l_set_sum/n_st:.3f} m={cur_margin:.2f}"
        if l_adv_sum > 0:
            msg += f" adv={l_adv_sum/n_st:.3f}"
        msg += f" lr={opt.param_groups[1]['lr']:.2e} ({ep_dt:.1f}s)"

        rec = dict(ep=ep, phase=(2 if in_p2 else 1), sc=l_sc_sum / n_st, rk=l_rk_sum / n_st, cf=l_cf_sum / n_st, dt=ep_dt)
        if ep % 2 == 0 or ep == args.epochs or ep == 1 or ep == args.phase1_ep:
            eval_m = ema_net if (args.resume_ckpt or ep >= 3) else net
            E_sub = embed_dataset(eval_m, val_u16[mon_rows], val_u8[mon_rows], val_vlen[mon_rows], val_scol[mon_rows], val_hd[mon_rows], dev)
            E_val_tmp = np.zeros((len(val_vlen), 256), np.float32)
            E_val_tmp[mon_rows] = E_sub
            rc, rb = quick_eval_s31(E_val_tmp, val_scol, pools_s31, g2r_val, n_pools=2)
            msg += f" | s31(2p): cent={rc:.4f} bal_l2={rb:.4f}"
            rec["s31_cent"] = rc
            rec["s31_bal"] = rb
            if rb > best_bal:
                best_bal = rb
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
                torch.save(dict(state_dict=best_state, args=vars(args), best_ep=best_ep, s31_bal_2p=best_bal), os.path.join(ckpt_dir, f"{tag}.pt"))
                msg += " *BEST*"
        say(msg)
        history.append(rec)

    assert best_state is not None
    ema_net.load_state_dict(best_state)
    ema_net.to(dev).eval()
    say(f"Exporting deterministic float32 embeddings from best_ep={best_ep} (s31_2p bal_l2={best_bal:.4f})...")
    E_val = embed_dataset(ema_net, val_u16, val_u8, val_vlen, val_scol, val_hd, dev)
    E_test = embed_dataset(ema_net, test_u16, test_u8, test_vlen, test_scol, test_hd, dev)
    assert np.isfinite(E_val).all() and np.isfinite(E_test).all(), "NaN/Inf in embeddings!"

    rc8, rb8 = quick_eval_s31(E_val, val_scol, pools_s31, g2r_val, n_pools=8)
    say(f"FINAL [{tag}] s31 (all 8 pools): cent={rc8:.4f} | bal_l2={rb8:.4f}")

    emb_path = os.path.join(args.cache_dir, f"emb_{tag}.npz")
    np.savez(
        emb_path,
        E_val=E_val.astype(np.float32),
        E_test=E_test.astype(np.float32),
        arch=args.arch,
        d_model=args.d_model,
        seed=args.seed,
        best_ep=best_ep,
        s31_cent=rc8,
        s31_bal=rb8,
    )
    ckpt_path = os.path.join(ckpt_dir, f"{tag}.pt")
    torch.save(dict(state_dict=best_state, args=vars(args), best_ep=best_ep, s31_cent=rc8, s31_bal=rb8, history=history), ckpt_path)
    say(f"Saved embeddings -> {emb_path} & ckpt -> {ckpt_path}")


if __name__ == "__main__":
    main()
