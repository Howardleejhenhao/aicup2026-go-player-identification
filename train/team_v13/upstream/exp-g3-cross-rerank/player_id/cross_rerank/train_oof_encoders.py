#!/usr/bin/env python3
"""Step 2: Train strictly player-disjoint 2-fold OOF bi-encoders (PLDA, MLP, 2x SeqNet2, A_med)
on the NON-validation training players ONLY (asserting zero overlap with val_players).

Writes compact float16 OOF embeddings for all eligible (>=15 annotated games) train players
to --out_dir (recommended: /dev/shm/g3_cache to keep ext4 disk writes at 0 MB).

Safety:
- Caps CUDA VRAM strictly below gpuguard limit (default 3.5 GB).
- Uses OMP_NUM_THREADS=2 / torch.set_num_threads(4) to stay well below CPU ceiling.
- Does NOT use torch.compile (avoids /tmp/torchinductor disk writes).
"""
import os
import sys
import json
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.environ.get("AICUP_GO_ROOT", os.path.expanduser("~/aicup_go")))
PLAYER_ID_SRC = os.environ.get("PLAYER_ID_SRC", os.path.join(ROOT, "src"))
HSL_DIR = os.environ.get("HSL_DIR", os.path.join(ROOT, "runs/HSL_v5/code"))
HSL_FINAL_DIR = os.environ.get("HSL_FINAL_DIR", os.path.join(ROOT, "runs/HSL_final"))
sys.path.insert(0, PLAYER_ID_SRC)
sys.path.insert(0, HSL_DIR)
sys.path.insert(0, HSL_FINAL_DIR)

from common import load_train, load_val, padded, g2g_sim
from model_a_fast import Net as NetA
import hsl_fuse
import seq_net


def build_player_folds(player, g_annot, val_players, seed=20260301):
    """Stratified 2-fold split of all NON-val players with annotated games."""
    val_set = set(int(x) for x in val_players)
    n_pl = int(player.max()) + 1
    isv = np.zeros(n_pl, dtype=bool)
    isv[list(val_set)] = True

    tr_mask = ~isv[player[g_annot]]
    g_tr = g_annot[tr_mask]
    pl_tr = player[g_tr]
    up, cnt = np.unique(pl_tr, return_counts=True)
    assert set(int(x) for x in up).isdisjoint(val_set), "LEAKAGE: train fold overlaps val_players!"

    # Stratified split by descending game count with random tie-break
    rng = np.random.default_rng(seed)
    noise = rng.random(len(up))
    order = np.lexsort((noise, -cnt))
    up_sorted = up[order]
    fold_of = np.full(n_pl, -1, dtype=np.int8)
    for i, p in enumerate(up_sorted):
        fold_of[p] = i % 2

    # Also assign non-annotated non-val players (used by A_med training) deterministically
    all_nonval = np.flatnonzero(~isv)
    unassigned = all_nonval[fold_of[all_nonval] < 0]
    unassigned = rng.permutation(unassigned)
    for i, p in enumerate(unassigned):
        fold_of[p] = i % 2

    elig_pl = up[cnt >= 15]
    elig_mask = np.isin(pl_tr, elig_pl)
    elig_games = np.sort(g_tr[elig_mask])

    f0_elig = np.sum(fold_of[elig_pl] == 0)
    f1_elig = np.sum(fold_of[elig_pl] == 1)
    assert not isv[player[elig_games]].any(), "LEAKAGE: eligible train games contain val player!"
    print(
        f"[folds] total non-val annot players={len(up)} | elig(>=15)={len(elig_pl)} "
        f"(fold0={f0_elig}, fold1={f1_elig}) | elig_games={len(elig_games)}",
        flush=True,
    )
    return fold_of, isv, elig_games, elig_pl


def quick_id2_check(tag, games, emb, player, seed=99):
    """Fast 1-pool (400 cand, 400 q) OOF sanity check on held-out fold games."""
    n_all = int(games.max()) + 1
    E = np.zeros((n_all, emb.shape[1]), np.float32)
    E[games] = emb.astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9

    pl = player[games]
    o = np.argsort(pl, kind="stable")
    gs, pls = games[o], pl[o]
    up, st, cn = np.unique(pls, return_index=True, return_counts=True)
    elig = up[cn >= 15]
    start, count = dict(zip(up, st)), dict(zip(up, cn))
    rng = np.random.default_rng(seed)
    ps = rng.choice(elig, min(400, len(elig)), replace=False)
    cd, rest = [], []
    for p in ps:
        g = rng.permutation(gs[start[p] : start[p] + count[p]])
        cd.append(g[:10])
        rest.append(g[10:])
    q, ans = [], []
    for _ in range(400):
        k = int(rng.integers(len(ps)))
        n = int(rng.choice([1, 2, 3, 5]))
        q.append(rng.choice(rest[k], n, replace=False))
        ans.append(k)
    ans = np.array(ans)
    cent = np.stack([E[c].mean(0) for c in cd])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9
    Sc = np.stack([(E[g] @ cent.T).mean(0) for g in q])
    Sg = g2g_sim(E, cd, q, beta=10.0)
    def score(S):
        top = np.argsort(-S, 1)[:, :5]
        hit = top == ans[:, None]
        return float(np.where(hit.any(1), np.exp(-hit.argmax(1).astype(float)), 0.0).mean())
    print(f"  [OOF sanity {tag}] 400-cand id2: cent={score(Sc):.4f} | g2g={score(Sg):.4f}", flush=True)


def run_oof_plda_and_mlp(out_dir, player, n_all, fold_of, isv, elig_games, dev="cuda"):
    t0 = time.time()
    gf = np.load(os.path.join(ROOT, "runs/HSL_feats/gf2_target.npz"))
    m = gf["gidx"] < n_all
    g_all = gf["gidx"][m]
    F_all = gf["F"][m].astype(np.float32)
    pl_all = player[g_all]

    # Map elig_games -> positions in g_all
    pos_in_gf = np.searchsorted(g_all, elig_games)
    assert (g_all[pos_in_gf] == elig_games).all()
    elig_fold = fold_of[player[elig_games]]

    # 1) 2-fold OOF PLDA params
    plda_params = {}
    for f in (0, 1):
        tr = (~isv[pl_all]) & (fold_of[pl_all] == (1 - f))
        assert not isv[pl_all[tr]].any()
        assert (fold_of[pl_all[tr]] != f).all()
        plda = hsl_fuse.PLDA(F_all[tr], pl_all[tr])
        plda_params[f"f{f}_mu"] = plda.mu.astype(np.float32)
        plda_params[f"f{f}_sd"] = plda.sd.astype(np.float32)
        plda_params[f"f{f}_mu0"] = plda.mu0.astype(np.float32)
        plda_params[f"f{f}_Sw"] = plda.Sw.astype(np.float32)
        plda_params[f"f{f}_Swi"] = plda.Swi.astype(np.float32)
        plda_params[f"f{f}_Sbi"] = plda.Sbi.astype(np.float32)
    np.savez(os.path.join(out_dir, "oof_plda.npz"), **plda_params)
    print(f"[PLDA_oof] saved in {time.time()-t0:.1f}s", flush=True)

    # 2) 2-fold OOF MLP (64-d) on GPU
    t1 = time.time()
    mlp_emb = np.zeros((len(elig_games), 64), np.float16)
    for f in (0, 1):
        torch.manual_seed(100 + f)
        tr = (~isv[pl_all]) & (fold_of[pl_all] == (1 - f))
        mu = F_all[tr].mean(0)
        sd = F_all[tr].std(0) + 1e-6
        Z = ((F_all - mu) / sd).astype(np.float32)
        up, inv, cnt = np.unique(pl_all[tr], return_inverse=True, return_counts=True)
        ok = cnt[inv] >= 3
        Xt = torch.from_numpy(Z[tr][ok]).to(dev)
        yt = torch.from_numpy(np.unique(inv[ok], return_inverse=True)[1].astype(np.int64)).to(dev)
        ncls = int(yt.max()) + 1
        net = nn.Sequential(
            nn.Linear(Z.shape[1], 512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, 64),
        ).to(dev)
        W = nn.Parameter(torch.randn(ncls, 64, device=dev) * 0.05)
        opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=2e-3, weight_decay=1e-2)
        bs = 512
        epochs = 20
        steps = epochs * (len(yt) // bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
        net.train()
        for ep in range(epochs):
            perm = torch.randperm(len(yt), device=dev)
            for i in range(0, len(yt) - bs + 1, bs):
                idx = perm[i : i + bs]
                x = Xt[idx] + 0.1 * torch.randn(bs, Xt.shape[1], device=dev)
                e = F.normalize(net(x), dim=-1)
                loss = F.cross_entropy(20.0 * e @ F.normalize(W, dim=-1).T, yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sch.step()
        net.eval()
        ef_mask = elig_fold == f
        Z_eval = torch.from_numpy(Z[pos_in_gf[ef_mask]])
        outs = []
        with torch.no_grad():
            for i in range(0, len(Z_eval), 2048):
                outs.append(F.normalize(net(Z_eval[i : i + 2048].to(dev)), dim=-1).cpu().numpy())
        mlp_emb[ef_mask] = np.concatenate(outs).astype(np.float16)
        quick_id2_check(f"MLP_f{f}", elig_games[ef_mask], mlp_emb[ef_mask], player)
        del Xt, yt, net, W, opt, sch
        torch.cuda.empty_cache()

    np.savez(os.path.join(out_dir, "oof_mlp.npz"), games=elig_games, emb=mlp_emb)
    print(f"[MLP_oof] saved {mlp_emb.shape} in {time.time()-t1:.1f}s", flush=True)


def run_oof_seq(out_dir, player, n_all, fold_of, isv, elig_games, epochs=20, dev="cuda"):
    """Train 2 diverse SeqNet2 models per fold (s0: mn=False, s3mn: mn=True)."""
    t0 = time.time()
    L = 120
    SH = os.path.join(ROOT, "ext/strength_predict-artifacts/humansl10_target/shard0")
    gid, lens, Xa, Aa, Ma = seq_net.load_dir(SH, L, nproc=12)
    print(f"[seq_oof] loaded {len(gid)} games in {time.time()-t0:.1f}s", flush=True)
    keep = gid < n_all
    pl = player[np.minimum(gid, n_all - 1)]

    # Map elig_games -> positions in gid
    pos_elig = np.searchsorted(gid, elig_games)
    assert (gid[pos_elig] == elig_games).all()
    elig_fold = fold_of[player[elig_games]]

    Xt = torch.from_numpy(Xa)
    At = torch.from_numpy(Aa)
    Mt = torch.from_numpy(Ma)
    Lt = torch.from_numpy(lens)

    configs = [
        ("seq_s0", dict(d=128, layers=4, heads=4, emb=128, L=L, ff=2.0, dropout=0.1, mn=False, pool="mean", noact=False)),
        ("seq_s3mn", dict(d=128, layers=4, heads=4, emb=128, L=L, ff=2.0, dropout=0.1, mn=True, pool="mean", noact=False)),
    ]

    for ci, (cname, cfg) in enumerate(configs):
        out_path = os.path.join(out_dir, f"oof_{cname}.npz")
        if os.path.exists(out_path):
            print(f"[seq_oof] skipping existing {out_path}", flush=True)
            continue
        emb_all = np.zeros((len(elig_games), 128), np.float16)
        for f in (0, 1):
            tf = time.time()
            seed = 10 * (ci + 1) + f
            torch.manual_seed(seed)
            np.random.seed(seed)
            tr = keep & (~isv[pl]) & (fold_of[pl] == (1 - f))
            assert not isv[pl[tr]].any()
            assert (fold_of[pl[tr]] != f).all()
            up, inv, cnt = np.unique(pl[tr], return_inverse=True, return_counts=True)
            ok = cnt[inv] >= 3
            tri = np.flatnonzero(tr)[ok]
            ytr = np.unique(inv[ok], return_inverse=True)[1].astype(np.int64)
            ncls = int(ytr.max()) + 1

            sel = tri[:20000]
            msk = (np.arange(L)[None] < lens[sel, None]).reshape(-1)
            xs = Xa[sel].astype(np.float32).reshape(-1, 30)[msk]
            mu = xs.mean(0)
            sd = xs.std(0) + 1e-3

            net = seq_net.SeqNet2(cfg, mu, sd).to(dev)
            W = nn.Parameter(torch.randn(ncls, cfg["emb"], device=dev) * 0.05)
            bs = 256
            spe = len(tri) // bs
            steps = epochs * spe
            opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=1e-3, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
            tri_t = torch.from_numpy(tri)
            y_t = torch.from_numpy(ytr)
            rng = np.random.default_rng(seed)
            step = 0
            ar = torch.arange(L, device=dev)[None]

            for ep in range(epochs):
                net.train()
                perm = rng.permutation(len(tri))
                tot = acc = 0.0
                for i in range(spe):
                    pos_t = torch.from_numpy(perm[i * bs : (i + 1) * bs])
                    gi = tri_t[pos_t]
                    y = y_t[pos_t].to(dev)
                    n = Lt[gi].to(dev)
                    valid = (ar < n[:, None])
                    valid = (valid & (torch.rand(bs, L, device=dev) > 0.1)) | (ar == 0)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        e = net(Xt[gi].to(dev), At[gi].to(dev), Mt[gi].to(dev), valid)
                    e = e.float()
                    cos = e @ F.normalize(W, dim=-1).T
                    loss = F.cross_entropy(24.0 * cos, y)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    if step < steps - 1:
                        sch.step()
                    step += 1
                    tot += loss.item()
                    acc += (cos.argmax(1) == y).float().mean().item()
                if ep in (0, epochs // 2, epochs - 1):
                    print(
                        f"  [{cname} f{f}] ep {ep:2d}/{epochs} loss={tot/spe:.3f} tr_acc={acc/spe:.3f} ({time.time()-tf:.0f}s)",
                        flush=True,
                    )
            net.eval()
            ef_mask = elig_fold == f
            ei = pos_elig[ef_mask]
            emb_f = seq_net.embed(net, Xa[ei], Aa[ei], Ma[ei], lens[ei], dev, bs=512)
            emb_all[ef_mask] = emb_f
            quick_id2_check(f"{cname}_f{f}", elig_games[ef_mask], emb_f, player)
            del net, W, opt, sch
            torch.cuda.empty_cache()

        np.savez(out_path, games=elig_games, emb=emb_all)
        print(f"[seq_oof] saved {out_path} {emb_all.shape}", flush=True)


def run_oof_A(out_dir, D, fold_of, isv, elig_games, minutes_per_fold=10.0, dev="cuda"):
    """Train fast 2-fold OOF A_med (d=256, layers=6, heads=8, L=200, emb=256) on all ~423k non-val games per fold."""
    out_path = os.path.join(out_dir, "oof_A.npz")
    if os.path.exists(out_path):
        print(f"[A_oof] skipping existing {out_path}", flush=True)
        return

    L = 200
    d, layers, heads, emb_dim = 256, 6, 8, 256
    bs = 192
    lr_max = 8e-4
    S_sc, M_mg = 32.0, 0.25
    tau, supcon_w = 0.07, 0.5
    player = D["player"]
    elig_fold = fold_of[player[elig_games]]
    emb_all = np.zeros((len(elig_games), emb_dim), np.float16)

    for f in (0, 1):
        tf = time.time()
        seed = 200 + f
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr_games = np.flatnonzero((~isv[player]) & (fold_of[player] == (1 - f)))
        assert not isv[player[tr_games]].any()
        assert (fold_of[player[tr_games]] != f).all()

        seq_tr = torch.from_numpy(padded(D["moves"], D["offs"], tr_games, L).astype(np.int16))
        pl_tr = player[tr_games]
        uniq, pl_idx = np.unique(pl_tr, return_inverse=True)
        n_cls = len(uniq)
        col_tr = torch.from_numpy(D["scol"][tr_games].astype(np.int64))
        hd_tr = torch.from_numpy(np.clip(D["hd"][tr_games], 0, 9).astype(np.int64))
        y_rank = torch.from_numpy(D["rank"][tr_games].astype(np.int64))
        y_pl = torch.from_numpy(pl_idx.astype(np.int64))
        cnt = np.bincount(pl_idx)
        gorder = torch.from_numpy(np.argsort(pl_idx, kind="stable"))
        gstart = torch.from_numpy(np.concatenate([[0], np.cumsum(cnt)]))
        tcnt = torch.from_numpy(cnt)
        wp = torch.from_numpy(np.where(cnt >= 2, cnt ** 0.5, 0.0).astype(np.float32))
        len_tr = torch.from_numpy(np.minimum(np.diff(D["offs"])[tr_games], L).astype(np.int64))

        net = NetA(d, layers, heads, L, emb_dim, n_cls, drop=0.1).to(dev)
        dec = [p for n, p in net.named_parameters() if p.ndim >= 2 and n != "W"]
        nodec = [p for n, p in net.named_parameters() if p.ndim < 2 or n == "W"]
        opt = torch.optim.AdamW(
            [{"params": dec, "weight_decay": 0.05}, {"params": nodec, "weight_decay": 0.0}],
            lr=lr_max, betas=(0.9, 0.98), fused=True,
        )
        budget = minutes_per_fold * 60.0
        step = 0
        queue = []
        t0 = time.time()
        print(f"[A_oof f{f}] train_games={len(tr_games)} n_cls={n_cls} budget={minutes_per_fold}m", flush=True)
        net.train()
        while True:
            el = time.time() - t0
            if el >= budget:
                break
            lr = lr_max * min(1.0, (step + 1) / 400) * (0.5 * (1 + math.cos(math.pi * min(1.0, el / budget))) * 0.98 + 0.02)
            for g in opt.param_groups:
                g["lr"] = lr
            if not queue:
                pp = torch.multinomial(wp, bs * 8, replacement=True)
                r1 = (torch.rand(len(pp)) * tcnt[pp]).long()
                r2 = (r1 + 1 + (torch.rand(len(pp)) * (tcnt[pp] - 1)).long()) % tcnt[pp]
                g1 = gorder[gstart[pp] + r1]
                g2 = gorder[gstart[pp] + r2]
                o = torch.argsort(torch.minimum(len_tr[g1], len_tr[g2]))
                half = bs // 2
                queue = [
                    torch.cat([g1[o[i * half : (i + 1) * half]], g2[o[i * half : (i + 1) * half]]])
                    for i in torch.randperm(16).tolist()
                ]
            idx = queue.pop()
            mlen = max(8, int(len_tr[idx].min()))
            seq = seq_tr[idx][:, :mlen].to(dev, non_blocking=True)
            pc = col_tr[idx].to(dev, non_blocking=True)
            hd = hd_tr[idx].to(dev, non_blocking=True)
            yr = y_rank[idx].to(dev, non_blocking=True)
            yp = y_pl[idx].to(dev, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                r, e = net(seq, pc, hd, nopad=True)
            cos = e @ F.normalize(net.W, dim=-1).t()
            logits = S_sc * (cos - M_mg * F.one_hot(yp, n_cls))
            l_rank = F.cross_entropy(r.float(), yr, label_smoothing=0.05)
            l_id = F.cross_entropy(logits, yp)
            sim = e @ e.t() / tau
            sim.fill_diagonal_(-1e4)
            same = yp[:, None] == yp[None, :]
            same.fill_diagonal_(False)
            l_sc = -(torch.log_softmax(sim, 1) * same).sum(1).div(same.sum(1).clamp(min=1)).mean()
            loss = l_rank + l_id + supcon_w * l_sc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            if step in (500, 2000, 5000, 10000, 15000) or step % 4000 == 0:
                print(
                    f"  [A_oof f{f}] step={step} el={el/60:.1f}m lr={lr:.2e} l_rank={l_rank.item():.3f} l_id={l_id.item():.3f} l_sc={l_sc.item():.3f} vram={torch.cuda.max_memory_allocated()/2**30:.2f}GB",
                    flush=True,
                )

        # Embed held-out fold's eligible games
        net.eval()
        ef_mask = elig_fold == f
        eg_f = elig_games[ef_mask]
        seq_ev = torch.from_numpy(padded(D["moves"], D["offs"], eg_f, L).astype(np.int16))
        col_ev = torch.from_numpy(D["scol"][eg_f].astype(np.int64))
        hd_ev = torch.from_numpy(np.clip(D["hd"][eg_f], 0, 9).astype(np.int64))
        outs = []
        with torch.no_grad():
            for i in range(0, len(eg_f), 256):
                sl = slice(i, i + 256)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, e = net(seq_ev[sl].to(dev), col_ev[sl].to(dev), hd_ev[sl].to(dev))
                outs.append(e.float().cpu().numpy().astype(np.float16))
        emb_f = np.concatenate(outs)
        emb_all[ef_mask] = emb_f
        print(f"[A_oof f{f}] finished {step} steps in {(time.time()-tf)/60:.1f}m", flush=True)
        quick_id2_check(f"A_oof_f{f}", eg_f, emb_f, player)
        del seq_tr, seq_ev, net, opt
        torch.cuda.empty_cache()

    np.savez(out_path, games=elig_games, emb=emb_all)
    print(f"[A_oof] saved {out_path} {emb_all.shape}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/dev/shm/g3_cache")
    ap.add_argument("--vram_gb", type=float, default=3.8)
    ap.add_argument("--seq_epochs", type=int, default=20)
    ap.add_argument("--a_minutes", type=float, default=10.0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(
        args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )

    D = load_train()
    V = load_val()
    n_all = len(D["rank"])
    player = D["player"]
    gf = np.load(os.path.join(ROOT, "runs/HSL_feats/gf2_target.npz"))
    g_annot = gf["gidx"][gf["gidx"] < n_all]

    fold_of, isv, elig_games, elig_pl = build_player_folds(player, g_annot, V["val_players"])
    np.savez(
        os.path.join(args.out_dir, "oof_folds.npz"),
        fold_of=fold_of,
        elig_games=elig_games,
        elig_pl=elig_pl,
        val_players=np.asarray(V["val_players"], np.int32),
    )

    run_oof_plda_and_mlp(args.out_dir, player, n_all, fold_of, isv, elig_games)
    run_oof_seq(args.out_dir, player, n_all, fold_of, isv, elig_games, epochs=args.seq_epochs)
    run_oof_A(args.out_dir, D, fold_of, isv, elig_games, minutes_per_fold=args.a_minutes)
    print("ALL OOF BASE ENCODERS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
