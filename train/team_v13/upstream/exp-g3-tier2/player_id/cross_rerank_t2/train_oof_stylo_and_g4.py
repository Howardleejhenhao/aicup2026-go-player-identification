#!/usr/bin/env python3
"""Step 1B (RTX 5060 workstation):
Train strictly player-disjoint 2-fold OOF encoders for BOTH orthogonal new pillars
using the EXACT SAME `oof_folds.npz` split as Step 1A (zero val player overlap!):

  Pillar 2 — Full Stylometry (`oof_stylo.npz`):
    - 2-fold OOF CrossColorMLP_full (2 seeds/fold, 676d -> 640 -> 256d, CosFace + 2x Cross-Color SupCon + Set CosFace)
    - 2-fold OOF CrossColorMLP_inv  (2 seeds/fold, 340d -> 512 -> 192d, mid/tactical)
    - 2-fold OOF whitened tactical (196d) + rSVD (480d) tables for elig_games
    - Immediately removes stylo_tr_pack.npz (~686 MB) after saving oof_stylo.npz to save disk!

  Pillar 3 — G4 base35 target+opponent (`oof_g4.npz`):
    - Strictly per-fold (color, hd>0) scaler on v2_f35 + v2_f35_opponent (1,610d)
    - Strictly per-fold 1,610d PLDA + 256d/128d Fisher-LDA (emb_lda128 + 256d LDA input for ResMLP)
    - 2-fold OOF G4ResMLP (2 seeds/fold, 1866d -> 768 -> 2xResBlock -> 256d, CosFace + 0.5x Cross-Color SupCon)
"""
import os
import gc
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.environ.get("AICUP_GO_ROOT", os.path.expanduser("~/aicup_go")))
PLAYER_ID_SRC = os.environ.get("PLAYER_ID_SRC", os.path.join(ROOT, "src"))
PYLIB = os.environ.get("PYLIB", os.path.join(ROOT, "runs/HSL_env/pylib"))
for _p in (PYLIB, PLAYER_ID_SRC):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import pyarrow.parquet as pq
from common import load_train, load_val, g2g_sim


def nrm(E):
    return (E / (np.linalg.norm(E, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)


def quick_id2_check(tag, games, emb, player, seed=99):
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


# ---------------------------------------------------------------------------
# Pillar 2: Stylometry CrossColorMLP (matches scale_full.py architecture!)
# ---------------------------------------------------------------------------
class CrossColorMLP(nn.Module):
    def __init__(self, d_in, hidden=640, emb=256, drop=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden))
        self.nf = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, emb)

    def forward(self, x):
        h = self.in_proj(x)
        h = h + 0.5 * self.b1(h)
        h = h + 0.5 * self.b2(h)
        return F.normalize(self.head(self.nf(h)), dim=-1)


def train_stylo_ccmlp_fold(X_tr_f16, ptr, tr_scol, X_ev_f16, hidden=640, emb_dim=256, epochs=15, batch_players=128, k_per_player=4, seed=0, dev="cuda"):
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    up, inv, cnt = np.unique(ptr, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 4
    idx_ok = np.flatnonzero(ok)
    y_all = np.unique(inv[ok], return_inverse=True)[1].astype(np.int64)
    ncls = int(y_all.max()) + 1

    def _build_flat(mask_sel):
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
    B_pos, B_st, B_cn = _build_flat(c_ok == 0)
    W_pos, W_st, W_cn = _build_flat(c_ok == 1)
    A_pos, A_st, A_cn = _build_flat(np.ones(len(idx_ok), bool))
    has_both = (B_cn > 0) & (W_cn > 0)
    B_cn_safe = np.maximum(B_cn, 1)
    W_cn_safe = np.maximum(W_cn, 1)

    net = CrossColorMLP(X_tr_f16.shape[1], hidden=hidden, emb=emb_dim, drop=0.25).to(dev)
    W = nn.Parameter(torch.randn(ncls, emb_dim, device=dev) * 0.05)
    opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=1.5e-3, weight_decay=2e-2)

    steps_per_ep = max(1, (ncls // batch_players) * 2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep)
    scale, margin, kb = 24.0, 0.15, k_per_player // 2

    X_tr_t = torch.from_numpy(X_tr_f16)  # stay fp16 in CPU RAM!
    for ep in range(epochs):
        net.train()
        tot_loss = 0.0
        for _ in range(steps_per_ep):
            ps = rng.choice(ncls, batch_players, replace=False)
            r = rng.integers(0, 1 << 30, size=(batch_players, k_per_player))
            gi_b = B_pos[B_st[ps, None] + (r[:, :kb] % B_cn_safe[ps, None])]
            gi_w = W_pos[W_st[ps, None] + (r[:, kb:] % W_cn_safe[ps, None])]
            gi_bw = np.concatenate([gi_b, gi_w], axis=1)
            gi_a = A_pos[A_st[ps, None] + (r % A_cn[ps, None])]
            gi = np.where(has_both[ps, None], gi_bw, gi_a).reshape(-1)

            yb = torch.from_numpy(np.repeat(ps, k_per_player).astype(np.int64)).to(dev, non_blocking=True)
            cb = torch.from_numpy(tr_scol[gi].astype(np.int64)).to(dev, non_blocking=True)
            xb = X_tr_t[gi].to(dev, dtype=torch.float32, non_blocking=True)
            xb = xb + 0.05 * torch.randn_like(xb)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = net(xb)
            e = e.float()
            Wn = F.normalize(W, dim=-1)
            cos = e @ Wn.T
            lg = scale * (cos - margin * F.one_hot(yb, ncls).float())
            loss_cf = F.cross_entropy(lg, yb)

            sim = (e @ e.T) * 18.0
            eye = torch.eye(len(yb), device=dev, dtype=torch.bool)
            sim = sim.masked_fill(eye, -1e4)
            lp = sim.log_softmax(1)
            same_p = (yb[:, None] == yb[None, :]) & ~eye
            diff_c = cb[:, None] != cb[None, :]
            wt = torch.where(same_p & diff_c, 2.0, torch.where(same_p, 1.0, 0.0))
            denom = wt.sum(1).clamp(min=1e-6)
            valid = wt.sum(1) > 0
            loss_sc = (-(lp * wt).sum(1) / denom)[valid].mean()

            es = F.normalize(e.view(batch_players, k_per_player, emb_dim).mean(1), dim=-1)
            ys = yb.view(batch_players, k_per_player)[:, 0]
            ls = scale * (es @ Wn.T - margin * F.one_hot(ys, ncls).float())
            loss_set = F.cross_entropy(ls, ys)

            loss = loss_cf + 0.6 * loss_sc + 0.5 * loss_set
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            tot_loss += float(loss.item())
        if ep in (0, epochs - 1):
            print(f"    [stylo seed {seed} ep {ep+1:2d}/{epochs}] loss={tot_loss/steps_per_ep:.3f} ({time.time()-t0:.1f}s)", flush=True)

    net.eval()
    X_ev_t = torch.from_numpy(X_ev_f16)
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_ev_t), 2048):
            xb = X_ev_t[i : i + 2048].to(dev, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = net(xb)
            outs.append(e.float().cpu().numpy().astype(np.float16))
    del net, W, opt, sch
    torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


def fit_within_whitener(X_tr_f32, y_tr, reg=1e-2):
    """Fit fast within-class whitening transform Sw^{-1/2} on X_tr_f32."""
    d = X_tr_f32.shape[1]
    mu_g = X_tr_f32.mean(0)
    up, inv, cnt = np.unique(y_tr, return_inverse=True, return_counts=True)
    ncls = len(up)
    sums = np.zeros((ncls, d), np.float64)
    np.add.at(sums, inv, X_tr_f32)
    means = (sums / cnt[:, None]).astype(np.float32)
    dif = X_tr_f32 - means[inv]
    Sw = (dif.T @ dif) / max(1, len(X_tr_f32) - ncls)
    Sw = 0.5 * (Sw + Sw.T) + reg * np.eye(d, dtype=np.float64)
    w, U = np.linalg.eigh(Sw)
    Tw = ((U * np.clip(w, 1e-4, None) ** (-0.5)) @ U.T).astype(np.float32)
    return mu_g.astype(np.float32), Tw


def run_oof_stylo(stylo_tr_pack, out_dir, player, fold_of, isv, elig_games, delete_pack=True, dev="cuda"):
    out_path = os.path.join(out_dir, "oof_stylo.npz")
    if os.path.exists(out_path):
        print(f"[stylo_oof] skipping existing {out_path}", flush=True)
        return

    t0 = time.time()
    z = np.load(stylo_tr_pack)
    tr_games = z["tr_sub_games"].astype(np.int32)
    tr_player = z["tr_sub_player"].astype(np.int32)
    tr_scol = z["tr_sub_scol"].astype(np.int8)
    X_676 = z["X_tr_676"]  # (504218, 676) float16
    assert not isv[tr_player].any(), "LEAKAGE in stylo_tr_pack!"

    # Map elig_games -> positions in tr_games
    o_tr = np.argsort(tr_games)
    tr_sorted = tr_games[o_tr]
    pos_s = np.searchsorted(tr_sorted, elig_games)
    assert (tr_sorted[pos_s] == elig_games).all(), "elig_games missing from tr_sub_games!"
    pos_elig = o_tr[pos_s]
    elig_fold = fold_of[player[elig_games]]

    # Fixed-basis tactical 196-d & rSVD 480-d for elig_games
    Zt_elig = X_676[pos_elig, :196].copy()
    Zsvd_elig = X_676[pos_elig, 196:].copy()

    # Inv indices: Zt(0:196) + Zu_mid(196+192 : 196+192+144 = 388:532) -> 340d
    inv_cols = np.concatenate([np.arange(0, 196), np.arange(388, 532)])

    E_full_s0 = np.zeros((len(elig_games), 256), np.float16)
    E_full_s1 = np.zeros((len(elig_games), 256), np.float16)
    E_inv_s0 = np.zeros((len(elig_games), 192), np.float16)
    E_inv_s1 = np.zeros((len(elig_games), 192), np.float16)
    E_tac_w = np.zeros((len(elig_games), 196), np.float16)
    E_svd_w = np.zeros((len(elig_games), 480), np.float16)

    for f in (0, 1):
        tr_m = (~isv[tr_player]) & (fold_of[tr_player] == (1 - f))
        assert not isv[tr_player[tr_m]].any()
        assert (fold_of[tr_player[tr_m]] != f).all()
        ef_m = elig_fold == f
        X_tr_f = X_676[tr_m]
        p_tr_f = tr_player[tr_m]
        c_tr_f = tr_scol[tr_m]
        X_ev_f = X_676[pos_elig[ef_m]]

        print(f"[stylo_oof f{f}] train={len(p_tr_f)} games, eval={ef_m.sum()} games", flush=True)
        # 2 seeds CrossColorMLP_full
        E_full_s0[ef_m] = train_stylo_ccmlp_fold(X_tr_f, p_tr_f, c_tr_f, X_ev_f, hidden=640, emb_dim=256, epochs=15, seed=10 * f + 0, dev=dev)
        E_full_s1[ef_m] = train_stylo_ccmlp_fold(X_tr_f, p_tr_f, c_tr_f, X_ev_f, hidden=640, emb_dim=256, epochs=15, seed=10 * f + 1, dev=dev)
        quick_id2_check(f"stylo_full2s_f{f}", elig_games[ef_m], nrm(np.concatenate([E_full_s0[ef_m], E_full_s1[ef_m]], 1)), player)

        # 2 seeds CrossColorMLP_inv
        X_tr_inv = X_tr_f[:, inv_cols]
        X_ev_inv = X_ev_f[:, inv_cols]
        E_inv_s0[ef_m] = train_stylo_ccmlp_fold(X_tr_inv, p_tr_f, c_tr_f, X_ev_inv, hidden=512, emb_dim=192, epochs=14, seed=100 + 10 * f + 0, dev=dev)
        E_inv_s1[ef_m] = train_stylo_ccmlp_fold(X_tr_inv, p_tr_f, c_tr_f, X_ev_inv, hidden=512, emb_dim=192, epochs=14, seed=100 + 10 * f + 1, dev=dev)
        quick_id2_check(f"stylo_inv2s_f{f}", elig_games[ef_m], nrm(np.concatenate([E_inv_s0[ef_m], E_inv_s1[ef_m]], 1)), player)

        # Whitened tac (196d) and rSVD (480d) per fold
        mu_t, Tw_t = fit_within_whitener(X_tr_f[:, :196].astype(np.float32), p_tr_f, reg=1e-2)
        E_tac_w[ef_m] = nrm((X_ev_f[:, :196].astype(np.float32) - mu_t) @ Tw_t).astype(np.float16)

        mu_s, Tw_s = fit_within_whitener(X_tr_f[:, 196:].astype(np.float32), p_tr_f, reg=1e-2)
        E_svd_w[ef_m] = nrm((X_ev_f[:, 196:].astype(np.float32) - mu_s) @ Tw_s).astype(np.float16)
        quick_id2_check(f"stylo_svdw_f{f}", elig_games[ef_m], E_svd_w[ef_m], player)

        del X_tr_f, X_tr_inv, X_ev_f, X_ev_inv
        gc.collect()

    np.savez(
        out_path,
        games=elig_games,
        E_full_s0=E_full_s0,
        E_full_s1=E_full_s1,
        E_inv_s0=E_inv_s0,
        E_inv_s1=E_inv_s1,
        E_tac_w=E_tac_w,
        E_svd_w=E_svd_w,
        Zt=Zt_elig,
        Zsvd=Zsvd_elig,
    )
    print(f"[stylo_oof] saved {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    del z, X_676
    gc.collect()

    if delete_pack and os.path.exists(stylo_tr_pack):
        os.remove(stylo_tr_pack)
        print(f"[stylo_oof] deleted temporary {stylo_tr_pack} to free ~686 MB disk.", flush=True)


# ---------------------------------------------------------------------------
# Pillar 3: G4 base35 target+opponent (matches train_g4_models.py architecture!)
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, dim, drop=0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.drop(F.gelu(self.norm2(self.fc1(self.norm1(x)))))
        h = self.drop(self.fc2(h))
        return x + h


class G4ResMLP(nn.Module):
    def __init__(self, d_in, hidden=768, emb_dim=256, drop=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
        )
        self.b1 = ResBlock(hidden, drop=drop)
        self.b2 = ResBlock(hidden, drop=drop)
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, emb_dim)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.b1(h)
        h = self.b2(h)
        return F.normalize(self.out_proj(self.out_norm(h)), dim=-1)


def fit_lda_and_whiten_fold(Z_tr_f32, y_tr, reg=1e-2, lda_dim=256):
    """Exact Fisher-LDA projection (d -> lda_dim) + Sw^{-1/2} whitening strictly on one fold."""
    d = Z_tr_f32.shape[1]
    up, inv, cnt = np.unique(y_tr, return_inverse=True, return_counts=True)
    ncls = len(up)
    mu0 = Z_tr_f32.mean(0, dtype=np.float64)
    sums = np.zeros((ncls, d), np.float64)
    np.add.at(sums, inv, Z_tr_f32)
    means = sums / cnt[:, None]

    # Within covariance Sw
    dif_w = Z_tr_f32 - means[inv].astype(np.float32)
    Sw = (dif_w.T @ dif_w).astype(np.float64) / max(1, len(Z_tr_f32) - ncls)
    Sw = 0.5 * (Sw + Sw.T) + reg * np.eye(d, dtype=np.float64)

    # Between covariance Sb
    dif_b = means - mu0[None, :]
    Sb = (dif_b.T * cnt[None, :]) @ dif_b / max(1, len(Z_tr_f32))
    Sb = 0.5 * (Sb + Sb.T)

    # Solve generalized eigenproblem via Sw^{-1/2}
    w_sw, U_sw = np.linalg.eigh(Sw)
    inv_sqrt = (U_sw * np.clip(w_sw, 1e-4, None) ** (-0.5)) @ U_sw.T
    M = inv_sqrt @ Sb @ inv_sqrt
    M = 0.5 * (M + M.T)
    w_b, U_b = np.linalg.eigh(M)
    top_idx = np.argsort(-w_b)[:lda_dim]
    # Whitened LDA projection: columns have unit within-class variance!
    W_lda = (inv_sqrt @ U_b[:, top_idx]).astype(np.float32)  # [d, lda_dim]
    return mu0.astype(np.float32), W_lda


def train_g4_resmlp_fold(X_tr_f16, y_tr_raw, col_tr, X_ev_f16, epochs=22, P=256, K=4, hidden=768, emb_dim=256, seed=0, dev="cuda"):
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    up, inv, cnt = np.unique(y_tr_raw, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 3
    idx_ok = np.flatnonzero(ok)
    y_all = np.unique(inv[ok], return_inverse=True)[1].astype(np.int64)
    ncls = int(y_all.max()) + 1

    # Fast vectorized B/W/All PK sampler
    def _build_flat(mask_sel):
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

    c_ok = col_tr[idx_ok]
    B_pos, B_st, B_cn = _build_flat(c_ok == 0)
    W_pos, W_st, W_cn = _build_flat(c_ok == 1)
    A_pos, A_st, A_cn = _build_flat(np.ones(len(idx_ok), bool))
    has_both = (B_cn > 0) & (W_cn > 0)
    B_cn_safe = np.maximum(B_cn, 1)
    W_cn_safe = np.maximum(W_cn, 1)

    model = G4ResMLP(X_tr_f16.shape[1], hidden=hidden, emb_dim=emb_dim, drop=0.25).to(dev)
    W = nn.Parameter(torch.randn(ncls, emb_dim, device=dev) * 0.05)
    opt = torch.optim.AdamW(list(model.parameters()) + [W], lr=2e-3, weight_decay=2e-2)

    steps_per_ep = max(1, len(idx_ok) // (P * K))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * steps_per_ep, pct_start=0.1)
    kb = K // 2
    X_tr_t = torch.from_numpy(X_tr_f16)  # fp16 in RAM

    for ep in range(epochs):
        model.train()
        tot_loss = 0.0
        for _ in range(steps_per_ep):
            ps = rng.choice(ncls, P, replace=False)
            r = rng.integers(0, 1 << 30, size=(P, K))
            gi_b = B_pos[B_st[ps, None] + (r[:, :kb] % B_cn_safe[ps, None])]
            gi_w = W_pos[W_st[ps, None] + (r[:, kb:] % W_cn_safe[ps, None])]
            gi_bw = np.concatenate([gi_b, gi_w], axis=1)
            gi_a = A_pos[A_st[ps, None] + (r % A_cn[ps, None])]
            gi = np.where(has_both[ps, None], gi_bw, gi_a).reshape(-1)

            yb = torch.from_numpy(np.repeat(ps, K).astype(np.int64)).to(dev, non_blocking=True)
            cb = torch.from_numpy(col_tr[gi].astype(np.int64)).to(dev, non_blocking=True)
            xb = X_tr_t[gi].to(dev, dtype=torch.float32, non_blocking=True)
            # Noise + 5% feature dropout matching train_g4_models.py
            xb = xb + 0.10 * torch.randn_like(xb)
            fmask = (torch.rand(1, xb.shape[1], device=dev) > 0.05).float()
            xb = xb * fmask

            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb = model(xb)
            emb = emb.float()
            Wn = F.normalize(W, dim=-1)
            cos = emb @ Wn.T
            lg = 24.0 * (cos - 0.15 * F.one_hot(yb, ncls).float())
            loss_cf = F.cross_entropy(lg, yb)

            # Cross-Color SupCon
            sim = (emb @ emb.T) / 0.07
            eye = torch.eye(len(yb), device=dev, dtype=torch.bool)
            sim = sim.masked_fill(eye, -1e4)
            lp = F.log_softmax(sim, dim=1)
            same_y = (yb[:, None] == yb[None, :]) & (~eye)
            diff_c = cb[:, None] != cb[None, :]
            wt = torch.where(same_y, torch.where(diff_c, 2.0, 1.0), 0.0)
            ws = wt.sum(dim=1)
            valid = ws > 0
            loss_sc = (-(wt * lp).sum(dim=1)[valid] / ws[valid]).mean()

            loss = loss_cf + 0.5 * loss_sc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [W], 2.0)
            opt.step()
            sch.step()
            tot_loss += float(loss.item())
        if ep in (0, epochs // 2, epochs - 1):
            print(f"    [g4 seed {seed} ep {ep+1:2d}/{epochs}] loss={tot_loss/steps_per_ep:.3f} ({time.time()-t0:.1f}s)", flush=True)

    model.eval()
    X_ev_t = torch.from_numpy(X_ev_f16)
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_ev_t), 2048):
            xb = X_ev_t[i : i + 2048].to(dev, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model(xb)
            outs.append(e.float().cpu().numpy().astype(np.float16))
    del model, W, opt, sch
    torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


def run_oof_g4(out_dir, D, fold_of, isv, elig_games, epochs=22, dev="cuda"):
    out_path = os.path.join(out_dir, "oof_g4.npz")
    if os.path.exists(out_path):
        print(f"[g4_oof] skipping existing {out_path}", flush=True)
        return

    t0 = time.time()
    player = D["player"]
    n_all = len(player)
    col_hd = (D["scol"][:n_all].astype(np.int32) * 2 + (D["hd"][:n_all] > 0).astype(np.int32))
    elig_fold = fold_of[player[elig_games]]

    fdir = os.path.join(ROOT, "ext/strength_predict-artifacts/features")
    p_tgt = os.path.join(fdir, "v2_f35.parquet")
    p_opp = os.path.join(fdir, "v2_f35_opponent.parquet")
    cols35 = [c for c in pq.ParquetFile(p_tgt).schema_arrow.names if c not in ("gidx", "nply")]
    d1 = len(cols35)
    print(f"[g4_oof] loading raw base35 target+opponent ({d1}x2={2*d1}d) into fp16 RAM...", flush=True)

    # Load only non-val games (~845,946) into float16 to keep RAM < 3 GB!
    nonval_g = np.flatnonzero(~isv[player[:n_all]]).astype(np.int32)
    assert not isv[player[nonval_g]].any(), "LEAKAGE in nonval_g!"
    raw_all = np.empty((len(nonval_g), 2 * d1), dtype=np.float16)

    for blk, path in enumerate((p_tgt, p_opp)):
        t = pq.read_table(path, columns=["gidx"] + cols35)
        g = t["gidx"].to_numpy()
        assert len(g) >= n_all and (g[:n_all] == np.arange(n_all)).all()
        off = blk * d1
        for j, c in enumerate(cols35):
            arr = t[c].to_numpy(zero_copy_only=False).astype(np.float32)[:n_all]
            raw_all[:, off + j] = arr[nonval_g].astype(np.float16)
        del t
        gc.collect()
    print(f"[g4_oof] loaded raw_all {raw_all.shape} fp16 in {time.time()-t0:.1f}s", flush=True)

    pl_nv = player[nonval_g]
    ch_nv = col_hd[nonval_g]
    sc_nv = D["scol"][nonval_g].astype(np.int8)

    # Map elig_games -> positions in nonval_g
    pos_elig = np.searchsorted(nonval_g, elig_games)
    assert (nonval_g[pos_elig] == elig_games).all()

    emb_s0 = np.zeros((len(elig_games), 256), np.float16)
    emb_s1 = np.zeros((len(elig_games), 256), np.float16)
    emb_lda128 = np.zeros((len(elig_games), 128), np.float16)
    emb_lda256_w = np.zeros((len(elig_games), 256), np.float16)

    for f in (0, 1):
        tf = time.time()
        tr_m = fold_of[pl_nv] == (1 - f)
        ef_m = elig_fold == f
        tr_idx = np.flatnonzero(tr_m)
        ev_idx = pos_elig[ef_m]
        assert not isv[pl_nv[tr_idx]].any()
        assert (fold_of[pl_nv[tr_idx]] != f).all()
        print(f"[g4_oof f{f}] train={len(tr_idx)} games, eval={len(ev_idx)} games", flush=True)

        # Strictly per-fold (color, hd>0) standardization
        Z_tr = np.empty((len(tr_idx), 2 * d1), dtype=np.float32)
        Z_ev = np.empty((len(ev_idx), 2 * d1), dtype=np.float32)
        ch_tr = ch_nv[tr_idx]
        ch_ev = ch_nv[ev_idx]
        tr_g_idx = [np.flatnonzero(ch_tr == gv) for gv in range(4)]
        ev_g_idx = [np.flatnonzero(ch_ev == gv) for gv in range(4)]

        for j in range(2 * d1):
            col_tr_j = raw_all[tr_idx, j].astype(np.float32)
            col_ev_j = raw_all[ev_idx, j].astype(np.float32)
            for gv in range(4):
                trv = col_tr_j[tr_g_idx[gv]]
                mu = float(np.nanmean(trv)) if len(trv) else 0.0
                sd = float(np.nanstd(trv)) + 1e-6 if len(trv) else 1.0
                v_tr = np.clip((trv - mu) / sd, -8.0, 8.0)
                v_tr[np.isnan(v_tr)] = 0.0
                Z_tr[tr_g_idx[gv], j] = v_tr
                if len(ev_g_idx[gv]):
                    v_ev = np.clip((col_ev_j[ev_g_idx[gv]] - mu) / sd, -8.0, 8.0)
                    v_ev[np.isnan(v_ev)] = 0.0
                    Z_ev[ev_g_idx[gv], j] = v_ev

        # Fit 256-d whitened Fisher-LDA strictly on fold (1-f)
        mu0, W_lda = fit_lda_and_whiten_fold(Z_tr, pl_nv[tr_idx], reg=1e-2, lda_dim=256)
        L_tr = ((Z_tr - mu0) @ W_lda).astype(np.float32)
        L_ev = ((Z_ev - mu0) @ W_lda).astype(np.float32)
        # Clip extreme LDA values just in case
        L_tr = np.clip(L_tr, -12.0, 12.0)
        L_ev = np.clip(L_ev, -12.0, 12.0)

        emb_lda128[ef_m] = nrm(L_ev[:, :128]).astype(np.float16)
        emb_lda256_w[ef_m] = nrm(L_ev).astype(np.float16)
        quick_id2_check(f"g4_lda128_f{f}", elig_games[ef_m], emb_lda128[ef_m], player)

        # Concat [1610d joint_colhd, 256d whitened LDA] -> 1866d fp16
        X_tr_1866 = np.concatenate([Z_tr, L_tr], axis=1).astype(np.float16)
        X_ev_1866 = np.concatenate([Z_ev, L_ev], axis=1).astype(np.float16)
        del Z_tr, Z_ev, L_tr, L_ev
        gc.collect()

        # Train 2 seeds G4ResMLP
        emb_s0[ef_m] = train_g4_resmlp_fold(X_tr_1866, pl_nv[tr_idx], sc_nv[tr_idx], X_ev_1866, epochs=epochs, seed=300 + 10 * f + 0, dev=dev)
        emb_s1[ef_m] = train_g4_resmlp_fold(X_tr_1866, pl_nv[tr_idx], sc_nv[tr_idx], X_ev_1866, epochs=epochs, seed=300 + 10 * f + 1, dev=dev)
        quick_id2_check(f"g4_mlp2s_f{f}", elig_games[ef_m], nrm(np.concatenate([emb_s0[ef_m], emb_s1[ef_m]], 1)), player)

        del X_tr_1866, X_ev_1866
        gc.collect()
        print(f"[g4_oof f{f}] done in {(time.time()-tf)/60:.1f}m", flush=True)

    np.savez(
        out_path,
        games=elig_games,
        emb_s0=emb_s0,
        emb_s1=emb_s1,
        emb_lda128=emb_lda128,
        emb_lda256_w=emb_lda256_w,
    )
    print(f"[g4_oof] saved {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB) in {(time.time()-t0)/60:.1f}m", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stylo_tr_pack", default="/tmp/g3_t2/data/stylo_tr_pack.npz")
    ap.add_argument("--out_dir", default="/tmp/g3_t2/oof_cache")
    ap.add_argument("--vram_gb", type=float, default=3.8)
    ap.add_argument("--g4_epochs", type=int, default=22)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(
        args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )

    D = load_train()
    V = load_val()
    player = D["player"]
    fz = np.load(os.path.join(args.out_dir, "oof_folds.npz"))
    fold_of = fz["fold_of"]
    elig_games = fz["elig_games"]
    val_set = set(int(x) for x in V["val_players"])
    isv = np.zeros(int(player.max()) + 1, dtype=bool)
    isv[list(val_set)] = True
    assert not isv[player[elig_games]].any(), "LEAKAGE detected in oof_folds!"

    run_oof_stylo(args.stylo_tr_pack, args.out_dir, player, fold_of, isv, elig_games, delete_pack=True)
    run_oof_g4(args.out_dir, D, fold_of, isv, elig_games, epochs=args.g4_epochs)
    print("STEP 1B (STYLO + G4 2-FOLD OOF) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
