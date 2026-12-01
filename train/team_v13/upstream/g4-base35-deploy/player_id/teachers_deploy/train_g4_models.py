#!/usr/bin/env python3
"""STEP 2 — Track G4 Deploy: Train 3-seed 30-epoch GPU ResMLP (CosFace + Cross-Color SupCon)
+ Closed-Form 1610d PLDA / Fisher-LDA on 845,946 non-val joint1610_colhd games.

Strict zero-leakage protocol:
  - (color, hd>0) standardization stats fitted ONLY on 845,946 non-val training games (0 val players).
  - 1610d PLDA (Sw, Sb, mu0) + Fisher-LDA fitted ONLY on non-val training games.
  - 3-seed 30-epoch GPU ResMLP (CosFace + Cross-Color SupCon) trained ONLY on non-val training games.
  - Evaluates exact v6 baseline (s31 OOF / frozen s32), Color-Balanced Sub-Centers, n=1 color cliff,
    and exports reusable models + val score matrices/embeddings to OUT_DIR.
"""
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

TH = int(os.environ.get("G4_THREADS", "2"))
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(TH)

if os.environ.get("PYLIB"):
    sys.path.insert(0, os.environ["PYLIB"])
sys.path.insert(0, os.environ["PLAYER_ID_SRC"])
sys.path.insert(0, os.environ["HSL_CODE"])
if os.environ.get("PILOT_CODE"):
    sys.path.insert(0, os.environ["PILOT_CODE"])

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(TH)

from common import ROOT, load_val, g2g_sim
import seqx_eval as sx
import run_pilot as rp
import run_color_pilot as rcp

T0 = time.time()


def log(msg):
    print(f"[G4-TR {time.time() - T0:6.1f}s] {msg}", file=sys.stderr, flush=True)


def fit_and_apply_colhd_scaler(path, cols, tg, col_hd, n_all):
    """Fit (color, hd>0) mean/std strictly on non-val tg; return standardized Z [n_all, d] float32 and (means, stds) [4, d]."""
    t = pq.read_table(path, columns=["gidx"] + cols)
    g = t["gidx"].to_numpy()
    assert len(g) >= n_all and (g[:n_all] == np.arange(n_all)).all()
    d = len(cols)
    Z = np.empty((n_all, d), dtype=np.float32)
    means = np.zeros((4, d), dtype=np.float32)
    stds = np.ones((4, d), dtype=np.float32)

    tr_mask = np.zeros(n_all, dtype=bool)
    tr_mask[tg] = True
    g_all_idx = [np.flatnonzero(col_hd == gv) for gv in range(4)]
    g_tr_idx = [np.flatnonzero((col_hd == gv) & tr_mask) for gv in range(4)]

    for j, c in enumerate(cols):
        arr = t[c].to_numpy(zero_copy_only=False).astype(np.float32)[:n_all]
        out = np.empty(n_all, dtype=np.float32)
        for gv in range(4):
            trv = arr[g_tr_idx[gv]]
            mu = float(np.nanmean(trv))
            sd = float(np.nanstd(trv)) + 1e-6
            means[gv, j] = mu
            stds[gv, j] = sd
            v = np.clip((arr[g_all_idx[gv]] - mu) / sd, -8.0, 8.0)
            v[np.isnan(v)] = 0.0
            out[g_all_idx[gv]] = v
        Z[:, j] = out
    del t
    return Z, means, stds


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
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(drop),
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


def cross_color_supcon_loss(emb, y, col, tau=0.07, cross_w=2.0):
    """Supervised contrastive loss weighting cross-color positive pairs by cross_w."""
    B = emb.shape[0]
    sim = (emb @ emb.T) / tau  # [B, B]
    eye = torch.eye(B, device=emb.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    log_prob = F.log_softmax(sim, dim=1)  # [B, B]

    same_y = (y[:, None] == y[None, :]) & (~eye)
    diff_c = (col[:, None] != col[None, :])
    w = torch.where(same_y, torch.where(diff_c, cross_w, 1.0), 0.0)
    w_sum = w.sum(dim=1)
    valid = w_sum > 0
    loss_i = -(w * log_prob).sum(dim=1)[valid] / w_sum[valid]
    return loss_i.mean()


class CrossColorPKSampler:
    """Samples P players x K=4 games/player, preferring 2 Black + 2 White per player."""

    def __init__(self, y_np, col_np, P=256, K=4, seed=0):
        self.P = P
        self.K = K
        self.rng = np.random.default_rng(seed)
        self.ncls = int(y_np.max()) + 1
        self.by_cls_all = [None] * self.ncls
        self.by_cls_b = [None] * self.ncls
        self.by_cls_w = [None] * self.ncls
        # Group indices fast via argsort
        o = np.argsort(y_np, kind="stable")
        ys = y_np[o]
        cs = col_np[o]
        uc, st, cnt = np.unique(ys, return_index=True, return_counts=True)
        for c_id, s, n in zip(uc, st, cnt):
            idxs = o[s:s + n].astype(np.int32)
            cc = cs[s:s + n]
            self.by_cls_all[c_id] = idxs
            b = idxs[cc == 0]
            w = idxs[cc == 1]
            self.by_cls_b[c_id] = b if len(b) > 0 else None
            self.by_cls_w[c_id] = w if len(w) > 0 else None
        self.has_both = np.array(
            [(self.by_cls_b[c] is not None) and (self.by_cls_w[c] is not None) for c in range(self.ncls)],
            dtype=bool,
        )

    def sample_epoch_batches(self, n_steps):
        """Yield n_steps index arrays of size P*K."""
        cls_pool = np.arange(self.ncls, dtype=np.int32)
        for _ in range(n_steps):
            chosen = self.rng.choice(cls_pool, size=self.P, replace=False)
            out = np.empty(self.P * self.K, dtype=np.int32)
            pos = 0
            for c_id in chosen:
                if self.has_both[c_id]:
                    b = self.by_cls_b[c_id]
                    w = self.by_cls_w[c_id]
                    nb = len(b)
                    nw = len(w)
                    # 2 Black + 2 White
                    out[pos] = b[self.rng.integers(0, nb)]
                    out[pos + 1] = b[self.rng.integers(0, nb)]
                    out[pos + 2] = w[self.rng.integers(0, nw)]
                    out[pos + 3] = w[self.rng.integers(0, nw)]
                else:
                    a = self.by_cls_all[c_id]
                    na = len(a)
                    for k in range(self.K):
                        out[pos + k] = a[self.rng.integers(0, na)]
                pos += self.K
            yield out


def train_resmlp_seed(
    X_tr_f16, y_tr_np, col_tr_np, X_val_f32,
    epochs=30, P=256, K=4, hidden=768, emb_dim=256,
    seed=0, device="cuda:0", ckpt_path=None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    N_tr, d_in = X_tr_f16.shape
    ncls = int(y_tr_np.max()) + 1
    steps_per_epoch = max(200, N_tr // (P * K))
    log(f"Seed {seed}: GPU ResMLP N={N_tr}, cls={ncls}, d_in={d_in}, ep={epochs}, steps/ep={steps_per_epoch}")

    model = G4ResMLP(d_in, hidden=hidden, emb_dim=emb_dim, drop=0.25).to(device)
    W_cls = nn.Parameter(torch.randn(ncls, emb_dim, device=device) * 0.05)
    opt = torch.optim.AdamW(list(model.parameters()) + [W_cls], lr=2.0e-3, weight_decay=2.0e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.0e-3, total_steps=epochs * steps_per_epoch, pct_start=0.1, div_factor=10.0, final_div_factor=100.0
    )
    sampler = CrossColorPKSampler(y_tr_np, col_tr_np, P=P, K=K, seed=seed * 1009 + 17)

    t_s = time.time()
    for ep in range(epochs):
        model.train()
        tot_cf = 0.0
        tot_sc = 0.0
        for idx in sampler.sample_epoch_batches(steps_per_epoch):
            xb = torch.from_numpy(X_tr_f16[idx]).to(device=device, dtype=torch.float32, non_blocking=True)
            yb = torch.from_numpy(y_tr_np[idx]).to(device=device, dtype=torch.long, non_blocking=True)
            cb = torch.from_numpy(col_tr_np[idx]).to(device=device, dtype=torch.long, non_blocking=True)

            # Input noise + feature dropout augmentation
            xb = xb + 0.10 * torch.randn_like(xb)
            if True:
                fmask = (torch.rand_like(xb) > 0.05).to(xb.dtype)
                xb = xb * fmask

            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model(xb)
                cos = e @ F.normalize(W_cls, dim=-1).T
                logits = cos.float()
                logits[torch.arange(len(yb), device=device), yb] -= 0.15
                loss_cf = F.cross_entropy(24.0 * logits, yb)
                loss_sc = cross_color_supcon_loss(e.float(), yb, cb, tau=0.07, cross_w=2.0)
                loss = loss_cf + 0.5 * loss_sc

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [W_cls], 5.0)
            opt.step()
            sch.step()
            tot_cf += float(loss_cf.item())
            tot_sc += float(loss_sc.item())

        if (ep + 1) in (1, 5, 10, 15, 20, 25, epochs):
            vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            log(
                f"  seed {seed} ep {ep + 1:2d}/{epochs}: cf={tot_cf / steps_per_epoch:.4f} "
                f"sc={tot_sc / steps_per_epoch:.4f} ({time.time() - t_s:.1f}s, peak_vram={vram_mb:.0f}MiB)"
            )

    if ckpt_path is not None:
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "d_in": d_in,
                "hidden": hidden,
                "emb_dim": emb_dim,
                "seed": seed,
                "epochs": epochs,
            },
            ckpt_path,
        )

    model.eval()
    embs = []
    with torch.inference_mode():
        for s in range(0, len(X_val_f32), 4096):
            xb = torch.from_numpy(X_val_f32[s:s + 4096]).to(device=device, dtype=torch.float32)
            embs.append(model(xb).cpu().numpy())
    E_val = np.concatenate(embs, axis=0).astype(np.float32)
    del model, W_cls, opt, sch
    torch.cuda.empty_cache()
    return E_val


def color_balanced_subcenter_scores(Ev, g_to_row, pools, color_arr, tau=2.0):
    """Color-Balanced Sub-Centers: L2(0.5*L2(mu_B_shrunk) + 0.5*L2(mu_W_shrunk))."""
    En = rp.l2norm(Ev)
    out_all = []
    for p in pools:
        cents = []
        for c in p["cand"]:
            loc = g_to_row[c]
            ec = En[loc]
            cc = color_arr[c]
            mu_all = ec.mean(0)
            mb = ec[cc == 0]
            mw = ec[cc == 1]
            nb, nw = len(mb), len(mw)
            if nb > 0 and nw > 0:
                mu_b = (nb * mb.mean(0) + tau * mu_all) / (nb + tau)
                mu_w = (nw * mw.mean(0) + tau * mu_all) / (nw + tau)
                cb = 0.5 * rp.l2norm(mu_b[None, :])[0] + 0.5 * rp.l2norm(mu_w[None, :])[0]
                cents.append(rp.l2norm(cb[None, :])[0])
            else:
                cents.append(rp.l2norm(mu_all[None, :])[0])
        cent_mat = np.stack(cents, axis=0)  # [C, D]
        q_loc = [g_to_row[g] for g in p["q"]]
        sc = np.stack([(En[g] @ cent_mat.T).mean(0) for g in q_loc]).astype(np.float32)
        out_all.append(rp.zscore(sc))
    return np.concatenate(out_all, axis=0)


def main():
    out_dir = Path(os.environ.get("G4_OUT_DIR", os.path.join(os.environ.get("AICUP_GO_ROOT", "."), "runs/G4_deploy")))
    export_dir = out_dir / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(os.environ.get("G4_EPOCHS", "30"))
    seeds = [int(s) for s in os.environ.get("G4_SEEDS", "0,1,2").split(",")]
    log(f"Starting Step 2 G4 Deploy: epochs={epochs}, seeds={seeds}, out_dir={out_dir}")

    meta = np.load(os.path.join(ROOT, "data/proc/meta.npz"))
    player = meta["player"]
    color = meta["color"].astype(np.int32)
    hd_bin = (meta["hd"] > 0).astype(np.int32)
    col_hd = color * 2 + hd_bin
    n_all = len(player)
    V = load_val()
    isv = np.zeros(player.max() + 1, dtype=bool)
    isv[V["val_players"]] = True
    tg = np.flatnonzero(~isv[player])

    # Strict zero-leakage assertion
    overlap = np.intersect1d(player[tg], V["val_players"])
    assert len(overlap) == 0, f"LEAKAGE DETECTED: {len(overlap)} overlapping players!"
    log(f"Verified ZERO train/val player overlap: tg={len(tg)} games, {len(np.unique(player[tg]))} train players, {len(V['val_players'])} val players")

    # Build exact v6 baselines on s31 & frozen s32
    vg = np.asarray(np.load(os.path.join(ROOT, "runs/HSL_final/seqH_big_v2.npz"))["games"])
    v5_embs = [
        sx.l2tab(n_all, e["games"], e["emb"])
        for e in (np.load(os.path.join(ROOT, f"runs/HSL_v5/final/{m}.npz")) for m in ("f_s0", "f_s1", "f_s2", "f_s3mn"))
    ]
    A = rp.ValSplit(31, os.path.join(ROOT, "runs/HSL_fuse/cache31.npz"), vg, player, n_all, v5_embs)
    B = rp.ValSplit(32, os.path.join(ROOT, "runs/HSL_fuse/cache32.npz"), vg, player, n_all, v5_embs)
    del v5_embs
    gc.collect()

    S_v6_oof31 = np.zeros((A.N, 400), np.float32)
    S_v6_oof31_cl = np.zeros((A.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(A.fold != k)
        te = np.flatnonzero(A.fold == k)
        P_cl, P_ch = rp.fit_v6_both(A.X_v6, A.ans, A.pool, tr)
        S_v6_oof31_cl[te] = rp.apply_v6_pipeline(A.X_v6, A.pool, te, P_cl)
        S_v6_oof31[te] = rp.apply_v6_pipeline(A.X_v6, A.pool, te, P_ch)
    P_v6_31_cl, P_v6_31_ch = rp.fit_v6_both(A.X_v6, A.ans, A.pool, np.arange(A.N))
    S_v6_frz32_cl = rp.apply_v6_pipeline(B.X_v6, B.pool, np.arange(B.N), P_v6_31_cl)
    S_v6_frz32 = rp.apply_v6_pipeline(B.X_v6, B.pool, np.arange(B.N), P_v6_31_ch)
    S_v6_oof32 = np.zeros((B.N, 400), np.float32)
    for k in range(5):
        tr = np.flatnonzero(B.fold != k)
        te = np.flatnonzero(B.fold == k)
        _, P_ch = rp.fit_v6_both(B.X_v6, B.ans, B.pool, tr)
        S_v6_oof32[te] = rp.apply_v6_pipeline(B.X_v6, B.pool, te, P_ch)

    v6_base = {
        "r31": rp.rr(S_v6_oof31, A.ans),
        "t31": rp.top1(S_v6_oof31, A.ans),
        "r32": rp.rr(S_v6_frz32, B.ans),
        "t32": rp.top1(S_v6_frz32, B.ans),
        "r32o": rp.rr(S_v6_oof32, B.ans),
        "t32o": rp.top1(S_v6_oof32, B.ans),
        "r31_cl": rp.rr(S_v6_oof31_cl, A.ans),
        "t31_cl": rp.top1(S_v6_oof31_cl, A.ans),
        "r32_cl": rp.rr(S_v6_frz32_cl, B.ans),
        "t32_cl": rp.top1(S_v6_frz32_cl, B.ans),
        "w_v6": P_v6_31_ch["w"].astype(np.float32),
    }
    assert abs(v6_base["r31"].mean() - 0.66665) < 0.0002, v6_base["r31"].mean()
    assert abs(v6_base["r32"].mean() - 0.65175) < 0.0002, v6_base["r32"].mean()
    log(f"Verified exact v6 baseline: s31 OOF={v6_base['r31'].mean():.5f}, s32 frozen={v6_base['r32'].mean():.5f}")

    vgs_all = np.unique(np.concatenate([np.concatenate(list(p["cand"]) + list(p["q"])) for p in A.pools + B.pools]))
    g_to_row = np.full(n_all, -1, dtype=np.int32)
    g_to_row[vgs_all] = np.arange(len(vgs_all), dtype=np.int32)

    # Load and (color, hd>0)-standardize v2_f35 + v2_f35_opponent strictly on tg
    fdir = os.path.join(ROOT, "ext/strength_predict-artifacts/features")
    cols35 = [c for c in pq.ParquetFile(os.path.join(fdir, "v2_f35.parquet")).schema_arrow.names if c not in ("gidx", "nply")]
    log(f"Loading v2_f35 ({len(cols35)}d) + v2_f35_opponent ({len(cols35)}d)...")
    Zf, mu_f, sd_f = fit_and_apply_colhd_scaler(os.path.join(fdir, "v2_f35.parquet"), cols35, tg, col_hd, n_all)
    Zo, mu_o, sd_o = fit_and_apply_colhd_scaler(os.path.join(fdir, "v2_f35_opponent.parquet"), cols35, tg, col_hd, n_all)

    # Save frozen colhd scaler + val_hd0 reference distribution stats for Step 3 test parity check!
    val_hd0_mask = (hd_bin[vgs_all] == 0)
    # Also save raw val_hd0 mean/std of standardized features (should be ~0, ~1)
    Zvj = np.concatenate([Zf[vgs_all], Zo[vgs_all]], axis=1).astype(np.float32)
    np.savez(
        out_dir / "colhd_scaler.npz",
        cols35=np.array(cols35),
        mu_f=mu_f,
        sd_f=sd_f,
        mu_o=mu_o,
        sd_o=sd_o,
        val_hd0_z_mean=Zvj[val_hd0_mask].mean(0).astype(np.float32),
        val_hd0_z_std=Zvj[val_hd0_mask].std(0).astype(np.float32),
    )

    # Fit 1610d PLDA + Fisher-LDA strictly on tg
    log("Fitting 1610d closed-form PLDA + Fisher-LDA on 845,946 non-val games...")
    get_j = lambda idx: np.concatenate([Zf[idx], Zo[idx]], axis=1)
    Sw, Sb, mu0 = rp.fit_sw_sb_chunked(get_j, tg, player, 2 * len(cols35), reg=1e-2, sb_floor=1e-6)
    W_lda, lam = rp.compute_fisher_lda(Sw, Sb, mu0)

    # Score val with 1610d PLDA & 128d LDA pool-PLDA / cent
    S31_plda = rp.plda_scores_dense(Zvj, g_to_row, Sw, Sb, mu0, A.pools)
    S32_plda = rp.plda_scores_dense(Zvj, g_to_row, Sw, Sb, mu0, B.pools)
    Ev_lda128 = ((Zvj.astype(np.float64) - mu0[None, :]) @ W_lda[:, :128]).astype(np.float32)
    clda31 = rp.cent_g2g_pool_scores(Ev_lda128, g_to_row, A.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)
    clda32 = rp.cent_g2g_pool_scores(Ev_lda128, g_to_row, B.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)

    # Build 1866d input = [1610d joint_colhd, 256d standardized Fisher-LDA] in fp16 for GPU ResMLP
    k_lda = 256
    log("Projecting 845,946 games to 256d Fisher-LDA + building 1866d fp16 training matrix...")
    X_tr_lda = rcp.project_in_chunks(get_j, tg, mu0, W_lda[:, :k_lda])
    X_va_lda = rcp.project_in_chunks(get_j, vgs_all, mu0, W_lda[:, :k_lda])
    lda_sd = (X_tr_lda.std(0) + 1e-6).astype(np.float32)
    X_tr_lda /= lda_sd[None, :]
    X_va_lda /= lda_sd[None, :]

    # Save frozen PLDA + LDA model for Step 3 test scoring
    np.savez(
        out_dir / "plda_model.npz",
        Sw=Sw.astype(np.float32),
        Sb=Sb.astype(np.float32),
        mu0=mu0.astype(np.float32),
        W_lda256=W_lda[:, :k_lda].astype(np.float32),
        lam256=lam[:k_lda].astype(np.float32),
        lda_sd=lda_sd,
    )

    # Filter training players with >= 3 games (same as run_color_pilot.py)
    pl_tg = player[tg]
    _, inv, cnt = np.unique(pl_tg, return_inverse=True, return_counts=True)
    ok_mask = cnt[inv] >= 3
    tg_ok = tg[ok_mask]
    y_tr_np = np.unique(inv[ok_mask], return_inverse=True)[1].astype(np.int32)
    col_tr_np = color[tg_ok].astype(np.int32)

    d_in = 2 * len(cols35) + k_lda
    X_tr_f16 = np.empty((len(tg_ok), d_in), dtype=np.float16)
    X_tr_f16[:, :len(cols35)] = Zf[tg_ok].astype(np.float16)
    X_tr_f16[:, len(cols35):2 * len(cols35)] = Zo[tg_ok].astype(np.float16)
    X_tr_f16[:, 2 * len(cols35):] = X_tr_lda[ok_mask].astype(np.float16)
    X_va_f32 = np.concatenate([Zvj, X_va_lda], axis=1).astype(np.float32)

    del Zf, Zo, X_tr_lda, X_va_lda, Sw, Sb, W_lda
    gc.collect()
    log(f"Prepared X_tr_f16={X_tr_f16.shape} ({X_tr_f16.nbytes / 1e9:.2f} GB), X_va_f32={X_va_f32.shape}")

    # Train 3 seeds of 30-epoch GPU ResMLP (CosFace + Cross-Color SupCon)
    seed_embs = []
    for sd in seeds:
        ckpt = out_dir / f"resmlp_s{sd}.pt"
        Ev_s = train_resmlp_seed(
            X_tr_f16, y_tr_np, col_tr_np, X_va_f32,
            epochs=epochs, P=256, K=4, hidden=768, emb_dim=256,
            seed=sd, device="cuda:0", ckpt_path=ckpt,
        )
        seed_embs.append(Ev_s)

    del X_tr_f16
    gc.collect()

    # Compute per-seed & 3-seed ensemble scores (standard cent, Color-Balanced Sub-Centers, pool-PLDA, g2g)
    log("Scoring validation splits s31 & frozen s32 across 3 seeds + Color-Balanced Sub-Centers...")
    s31_cent_list, s32_cent_list = [], []
    s31_cb_list, s32_cb_list = [], []
    s31_pool_list, s32_pool_list = [], []
    s31_g2g_list, s32_g2g_list = [], []

    for si, Ev_s in enumerate(seed_embs):
        c31 = rp.cent_g2g_pool_scores(Ev_s, g_to_row, A.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=True)
        c32 = rp.cent_g2g_pool_scores(Ev_s, g_to_row, B.pools, beta=10.0, shrink=0.5, do_pool=True, do_g2g=True)
        cb31 = color_balanced_subcenter_scores(Ev_s, g_to_row, A.pools, color, tau=2.0)
        cb32 = color_balanced_subcenter_scores(Ev_s, g_to_row, B.pools, color, tau=2.0)
        s31_cent_list.append(c31["cent"])
        s32_cent_list.append(c32["cent"])
        s31_cb_list.append(cb31)
        s32_cb_list.append(cb32)
        s31_pool_list.append(c31["pool"])
        s32_pool_list.append(c32["pool"])
        s31_g2g_list.append(c31["g2g"])
        s32_g2g_list.append(c32["g2g"])

    S31_mlp_cent = rp.zscore(np.mean(s31_cent_list, axis=0))
    S32_mlp_cent = rp.zscore(np.mean(s32_cent_list, axis=0))
    S31_mlp_cb = rp.zscore(np.mean(s31_cb_list, axis=0))
    S32_mlp_cb = rp.zscore(np.mean(s32_cb_list, axis=0))
    S31_mlp_pool = rp.zscore(np.mean(s31_pool_list, axis=0))
    S32_mlp_pool = rp.zscore(np.mean(s32_pool_list, axis=0))
    S31_mlp_g2g = rp.zscore(np.mean(s31_g2g_list, axis=0))
    S32_mlp_g2g = rp.zscore(np.mean(s32_g2g_list, axis=0))

    # Also test concatenated 768d embedding centroid & cbcent
    Ev_cat = rp.l2norm(np.concatenate([rp.l2norm(e) for e in seed_embs], axis=1))
    S31_cat_cb = color_balanced_subcenter_scores(Ev_cat, g_to_row, A.pools, color, tau=2.0)
    S32_cat_cb = color_balanced_subcenter_scores(Ev_cat, g_to_row, B.pools, color, tau=2.0)

    # Combined G4 feature bundles
    S31_mix_std = rp.zscore((S31_plda + clda31["pool"] + S31_mlp_cent + S31_mlp_pool) / 4.0)
    S32_mix_std = rp.zscore((S32_plda + clda32["pool"] + S32_mlp_cent + S32_mlp_pool) / 4.0)

    S31_mix_cb = rp.zscore((S31_plda + clda31["pool"] + S31_mlp_cb + S31_mlp_pool) / 4.0)
    S32_mix_cb = rp.zscore((S32_plda + clda32["pool"] + S32_mlp_cb + S32_mlp_pool) / 4.0)

    S31_mix_all = rp.zscore((S31_plda + clda31["pool"] + S31_mlp_cb + S31_mlp_pool + S31_mlp_g2g) / 5.0)
    S32_mix_all = rp.zscore((S32_plda + clda32["pool"] + S32_mlp_cb + S32_mlp_pool + S32_mlp_g2g) / 5.0)

    S31_plda_grp = rp.zscore((S31_plda + clda31["pool"] + clda31["cent"]) / 3.0)
    S32_plda_grp = rp.zscore((S32_plda + clda32["pool"] + clda32["cent"]) / 3.0)
    S31_mlp_grp = rp.zscore((S31_mlp_cb + S31_mlp_pool + 0.5 * S31_mlp_g2g) / 2.5)
    S32_mlp_grp = rp.zscore((S32_mlp_cb + S32_mlp_pool + 0.5 * S32_mlp_g2g) / 2.5)

    out = {
        "config": {"epochs": epochs, "seeds": seeds, "d_in": d_in, "hidden": 768, "emb_dim": 256, "train_games": int(len(tg)), "train_players": int(len(np.unique(player[tg]))), "val_overlap": 0},
        "v6_baseline": {
            "s31_oof_rr": round(float(v6_base["r31"].mean()), 6),
            "s31_oof_top1": round(float(v6_base["t31"].mean()), 6),
            "s32_frozen_rr": round(float(v6_base["r32"].mean()), 6),
            "s32_frozen_top1": round(float(v6_base["t32"].mean()), 6),
            "s31_color": rcp.color_diagnostics(S_v6_oof31, A, color),
            "s32_color": rcp.color_diagnostics(S_v6_frz32, B, color),
        },
        "models": {},
    }

    eval_items = [
        ("g4_plda1610", S31_plda, S32_plda),
        ("g4_lda128_pool", clda31["pool"], clda32["pool"]),
        ("g4_mlp_s0_cent", s31_cent_list[0], s32_cent_list[0]),
        ("g4_mlp_s0_cbcent", s31_cb_list[0], s32_cb_list[0]),
        ("g4_mlp3_cent", S31_mlp_cent, S32_mlp_cent),
        ("g4_mlp3_cbcent", S31_mlp_cb, S32_mlp_cb),
        ("g4_mlp3_cat_cbcent", S31_cat_cb, S32_cat_cb),
        ("g4_mlp3_pool", S31_mlp_pool, S32_mlp_pool),
        ("g4_mlp3_g2g", S31_mlp_g2g, S32_mlp_g2g),
        ("g4_mix_std", S31_mix_std, S32_mix_std),
        ("g4_mix_cb", S31_mix_cb, S32_mix_cb),
        ("g4_mix_all5", S31_mix_all, S32_mix_all),
        ("g4_2feat_plda_mlp", np.stack([S31_plda_grp, S31_mlp_grp], axis=-1), np.stack([S32_plda_grp, S32_mlp_grp], axis=-1)),
        ("g4_3feat_plda_pool_cb", np.stack([S31_plda, S31_mlp_pool, S31_mlp_cb], axis=-1), np.stack([S32_plda, S32_mlp_pool, S32_mlp_cb], axis=-1)),
    ]
    for name, s31, s32 in eval_items:
        out["models"][name] = rcp.eval_with_color_fast(name, s31, s32, A, B, v6_base, color)

    # Export reusable validation score matrices & embeddings!
    np.savez_compressed(
        export_dir / "g4_val_scores.npz",
        s31_plda=S31_plda.astype(np.float32),
        s32_plda=S32_plda.astype(np.float32),
        s31_lda_pool=clda31["pool"].astype(np.float32),
        s32_lda_pool=clda32["pool"].astype(np.float32),
        s31_lda_cent=clda31["cent"].astype(np.float32),
        s32_lda_cent=clda32["cent"].astype(np.float32),
        s31_mlp3_cent=S31_mlp_cent.astype(np.float32),
        s32_mlp3_cent=S32_mlp_cent.astype(np.float32),
        s31_mlp3_cbcent=S31_mlp_cb.astype(np.float32),
        s32_mlp3_cbcent=S32_mlp_cb.astype(np.float32),
        s31_mlp3_pool=S31_mlp_pool.astype(np.float32),
        s32_mlp3_pool=S32_mlp_pool.astype(np.float32),
        s31_mlp3_g2g=S31_mlp_g2g.astype(np.float32),
        s32_mlp3_g2g=S32_mlp_g2g.astype(np.float32),
        s31_mix_cb=S31_mix_cb.astype(np.float32),
        s32_mix_cb=S32_mix_cb.astype(np.float32),
        s31_mix_all5=S31_mix_all.astype(np.float32),
        s32_mix_all5=S32_mix_all.astype(np.float32),
        s31_plda_grp=S31_plda_grp.astype(np.float32),
        s32_plda_grp=S32_plda_grp.astype(np.float32),
        s31_mlp_grp=S31_mlp_grp.astype(np.float32),
        s32_mlp_grp=S32_mlp_grp.astype(np.float32),
    )
    np.savez_compressed(
        export_dir / "g4_val_embs.npz",
        games=vgs_all.astype(np.int32),
        emb_s0=seed_embs[0].astype(np.float16),
        emb_s1=seed_embs[1].astype(np.float16),
        emb_s2=seed_embs[2].astype(np.float16),
        emb_lda128=Ev_lda128.astype(np.float16),
    )

    out["total_elapsed_s"] = round(time.time() - T0, 1)
    with open(out_dir / "val_results.json", "w") as f:
        json.dump(out, f, indent=2)
    log(f"Step 2 COMPLETE in {out['total_elapsed_s']}s! Wrote {out_dir / 'val_results.json'} and {export_dir}")


if __name__ == "__main__":
    main()
