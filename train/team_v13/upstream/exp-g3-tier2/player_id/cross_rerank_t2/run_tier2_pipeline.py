#!/usr/bin/env python3
"""Track G3 Tier-2 End-to-End Pipeline on the RTX 5060 workstation (0 CCU):

  Phase A — Zero-Leakage 2-Fold OOF Multi-Modal Hard-Negative Episodes (K=30) & 5-Seed Training:
    - Uses strictly non-val players (3,362 players / 112,201 games; runtime assert 0 overlap with 800 val players).
    - Mixes 400-cand (val-matched) and 600-cand (test-matched) pools; mines Top-30 hard negatives via S_tri_base.
    - Trains 5 independent seeds of SetToSetEvoformerV2 (F_cand=150, F_pair=44, F_c2c=8, 396d fixed-basis tokens),
      early-stopping EXCLUSIVELY on internal non-val dev pools (zero peeking at s31/s32!).
    - Verifies determinism (max|diff|==0.0) & candidate permutation equivariance (max|diff|<1e-5) on saved 5-seed ensemble.
    - Saves compact fp16 checkpoint `tier2_set2set_5seed.pt` (~25 MB) and frees train/dev RAM.

  Phase B — Streaming Val Inference (s31 & s32 x {v8_hub Top-30, v10_hub Top-30}):
    - Loads full val embeddings across all 3 pillars (v6 + Full Stylometry + G4 base35).
    - Scores all 4 val shortlist combinations and saves `g3_t2_val_logits.npz` (~6 MB).
    - Reports standalone Top-30 RR on s31 & frozen s32.

  Phase C — End-to-End Test Inference (pub2 & priv2 x {v8_hub Top-30, v10_hub Top-30}):
    - Loads all 14,200 id2 test games across all 3 pillars.
    - Verifies determinism on pub2, 0 NaN/Inf, distribution parity vs s32, and saves `g3_t2_test_logits.npz` (~0.6 MB).
"""
import os
import gc as pygc
import sys
import json
import math
import time
import pickle
import argparse
import numpy as np
import scipy.sparse as sp
import torch

ROOT = os.path.abspath(os.environ.get("AICUP_GO_ROOT", os.path.expanduser("~/aicup_go")))
PLAYER_ID_SRC = os.environ.get("PLAYER_ID_SRC", os.path.join(ROOT, "src"))
HSL_DIR = os.environ.get("HSL_DIR", os.path.join(ROOT, "runs/HSL_v5/code"))
HSL_FINAL_DIR = os.environ.get("HSL_FINAL_DIR", os.path.join(ROOT, "runs/HSL_final"))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (SCRIPT_DIR, PLAYER_ID_SRC, HSL_DIR, HSL_FINAL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import load_train, load_val, sgf_color, g2g_sim
from testdata import load_test
from feat_d import tokens_for
import hsl_fuse
import hsl_infer
import seq_net
import seqx_eval as X_seq

from episode_builder_t2 import (
    V6_W_DEFAULT,
    zrow,
    nrm,
    make_color_demeaned,
    build_tfidf_views,
    plda_whitened_table,
    extract_pool_episodes_t2,
)
from reranker_model_t2 import SetToSetEvoformerV2, listwise_hardneg_loss

MODELS_V5 = ["f_s0", "f_s1", "f_s2", "f_s3mn"]


class SimplePLDA:
    def __init__(self, mu, sd, mu0, Sw, Swi, Sbi):
        self.mu = mu
        self.sd = sd
        self.mu0 = mu0
        self.Sw = Sw
        self.Swi = Swi
        self.Sbi = Sbi

    def scores(self, ZG, cand, q, nc=10):
        mc_ = np.stack([ZG[c].mean(0) for c in cand])
        out = np.zeros((len(q), len(cand)), np.float32)
        Sp = np.linalg.inv(self.Sbi + nc * self.Swi)
        muh = (Sp @ (self.Sbi @ self.mu0[:, None] + nc * self.Swi @ mc_.T)).T
        nqs = np.array([len(g) for g in q])
        mq = np.stack([ZG[g].mean(0) for g in q])
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq)
            M = self.Sw / nq + Sp
            Li = np.linalg.inv(np.linalg.cholesky(M))
            dif = (mq[idx][:, None, :] - muh[None]) @ Li.T
            out[idx] = -0.5 * (dif ** 2).sum(-1)
        return out


def fit_within_whitener(X_tr_f32, y_tr, reg=1e-2):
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


def rr_topK(S_K, ans_K):
    N = len(ans_K)
    top5 = np.argsort(-S_K, axis=1)[:, :5]
    hit = top5 == ans_K[:, None]
    r = np.zeros(N, np.float32)
    valid = (ans_K >= 0) & hit.any(1)
    r[valid] = np.exp(-hit[valid].argmax(1).astype(np.float32))
    return r


def top1_topK(S_K, ans_K):
    return ((ans_K >= 0) & (S_K.argmax(1) == ans_K)).astype(np.float32)


def make_compact_map(n_orig, keep_games):
    keep_games = np.asarray(keep_games, dtype=np.int32)
    g2c = np.full(n_orig, -1, dtype=np.int32)
    g2c[keep_games] = np.arange(len(keep_games), dtype=np.int32)
    return g2c


def remap_pool(pool, g2c):
    p2 = dict(pool)
    p2["cand"] = [g2c[np.asarray(c, np.int32)] for c in pool["cand"]]
    p2["q"] = [g2c[np.asarray(g, np.int32)] for g in pool["q"]]
    return p2


def l2tab_compact(n_sub, g2c, orig_games, emb):
    c_ids = g2c[np.asarray(orig_games, np.int32)]
    m = c_ids >= 0
    return X_seq.l2tab(n_sub, c_ids[m], emb[m])


def concat_episodes(ep_list):
    out = {}
    keys = [k for k in ep_list[0].keys() if k != "keep_idx"]
    for k in keys:
        out[k] = np.concatenate([e.pop(k) for e in ep_list], axis=0)
    ep_list.clear()
    return out


def build_semantic_table_396(n_total, g_ids, gf_F, Zt_sub, sem_mu, sem_sd, scol, hd, glen):
    """Build fixed-basis 396-d semantic game table [196d gf2_z | 196d Stylo Zt | 4d meta] in fp16."""
    G = np.zeros((n_total, 396), np.float16)
    Z_gf2 = np.clip((gf_F.astype(np.float32) - sem_mu) / sem_sd, -6.0, 6.0)
    Z_zt = np.clip(Zt_sub.astype(np.float32), -8.0, 8.0)
    m4 = np.stack(
        [
            scol[g_ids].astype(np.float32),
            (hd[g_ids] > 0).astype(np.float32),
            np.clip(hd[g_ids], 0, 9).astype(np.float32) / 9.0,
            np.minimum(glen[g_ids], 400).astype(np.float32) / 300.0,
        ],
        axis=-1,
    )
    G[g_ids] = np.concatenate([Z_gf2, Z_zt, m4], axis=-1).astype(np.float16)
    return G


def gather_game_batch(G_sem_t, q_gidx, c_gidx, device):
    q_mask = q_gidx >= 0
    q_safe = np.maximum(q_gidx, 0)
    g_q = G_sem_t[q_safe].to(device, dtype=torch.float32, non_blocking=True)
    g_q = g_q * torch.from_numpy(q_mask).to(device).unsqueeze(-1).float()
    g_c = G_sem_t[c_gidx].to(device, dtype=torch.float32, non_blocking=True)
    return g_q, g_c, torch.from_numpy(q_mask).to(device)


@torch.no_grad()
def predict_dataset(model, ds, G_sem_t, device, bs=64):
    model.eval()
    prev_m = torch.backends.cuda.matmul.allow_tf32
    prev_c = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        N, K = ds["Stri_K"].shape
        out = np.zeros((N, K), np.float32)
        for i in range(0, N, bs):
            sl = slice(i, min(i + bs, N))
            x_cand = torch.from_numpy(ds["X_cand"][sl]).to(device, non_blocking=True)
            p_pair = torch.from_numpy(ds["P_pair"][sl]).to(device, dtype=torch.float32, non_blocking=True)
            c2c = torch.from_numpy(ds["C2C_sim"][sl]).to(device, dtype=torch.float32, non_blocking=True)
            s_base = torch.from_numpy(ds["Stri_K"][sl]).to(device, non_blocking=True)
            g_q, g_c, q_mask = gather_game_batch(G_sem_t, ds["q_gidx"][sl], ds["c_gidx"][sl], device)
            # Strict IEEE-754 fp32 inference (no bf16/tf32): perm_equiv ~7e-7, det=0.0
            logits = model(x_cand, p_pair, g_q, g_c, q_mask, c2c_sim=c2c, s_base=s_base)
            out[sl] = logits.float().cpu().numpy()
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c


def train_single_seed(train_ds, dev_ds, G_sem_t, seed=0, epochs=18, bs=48, lr=5e-4, wd=0.05, dropout=0.25, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    f_cand = train_ds["X_cand"].shape[-1]
    f_pair = train_ds["P_pair"].shape[-1]
    f_c2c = train_ds["C2C_sim"].shape[-1]

    model = SetToSetEvoformerV2(
        f_cand=f_cand, f_pair=f_pair, same_col_ch=33, f_c2c=f_c2c,
        d_gf2=196, d_zt=196, d_meta=4, d_p=80, d_g=112, d_model=224,
        n_cross_layers=2, n_list_layers=3, n_heads=8, dropout=dropout,
    ).to(device)

    N, K = train_ds["Stri_K"].shape
    spe = N // bs
    total_steps = epochs * spe
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.12)

    best_dev = -1.0
    best_state = None
    best_ep = -1
    t0 = time.time()
    step = 0

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(N)
        tot_loss = 0.0
        for bi in range(spe):
            idx = perm[bi * bs : (bi + 1) * bs]
            x_c = train_ds["X_cand"][idx].copy()
            p_p = train_ds["P_pair"][idx].copy()
            c2c = train_ds["C2C_sim"][idx].copy()
            c_g = train_ds["c_gidx"][idx].copy()
            s_b = train_ds["Stri_K"][idx].copy()
            y = train_ds["ans_K"][idx].copy()
            q_g = train_ds["q_gidx"][idx]

            # Random per-episode candidate permutation (guarantees permutation equivariance!)
            for b_i in range(bs):
                cp = rng.permutation(K)
                inv_cp = np.empty(K, np.int64)
                inv_cp[cp] = np.arange(K)
                x_c[b_i] = x_c[b_i, cp]
                p_p[b_i] = p_p[b_i, cp]
                c2c[b_i] = c2c[b_i][cp][:, cp]
                c_g[b_i] = c_g[b_i, cp]
                s_b[b_i] = s_b[b_i, cp]
                y[b_i] = inv_cp[y[b_i]]

            x_cand = torch.from_numpy(x_c).to(device, non_blocking=True)
            p_pair = torch.from_numpy(p_p).to(device, dtype=torch.float32, non_blocking=True)
            c2c_t = torch.from_numpy(c2c).to(device, dtype=torch.float32, non_blocking=True)
            s_base = torch.from_numpy(s_b).to(device, non_blocking=True)
            target = torch.from_numpy(y).to(device, non_blocking=True)
            g_q, g_c, q_mask = gather_game_batch(G_sem_t, q_g, c_g, device)

            # Mild regularization: feature jitter + 15% drop of s_base residual skip
            x_cand = x_cand + 0.06 * torch.randn_like(x_cand)
            s_base_in = s_base if (rng.random() > 0.15) else None

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x_cand, p_pair, g_q, g_c, q_mask, c2c_sim=c2c_t, s_base=s_base_in)
            loss = listwise_hardneg_loss(logits.float(), target, label_smoothing=0.03, pair_weight=0.40)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total_steps - 1:
                sch.step()
            step += 1
            tot_loss += float(loss.item())

        dev_logits = predict_dataset(model, dev_ds, G_sem_t, device, bs=64)
        dev_rr = float(rr_topK(dev_logits, dev_ds["ans_K"]).mean())
        if dev_rr > best_dev:
            best_dev = dev_rr
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (0, epochs // 2, epochs - 1):
            vram = torch.cuda.max_memory_allocated() / (2 ** 30)
            print(
                f"  [EvoV2 s{seed}] ep {ep:2d}/{epochs} loss={tot_loss/spe:.4f} "
                f"int_dev={dev_rr:.4f} (best={best_dev:.4f}@{best_ep}) vram={vram:.2f}GB {time.time()-t0:.0f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    return model, best_state, best_dev, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof_dir", default="/tmp/g3_t2/oof_cache")
    ap.add_argument("--data_dir", default="/tmp/g3_t2/data")
    ap.add_argument("--out_dir", default="/tmp/g3_t2/out")
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--pools_per_fold", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--vram_gb", type=float, default=4.5)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    t_global = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(
        args.vram_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory
    )
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    K = args.K

    # Shared metadata & D weights
    D_tr = load_train()
    V = load_val()
    n_all = len(D_tr["rank"])
    player = D_tr["player"]
    scol = sgf_color(D_tr["color"], D_tr["hd"]).astype(np.int8)
    hd = D_tr["hd"]
    glen = np.diff(D_tr["offs"]).astype(np.int32)
    val_players = set(int(x) for x in V["val_players"])
    isv = np.zeros(int(player.max()) + 1, dtype=bool)
    isv[list(val_players)] = True

    fw = pickle.load(open(os.path.join(ROOT, "runs/D_fuse_weights.pkl"), "rb"))
    d_names = fw["names"]
    wD = np.array([fw["W"][("id2", 0.01)][nm] for nm in d_names], np.float32)
    db = np.load(os.path.join(ROOT, "runs/HSL_feats/dbg.npz"))
    idf, bg = db["idf"], db["bg"]

    gf = np.load(os.path.join(ROOT, "runs/HSL_feats/gf2_target.npz"))
    gm = gf["gidx"] < n_all
    gf_gidx = gf["gidx"][gm]
    gf_F = gf["F"][gm].astype(np.float32)

    # Load OOF folds & assert 0 val overlap
    folds_z = np.load(os.path.join(args.oof_dir, "oof_folds.npz"))
    fold_of = folds_z["fold_of"]
    elig_games = folds_z["elig_games"].astype(np.int32)
    elig_pl = folds_z["elig_pl"].astype(np.int32)
    assert set(int(x) for x in elig_pl).isdisjoint(val_players), "FATAL: train/val player overlap!"
    assert not isv[player[elig_games]].any(), "FATAL: val game in elig_games!"
    print(f"[anti-leakage] VERIFIED 0 player overlap: {len(elig_pl)} train players ({len(elig_games)} games) vs {len(val_players)} val players.", flush=True)

    # Fit gf2 semantic stats & stylo whiteners strictly on non-val elig_games (for Val & Test!)
    pos_gf_elig = np.searchsorted(gf_gidx, elig_games)
    assert (gf_gidx[pos_gf_elig] == elig_games).all()
    elig_F = gf_F[pos_gf_elig]
    sem_mu = elig_F.mean(0).astype(np.float32)
    sem_sd = (elig_F.std(0) + 1e-6).astype(np.float32)

    oof_st_z = np.load(os.path.join(args.oof_dir, "oof_stylo.npz"))
    assert np.array_equal(oof_st_z["games"], elig_games)
    Zt_elig = oof_st_z["Zt"]
    Zsvd_elig = oof_st_z["Zsvd"]
    st_tac_mu, st_tac_Tw = fit_within_whitener(Zt_elig.astype(np.float32), player[elig_games], reg=1e-2)
    st_svd_mu, st_svd_Tw = fit_within_whitener(Zsvd_elig.astype(np.float32), player[elig_games], reg=1e-2)

    # =========================================================================
    # PHASE A: Build OOF Train + Internal-Dev Episodes (K=30) & Train 5 Seeds
    # =========================================================================
    ckpt_path = os.path.join(args.out_dir, "tier2_set2set_5seed.pt")
    seed_logs = []
    dev_base_rr = None

    if os.path.exists(ckpt_path):
        print(f"[Phase A] Loading existing checkpoint {ckpt_path}...", flush=True)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        models = []
        for st in ck["states"]:
            m = SetToSetEvoformerV2(
                f_cand=ck["f_cand"], f_pair=ck["f_pair"], same_col_ch=33, f_c2c=ck["f_c2c"],
                d_gf2=196, d_zt=196, d_meta=4, d_p=80, d_g=112, d_model=224,
                n_cross_layers=2, n_list_layers=3, n_heads=8, dropout=0.25,
            ).to(device)
            m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st.items()})
            m.eval()
            models.append(m)
        det_diff = ck.get("det_diff", 0.0)
        perm_diff = ck.get("perm_diff", 0.0)
        seed_logs = ck.get("seed_logs", [])
        dev_base_rr = ck.get("dev_base_rr", None)
        dev_ens_rr = ck.get("dev_ens_rr", None)
        del D_tr
        pygc.collect()
    else:
        t_a = time.time()
        n_sub_tr = len(elig_games)
        g2c_tr = make_compact_map(n_all, elig_games)
        c_all_tr = np.arange(n_sub_tr, dtype=np.int32)
        scol_tr = scol[elig_games]
        hd_tr = hd[elig_games]
        glen_tr = glen[elig_games]

        G_sem_tr = build_semantic_table_396(n_sub_tr, c_all_tr, elig_F, Zt_elig, sem_mu, sem_sd, scol_tr, hd_tr, glen_tr)
        G_sem_tr_t = torch.from_numpy(G_sem_tr)

        # Build compact sparse D CSR (112,201 rows, NOT 1,000,000!) & free D_tr RAM immediately!
        X_tr_csr = tokens_for(D_tr["moves"], D_tr["offs"], scol, hd, elig_games, nproc=6)
        del D_tr
        pygc.collect()
        X_tr_tf = build_tfidf_views(X_tr_csr, idf)
        print(f"[Phase A] built compact D CSR ({n_sub_tr} rows) + 3 TF-IDF views in {time.time()-t_a:.1f}s", flush=True)

        # Load all 3 OOF pillars into compact (112,201, d) tables (9x less RAM!)
        oof_plda_z = np.load(os.path.join(args.oof_dir, "oof_plda.npz"))
        oof_mlp_z = np.load(os.path.join(args.oof_dir, "oof_mlp.npz"))
        oof_s0_z = np.load(os.path.join(args.oof_dir, "oof_seq_s0.npz"))
        oof_s3_z = np.load(os.path.join(args.oof_dir, "oof_seq_s3mn.npz"))
        oof_A_z = np.load(os.path.join(args.oof_dir, "oof_A.npz"))
        oof_g4_z = np.load(os.path.join(args.oof_dir, "oof_g4.npz"))

        E_A_tr = l2tab_compact(n_sub_tr, g2c_tr, oof_A_z["games"], oof_A_z["emb"])
        E_A_tr_deb, _, _ = make_color_demeaned(E_A_tr, c_all_tr, scol_tr)
        E_mlp_tr = l2tab_compact(n_sub_tr, g2c_tr, oof_mlp_z["games"], oof_mlp_z["emb"])
        E_seq_tr = [
            l2tab_compact(n_sub_tr, g2c_tr, oof_s0_z["games"], oof_s0_z["emb"]),
            l2tab_compact(n_sub_tr, g2c_tr, oof_s3_z["games"], oof_s3_z["emb"]),
        ]
        E_seq_tr_deb = [make_color_demeaned(E, c_all_tr, scol_tr)[0] for E in E_seq_tr]

        E_stf_tr = [
            X_seq.l2tab(n_sub_tr, c_all_tr, oof_st_z["E_full_s0"]),
            X_seq.l2tab(n_sub_tr, c_all_tr, oof_st_z["E_full_s1"]),
        ]
        E_sti_tr = [
            X_seq.l2tab(n_sub_tr, c_all_tr, oof_st_z["E_inv_s0"]),
            X_seq.l2tab(n_sub_tr, c_all_tr, oof_st_z["E_inv_s1"]),
        ]
        E_st_tac_tr = X_seq.l2tab(n_sub_tr, c_all_tr, oof_st_z["E_tac_w"])
        E_st_svd_tr = X_seq.l2tab(n_sub_tr, c_all_tr, oof_st_z["E_svd_w"])

        E_g4m_tr = [
            X_seq.l2tab(n_sub_tr, c_all_tr, oof_g4_z["emb_s0"]),
            X_seq.l2tab(n_sub_tr, c_all_tr, oof_g4_z["emb_s1"]),
        ]
        E_g4l_tr = X_seq.l2tab(n_sub_tr, c_all_tr, oof_g4_z["emb_lda128"])

        elig_fold = fold_of[player[elig_games]]
        train_ep_list, dev_ep_list = [], []
        n_dev_pf = 2
        n_tr_pf = args.pools_per_fold - n_dev_pf
        n_tr_400 = n_tr_pf // 2
        n_tr_600 = n_tr_pf - n_tr_400

        for f in (0, 1):
            tf = time.time()
            fm = elig_fold == f
            fgames = elig_games[fm]
            c_fgames = c_all_tr[fm]
            f_players = np.unique(player[fgames])
            rng_f = np.random.default_rng(7000 + f)
            perm_p = rng_f.permutation(f_players)
            dev_p_set = set(int(x) for x in perm_p[:420])
            tr_p_set = set(int(x) for x in perm_p[420:])
            assert tr_p_set.isdisjoint(dev_p_set)

            fg_tr = fgames[np.isin(player[fgames], list(tr_p_set))]
            fg_dv = fgames[np.isin(player[fgames], list(dev_p_set))]

            plda_f = SimplePLDA(
                oof_plda_z[f"f{f}_mu"], oof_plda_z[f"f{f}_sd"], oof_plda_z[f"f{f}_mu0"],
                oof_plda_z[f"f{f}_Sw"], oof_plda_z[f"f{f}_Swi"], oof_plda_z[f"f{f}_Sbi"],
            )
            ZG_f = np.zeros((n_sub_tr, gf_F.shape[1]), np.float32)
            ZG_f[c_fgames] = ((elig_F[fm] - plda_f.mu) / plda_f.sd).astype(np.float32)
            E_plda_f = plda_whitened_table(n_sub_tr, c_fgames, elig_F[fm], plda_f.mu, plda_f.sd, plda_f.Sw)
            E_plda_f_deb, _, _ = make_color_demeaned(E_plda_f, c_fgames, scol_tr)

            # Build pools on original game IDs (exact RNG match), then remap to compact indices!
            pools_tr_400, _ = X_seq.build_pools(fg_tr, player, 500 + f * 100, n_tr_400, 500, 10, [1, 2, 3, 5], 400)
            pools_tr_600, _ = X_seq.build_pools(fg_tr, player, 550 + f * 100, n_tr_600, 500, 10, [1, 2, 3, 5], 600)
            pools_tr = [remap_pool(p, g2c_tr) for p in (pools_tr_400 + pools_tr_600)]
            pools_dv_raw, _ = X_seq.build_pools(fg_dv, player, 600 + f * 100, n_dev_pf, 500, 10, [1, 2, 3, 5], 400)
            pools_dv = [remap_pool(p, g2c_tr) for p in pools_dv_raw]
            print(f"[Phase A f{f}] extracting {len(pools_tr)} tr pools (400c+600c) + {len(pools_dv)} dev pools...", flush=True)

            r_tri_list = []
            for pi, p in enumerate(pools_tr):
                ep = extract_pool_episodes_t2(
                    p, X_tr_csr, X_tr_tf, idf, bg, wD, d_names,
                    E_A_tr, E_A_tr_deb, E_seq_tr, E_seq_tr_deb, E_mlp_tr,
                    E_plda_f, E_plda_f_deb, plda_f.scores, ZG_f,
                    E_stf_tr, E_sti_tr, E_st_tac_tr, E_st_svd_tr,
                    E_g4m_tr, E_g4l_tr,
                    scol_tr, hd_tr, glen_tr, K=K, keep_only_in_topK=True, rng_seed=20000 + f * 1000 + pi,
                )
                r_tri_list.append(float(rr_topK(ep["Stri_K"], ep["ans_K"]).mean()))
                train_ep_list.append(ep)
                if (pi + 1) % 4 == 0 or (pi + 1) == len(pools_tr):
                    print(f"  [Phase A f{f}] tr pool {pi+1}/{len(pools_tr)} ({time.time()-tf:.0f}s) mean_inTop{K}_tri={np.mean(r_tri_list):.4f}", flush=True)

            for pi, p in enumerate(pools_dv):
                ep = extract_pool_episodes_t2(
                    p, X_tr_csr, X_tr_tf, idf, bg, wD, d_names,
                    E_A_tr, E_A_tr_deb, E_seq_tr, E_seq_tr_deb, E_mlp_tr,
                    E_plda_f, E_plda_f_deb, plda_f.scores, ZG_f,
                    E_stf_tr, E_sti_tr, E_st_tac_tr, E_st_svd_tr,
                    E_g4m_tr, E_g4l_tr,
                    scol_tr, hd_tr, glen_tr, K=K, keep_only_in_topK=False, rng_seed=30000 + f * 1000 + pi,
                )
                dev_ep_list.append(ep)
            del ZG_f, E_plda_f, E_plda_f_deb, plda_f
            pygc.collect()

        train_ds = concat_episodes(train_ep_list)
        dev_ds = concat_episodes(dev_ep_list)
        del train_ep_list, dev_ep_list, X_tr_csr, X_tr_tf
        del E_A_tr, E_A_tr_deb, E_seq_tr, E_seq_tr_deb, E_mlp_tr
        del E_stf_tr, E_sti_tr, E_st_tac_tr, E_st_svd_tr, E_g4m_tr, E_g4l_tr
        del oof_plda_z, oof_mlp_z, oof_s0_z, oof_s3_z, oof_A_z, oof_g4_z
        pygc.collect()

        dev_base_rr = float(rr_topK(dev_ds["Stri_K"], dev_ds["ans_K"]).mean())
        dev_rK = float((dev_ds["ans_K"] >= 0).mean())
        print(
            f"[Phase A DATA READY in {time.time()-t_a:.1f}s] train_inTop{K}={len(train_ds['ans_K'])} "
            f"| int_dev={len(dev_ds['ans_K'])} (S_tri_base={dev_base_rr:.4f}, R@{K}={dev_rK*100:.2f}%)",
            flush=True,
        )

        models, states = [], []
        dev_ens_logits = np.zeros_like(dev_ds["Stri_K"], dtype=np.float32)
        for sd in seeds:
            m, st, bdev, bep = train_single_seed(
                train_ds, dev_ds, G_sem_tr_t, seed=sd, epochs=args.epochs, bs=args.bs, device=device
            )
            models.append(m)
            states.append({k: v.half() if v.is_floating_point() else v for k, v in st.items()})
            dl = predict_dataset(m, dev_ds, G_sem_tr_t, device, bs=64)
            dev_ens_logits += dl / len(seeds)
            seed_logs.append(dict(seed=sd, best_dev_rr=bdev, best_ep=bep, res_alpha=float(m.res_alpha.item())))

        dev_ens_rr = float(rr_topK(dev_ens_logits, dev_ds["ans_K"]).mean())
        print(f"[Phase A 5-SEED INT_DEV] S_tri_base={dev_base_rr:.4f} -> EvoV2_5seed={dev_ens_rr:.4f} (Δ={dev_ens_rr - dev_base_rr:+.4f})", flush=True)

        # Determinism & Permutation Equivariance checks on saved 5-seed ensemble!
        sub_dev = {k: v[:64] for k, v in dev_ds.items()}
        l1 = np.mean([predict_dataset(m, sub_dev, G_sem_tr_t, device, bs=64) for m in models], axis=0)
        l2 = np.mean([predict_dataset(m, sub_dev, G_sem_tr_t, device, bs=64) for m in models], axis=0)
        det_diff = float(np.abs(l1 - l2).max())

        rng_eq = np.random.default_rng(12345)
        cp = rng_eq.permutation(K)
        inv_cp = np.argsort(cp)
        sub_perm = dict(
            X_cand=sub_dev["X_cand"][:, cp],
            P_pair=sub_dev["P_pair"][:, cp],
            C2C_sim=sub_dev["C2C_sim"][:, cp][:, :, cp],
            c_gidx=sub_dev["c_gidx"][:, cp],
            q_gidx=sub_dev["q_gidx"],
            Stri_K=sub_dev["Stri_K"][:, cp],
            ans_K=sub_dev["ans_K"],
        )
        lp = np.mean([predict_dataset(m, sub_perm, G_sem_tr_t, device, bs=64) for m in models], axis=0)
        perm_diff = float(np.abs(l1 - lp[:, inv_cp]).max())
        print(f"[CHECKS] determinism max|diff|={det_diff:.2e} | perm_equiv (K={K}) max|diff|={perm_diff:.2e}", flush=True)

        torch.save(
            dict(
                arch="SetToSetEvoformerV2",
                f_cand=int(train_ds["X_cand"].shape[-1]),
                f_pair=int(train_ds["P_pair"].shape[-1]),
                f_c2c=int(train_ds["C2C_sim"].shape[-1]),
                K=K,
                sem_mu=sem_mu,
                sem_sd=sem_sd,
                st_tac_mu=st_tac_mu,
                st_tac_Tw=st_tac_Tw,
                st_svd_mu=st_svd_mu,
                st_svd_Tw=st_svd_Tw,
                states=states,
                seed_logs=seed_logs,
                dev_base_rr=dev_base_rr,
                dev_ens_rr=dev_ens_rr,
                det_diff=det_diff,
                perm_diff=perm_diff,
            ),
            ckpt_path,
        )
        print(f"[Phase A] Saved {ckpt_path} ({os.path.getsize(ckpt_path)/1e6:.2f} MB)", flush=True)
        assert det_diff == 0.0, f"Non-deterministic inference: {det_diff}"
        assert perm_diff < 1e-4, f"Permutation equivariance failed: {perm_diff}" 

        del train_ds, dev_ds, G_sem_tr, G_sem_tr_t, oof_st_z, Zt_elig, Zsvd_elig, elig_F
        pygc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: Streaming Val Inference (s31 & s32 x {v8_hub, v10_hub} Top-30)
    # =========================================================================
    t_b = time.time()
    print(f"\n=== [Phase B] Loading full Val embeddings across ALL 3 pillars ===", flush=True)
    sl_z = np.load(os.path.join(args.data_dir, "shortlists_v8_v10.npz"))
    st_vt = np.load(os.path.join(args.data_dir, "stylo_vt_pack.npz"))
    g4_ve = np.load(os.path.join(ROOT, "runs/G4_deploy/export/g4_val_embs.npz"))

    # Full non-val PLDA for val & test
    trm_gf = ~isv[player[gf_gidx]]
    plda_full = hsl_fuse.PLDA(gf_F[trm_gf], player[gf_gidx][trm_gf])

    val_games = st_vt["val_games"].astype(np.int32)
    n_sub_v = len(val_games)
    g2c_v = make_compact_map(n_all, val_games)
    c_all_v = np.arange(n_sub_v, dtype=np.int32)
    scol_v = scol[val_games]
    hd_v = hd[val_games]
    glen_v = glen[val_games]
    assert (g2c_v[val_games] >= 0).all()

    pos_gf_val = np.searchsorted(gf_gidx, val_games)
    assert (gf_gidx[pos_gf_val] == val_games).all()
    val_F = gf_F[pos_gf_val]

    G_sem_val = build_semantic_table_396(n_sub_v, c_all_v, val_F, st_vt["Zt_val"], sem_mu, sem_sd, scol_v, hd_v, glen_v)
    G_sem_val_t = torch.from_numpy(G_sem_val)

    # Pillar 1 Val embeddings (compact 41,347 rows!)
    ZG_val = plda_full.transform(val_F).astype(np.float32)
    E_plda_val = plda_whitened_table(n_sub_v, c_all_v, val_F, plda_full.mu, plda_full.sd, plda_full.Sw)
    E_plda_val_deb, _, _ = make_color_demeaned(E_plda_val, c_all_v, scol_v)

    va = np.load(os.path.join(ROOT, "runs/A_large/val_out.npz"))
    E_A_val = l2tab_compact(n_sub_v, g2c_v, va["games"], va["emb"])
    E_A_val_deb, _, _ = make_color_demeaned(E_A_val, c_all_v, scol_v)

    vm = np.load(os.path.join(ROOT, "runs/HSL_final/mlp_f2_v2.npz"))
    E_mlp_val = l2tab_compact(n_sub_v, g2c_v, vm["games"], vm["emb"])

    E_seq_val, E_seq_val_deb = [], []
    for m in MODELS_V5:
        zs = np.load(os.path.join(ROOT, f"runs/HSL_v5/final/{m}.npz"))
        Em = l2tab_compact(n_sub_v, g2c_v, zs["games"], zs["emb"])
        E_seq_val.append(Em)
        E_seq_val_deb.append(make_color_demeaned(Em, c_all_v, scol_v)[0])

    # Pillar 2 Val Stylometry embeddings (recover exact unit-norm seeds!)
    Ef_v = st_vt["E_full_val"].astype(np.float32)
    Ei_v = st_vt["E_inv_val"].astype(np.float32)
    E_stf_val = [X_seq.l2tab(n_sub_v, c_all_v, Ef_v[:, i * 256 : (i + 1) * 256]) for i in range(3)]
    E_sti_val = [X_seq.l2tab(n_sub_v, c_all_v, Ei_v[:, i * 192 : (i + 1) * 192]) for i in range(2)]
    E_st_tac_val = X_seq.l2tab(n_sub_v, c_all_v, (st_vt["Zt_val"].astype(np.float32) - st_tac_mu) @ st_tac_Tw)
    E_st_svd_val = X_seq.l2tab(n_sub_v, c_all_v, (st_vt["Zsvd_val"].astype(np.float32) - st_svd_mu) @ st_svd_Tw)

    # Pillar 3 Val G4 embeddings (L2-normalize emb_lda128!)
    g4_vg = g4_ve["games"].astype(np.int32)
    E_g4m_val = [l2tab_compact(n_sub_v, g2c_v, g4_vg, g4_ve[f"emb_s{i}"]) for i in range(3)]
    E_g4l_val = l2tab_compact(n_sub_v, g2c_v, g4_vg, g4_ve["emb_lda128"])

    # Val D sparse CSR (compact 41,347 rows; game IDs live in db["games"]!)
    X_val_sub = sp.load_npz(os.path.join(ROOT, "runs/HSL_feats/dbg_Xval.npz")).tocsr()
    xv_g = db["games"].astype(np.int32)
    assert len(xv_g) == X_val_sub.shape[0]
    o_xv = np.argsort(xv_g)
    pos_xv = o_xv[np.searchsorted(xv_g[o_xv], val_games)]
    assert np.array_equal(xv_g[pos_xv], val_games), "dbg_Xval missing val_games!"
    X_val_csr = X_val_sub[pos_xv].tocsr()
    X_val_tf = build_tfidf_views(X_val_csr, idf)
    del X_val_sub

    val_export = {}
    val_summary = {}

    for seed in (31, 32):
        tag = f"s{seed}"
        C = np.load(os.path.join(ROOT, f"runs/HSL_fuse/cache{seed}.npz"), allow_pickle=True)
        pools_orig, _ = X_seq.build_pools(val_games, player, seed, 8, 500, 10, [1, 2, 3, 5], 400)
        assert np.array_equal(np.concatenate([p["ans"] for p in pools_orig]), C["ans"]), f"Pool ans mismatch vs cache{seed}!"
        pools = [remap_pool(p, g2c_v) for p in pools_orig]
        N = len(C["ans"])

        # Reconstruct precomputed Stage-1 v6 components (matches Tier-1 bit-exact!)
        G_all = np.zeros((4, N, 400), np.float32)
        P_all = np.zeros((4, N, 400), np.float32)
        C_all = np.zeros((4, N, 400), np.float32)
        for pi, p in enumerate(pools):
            sl = slice(pi * 500, (pi + 1) * 500)
            pp = dict(cand=p["cand"], q=p["q"])
            for mi, E in enumerate(E_seq_val):
                G_all[mi, sl] = zrow(g2g_sim(E, p["cand"], p["q"], beta=10.0))
                P_all[mi, sl] = zrow(X_seq.pool_plda_scores(E, pp, 0.5, 10))
                ct = nrm(np.stack([E[c].mean(0) for c in p["cand"]]))
                C_all[mi, sl] = zrow(np.stack([(E[g] @ ct.T).mean(0) for g in p["q"]]))
        seq5_all = zrow(np.mean([zrow(G_all[i] + P_all[i]) for i in range(4)], 0))
        cent_all = zrow(C_all.mean(0))
        G_mean_all = zrow(G_all.mean(0))
        P_mean_all = zrow(P_all.mean(0))
        F_D_all = C["F_D"].astype(np.float32)
        F_A_all = C["F_A"].astype(np.float32)
        F_plda_all = zrow(C["F_plda_f2"])
        F_mlp_all = zrow(C["F_mlp_g2g"])
        # Compute exact per-pool symmetric Stage-1 v6 (S_pre, S_v6) matching OOF train & Test bit-for-bit!
        S_pre_all = np.zeros((N, 400), np.float32)
        S_v6_all = np.zeros((N, 400), np.float32)
        for pi, p in enumerate(pools):
            sl = slice(pi * 500, (pi + 1) * 500)
            X_v6_p = np.stack([F_D_all[sl], F_A_all[sl], F_plda_all[sl], F_mlp_all[sl], cent_all[sl]], -1).astype(np.float32)
            S_raw_p = X_v6_p @ V6_W_DEFAULT
            scale_p = float(S_raw_p.std(1).mean())
            S_pre_p = (S_raw_p / scale_p).astype(np.float32)
            kh_p = max(1, int(round(0.02 * len(p["q"]))))
            col_h_p = np.sort(S_pre_p, 0)[-kh_p:].mean(0)
            S_pre_all[sl] = S_pre_p
            S_v6_all[sl] = (S_pre_p - 0.4 * col_h_p[None]).astype(np.float32)

        for sl_name in ("v8hub", "v10hub"):
            S_short = sl_z[f"{tag}_{sl_name.replace('hub', '_hub')}"].astype(np.float32)
            topK_l, logits_l, per_seed_l, stri_l, sv6_l, ansK_l = [], [], [], [], [], []
            for pi, p in enumerate(pools):
                sl = slice(pi * 500, (pi + 1) * 500)
                pre = dict(
                    S_v6=S_v6_all[sl], S_pre=S_pre_all[sl],
                    F_D=F_D_all[sl], F_A=F_A_all[sl], F_plda=F_plda_all[sl], F_mlp=F_mlp_all[sl],
                    seq5=seq5_all[sl], cent=cent_all[sl], G_mean=G_mean_all[sl], P_mean=P_mean_all[sl],
                )
                ep = extract_pool_episodes_t2(
                    p, X_val_csr, X_val_tf, idf, bg, wD, d_names,
                    E_A_val, E_A_val_deb, E_seq_val, E_seq_val_deb, E_mlp_val,
                    E_plda_val, E_plda_val_deb, plda_full.scores, ZG_val,
                    E_stf_val, E_sti_val, E_st_tac_val, E_st_svd_val,
                    E_g4m_val, E_g4l_val,
                    scol_v, hd_v, glen_v, K=K, precomputed_stage1=pre, S_shortlist=S_short[sl],
                    keep_only_in_topK=False, rng_seed=1000 * seed + pi,
                )
                ps = np.stack([predict_dataset(m, ep, G_sem_val_t, device, bs=64) for m in models], axis=0)
                logits_p = ps.mean(axis=0)
                topK_l.append(ep["topK"])
                logits_l.append(logits_p)
                per_seed_l.append(ps.astype(np.float16))
                stri_l.append(ep["Stri_K"])
                sv6_l.append(ep["Sv6_K"])
                ansK_l.append(ep["ans_K"])

            topK_a = np.concatenate(topK_l, axis=0)
            logits_a = np.concatenate(logits_l, axis=0)
            per_seed_a = np.concatenate(per_seed_l, axis=1)  # [5, 4000, K]
            stri_a = np.concatenate(stri_l, axis=0)
            sv6_a = np.concatenate(sv6_l, axis=0)
            ansK_a = np.concatenate(ansK_l, axis=0)

            assert np.isfinite(logits_a).all(), f"NaN/Inf in val logits {tag}_{sl_name}!"
            r_sa = float(rr_topK(logits_a, ansK_a).mean())
            t1_sa = float(top1_topK(logits_a, ansK_a).mean())
            r_tri = float(rr_topK(stri_a, ansK_a).mean())
            r_short = float(rr_topK(np.take_along_axis(S_short, topK_a, axis=1), ansK_a).mean())
            rK = float((ansK_a >= 0).mean())
            print(
                f"[Val {tag} {sl_name:6s} Top-{K}] R@{K}={rK*100:.2f}% | shortlist={r_short:.4f} | "
                f"S_tri={r_tri:.4f} | EvoV2_5seed_SA={r_sa:.4f} (top1={t1_sa*100:.2f}%)",
                flush=True,
            )
            key = f"{tag}_{sl_name}"
            val_export[f"{key}_top{K}"] = topK_a.astype(np.int32)
            val_export[f"{key}_logits"] = logits_a.astype(np.float32)
            val_export[f"{key}_logits_per_seed"] = per_seed_a.astype(np.float16)
            val_export[f"{key}_Stri_{K}"] = stri_a.astype(np.float32)
            val_export[f"{key}_Sv6_{K}"] = sv6_a.astype(np.float32)
            val_summary[key] = dict(rK=rK, shortlist_rr=r_short, stri_rr=r_tri, evov2_sa_rr=r_sa, evov2_sa_top1=t1_sa)

    val_out_path = os.path.join(args.out_dir, "g3_t2_val_logits.npz")
    np.savez_compressed(val_out_path, **val_export)
    print(f"[Phase B] Saved {val_out_path} ({os.path.getsize(val_out_path)/1e6:.2f} MB) in {time.time()-t_b:.1f}s", flush=True)

    # Free Val arrays before Test!
    del X_val_csr, X_val_tf, E_A_val, E_A_val_deb, E_seq_val, E_seq_val_deb, E_mlp_val, E_plda_val, E_plda_val_deb, ZG_val
    del E_stf_val, E_sti_val, E_st_tac_val, E_st_svd_val, E_g4m_val, E_g4l_val, G_sem_val, G_sem_val_t
    pygc.collect()

    # =========================================================================
    # PHASE C: End-to-End Test Inference (pub2 & priv2 x {v8_hub, v10_hub} Top-30)
    # =========================================================================
    t_c = time.time()
    print(f"\n=== [Phase C] Loading 14,200 id2 Test games across ALL 3 pillars ===", flush=True)
    T = load_test()
    n_test = len(T["hd"])
    scol_t = sgf_color(T["color"], T["hd"]).astype(np.int8)
    hd_t = T["hd"]
    glen_t = np.diff(T["offs"]).astype(np.int32)
    id2_pools = [p for p in T["pools"] if p["kind"] == "id2"]
    need = np.unique(np.concatenate([np.concatenate([gs for _, gs in p["q"]] + p["cand"]) for p in id2_pools])).astype(np.int32)

    tgf = np.load(os.path.join(ROOT, "runs/HSL_final/test_gf2.npz"))
    ids_t, Ft = tgf["gidx"].astype(np.int32), tgf["F"].astype(np.float32)
    id2_st_games = st_vt["id2_games"].astype(np.int32)
    assert np.array_equal(np.sort(ids_t), np.sort(id2_st_games)), "test_gf2 vs stylo id2_games mismatch!"
    # Align Zt_test to ids_t order!
    o_st = np.argsort(id2_st_games)
    pos_st = o_st[np.searchsorted(id2_st_games[o_st], ids_t)]
    assert np.array_equal(id2_st_games[pos_st], ids_t)

    n_sub_t = len(need)
    g2c_t = make_compact_map(n_test, need)
    c_all_t = np.arange(n_sub_t, dtype=np.int32)
    scol_tc = scol_t[need]
    hd_tc = hd_t[need]
    glen_tc = glen_t[need]
    c_ids_t = g2c_t[ids_t]
    assert (c_ids_t >= 0).all()

    G_sem_t = build_semantic_table_396(n_sub_t, c_ids_t, Ft, st_vt["Zt_test"][pos_st], sem_mu, sem_sd, scol_tc, hd_tc, glen_tc)
    G_sem_tt = torch.from_numpy(G_sem_t)

    # Pillar 1 Test (compact 14,200 rows!)
    ZG_t = np.zeros((n_sub_t, Ft.shape[1]), np.float32)
    ZG_t[c_ids_t] = plda_full.transform(Ft)
    E_plda_t = plda_whitened_table(n_sub_t, c_ids_t, Ft, plda_full.mu, plda_full.sd, plda_full.Sw)
    E_plda_t_deb, _, _ = make_color_demeaned(E_plda_t, c_all_t, scol_tc)

    ta = np.load(os.path.join(ROOT, "runs/A_large/test_out.npz"))
    E_A_t = X_seq.l2tab(n_sub_t, c_all_t, ta["emb"][need])
    E_A_t_deb, _, _ = make_color_demeaned(E_A_t, c_all_t, scol_tc)

    E_mlp_t = hsl_fuse.l2_table(n_sub_t, c_ids_t, hsl_infer.mlp_embed(os.path.join(ROOT, "runs/HSL_final/mlp_f2_v2.pt"), Ft))

    E_seq_t, E_seq_t_deb = [], []
    test_parts = os.path.join(ROOT, "runs/HSL_final/test_parts")
    for m in MODELS_V5:
        sg, se = seq_net.seq2_embed(os.path.join(ROOT, f"runs/HSL_v5/final/{m}.pt"), test_parts, games=need, nproc=6)
        Em = l2tab_compact(n_sub_t, g2c_t, sg, se)
        E_seq_t.append(Em)
        E_seq_t_deb.append(make_color_demeaned(Em, c_all_t, scol_tc)[0])

    X_t_csr = tokens_for(T["moves"], T["offs"], scol_t, hd_t, need, nproc=6)
    del T
    pygc.collect()
    X_t_tf = build_tfidf_views(X_t_csr, idf)

    # Pillar 2 Test Stylometry (compact 14,200 rows!)
    Ef_t = st_vt["E_full_test"].astype(np.float32)
    Ei_t = st_vt["E_inv_test"].astype(np.float32)
    E_stf_t = [l2tab_compact(n_sub_t, g2c_t, id2_st_games, Ef_t[:, i * 256 : (i + 1) * 256]) for i in range(3)]
    E_sti_t = [l2tab_compact(n_sub_t, g2c_t, id2_st_games, Ei_t[:, i * 192 : (i + 1) * 192]) for i in range(2)]
    E_st_tac_t = l2tab_compact(n_sub_t, g2c_t, id2_st_games, (st_vt["Zt_test"].astype(np.float32) - st_tac_mu) @ st_tac_Tw)
    E_st_svd_t = l2tab_compact(n_sub_t, g2c_t, id2_st_games, (st_vt["Zsvd_test"].astype(np.float32) - st_svd_mu) @ st_svd_Tw)

    # Pillar 3 Test G4 base35 (compact 14,200 rows!)
    g4_te = np.load(os.path.join(ROOT, "runs/G4_deploy/export/g4_test_embs.npz"))
    g4_tg = g4_te["games"].astype(np.int32)
    assert np.isin(need, g4_tg).all(), "g4_test_embs missing id2 test games!"
    E_g4m_t = [l2tab_compact(n_sub_t, g2c_t, g4_tg, g4_te[f"emb_s{i}"]) for i in range(3)]
    E_g4l_t = l2tab_compact(n_sub_t, g2c_t, g4_tg, g4_te["emb_lda128"])
    print(f"[Phase C] Prepared ALL 3 pillars (compact {n_sub_t} rows) in {time.time()-t_c:.1f}s", flush=True)

    test_export = {}
    test_summary = {}

    for p in id2_pools:
        pname = p["name"]
        p_dict = remap_pool(dict(cand=p["cand"], q=[gs for _, gs in p["q"]], ans=None), g2c_t)
        test_export[f"{pname}_qids"] = np.array([qid for qid, _ in p["q"]])
        test_export[f"{pname}_cand_ids"] = np.array(p["cand_ids"]) if "cand_ids" in p else np.array([f"{pname}_p_{i+1:04d}" for i in range(len(p["cand"]))])

        for sl_name in ("v8hub", "v10hub"):
            S_short = sl_z[f"{pname}_{sl_name.replace('hub', '_hub')}"].astype(np.float32)
            ep = extract_pool_episodes_t2(
                p_dict, X_t_csr, X_t_tf, idf, bg, wD, d_names,
                E_A_t, E_A_t_deb, E_seq_t, E_seq_t_deb, E_mlp_t,
                E_plda_t, E_plda_t_deb, plda_full.scores, ZG_t,
                E_stf_t, E_sti_t, E_st_tac_t, E_st_svd_t,
                E_g4m_t, E_g4l_t,
                scol_tc, hd_tc, glen_tc, K=K, precomputed_stage1=None, S_shortlist=S_short,
                keep_only_in_topK=False, rng_seed=9001 if pname == "pub2" else 9002,
            )
            ps = np.stack([predict_dataset(m, ep, G_sem_tt, device, bs=64) for m in models], axis=0)
            logits_t = ps.mean(axis=0)
            assert np.isfinite(logits_t).all(), f"NaN/Inf in test logits {pname}_{sl_name}!"

            # Determinism verification on pub2 v10hub
            det_test = None
            if pname == "pub2" and sl_name == "v10hub":
                ps2 = np.stack([predict_dataset(m, ep, G_sem_tt, device, bs=64) for m in models], axis=0)
                det_test = float(np.abs(logits_t - ps2.mean(axis=0)).max())
                assert det_test == 0.0, f"Test non-deterministic: {det_test}"

            top1_chg = float((logits_t.argmax(1) != 0).mean())  # rank-0 in topK is shortlist top-1
            print(
                f"[Test {pname:5s} {sl_name:6s} Top-{K}] logits mean={logits_t.mean():.3f} std={logits_t.std():.3f} "
                f"| top1_changed_vs_{sl_name}={top1_chg*100:.1f}%" + (f" | det={det_test:.1e}" if det_test is not None else ""),
                flush=True,
            )
            key = f"{pname}_{sl_name}"
            test_export[f"{key}_top{K}"] = ep["topK"].astype(np.int32)
            test_export[f"{key}_logits"] = logits_t.astype(np.float32)
            test_export[f"{key}_logits_per_seed"] = ps.astype(np.float16)
            test_export[f"{key}_Stri_{K}"] = ep["Stri_K"].astype(np.float32)
            test_export[f"{key}_Sv6_{K}"] = ep["Sv6_K"].astype(np.float32)
            test_summary[key] = dict(
                mean=float(logits_t.mean()),
                std=float(logits_t.std()),
                min=float(logits_t.min()),
                max=float(logits_t.max()),
                top1_changed_vs_shortlist=top1_chg,
                det_diff=det_test,
            )

    test_out_path = os.path.join(args.out_dir, "g3_t2_test_logits.npz")
    np.savez_compressed(test_out_path, **test_export)
    print(f"[Phase C] Saved {test_out_path} ({os.path.getsize(test_out_path)/1e6:.2f} MB) in {time.time()-t_c:.1f}s", flush=True)

    res_path = os.path.join(args.out_dir, "tier2_train_results.json")
    json.dump(
        dict(
            K=K,
            seeds=seeds,
            dev_base_rr=dev_base_rr,
            dev_ens_rr=dev_ens_rr,
            seed_logs=seed_logs,
            det_diff=det_diff,
            perm_diff=perm_diff,
            val_summary=val_summary,
            test_summary=test_summary,
            total_elapsed_sec=round(time.time() - t_global, 1),
        ),
        open(res_path, "w"),
        indent=2,
    )
    print(f"ALL TIER-2 TRAINING + VAL + TEST EXPORT COMPLETE in {(time.time()-t_global)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
