#!/usr/bin/env python3
"""STEP 3 — Annotate ALL 14,200 pub2/priv2 id2 test games (target + opponent) with base35
on RTX 5060 (0 CCU), verify 0 NaN/Inf + test vs val_hd0 feature distribution parity,
and score pub2/priv2 with frozen Step 2 PLDA + 3-seed GPU ResMLP.

Resumable in 1,000-game shards (15 shards total; ~6 MB/shard, ~91 MB merged).
Runs a 200-game throughput benchmark FIRST and writes live progress + ETA to test_progress.json.
"""
import gc
import json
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

torch.set_num_threads(TH)

from common import ROOT, g2g_sim
from testdata import load_test
import run_pilot as rp
import base35_extractor as bx
import train_g4_models as tm

T0 = time.time()


def log(msg):
    print(f"[G4-TE {time.time() - T0:6.1f}s] {msg}", file=sys.stderr, flush=True)


def write_progress(path, data):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def score_test_pools(out_dir, export_dir, T, id2_pools, need, F_tgt, F_opp):
    """Apply frozen colhd_scaler, PLDA/LDA, and 3-seed GPU ResMLP to all 14,200 test games and score pub2/priv2."""
    log("Scoring pub2 & priv2 with frozen Step 2 colhd_scaler + PLDA/LDA + 3-seed GPU ResMLP...")
    sc = np.load(out_dir / "colhd_scaler.npz", allow_pickle=True)
    pm = np.load(out_dir / "plda_model.npz")

    mu_f, sd_f = sc["mu_f"], sc["sd_f"]
    mu_o, sd_o = sc["mu_o"], sc["sd_o"]
    cols35 = sc["cols35"].tolist()

    # Standardize all 14,200 test games using frozen training (color, hd>0) means/stds
    col_t = T["color"][need].astype(np.int32)
    hd_t = (T["hd"][need] > 0).astype(np.int32)
    col_hd_t = col_t * 2 + hd_t

    Zt = np.empty_like(F_tgt, dtype=np.float32)
    Zo = np.empty_like(F_opp, dtype=np.float32)
    for gv in range(4):
        m = col_hd_t == gv
        if m.any():
            vt = np.clip((F_tgt[m] - mu_f[gv][None, :]) / sd_f[gv][None, :], -8.0, 8.0)
            vt[np.isnan(vt)] = 0.0
            Zt[m] = vt
            vo = np.clip((F_opp[m] - mu_o[gv][None, :]) / sd_o[gv][None, :], -8.0, 8.0)
            vo[np.isnan(vo)] = 0.0
            Zo[m] = vo

    assert np.isfinite(Zt).all() and np.isfinite(Zo).all(), "Non-finite standardized test features!"
    Zj = np.concatenate([Zt, Zo], axis=1).astype(np.float32)  # [14200, 1610]

    # Distribution parity check: test_hd0 vs val_hd0
    m_hd0 = (hd_t == 0)
    t_mean = Zj[m_hd0].mean(0)
    t_std = Zj[m_hd0].std(0)
    v_mean = sc["val_hd0_z_mean"]
    v_std = sc["val_hd0_z_std"]
    mean_diff = np.abs(t_mean - v_mean)
    std_ratio = t_std / np.maximum(v_std, 1e-4)
    dist_check = {
        "n_test_games": int(len(need)),
        "n_test_hd0": int(m_hd0.sum()),
        "n_test_hd1": int((hd_t == 1).sum()),
        "nan_inf_after_std": 0,
        "raw_nan_rate_tgt": round(float(np.isnan(F_tgt).mean()), 6),
        "raw_nan_rate_opp": round(float(np.isnan(F_opp).mean()), 6),
        "mean_abs_shift_vs_val_hd0": {
            "median": round(float(np.median(mean_diff)), 4),
            "p95": round(float(np.quantile(mean_diff, 0.95)), 4),
            "max": round(float(mean_diff.max()), 4),
        },
        "std_ratio_vs_val_hd0": {
            "p05": round(float(np.quantile(std_ratio, 0.05)), 4),
            "median": round(float(np.median(std_ratio)), 4),
            "p95": round(float(np.quantile(std_ratio, 0.95)), 4),
        },
    }
    (out_dir / "test_dist_parity.json").write_text(json.dumps(dist_check, indent=2) + "\n")
    log(
        f"Test vs val_hd0 parity: median|d_mean|={dist_check['mean_abs_shift_vs_val_hd0']['median']:.4f}, "
        f"p95|d_mean|={dist_check['mean_abs_shift_vs_val_hd0']['p95']:.4f}, "
        f"median std_ratio={dist_check['std_ratio_vs_val_hd0']['median']:.4f}"
    )

    # Map global test game index -> row in [0..14199]
    n_test_all = len(T["hd"])
    g_to_row = np.full(n_test_all, -1, dtype=np.int32)
    g_to_row[need] = np.arange(len(need), dtype=np.int32)

    Sw = pm["Sw"].astype(np.float64)
    Sb = pm["Sb"].astype(np.float64)
    mu0 = pm["mu0"].astype(np.float64)
    W_lda256 = pm["W_lda256"].astype(np.float64)
    lda_sd = pm["lda_sd"].astype(np.float32)

    # Project to 256d Fisher-LDA & 128d LDA
    Et_lda256 = ((Zj.astype(np.float64) - mu0[None, :]) @ W_lda256).astype(np.float32)
    Et_lda128 = Et_lda256[:, :128].copy()
    Et_lda256_std = Et_lda256 / lda_sd[None, :]
    Xt_1866 = np.concatenate([Zj, Et_lda256_std], axis=1).astype(np.float32)

    # Embed all 14,200 test games with each of the 3 frozen ResMLP checkpoints
    seed_embs = []
    for sd in (0, 1, 2):
        ck = torch.load(out_dir / f"resmlp_s{sd}.pt", map_location="cpu", weights_only=False)
        model = tm.G4ResMLP(ck["d_in"], hidden=ck["hidden"], emb_dim=ck["emb_dim"], drop=0.0).to("cuda:0")
        model.load_state_dict(ck["state_dict"])
        model.eval()
        out_e = []
        with torch.inference_mode():
            for s in range(0, len(Xt_1866), 2048):
                xb = torch.from_numpy(Xt_1866[s:s + 2048]).to(device="cuda:0", dtype=torch.float32)
                out_e.append(model(xb).cpu().numpy())
        seed_embs.append(np.concatenate(out_e, axis=0).astype(np.float32))
        del model
        torch.cuda.empty_cache()

    # Score each id2 pool (pub2, priv2)
    test_scores = {}
    t_color_all = T["color"].astype(np.int32)
    for p in id2_pools:
        pname = p["name"]
        # Adapt test pool dict to match ValSplit pool format (q is list of arrays, not (qid, arr))
        p_eval = {"cand": p["cand"], "q": [g for _, g in p["q"]]}
        S_plda = rp.plda_scores_dense(Zj, g_to_row, Sw, Sb, mu0, [p_eval], nc=10)
        clda = rp.cent_g2g_pool_scores(Et_lda128, g_to_row, [p_eval], beta=10.0, shrink=0.5, do_pool=True, do_g2g=False)

        cent_l, cb_l, pool_l, g2g_l = [], [], [], []
        for Ev_s in seed_embs:
            c = rp.cent_g2g_pool_scores(Ev_s, g_to_row, [p_eval], beta=10.0, shrink=0.5, do_pool=True, do_g2g=True)
            cb = tm.color_balanced_subcenter_scores(Ev_s, g_to_row, [p_eval], t_color_all, tau=2.0)
            cent_l.append(c["cent"])
            cb_l.append(cb)
            pool_l.append(c["pool"])
            g2g_l.append(c["g2g"])

        S_mlp_cent = rp.zscore(np.mean(cent_l, axis=0))
        S_mlp_cb = rp.zscore(np.mean(cb_l, axis=0))
        S_mlp_pool = rp.zscore(np.mean(pool_l, axis=0))
        S_mlp_g2g = rp.zscore(np.mean(g2g_l, axis=0))
        S_mix_cb = rp.zscore((S_plda + clda["pool"] + S_mlp_cb + S_mlp_pool) / 4.0)
        S_mix_all5 = rp.zscore((S_plda + clda["pool"] + S_mlp_cb + S_mlp_pool + S_mlp_g2g) / 5.0)
        S_plda_grp = rp.zscore((S_plda + clda["pool"] + clda["cent"]) / 3.0)
        S_mlp_grp = rp.zscore((S_mlp_cb + S_mlp_pool + 0.5 * S_mlp_g2g) / 2.5)

        for k, mat in [
            ("plda", S_plda),
            ("lda_pool", clda["pool"]),
            ("lda_cent", clda["cent"]),
            ("mlp3_cent", S_mlp_cent),
            ("mlp3_cbcent", S_mlp_cb),
            ("mlp3_pool", S_mlp_pool),
            ("mlp3_g2g", S_mlp_g2g),
            ("mix_cb", S_mix_cb),
            ("mix_all5", S_mix_all5),
            ("plda_grp", S_plda_grp),
            ("mlp_grp", S_mlp_grp),
        ]:
            assert mat.shape == (len(p["q"]), len(p["cand"])) and np.isfinite(mat).all(), (pname, k, mat.shape)
            test_scores[f"{pname}_{k}"] = mat.astype(np.float32)
        test_scores[f"{pname}_qids"] = np.array([qid for qid, _ in p["q"]])
        test_scores[f"{pname}_cand_ids"] = np.array(p["cand_ids"])
        log(f"Scored {pname}: shape={(len(p['q']), len(p['cand']))}, all finite")

    np.savez_compressed(export_dir / "g4_test_scores.npz", **test_scores)
    np.savez_compressed(
        export_dir / "g4_test_embs.npz",
        games=need.astype(np.int32),
        emb_s0=seed_embs[0].astype(np.float16),
        emb_s1=seed_embs[1].astype(np.float16),
        emb_s2=seed_embs[2].astype(np.float16),
        emb_lda128=Et_lda128.astype(np.float16),
    )
    log(f"Exported g4_test_scores.npz & g4_test_embs.npz to {export_dir}")
    return dist_check


def main():
    root = Path(os.environ.get("AICUP_GO_ROOT", "."))
    reg_path = Path(os.environ.get("TEACHERS_JSON", "/tmp/g4_deploy/teachers.json"))
    models_dir = root / "ext/strength_predict-artifacts/models"
    out_dir = Path(os.environ.get("G4_OUT_DIR", os.path.join(os.environ.get("AICUP_GO_ROOT", "."), "runs/G4_deploy")))
    shard_dir = out_dir / "test_shards"
    export_dir = out_dir / "export"
    shard_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "test_progress.json"

    fp16 = os.environ.get("G4_TEST_FP16", "1") == "1"
    batch = int(os.environ.get("G4_TEST_BATCH", "512"))
    shard_size = int(os.environ.get("G4_SHARD_GAMES", "1000"))
    chunk_games = int(os.environ.get("G4_CHUNK_GAMES", "50"))

    T = load_test()
    id2_pools = [p for p in T["pools"] if p["kind"] == "id2"]
    need = np.unique(np.concatenate([np.concatenate([g for _, g in p["q"]] + p["cand"]) for p in id2_pools]))
    assert len(need) == 14200, len(need)
    moves = T["moves"]
    offs = T["offs"]
    colors = T["color"].astype(np.int32)
    total_pos_all = int(np.diff(offs)[need].sum())

    n_shards = (len(need) + shard_size - 1) // shard_size
    prog = {
        "status": "loading_models",
        "pid": os.getpid(),
        "fp16": fp16,
        "batch": batch,
        "total_games": int(len(need)),
        "total_positions": total_pos_all,
        "n_shards": n_shards,
        "shards_done": 0,
        "games_done": 0,
        "bench_200g": None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_progress(prog_path, prog)

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    teacher_ids, models = bx.load_base35_models(reg_path, models_dir, device="cuda:0", channels_last=True)
    log(f"Loaded 35 base35 models (fp16={fp16}, batch={batch}), GPU mem={torch.cuda.memory_allocated() / 1e6:.1f} MB")

    # Warmup cudnn + numba
    _ = bx.annotate_and_aggregate_chunk(need[:4], moves, offs, colors, models, device="cuda:0", batch=batch, fp16=fp16, channels_last=True)
    torch.cuda.synchronize()

    # Check existing shards
    done_shards = [si for si in range(n_shards) if (shard_dir / f"shard_{si:02d}.npz").is_file()]
    log(f"Existing shards: {len(done_shards)}/{n_shards}")

    # Mandatory 200-game test benchmark if shard 0 not done yet
    if 0 not in done_shards:
        log("Running 200-game test throughput benchmark...")
        torch.cuda.reset_peak_memory_stats()
        t_b = time.time()
        n_pos_b = 0
        for cs in range(0, 200, chunk_games):
            g_ch = need[cs:min(200, cs + chunk_games)]
            _, _, _, _, np_c = bx.annotate_and_aggregate_chunk(
                g_ch, moves, offs, colors, models, device="cuda:0", batch=batch, fp16=fp16, channels_last=True
            )
            n_pos_b += np_c
        torch.cuda.synchronize()
        dt_b = time.time() - t_b
        pos_s = n_pos_b / dt_b
        eta_min = (total_pos_all / pos_s) / 60.0
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        prog["bench_200g"] = {
            "games": 200,
            "positions": int(n_pos_b),
            "elapsed_s": round(dt_b, 2),
            "pos_per_s": round(pos_s, 1),
            "eta_14200_min": round(eta_min, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }
        prog["status"] = "annotating"
        prog["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_progress(prog_path, prog)
        log(
            f"200-game test benchmark: {pos_s:.1f} pos/s ({dt_b:.1f}s for {n_pos_b} pos) -> "
            f"ETA 14,200 games = {eta_min:.1f} min, peak_vram={peak_vram_mb:.0f} MiB"
        )

    # Annotate all 15 shards (resumable, atomic replace)
    t_loop = time.time()
    pos_done_this_run = 0
    for si in range(n_shards):
        sp = shard_dir / f"shard_{si:02d}.npz"
        s0 = si * shard_size
        s1 = min(len(need), s0 + shard_size)
        g_shard = need[s0:s1]
        if sp.is_file():
            continue

        t_sh = time.time()
        Ft_l, Fo_l, nt_l, no_l = [], [], [], []
        n_pos_sh = 0
        for cs in range(0, len(g_shard), chunk_games):
            g_ch = g_shard[cs:min(len(g_shard), cs + chunk_games)]
            Ft, Fo, nt, no, np_c = bx.annotate_and_aggregate_chunk(
                g_ch, moves, offs, colors, models, device="cuda:0", batch=batch, fp16=fp16, channels_last=True
            )
            Ft_l.append(Ft)
            Fo_l.append(Fo)
            nt_l.append(nt)
            no_l.append(no)
            n_pos_sh += np_c
        torch.cuda.synchronize()
        dt_sh = time.time() - t_sh
        pos_done_this_run += n_pos_sh

        tmp = sp.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            gids=g_shard.astype(np.int32),
            F_tgt=np.concatenate(Ft_l, axis=0).astype(np.float32),
            F_opp=np.concatenate(Fo_l, axis=0).astype(np.float32),
            nply_t=np.concatenate(nt_l, axis=0).astype(np.int32),
            nply_o=np.concatenate(no_l, axis=0).astype(np.int32),
        )
        os.replace(tmp, sp)

        done_cnt = sum(1 for k in range(n_shards) if (shard_dir / f"shard_{k:02d}.npz").is_file())
        games_done = min(len(need), done_cnt * shard_size)
        avg_pos_s = pos_done_this_run / max(time.time() - t_loop, 1e-3)
        rem_games = len(need) - games_done
        rem_eta_min = (rem_games * (total_pos_all / len(need)) / avg_pos_s) / 60.0
        prog.update({
            "status": "annotating",
            "shards_done": done_cnt,
            "games_done": int(games_done),
            "last_shard": si,
            "last_shard_s": round(dt_sh, 1),
            "avg_pos_per_s": round(avg_pos_s, 1),
            "eta_remaining_min": round(rem_eta_min, 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        })
        write_progress(prog_path, prog)
        log(f"Shard {si:02d}/{n_shards - 1:02d} ({len(g_shard)}g, {n_pos_sh} pos) done in {dt_sh:.1f}s | avg={avg_pos_s:.1f} pos/s | rem ETA={rem_eta_min:.1f}m")

    # Free teacher models before scoring
    del models
    torch.cuda.empty_cache()
    gc.collect()

    # Merge all 15 shards in exact need order
    log("Merging all 15 shards into test_base35_joint1610.npz...")
    g_all, Ft_all, Fo_all, nt_all, no_all = [], [], [], [], []
    for si in range(n_shards):
        z = np.load(shard_dir / f"shard_{si:02d}.npz")
        g_all.append(z["gids"])
        Ft_all.append(z["F_tgt"])
        Fo_all.append(z["F_opp"])
        nt_all.append(z["nply_t"])
        no_all.append(z["nply_o"])
    g_all = np.concatenate(g_all)
    assert np.array_equal(g_all, need), "Merged gids do not match need!"
    F_tgt = np.concatenate(Ft_all, axis=0)
    F_opp = np.concatenate(Fo_all, axis=0)
    nply_t = np.concatenate(nt_all, axis=0)
    nply_o = np.concatenate(no_all, axis=0)

    merged_path = out_dir / "test_base35_joint1610.npz"
    np.savez(merged_path, gids=g_all, F_tgt=F_tgt, F_opp=F_opp, nply_t=nply_t, nply_o=nply_o)
    log(f"Saved merged test features {merged_path} ({merged_path.stat().st_size / 1e6:.1f} MB)")

    # Score pub2 & priv2 with frozen Step 2 models
    prog["status"] = "scoring"
    prog["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_progress(prog_path, prog)

    dist_check = score_test_pools(out_dir, export_dir, T, id2_pools, need, F_tgt, F_opp)

    prog.update({
        "status": "completed",
        "shards_done": n_shards,
        "games_done": int(len(need)),
        "eta_remaining_min": 0.0,
        "total_elapsed_s": round(time.time() - T0, 1),
        "dist_check": dist_check,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    write_progress(prog_path, prog)
    log(f"STEP 3 COMPLETE in {prog['total_elapsed_s']}s!")


if __name__ == "__main__":
    main()
