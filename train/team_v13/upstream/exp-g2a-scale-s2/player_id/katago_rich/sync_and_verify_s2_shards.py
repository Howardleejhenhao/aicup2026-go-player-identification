#!/usr/bin/env python3
"""Incremental downloader & zero-leakage/zero-NaN verifier for Stage 2 shards (tr_s2_00..64).

Uses `colab ls` + `colab download` (HTTP Contents API, ZERO Jupyter websocket contention!)
to download completed shards from `g2a-l4-s2` into:
  $TEAM_CODE_ROOT/.cache_data/g2a_full/shards_s2/
and verifies:
  - exact n_games matching shard_manifest_s2.json
  - 0 NaN/Inf across full_1536, phase_2304, pol_stats
  - 0 overlap with val_players (800 val players)
  - 100% gidx membership in stage2_remaining_gids.npy
"""
import os
import re
import json
import time
import pickle
import argparse
import subprocess
import numpy as np


def run_cmd(cmd, timeout=115):
    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    return p.returncode, p.stdout


def list_remote_shards_http(colab_bin, session, remote_dir):
    rc, out = run_cmd([colab_bin, "ls", "-s", session, remote_dir], timeout=45)
    if rc != 0:
        raise RuntimeError(f"colab ls failed (rc={rc}): {out}")
    names = sorted(set(re.findall(r"\btr_s2_\d{2}\.npz\b", out)))
    return names


def verify_shard(npz_path, expected_n, is_val_player, rem_gids_sorted):
    z = np.load(npz_path)
    gidx = z["gidx"].astype(np.int32)
    player = z["player"].astype(np.int32)
    full = z["full_1536"]
    phase = z["phase_2304"]
    pol = z["pol_stats"]

    assert len(gidx) == expected_n, f"Expected {expected_n} games, got {len(gidx)}"
    assert full.shape == (expected_n, 1536), f"Bad full shape: {full.shape}"
    assert phase.shape == (expected_n, 2304), f"Bad phase shape: {phase.shape}"
    assert pol.shape == (expected_n, 8), f"Bad pol shape: {pol.shape}"

    nan_inf = int(
        (~np.isfinite(full)).sum()
        + (~np.isfinite(phase)).sum()
        + (~np.isfinite(pol)).sum()
    )
    assert nan_inf == 0, f"Found {nan_inf} NaN/Inf values!"
    val_ov = int(is_val_player[player].sum())
    assert val_ov == 0, f"LEAKAGE: {val_ov} val player games found!"

    idx = np.searchsorted(rem_gids_sorted, gidx)
    in_rem = (idx < len(rem_gids_sorted)) & (rem_gids_sorted[np.minimum(idx, len(rem_gids_sorted) - 1)] == gidx)
    assert in_rem.all(), f"{(~in_rem).sum()} gids not in stage2_remaining_gids!"
    return dict(
        n_games=int(len(gidx)),
        bytes=int(os.path.getsize(npz_path)),
        nan_inf=nan_inf,
        val_overlap=val_ov,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="g2a-l4-s2")
    ap.add_argument("--colab_bin", default=os.environ.get("COLAB_BIN", "colab"))
    ap.add_argument("--remote_dir", default="/tmp/g2a_s2/shards_s2")
    ap.add_argument("--local_dir", default=os.path.join(os.environ.get("TEAM_CODE_ROOT", "."), ".cache_data/g2a_full/shards_s2"))
    ap.add_argument("--manifest", default=os.path.join(os.environ.get("TEAM_CODE_ROOT", "."), ".cache_data/g2a_full/inputs_s2/shard_manifest_s2.json"))
    ap.add_argument("--rem_gids", default=os.path.join(os.environ.get("TEAM_CODE_ROOT", "."), ".cache_data/g2a_full/stage2_remaining_gids.npy"))
    ap.add_argument("--val_pkl", default=os.path.join(os.environ.get("TEAM_CODE_ROOT", "."), "work/.cache/exp-stylometry/data/proc/val.pkl"))
    ap.add_argument("--max_downloads", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(args.local_dir, exist_ok=True)
    man = json.load(open(args.manifest))
    expected_map = {f"{s['shard_id']}.npz": int(s["n_games"]) for s in man["shards"]}

    V = pickle.load(open(args.val_pkl, "rb"))
    val_players = np.asarray(V["val_players"], dtype=np.int32)
    rem_gids = np.sort(np.load(args.rem_gids).astype(np.int32))
    max_p = max(int(val_players.max()), 100000)
    is_val = np.zeros(max_p + 1, dtype=bool)
    is_val[val_players] = True

    remote_names = list_remote_shards_http(args.colab_bin, args.session, args.remote_dir)
    print(f"[SYNC] Remote completed shards: {len(remote_names)}/65", flush=True)

    downloaded = 0
    for name in remote_names:
        if name not in expected_map:
            continue
        loc_path = os.path.join(args.local_dir, name)
        if os.path.exists(loc_path) and os.path.getsize(loc_path) > 1024 * 1024:
            continue
        if downloaded >= args.max_downloads:
            break
        tmp_path = loc_path + ".downloading"
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        t0 = time.time()
        rc, out = run_cmd(
            [args.colab_bin, "download", "-s", args.session, f"{args.remote_dir}/{name}", tmp_path],
            timeout=110,
        )
        if rc != 0 or not os.path.exists(tmp_path):
            print(f"  [WARN] download failed for {name} (rc={rc}): {out.strip()[:300]}", flush=True)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            continue
        info = verify_shard(tmp_path, expected_map[name], is_val, rem_gids)
        os.replace(tmp_path, loc_path)
        downloaded += 1
        print(
            f"  [OK] {name}: {info['n_games']}g, {info['bytes']/1e6:.1f}MB, "
            f"nan_inf=0, val_ov=0 ({time.time()-t0:.1f}s)",
            flush=True,
        )

    all_local = sorted(f for f in os.listdir(args.local_dir) if f.startswith("tr_s2_") and f.endswith(".npz"))
    print(f"[SYNC SUMMARY] remote={len(remote_names)}/65 | local_verified={len(all_local)}/65 | newly_downloaded={downloaded}", flush=True)


if __name__ == "__main__":
    main()
