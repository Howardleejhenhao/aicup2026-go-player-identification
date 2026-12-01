#!/usr/bin/env python3
"""Deterministic Stage 2 dataset & shard manifest builder for Track G2-A Full-Scale.

Strictly READ-ONLY against Stage 1 assets (`shard_manifest.json`, `stage2_remaining_gids.npy`,
`shards/tr_s1_00..19.npz`). Writes ONLY into new directory:
  `$TEAM_CODE_ROOT/.cache_data/g2a_full/inputs_s2/`

Produces:
  - moves_parity100_tr_s1_00.npz : first 100 games of Stage 1 tr_s1_00.npz
  - parity100_ref_tr_s1_00.npz   : exact Stage 1 features for those 100 games (parity gate)
  - moves_tr_s2_part00..12.npz   : 13 compact move bundles covering ALL 645,946 remaining non-val games
  - shard_manifest_s2.json       : deterministic 65-shard manifest (tr_s2_00..tr_s2_64)
"""
import os
import json
import time
import glob
import pickle
import argparse
import numpy as np


def pack_moves_from_main(gidx, mv_all, offs_all, player, rank, hd, scol, out_path):
    parts = [np.asarray(mv_all[int(offs_all[g]):int(offs_all[g + 1])], np.uint16) for g in gidx]
    offs = np.concatenate([[0], np.cumsum([len(x) for x in parts], dtype=np.int64)])
    moves = np.concatenate(parts) if parts else np.zeros(0, np.uint16)
    np.savez_compressed(
        out_path,
        gidx=gidx.astype(np.int32),
        player=player[gidx].astype(np.int32),
        rank=rank[gidx].astype(np.int8),
        hd=hd[gidx].astype(np.int8),
        scol=scol[gidx].astype(np.int8),
        offs=offs,
        moves=moves,
    )
    return os.path.getsize(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", default=os.environ.get("TEAM_CODE_ROOT", "."))
    ap.add_argument("--g2a_root", default=os.path.join(os.environ.get("TEAM_CODE_ROOT", "."), ".cache_data/g2a_full"))
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--shard_size", type=int, default=10000)
    ap.add_argument("--bundle_shards", type=int, default=5)  # 50,000 games per input bundle
    args = ap.parse_args()

    t0 = time.time()
    inp_s2 = os.path.join(args.g2a_root, "inputs_s2")
    sh_s2 = os.path.join(args.g2a_root, "shards_s2")
    os.makedirs(inp_s2, exist_ok=True)
    os.makedirs(sh_s2, exist_ok=True)

    proc_dir = os.path.join(args.repo_root, "work/.cache/exp-stylometry/data/proc")
    m = np.load(os.path.join(proc_dir, "meta.npz"))
    player = m["player"]
    rank = m["rank"]
    color = m["color"]
    hd = m["hd"]
    scol = (color ^ (hd >= 2)).astype(np.int8)

    V = pickle.load(open(os.path.join(proc_dir, "val.pkl"), "rb"))
    val_players = np.asarray(V["val_players"], dtype=np.int32)
    isv = np.zeros(int(player.max()) + 1, dtype=bool)
    isv[val_players] = True

    mv_all = np.load(os.path.join(proc_dir, "moves.npy"), mmap_mode="r")
    offs_all = np.load(os.path.join(proc_dir, "offs.npy"))

    # 1. Load Stage 2 remaining gids (read-only) & strictly audit against val players and Stage 1 shards
    rem_path = os.path.join(args.g2a_root, "stage2_remaining_gids.npy")
    rem_gids = np.load(rem_path).astype(np.int32)
    assert len(rem_gids) == 645946, f"Expected 645946 remaining gids, got {len(rem_gids)}"
    assert len(np.unique(rem_gids)) == 645946, "Duplicate gids in stage2_remaining_gids!"
    assert not isv[player[rem_gids]].any(), "LEAKAGE: val player found in stage2_remaining_gids!"
    assert len(np.intersect1d(player[rem_gids], val_players)) == 0, "LEAKAGE: val player overlap!"

    s1_shards = sorted(glob.glob(os.path.join(args.g2a_root, "shards", "tr_s1_*.npz")))
    assert len(s1_shards) == 20, f"Expected 20 Stage 1 train shards, got {len(s1_shards)}"
    s1_gids_list = []
    for f in s1_shards:
        z = np.load(f)
        s1_gids_list.append(z["gidx"].astype(np.int32))
    s1_gids = np.concatenate(s1_gids_list)
    assert len(s1_gids) == 200000 and len(np.unique(s1_gids)) == 200000
    assert not isv[player[s1_gids]].any(), "LEAKAGE: val player in Stage 1 train shards!"

    overlap_s1_s2 = np.intersect1d(s1_gids, rem_gids)
    assert len(overlap_s1_s2) == 0, f"OVERLAP between Stage 1 and Stage 2 gids: {len(overlap_s1_s2)}"

    nonval_all = np.flatnonzero(~isv[player]).astype(np.int32)
    union_s1_s2 = np.sort(np.concatenate([s1_gids, rem_gids]))
    assert len(union_s1_s2) == 845946
    assert np.array_equal(union_s1_s2, nonval_all), "Stage 1 + Stage 2 union does NOT match all 845,946 non-val games!"
    print(
        f"[AUDIT PASS] rem_gids={len(rem_gids)} | s1_gids={len(s1_gids)} | union={len(union_s1_s2)} "
        f"| val_player_overlap=0 | s1_s2_gid_overlap=0 | unique_players_s2={len(np.unique(player[rem_gids]))}",
        flush=True,
    )

    # 2. Build 100-game parity test bundle + exact Stage 1 reference from tr_s1_00.npz[:100]
    s1_00 = np.load(os.path.join(args.g2a_root, "shards", "tr_s1_00.npz"))
    p100_gidx = s1_00["gidx"][:100].astype(np.int32)
    assert np.array_equal(player[p100_gidx], s1_00["player"][:100])
    assert np.array_equal(hd[p100_gidx], s1_00["hd"][:100])
    assert np.array_equal(scol[p100_gidx], s1_00["scol"][:100])
    sz_p100 = pack_moves_from_main(
        p100_gidx, mv_all, offs_all, player, rank, hd, scol,
        os.path.join(inp_s2, "moves_parity100_tr_s1_00.npz"),
    )
    ref_p100_path = os.path.join(inp_s2, "parity100_ref_tr_s1_00.npz")
    np.savez_compressed(
        ref_p100_path,
        gidx=p100_gidx,
        player=s1_00["player"][:100].astype(np.int32),
        hd=s1_00["hd"][:100].astype(np.int8),
        scol=s1_00["scol"][:100].astype(np.int8),
        n_moves_sampled=s1_00["n_moves_sampled"][:100].astype(np.int16),
        phase_counts=s1_00["phase_counts"][:100].astype(np.int16),
        full_1536=s1_00["full_1536"][:100].astype(np.float16),
        phase_2304=s1_00["phase_2304"][:100].astype(np.float16),
        pol_stats=s1_00["pol_stats"][:100].astype(np.float16),
    )
    sz_p100_ref = os.path.getsize(ref_p100_path)
    print(f"[PARITY100] moves={sz_p100/1e3:.1f}KB, ref={sz_p100_ref/1e3:.1f}KB", flush=True)

    # 3. Deterministic shuffle across shards so every 10k shard is balanced across players/colors/hd
    rng = np.random.default_rng(args.seed)
    s2_shuffled = rem_gids.copy()
    rng.shuffle(s2_shuffled)

    n_tot = len(s2_shuffled)
    bundle_size = args.shard_size * args.bundle_shards  # 50,000
    n_bundles = (n_tot + bundle_size - 1) // bundle_size  # 13
    bundle_sizes = {}
    shards = []
    shard_idx = 0

    for b_i in range(n_bundles):
        bs = b_i * bundle_size
        be = min(n_tot, (b_i + 1) * bundle_size)
        b_gidx = s2_shuffled[bs:be]
        b_name = f"moves_tr_s2_part{b_i:02d}.npz"
        b_path = os.path.join(inp_s2, b_name)
        sz = pack_moves_from_main(b_gidx, mv_all, offs_all, player, rank, hd, scol, b_path)
        bundle_sizes[b_name] = sz
        n_b = len(b_gidx)
        for loc_a in range(0, n_b, args.shard_size):
            loc_b = min(n_b, loc_a + args.shard_size)
            shards.append(dict(
                shard_id=f"tr_s2_{shard_idx:02d}",
                split="train_s2",
                input_bundle=b_name,
                local_start=loc_a,
                local_end=loc_b,
                n_games=loc_b - loc_a,
            ))
            shard_idx += 1
        print(f"  packed {b_name}: {n_b} games ({sz/1e6:.2f} MB), shards so far={shard_idx}", flush=True)

    assert shard_idx == 65, f"Expected 65 shards (tr_s2_00..64), got {shard_idx}"
    assert sum(s["n_games"] for s in shards) == 645946

    manifest = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        seed=args.seed,
        stage2_games=int(n_tot),
        stage2_unique_players=int(len(np.unique(player[s2_shuffled]))),
        stage2_scol_mean=round(float(scol[s2_shuffled].mean()), 5),
        stage2_hd_counts=[int(x) for x in np.bincount(hd[s2_shuffled])],
        total_combined_train_games=int(len(union_s1_s2)),
        total_combined_unique_players=int(len(np.unique(player[union_s1_s2]))),
        zero_val_player_overlap_verified=True,
        zero_s1_s2_gid_overlap_verified=True,
        exact_union_all_nonval_verified=True,
        n_shards=len(shards),
        n_bundles=n_bundles,
        parity100_files=dict(
            moves="moves_parity100_tr_s1_00.npz",
            ref="parity100_ref_tr_s1_00.npz",
            moves_bytes=sz_p100,
            ref_bytes=sz_p100_ref,
        ),
        input_bundle_bytes=bundle_sizes,
        shards=shards,
    )
    man_path = os.path.join(inp_s2, "shard_manifest_s2.json")
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"STAGE 2 PREP DONE in {time.time()-t0:.1f}s -> {man_path} ({len(shards)} shards, total {sum(bundle_sizes.values())/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
