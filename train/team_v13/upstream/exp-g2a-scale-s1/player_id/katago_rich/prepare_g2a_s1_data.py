#!/usr/bin/env python3
"""Deterministic Stage 1 dataset & shard manifest builder for Track G2-A Full-Scale.

Builds compact move bundles from 100% local Mac caches (ZERO access to the RTX 5060 workstation):
  - val_00..04       : ALL 41,347 val games (seqH_big_v2.npz["games"], all in val_players)
  - test_00..01      : ALL 14,200 pub2/priv2 test games (exact match to g4_test_embs.npz)
  - tr_s1_00..19     : 200,000 color-balanced non-val train games covering ALL 7,207 non-val
                       players with STRICT ZERO val-player overlap (20 shards x 10,000 games)
  - stage2_remaining_gids.npy : exact remaining 645,946 non-val train gids for Stage 2 append
  - moves_parity50.npz : 50 val games overlapping pilot_moves.npz (HD=0/1/>=2) for Step 0 parity gate
"""
import os
import json
import time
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


def pack_moves_from_test(gidx, T, out_path):
    mv_all = T["moves"]
    offs_all = T["offs"]
    parts = [np.asarray(mv_all[int(offs_all[g]):int(offs_all[g + 1])], np.uint16) for g in gidx]
    offs = np.concatenate([[0], np.cumsum([len(x) for x in parts], dtype=np.int64)])
    moves = np.concatenate(parts) if parts else np.zeros(0, np.uint16)
    n = len(gidx)
    np.savez_compressed(
        out_path,
        gidx=gidx.astype(np.int32),
        player=np.full(n, -1, np.int32),
        rank=np.full(n, -1, np.int8),
        hd=np.asarray(T["hd"][gidx], np.int8),
        scol=np.asarray(T["scol"][gidx], np.int8),
        offs=offs,
        moves=moves,
    )
    return os.path.getsize(out_path)


def select_color_balanced_nonval(nonval_g, player, scol, n_select=200000, seed=20261120):
    """Deterministic round-robin color-balanced selection across ALL non-val players.

    For each player p:
      - Separate games into scol==0 and scol==1, shuffle each deterministically,
        and interleave [B0, W0, B1, W1, ...] (randomizing start color per player
        so global scol mean stays ~0.50 even for 1-game players).
    Then iterate round-robin over all players (pass r = 0, 1, 2, ...) until exact
    n_select games are picked. Guarantees 100% coverage of all 7,207 non-val players
    and near-50/50 per-player color balance.
    """
    rng = np.random.default_rng(seed)
    pls = player[nonval_g]
    o = np.argsort(pls, kind="stable")
    gs_sorted = nonval_g[o]
    ps_sorted = pls[o]
    up, st, cnt = np.unique(ps_sorted, return_index=True, return_counts=True)

    per_player_lists = []
    for p, s, c in zip(up, st, cnt):
        g = gs_sorted[s : s + c]
        g0 = g[scol[g] == 0].copy()
        g1 = g[scol[g] == 1].copy()
        rng.shuffle(g0)
        rng.shuffle(g1)
        # Alternate starting color deterministically based on player hash/order
        inter = []
        i0 = i1 = 0
        start_white = int(rng.integers(2))
        turn = start_white
        while i0 < len(g0) and i1 < len(g1):
            if turn == 0:
                inter.append(int(g0[i0]))
                i0 += 1
            else:
                inter.append(int(g1[i1]))
                i1 += 1
            turn ^= 1
        while i0 < len(g0):
            inter.append(int(g0[i0]))
            i0 += 1
        while i1 < len(g1):
            inter.append(int(g1[i1]))
            i1 += 1
        per_player_lists.append(inter)

    # Shuffle player visit order once for fair tie-breaking on the final partial round
    pl_order = rng.permutation(len(per_player_lists))
    selected = []
    max_len = max(len(x) for x in per_player_lists)
    for r in range(max_len):
        for idx in pl_order:
            lst = per_player_lists[idx]
            if r < len(lst):
                selected.append(lst[r])
                if len(selected) == n_select:
                    break
        if len(selected) == n_select:
            break

    assert len(selected) == n_select
    selected = np.array(selected, dtype=np.int32)
    # Shuffle selected games deterministically across shards so every 10k shard is balanced
    rng.shuffle(selected)

    sel_mask = np.zeros(int(nonval_g.max()) + 1, dtype=bool)
    sel_mask[selected] = True
    remaining = nonval_g[~sel_mask[nonval_g]].astype(np.int32)
    remaining.sort()
    assert len(selected) + len(remaining) == len(nonval_g)
    assert len(np.intersect1d(selected, remaining)) == 0
    return selected, remaining, len(up)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", default=os.environ.get("TEAM_CODE_ROOT", "."))
    ap.add_argument("--out_dir", default=os.path.join(os.environ.get("TEAM_CODE_ROOT", "."), ".cache_data/g2a_full"))
    ap.add_argument("--n_train_s1", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=20261120)
    args = ap.parse_args()

    t0 = time.time()
    inp_dir = os.path.join(args.out_dir, "inputs")
    os.makedirs(inp_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "shards"), exist_ok=True)

    proc_dir = os.path.join(args.repo_root, "work/.cache/exp-stylometry/data/proc")
    m = np.load(os.path.join(proc_dir, "meta.npz"))
    player = m["player"]
    rank = m["rank"]
    color = m["color"]
    hd = m["hd"]
    scol = (color ^ (hd >= 2)).astype(np.int8)
    V = pickle.load(open(os.path.join(proc_dir, "val.pkl"), "rb"))
    isv = np.zeros(int(player.max()) + 1, dtype=bool)
    isv[V["val_players"]] = True

    mv_all = np.load(os.path.join(proc_dir, "moves.npy"), mmap_mode="r")
    offs_all = np.load(os.path.join(proc_dir, "offs.npy"))

    # 1. Val games (exact 41,347 from seqH_big_v2.npz)
    val_gidx = np.asarray(
        np.load(os.path.join(args.repo_root, ".cache_data/g2_eval/seqH_big_v2.npz"))["games"],
        dtype=np.int32,
    )
    assert len(val_gidx) == 41347, f"Expected 41347 val games, got {len(val_gidx)}"
    assert isv[player[val_gidx]].all(), "Non-val player found in val_gidx!"
    val_gidx = np.sort(val_gidx)

    # 2. Parity 50 games (overlapping pilot val games, covering HD=0, HD=1, HD>=2)
    pm_pilot = np.load(os.path.join(args.repo_root, ".cache_data/g2_pilot/pilot_moves.npz"))
    p_val = pm_pilot["gidx"][pm_pilot["kind"] == 0]
    p_val_hd0 = p_val[hd[p_val] == 0][:40]
    p_val_hd1 = p_val[hd[p_val] == 1][:6]
    p_val_hd2 = p_val[hd[p_val] >= 2][:4]
    parity50_gidx = np.sort(np.concatenate([p_val_hd0, p_val_hd1, p_val_hd2]).astype(np.int32))
    assert len(parity50_gidx) == 50
    assert np.isin(parity50_gidx, val_gidx).all()

    # 3. Test games (exact 14,200 pub2/priv2 games matching g4_test_embs.npz)
    T = pickle.load(open(os.path.join(args.repo_root, "work/.cache/exp-stylometry-full/test_assets/test.pkl"), "rb"))
    u_p2 = set()
    for pool in T["pools"]:
        if pool["name"] in ("pub2", "priv2"):
            for _, g in pool["q"]:
                u_p2.update(int(x) for x in g)
            for c in pool["cand"]:
                u_p2.update(int(x) for x in c)
    test_gidx = np.array(sorted(u_p2), dtype=np.int32)
    assert len(test_gidx) == 14200
    g4_test = np.load(os.path.join(args.repo_root, ".bot/artifacts/exp-g4-deploy/g4_test_embs.npz"))["games"]
    assert np.array_equal(test_gidx, g4_test), "Test gidx mismatch with G4!"

    # 4. Stage 1 200,000 color-balanced non-val train games + Stage 2 remaining 645,946 gids
    nonval_g = np.flatnonzero(~isv[player]).astype(np.int32)
    assert len(nonval_g) == 845946
    tr_s1_gidx, tr_s2_rem_gidx, n_nonval_pl = select_color_balanced_nonval(
        nonval_g, player, scol, n_select=args.n_train_s1, seed=args.seed
    )
    assert not isv[player[tr_s1_gidx]].any(), "LEAKAGE: val player in tr_s1!"
    assert not isv[player[tr_s2_rem_gidx]].any(), "LEAKAGE: val player in tr_s2_rem!"
    assert len(np.intersect1d(player[tr_s1_gidx], V["val_players"])) == 0
    assert len(np.unique(player[tr_s1_gidx])) == n_nonval_pl, "Did not cover all 7,207 non-val players!"

    rem_path = os.path.join(args.out_dir, "stage2_remaining_gids.npy")
    np.save(rem_path, tr_s2_rem_gidx)

    # 5. Pack input bundles
    sz_p50 = pack_moves_from_main(parity50_gidx, mv_all, offs_all, player, rank, hd, scol, os.path.join(inp_dir, "moves_parity50.npz"))
    sz_val = pack_moves_from_main(val_gidx, mv_all, offs_all, player, rank, hd, scol, os.path.join(inp_dir, "moves_val.npz"))
    sz_test = pack_moves_from_test(test_gidx, T, os.path.join(inp_dir, "moves_test.npz"))

    # Pack 200k train into 4 input bundles of 50,000 games each (5 shards of 10,000 per bundle)
    tr_part_sizes = {}
    for p_i in range(4):
        s_g = p_i * 50000
        e_g = (p_i + 1) * 50000
        fname = f"moves_tr_s1_part{p_i}.npz"
        sz = pack_moves_from_main(
            tr_s1_gidx[s_g:e_g], mv_all, offs_all, player, rank, hd, scol, os.path.join(inp_dir, fname)
        )
        tr_part_sizes[fname] = sz

    # Build deterministic shard manifest
    shards = []
    # val_00..04 (10000 x 4 + 1347)
    val_bounds = [(0, 10000), (10000, 20000), (20000, 30000), (30000, 40000), (40000, 41347)]
    for i, (a, b) in enumerate(val_bounds):
        shards.append(dict(
            shard_id=f"val_{i:02d}", split="val", input_bundle="moves_val.npz",
            local_start=a, local_end=b, n_games=b - a,
        ))
    # test_00..01 (7100 x 2)
    test_bounds = [(0, 7100), (7100, 14200)]
    for i, (a, b) in enumerate(test_bounds):
        shards.append(dict(
            shard_id=f"test_{i:02d}", split="test", input_bundle="moves_test.npz",
            local_start=a, local_end=b, n_games=b - a,
        ))
    # tr_s1_00..19 (10000 x 20)
    for i in range(20):
        p_i = i // 5
        sub = i % 5
        shards.append(dict(
            shard_id=f"tr_s1_{i:02d}", split="train_s1", input_bundle=f"moves_tr_s1_part{p_i}.npz",
            local_start=sub * 10000, local_end=(sub + 1) * 10000, n_games=10000,
        ))

    up_tr, cnt_tr = np.unique(player[tr_s1_gidx], return_counts=True)
    # Per-player color balance check among players with >=2 selected games
    both_col_pl = 0
    ge2_pl = 0
    o_p = np.argsort(player[tr_s1_gidx], kind="stable")
    sc_s = scol[tr_s1_gidx][o_p]
    _, st_p, cn_p = np.unique(player[tr_s1_gidx][o_p], return_index=True, return_counts=True)
    for s, c in zip(st_p, cn_p):
        if c >= 2:
            ge2_pl += 1
            seg = sc_s[s : s + c]
            if (seg == 0).any() and (seg == 1).any():
                both_col_pl += 1

    manifest = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        seed=args.seed,
        total_stage1_games=int(len(val_gidx) + len(test_gidx) + len(tr_s1_gidx)),
        val_games=int(len(val_gidx)),
        val_players=int(len(np.unique(player[val_gidx]))),
        test_games=int(len(test_gidx)),
        train_s1_games=int(len(tr_s1_gidx)),
        train_s1_players=int(len(up_tr)),
        train_s1_games_per_player=dict(min=int(cnt_tr.min()), median=float(np.median(cnt_tr)), max=int(cnt_tr.max())),
        train_s1_scol_mean=round(float(scol[tr_s1_gidx].mean()), 5),
        train_s1_hd_counts=[int(x) for x in np.bincount(hd[tr_s1_gidx])],
        train_s1_players_ge2_games=int(ge2_pl),
        train_s1_players_ge2_both_colors=int(both_col_pl),
        zero_val_player_overlap_verified=True,
        stage2_remaining_games=int(len(tr_s2_rem_gidx)),
        stage2_remaining_gids_path=rem_path,
        input_bundle_bytes=dict(
            moves_parity50=sz_p50,
            moves_val=sz_val,
            moves_test=sz_test,
            **tr_part_sizes,
        ),
        shards=shards,
    )
    man_path = os.path.join(args.out_dir, "shard_manifest.json")
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"PREP DONE in {time.time()-t0:.1f}s -> {man_path}")
    print(json.dumps({k: v for k, v in manifest.items() if k != "shards"}, indent=2))
    print(f"Total shards: {len(shards)} (val=5, test=2, tr_s1=20)")


if __name__ == "__main__":
    main()
