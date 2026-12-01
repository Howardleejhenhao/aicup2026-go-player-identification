#!/usr/bin/env python3
"""Step 0 (Mac-local, lightweight CPU IO only):
Pack compact float16 Stylometry assets for the RTX 5060 workstation (Track G3 Tier-2):
  1) stylo_tr_pack.npz (~640 MB): 504,218 non-val training games (676-d float16)
     for strict 2-fold player-disjoint OOF CrossColorMLP / PLDA training.
     (Deleted on the RTX 5060 workstation immediately after OOF Stylometry finishes!)
  2) stylo_vt_pack.npz (~230 MB): val (41,347) & test (14,200) Stylometry embeddings
     (E_full 768d, E_inv 384d, fixed-basis Zt 196d, Zsvd 480d) + v8_hub/v10_hub scores.

Zero MPS/GPU usage on Mac; asserts zero train/val player overlap.
"""
import os
import sys
import time
import pickle
import numpy as np

REPO = os.environ.get("TEAM_CODE_ROOT", ".")
STYLO_WORK = os.path.join(REPO, "work/.cache/exp-stylometry-full")
V9_CACHE = os.path.join(REPO, "work/.cache/exp-v9-fusion")
OUT_DIR = "/tmp/g3_t2_pack"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)

    meta_st = np.load(os.path.join(STYLO_WORK, "tr_meta_full.npz"))
    val_pkl = pickle.load(open(os.path.join(REPO, "work/.cache/exp-stylometry/data/proc/val.pkl"), "rb"))
    val_players = set(int(x) for x in val_pkl["val_players"])

    tr_sub_games = meta_st["tr_sub_games"].astype(np.int32)
    tr_sub_player = meta_st["tr_sub_player"].astype(np.int32)
    tr_sub_scol = meta_st["tr_sub_scol"].astype(np.int8)
    assert set(int(x) for x in np.unique(tr_sub_player)).isdisjoint(val_players), "LEAKAGE in tr_sub_player!"
    say(f"Verified 0 val player overlap across {len(tr_sub_games)} tr_sub games ({len(np.unique(tr_sub_player))} players).")

    # Load 4 feature blocks (all already float16!)
    vt = np.load(os.path.join(STYLO_WORK, "vec_tac.npz"))
    vl = np.load(os.path.join(STYLO_WORK, "vec_local.npz"))
    vm = np.load(os.path.join(STYLO_WORK, "vec_midinv.npz"))
    vj = np.load(os.path.join(STYLO_WORK, "vec_joseki.npz"))

    X_tr_676 = np.concatenate(
        [vt["Zt_tr"], vl["Zu_loc_tr"], vm["Zu_mid_tr"], vj["Zu_jos_tr"]], axis=1
    ).astype(np.float16)
    assert X_tr_676.shape == (len(tr_sub_games), 676)
    tr_path = os.path.join(OUT_DIR, "stylo_tr_pack.npz")
    np.savez(
        tr_path,
        tr_sub_games=tr_sub_games,
        tr_sub_player=tr_sub_player,
        tr_sub_scol=tr_sub_scol,
        X_tr_676=X_tr_676,
    )
    say(f"Saved {tr_path} ({os.path.getsize(tr_path)/1e6:.1f} MB)")
    del X_tr_676

    # Val + Test embeddings & fixed-basis features
    embs = np.load(os.path.join(STYLO_WORK, "stylo_embs_full.npz"))
    Zsvd_val = np.concatenate([vl["Zu_loc_val"], vm["Zu_mid_val"], vj["Zu_jos_val"]], axis=1).astype(np.float16)
    Zsvd_test = np.concatenate([vl["Zu_loc_test"], vm["Zu_mid_test"], vj["Zu_jos_test"]], axis=1).astype(np.float16)

    # Also include exact s31/s32 v8_hub and v6 scores for Top-30 candidate selection parity on the RTX 5060 workstation
    s1 = np.load(os.path.join(V9_CACHE, "val_stage1_cache.npz"))

    vt_path = os.path.join(OUT_DIR, "stylo_vt_pack.npz")
    np.savez(
        vt_path,
        val_games=embs["val_games"].astype(np.int32),
        id2_games=embs["id2_games"].astype(np.int32),
        E_full_val=embs["E_full_val"].astype(np.float16),
        E_full_test=embs["E_full_test"].astype(np.float16),
        E_inv_val=embs["E_inv_val"].astype(np.float16),
        E_inv_test=embs["E_inv_test"].astype(np.float16),
        Zt_val=vt["Zt_val"].astype(np.float16),
        Zt_test=vt["Zt_test"].astype(np.float16),
        Zsvd_val=Zsvd_val,
        Zsvd_test=Zsvd_test,
        s31_S_v8hub=s1["s31_S_v8hub"].astype(np.float32),
        s32_S_v8hub=s1["s32_S_v8hub"].astype(np.float32),
        s31_S_v6=s1["s31_S_v6"].astype(np.float32),
        s32_S_v6=s1["s32_S_v6"].astype(np.float32),
    )
    say(f"Saved {vt_path} ({os.path.getsize(vt_path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
