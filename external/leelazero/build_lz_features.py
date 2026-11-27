#!/usr/bin/env python3
"""Per-game Leela Zero (35 teachers, 805 numbers per game and side) features of the team dataset -> compact float16 arrays in OUR game numbering.
  runs/HSL3/cache/lz_own.npy  [1e6, 805]  side of the labelled player (OUR colour convention: for the HD>=2 games the team's "target" is the other side)
  runs/HSL3/cache/lz_opp.npy  [1e6, 805]  the other side
  runs/HSL3/cache/lzt_own.npy / lzt_opp.npy  [114200, 805]  test-bundle games (rank-test games 0..9999 from the HF files; zeros where no features exist)
  runs/HSL3/cache/lz_stats.npz  names, mu, sd (z-scores from the train rows of both sides pooled; NaN -> 0 after scaling; clipped to +-6)
Inputs (team-restricted; team dataset features/ and cache/, and the v13 Task 1 package): ext/lz/{games_meta,v2_f35,v2_f35_opponent}.parquet,
ext/lz/test_base35_joint1610.npz; our move-only caches runs/HSL3/cache/nh_{own,opp} (consistency check of the side swap).
The Leela Zero teacher networks themselves are not used here: the team computed these statistics.  Needs pyarrow and a lot of RAM
(the two parquet files are about 7 GB).  The body is the competition code unchanged (only the path setup differs).
usage: python -m external.leelazero.build_lz_features"""
import os, pickle, time, numpy as np, pyarrow.parquet as pq
from aicup_go.games import sgf_color
from aicup_go.paths import data_root
os.chdir(data_root())   # [refactor] every path below is relative to AICUP_GO_ROOT, as in the competition run
N = 1_000_000; C = "runs/HSL3/cache"; t0 = time.time()


def load(f):
    tb = pq.read_table(f); names = [c for c in tb.column_names if c not in ("gidx", "nply")]; g = tb.column("gidx").to_numpy()
    assert len(g) == N + 10000 and (g == np.arange(len(g))).all(), "gidx is not 0..1009999 in order"
    A = np.empty((len(g), len(names)), np.float32)
    for j, c in enumerate(names): A[:, j] = tb.column(c).to_numpy()
    return A, tb.column("nply").to_numpy().astype(np.int64), names


At, nt, names = load("ext/lz/v2_f35.parquet"); print("target", At.shape, "nan frac", round(float(np.isnan(At).mean()), 5), round(time.time() - t0), "s", flush=True)
Ao, no, names2 = load("ext/lz/v2_f35_opponent.parquet"); assert names == names2; print("opponent", Ao.shape, "nan frac", round(float(np.isnan(Ao).mean()), 5), round(time.time() - t0), "s", flush=True)
tb = pq.read_table("ext/lz/games_meta.parquet"); gm = {c: tb.column(c).to_numpy(zero_copy_only=False) for c in ("gidx", "color", "hd", "nmov", "qid", "qpos")}
m = np.load("data/proc/meta.npz"); hd = m["hd"]; scol = sgf_color(m["color"], hd); assert (gm["hd"][:N] == hd).all()
tcol = np.where(gm["color"][:N] == 1, 0, 1); assert (tcol == m["color"]).all()          # the team's target colour = the SGF label of the labelled player
swap = scol != m["color"]; print("games whose labelled player is NOT the team's target side:", int(swap.sum()), "| by hd<=1 / hd>=2:", int(swap[hd <= 1].sum()), int(swap[hd >= 2].sum()), flush=True)
# check with the number of plies per side: our caches of the labelled player's moves (nh_own) and of the other side (nh_opp)
def counts(pre):
    g = np.load(f"{C}/{pre}_g.npy").astype(np.int64); c = np.diff(np.load(f"{C}/{pre}_off.npy")).astype(np.int64); o = np.zeros(int(g.max()) + 1, np.int64); o[g] = c; return o
cown, copp = counts("nh_own")[:N], counts("nh_opp")[:N]
for nm_, k in (("hd<=1", hd <= 1), ("hd>=2", hd >= 2)):
    print(f"  {nm_}: n {int(k.sum())} | team target nply == our own-side rows {np.mean(nt[:N][k] == cown[k]):.4f}, == our opp-side rows {np.mean(nt[:N][k] == copp[k]):.4f}"
          f" | team opponent nply == own {np.mean(no[:N][k] == cown[k]):.4f}, == opp {np.mean(no[:N][k] == copp[k]):.4f} | own != opp count in {np.mean(cown[k] != copp[k]):.4f}", flush=True)
own = np.where(swap[:, None], Ao[:N], At[:N]); opp = np.where(swap[:, None], At[:N], Ao[:N])
nown = np.where(swap, no[:N], nt[:N]); print("after the swap: nply == our own-side rows", round(float(np.mean(nown == cown)), 4), "| abs diff <= 1:", round(float(np.mean(np.abs(nown - cown) <= 1)), 4), flush=True)
both = np.concatenate([own[::4], opp[::4]]); mu = np.nanmean(both, 0); sd = np.nanstd(both, 0) + 1e-6; del both
def z(a): a = (a - mu) / sd; a[~np.isfinite(a)] = 0.0; return np.clip(a, -6, 6).astype(np.float16)
np.save(f"{C}/lz_own.npy", z(own)); np.save(f"{C}/lz_opp.npy", z(opp)); np.savez(f"{C}/lz_stats.npz", names=np.array(names), mu=mu, sd=sd)
# rank-test games: team rows N + i are (qid, qpos) in order; ours: test.pkl rank_q -> test-bundle game indices
B = pickle.load(open("data/proc/test.pkl", "rb")); nmov_t = np.diff(np.asarray(B["offs"])); NT = len(nmov_t); idx = np.full(10000, -1, np.int64); pos = {(q, int(p)): i for i, (q, p) in enumerate(zip(gm["qid"][N:], gm["qpos"][N:]))}
for q, games in B["rank_q"]:
    for p, g in enumerate(np.asarray(games)): idx[pos[(q, p)]] = g
assert (idx >= 0).all() and len(np.unique(idx)) == 10000; print("rank-test mapping: nmov equal", round(float(np.mean(gm["nmov"][N:] == nmov_t[idx])), 4), "| test hd>=2:", int((np.asarray(B["hd"])[idx] >= 2).sum()), flush=True)
to = np.zeros((NT, len(names)), np.float16); tw = np.zeros((NT, len(names)), np.float16); to[idx] = z(Ao[N:]); tw[idx] = z(At[N:])
EXTRA = "ext/lz/test_base35_joint1610.npz"                     # the team's G4 file: the same 805 numbers for the pub2 / priv2 identification pool games
if os.path.exists(EXTRA):
    zz = np.load(EXTRA); gi = zz["gids"].astype(np.int64); assert zz["F_tgt"].shape[1] == len(names) and gi.max() < NT
    tw[gi] = z(zz["F_tgt"].astype(np.float32)); to[gi] = z(zz["F_opp"].astype(np.float32)); print("identification pool games with features:", len(gi), "| nply == our test nmov//2-ish check:", round(float(np.mean(np.abs(zz["nply_t"] + zz["nply_o"] - nmov_t[gi]) <= 1)), 4), flush=True)
np.save(f"{C}/lzt_own.npy", tw); np.save(f"{C}/lzt_opp.npy", to)
zo = np.load(f"{C}/lz_own.npy", mmap_mode="r"); print("saved", zo.shape, "| own z mean/std of 5 columns", np.round(np.asarray(zo[:20000, :5], np.float32).mean(0), 3).tolist(), np.round(np.asarray(zo[:20000, :5], np.float32).std(0), 3).tolist(), "| zero frac", round(float((np.asarray(zo[:20000]) == 0).mean()), 4), round(time.time() - t0), "s", flush=True)
r = np.asarray(m["rank"]); print("corr(rank, first 6 own columns):", [round(float(np.corrcoef(r[:200000], np.asarray(zo[:200000, j], np.float32))[0, 1]), 3) for j in range(6)], "LZ_BUILD_DONE", flush=True)
