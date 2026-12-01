#!/usr/bin/env python3
"""HumanSL annotation of the labelled player's moves with KataGo (human-SL model, 1 visit, raw policy), in the same output
layout as the shared humansl10_target shards: per target move the probability of the played move under each of the 10
profiles (actual), the max legal policy (maximum) and the one-visit side-to-move winrate (value).
usage: python -m external.humansl.annotate SRC GAMES.npy OUT.npz [--rules japanese --komi0 6.5 --komi1 6.5 --maxturns N --inflight 192 --threads 48]
  SRC = train (data/proc/moves.npy, meta.npz) | test (data/proc/test.pkl).  GAMES.npy = game indices in that source.
Games with HD>=2 are skipped (handicap stones are not handled).  Paths are relative to AICUP_GO_ROOT; the KataGo engine and model default to
the files of external/katago/download.sh (ext/katago/...).  Extra shared-library directories for the engine: LD_LIBRARY_PATH.
--side label (regeneration of the team shards humansl10_target, external/humansl/regenerate_team_shards.sh): annotate the moves of the SGF
colour LABEL of the labelled player and keep the HD>=2 games (replayed without handicap stones), as the team shards do; the default
--side scol (the labelled player's colour in the SGF move order, HD>=2 skipped) is the setting of our pool-2 test annotation.  The two are
identical for HD 0/1 games."""
import os, json, argparse, subprocess, threading, time, pickle, numpy as np
from aicup_go.games import sgf_color
from aicup_go.paths import path, resolve
P = path("proc_dir")
try:
    import orjson; loads = orjson.loads
except ImportError:
    loads = json.loads
PROFILES = ["preaz_10k", "preaz_8k", "preaz_6k", "preaz_4k", "preaz_2k", "preaz_1d", "preaz_3d", "preaz_5d", "preaz_7d", "preaz_9d"]
COLS = "ABCDEFGHJKLMNOPQRST"
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("games"); ap.add_argument("out")
ap.add_argument("--rules", default="japanese"); ap.add_argument("--komi0", type=float, default=6.5); ap.add_argument("--komi1", type=float, default=6.5)
ap.add_argument("--maxturns", type=int, default=0); ap.add_argument("--inflight", type=int, default=192); ap.add_argument("--threads", type=int, default=48)
ap.add_argument("--batch", type=int, default=64); ap.add_argument("--fp16", default="true"); ap.add_argument("--katago", default="ext/katago/squashfs-root/usr/bin/katago")
ap.add_argument("--model", default="ext/katago/b18c384nbt-humanv0.bin.gz"); ap.add_argument("--cfgdir", default="runs/HSL_work")
ap.add_argument("--side", choices=["scol", "label"], default="scol")
a = ap.parse_args(); a.games, a.out, a.katago, a.model, a.cfgdir = map(resolve, (a.games, a.out, a.katago, a.model, a.cfgdir))
games = np.load(a.games)
if a.src == "train":
    mv = np.load(os.path.join(P, "moves.npy"), mmap_mode="r"); offs = np.load(os.path.join(P, "offs.npy")); m = np.load(os.path.join(P, "meta.npz"))
    hd = m["hd"]; scol = sgf_color(m["color"], hd); label = m["color"]
else:
    T = pickle.load(open(os.path.join(P, "test.pkl"), "rb")); mv, offs, hd, scol, label = T["moves"], T["offs"], T["hd"], T["scol"], T["color"]
side = scol if a.side == "scol" else np.asarray(label)
# The shared shards were produced on the vertically mirrored board (SGF row 'a' = GTP row 1, i.e. GTP row = y + 1); the stored
# action is the KataGo policy index of that mirrored point ((18 - y) * 19 + x).  Same convention here so features match.
gtp = lambda p: "pass" if p == 361 else f"{COLS[p % 19]}{p // 19 + 1}"
kidx = lambda p: np.where(p == 361, 361, (18 - p // 19) * 19 + p % 19)
jobs = {}
for g in games:
    if hd[g] >= 2 and a.side == "scol": continue
    s = np.asarray(mv[offs[g]:offs[g + 1]]); col = s >> 9; pt = s & 511
    turns = np.flatnonzero(col == side[g]); turns = turns[:a.maxturns] if a.maxturns else turns
    jobs[int(g)] = dict(moves=[["W" if c else "B", gtp(int(p))] for c, p in zip(col, pt)], turns=turns, act=kidx(pt[turns].astype(np.int64)), hd=int(hd[g]))
print("games", len(jobs), "target moves", sum(len(j["turns"]) for j in jobs.values()), "evals", 10 * sum(len(j["turns"]) for j in jobs.values()), flush=True)
os.makedirs(a.cfgdir, exist_ok=True); cfg = os.path.join(a.cfgdir, os.path.basename(a.out) + ".cfg")
open(cfg, "w").write(f"""logDir = {os.path.abspath(a.cfgdir)}/katago_logs
logToStderr = false
reportAnalysisWinratesAs = SIDETOMOVE
analysisPVLen = 1
maxVisits = 1
numAnalysisThreads = {a.threads}
numSearchThreadsPerAnalysisThread = 1
nnMaxBatchSize = {a.batch}
nnCacheSizePowerOfTwo = 16
nnMutexPoolSizePowerOfTwo = 12
nnRandomize = false
useFP16 = {a.fp16}
humanSLProfile = preaz_1d
""")
try:   # CUDA libraries shipped with the torch wheels of this interpreter (as the competition run used), then the caller's LD_LIBRARY_PATH
    import nvidia; nvd = list(nvidia.__path__)[0]
except ImportError:
    nvd = ""
libs = [os.path.join(os.path.dirname(os.path.abspath(a.katago)), "../lib")] + ([os.path.join(nvd, d, "lib") for d in os.listdir(nvd)] if os.path.isdir(nvd) else []) + [x for x in os.environ.get("LD_LIBRARY_PATH", "").split(":") if x]
proc = subprocess.Popen([a.katago, "analysis", "-config", cfg, "-model", a.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=open(os.path.join(a.cfgdir, os.path.basename(a.out) + ".stderr"), "w"), env=dict(os.environ, LD_LIBRARY_PATH=":".join(libs)))
tmap = {g: {int(t): j for j, t in enumerate(j_["turns"])} for g, j_ in jobs.items()}
res = {g: dict(actual=np.full((len(j["turns"]), 10), np.nan, np.float32), maximum=np.full((len(j["turns"]), 10), np.nan, np.float32),
               value=np.full((len(j["turns"]), 10), np.nan, np.float32)) for g, j in jobs.items()}
sem = threading.Semaphore(a.inflight); nsent = [0]; ndone = [0]; nerr = [0]; total = len(jobs) * len(PROFILES)


def writer():   # one query per (game, profile); at most --inflight unfinished queries
    for g, j in jobs.items():
        for k, pr in enumerate(PROFILES):
            sem.acquire()
            q = {"id": f"{g}_{k}", "moves": j["moves"], "rules": a.rules, "komi": a.komi0 if j["hd"] == 0 else a.komi1, "boardXSize": 19, "boardYSize": 19,
                 "analyzeTurns": [int(t) for t in j["turns"]], "maxVisits": 1, "includePolicy": True, "overrideSettings": {"humanSLProfile": pr}}
            proc.stdin.write((json.dumps(q) + "\n").encode()); proc.stdin.flush(); nsent[0] += 1
    proc.stdin.close()


th = threading.Thread(target=writer, daemon=True); th.start(); t0 = time.time(); nev = 0; got = {}
for ln in proc.stdout:
    d = loads(ln)
    if "error" in d or "turnNumber" not in d:
        nerr[0] += 1; print("ERR", ln[:300], flush=True); continue
    g, k = map(int, d["id"].split("_")); t = d["turnNumber"]; j = tmap[g][t]; pol = np.asarray(d["policy"], np.float32)
    res[g]["actual"][j, k] = pol[jobs[g]["act"][j]]; res[g]["maximum"][j, k] = pol.max(); res[g]["value"][j, k] = d["rootInfo"]["winrate"]
    nev += 1; got[(g, k)] = got.get((g, k), 0) + 1
    if got[(g, k)] == len(jobs[g]["turns"]): sem.release(); ndone[0] += 1
    if nev % 50000 == 0: print(f"{nev} evals {nev / (time.time() - t0):.0f}/s  queries {ndone[0]}/{total}", flush=True)
print("done evals", nev, "errors", nerr[0], "sec", round(time.time() - t0), "evals/s", round(nev / (time.time() - t0)), flush=True)
gl = np.array(sorted(res)); np.savez(a.out, gidx=gl, turns=np.array([jobs[g]["turns"] for g in gl], dtype=object), action=np.array([jobs[g]["act"] for g in gl], dtype=object),
         actual=np.array([res[g]["actual"] for g in gl], dtype=object), maximum=np.array([res[g]["maximum"] for g in gl], dtype=object),
         value=np.array([res[g]["value"] for g in gl], dtype=object), settings=json.dumps(vars(a)))
