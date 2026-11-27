#!/usr/bin/env python3
"""Run annotate.py over a list of games in resumable shards, with several KataGo processes sharing one GPU.
usage: python -m external.humansl.annotate_shards SRC GAMES.npy OUTDIR [--shard 200] [--procs 4] [--limit N_SHARDS] [-- <extra annotate.py args>]
(paths relative to AICUP_GO_ROOT)
Games (sorted) are cut into shards of --shard games; shard i is written to OUTDIR/shard_<i>.npz (written to a temp name, renamed when done), shards that
already exist are skipped, so the run can be restarted after a disconnect.  Each process annotates one shard at a time (annotate.py: one KataGo each)."""
import os, sys, argparse, subprocess, threading, time, numpy as np
from aicup_go.paths import resolve
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("games"); ap.add_argument("outdir")
ap.add_argument("--shard", type=int, default=200); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
a, extra = ap.parse_known_args(); extra = [x for x in extra if x != "--"]; a.games, a.outdir = resolve(a.games), resolve(a.outdir)
games = np.sort(np.load(a.games)); os.makedirs(a.outdir, exist_ok=True)
shards = [games[i:i + a.shard] for i in range(0, len(games), a.shard)]
todo = [i for i in range(len(shards)) if not os.path.exists(os.path.join(a.outdir, f"shard_{i:04d}.npz"))]
if a.limit: todo = todo[:a.limit]
print("games", len(games), "shards", len(shards), "todo", len(todo), flush=True)
lock = threading.Lock(); t0 = time.time(); fails = []
here = "external.humansl.annotate"


def worker(k):
    while True:
        with lock:
            if not todo: return
            i = todo.pop(0)
        base = os.path.join(a.outdir, f"shard_{i:04d}"); np.save(base + ".games.npy", shards[i])
        cmd = [sys.executable, "-m", here, a.src, base + ".games.npy", base + ".tmp.npz", "--cfgdir", os.path.join(a.outdir, f"work{k}")] + extra
        with open(base + ".log", "w") as lf: rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT)
        ok = rc == 0 and os.path.exists(base + ".tmp.npz")
        if ok: os.replace(base + ".tmp.npz", base + ".npz")
        else: fails.append(i)
        with lock: print(f"[{time.time() - t0:7.0f}s] proc {k} shard {i} {'ok' if ok else 'FAILED rc=%s' % rc}; remaining {len(todo)}", flush=True)


ths = [threading.Thread(target=worker, args=(k,)) for k in range(a.procs)]
[t.start() for t in ths]; [t.join() for t in ths]
print("done; failed shards:", fails, "wall", round(time.time() - t0), flush=True); sys.exit(1 if fails else 0)
