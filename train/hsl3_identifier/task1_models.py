"""Train and embed the 66 Task 1 HSL3 models of configs/task1_models.csv (Task 1 step S8; GPU, one model at a time, in CSV order).

Per model NAME:
  python -m train.hsl3_identifier.train runs/HSL3/out/NAME.npz --shards shard0,..,shard3 --d 256 --layers 6 --heads 8 --emb 256 --epochs 18
         --L <L> --seed <seed> --optim muon --muon_lr <lr> [--all_players 1] [--gfeat runs/HSL3/cache/lz] --save/--resume runs/HSL3/out/NAME.pt
  python -m train.hsl3_identifier.embed runs/HSL3/out/NAME.pt test runs/HSL3/cache/test_id2 runs/HSL3/out/NAME_test.npz
A model whose NAME_test.npz exists is skipped.  --vram / --threads override the per-model values of the CSV (they only cap GPU memory and
CPU threads); --epochs / --L override the recipe (smoke test only).  Logs: runs/HSL3/log/NAME.log.
usage: python -m train.hsl3_identifier.task1_models all | NAME [NAME ...]
"""
import argparse
import csv
import os
import subprocess
import sys

from aicup_go.paths import CONFIGS, path


def models():
    with open(os.path.join(CONFIGS, "task1_models.csv")) as f:
        return list(csv.DictReader(f))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+"); ap.add_argument("--vram", type=float); ap.add_argument("--threads", type=int)
    ap.add_argument("--epochs", type=int); ap.add_argument("--L", type=int); ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv); rows = {r["name"]: r for r in models()}; names = list(rows) if a.names == ["all"] else a.names
    O = path("hsl3_out"); os.makedirs(O, exist_ok=True); os.makedirs(path("hsl3_logs"), exist_ok=True)
    for n in names:
        r = rows[n]; log = os.path.join(path("hsl3_logs"), f"{n}.log")
        if os.path.exists(f"{O}/{n}_test.npz"): print(n, "done"); continue
        assert r["extras"] == "1" and r["optimizer"] == "muon"
        cmd = [sys.executable, "-m", "train.hsl3_identifier.train", f"{O}/{n}.npz", "--shards", r["shards"].replace(";", ","),
               "--d", r["d"], "--layers", r["layers"], "--heads", r["heads"], "--emb", r["emb"], "--epochs", str(a.epochs or r["epochs"]),
               "--L", str(a.L or r["L"]), "--seed", r["seed"], "--optim", "muon", "--muon_lr", r["muon_lr"],
               "--vram", str(a.vram or r["vram_gb"]), "--threads", str(a.threads or r["threads"]), "--save", f"{O}/{n}.pt", "--resume", f"{O}/{n}.pt", "--device", a.device]
        if r["all_players"] == "1": cmd += ["--all_players", "1"]
        if r["gfeat"]: cmd += ["--gfeat", r["gfeat"]]
        emb = [sys.executable, "-m", "train.hsl3_identifier.embed", f"{O}/{n}.pt", "test", path("hsl3_cache", name="test_id2"), f"{O}/{n}_test.npz", "--device", a.device] + (["--vram", str(a.vram)] if a.vram else [])
        print(n, "start", r["family"], r["role"], "lr", r["muon_lr"], "L", r["L"], "seed", r["seed"], flush=True)
        with open(log, "a") as fh:
            for c in (cmd, emb):
                fh.write("$ " + " ".join(c) + "\n"); fh.flush()
                if subprocess.call(c, stdout=fh, stderr=subprocess.STDOUT): raise SystemExit(f"{n} failed, see {log}")
        print(n, "TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
