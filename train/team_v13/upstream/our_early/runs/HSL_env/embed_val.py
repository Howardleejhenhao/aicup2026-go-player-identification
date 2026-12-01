#!/usr/bin/env python3
"""Embed every HumanSL-covered game of the 800 validation players with an A run (default A_large).
Usage (from work root, AICUP_GO_ROOT set): embed_val.py RUN OUT.npz [vram_gb]. Needs CUDA; read-only on runs/RUN."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.environ["PLAYER_ID_SRC"])
from common import ROOT, padded, load_train, load_val
from model_a import Net
run, outp = sys.argv[1], sys.argv[2]; vram = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
torch.cuda.set_per_process_memory_fraction(vram * 2**30 / torch.cuda.get_device_properties(0).total_memory)
D = load_train(); V = load_val(); cov = np.load("/dev/shm/cov_humansl10_target.npy")
isv = np.zeros(D["player"].max() + 1, bool); isv[V["val_players"]] = True
games = np.flatnonzero(isv[D["player"]] & cov[:len(D["rank"])]); print("val-player covered games", len(games), flush=True)
ck = torch.load(os.path.join(ROOT, "runs", run, "model.pt"), map_location="cpu", weights_only=False); a = ck["args"]
net = Net(a["d"], a["layers"], a["heads"], a["L"], a["emb"], len(ck["players"]), a.get("drop", 0.0)); net.load_state_dict(ck["model"]); net.cuda().eval()
lens = np.minimum(np.diff(D["offs"])[games], a["L"]); order = np.argsort(lens, kind="stable")
out = np.zeros((len(games), a["emb"]), np.float16)
col = D["scol"].astype(np.int64); hd = np.clip(D["hd"], 0, 9).astype(np.int64)
with torch.no_grad():
    for i in range(0, len(games), 128):
        ii = order[i:i + 128]; g = games[ii]; L = int(lens[ii].max())
        seq = torch.from_numpy(padded(D["moves"], D["offs"], g, L).astype(np.int16)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, e = net(seq, torch.from_numpy(col[g]).cuda(), torch.from_numpy(hd[g]).cuda())
        out[ii] = e.float().cpu().numpy().astype(np.float16)
np.savez(outp, games=games, emb=out); print("saved", out.shape, "peak VRAM GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
