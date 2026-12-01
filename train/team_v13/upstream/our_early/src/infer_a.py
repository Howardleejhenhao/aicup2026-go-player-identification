#!/usr/bin/env python3
"""Run a trained A model on the official test games.  Usage: infer_a.py RUN  -> runs/RUN/test_out.npz (logp, emb per test game)"""
import os, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, padded
from testdata import load_test
from model_a import Net
run = sys.argv[1]; vram = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
torch.cuda.set_per_process_memory_fraction(vram * 2**30 / torch.cuda.get_device_properties(0).total_memory)
ck = torch.load(os.path.join(ROOT, "runs", run, "model.pt"), map_location="cpu", weights_only=False); a = ck["args"]
net = Net(a["d"], a["layers"], a["heads"], a["L"], a["emb"], len(ck["players"])); net.load_state_dict(ck["model"]); net.cuda().eval()
T = load_test(); n = len(T["hd"])
seq = torch.from_numpy(padded(T["moves"], T["offs"], np.arange(n), a["L"]).astype(np.int16))
col = torch.from_numpy(T["scol"].astype(np.int64)); hd = torch.from_numpy(np.clip(T["hd"], 0, 9).astype(np.int64))
lp, em = [], []
with torch.no_grad():
    for i in range(0, n, 128):
        sl = slice(i, i + 128)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r, e = net(seq[sl].cuda(), col[sl].cuda(), hd[sl].cuda())
        lp.append(F.log_softmax(r.float(), -1).cpu().numpy()); em.append(e.cpu().numpy())
np.savez_compressed(os.path.join(ROOT, "runs", run, "test_out.npz"), logp=np.concatenate(lp), emb=np.concatenate(em).astype(np.float16))
print("saved", n, "games; peak VRAM GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
