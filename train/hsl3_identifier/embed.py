"""Embed games with a trained HSL3 checkpoint (any family, including the competition checkpoints).

  python -m train.hsl3_identifier.embed CKPT test  PREFIX OUT.npz [options]   games of the test bundle (cache game id = test game index)
  python -m train.hsl3_identifier.embed CKPT train PREFIX OUT.npz [options]   training games of a cache (validation players included)
PREFIX = compact cache (runs/HSL3/cache/<name>, without the _g/_off/_t/_x suffix).
Options:
  --side opp      the cache rows are the OPPONENT's moves -> colour input flipped (Task 2 vote files)
  --classes K     also write the K best training-player classes of every game from the checkpoint's class vectors:
                  cls_top (cosines), cls_arg (indices into cls_players), cls_p (softmax(scale * cosine) of those classes), cls_players
  --gamefold k/K  only the games of game fold k (Task 2 train / ownchk vote files)
  --gfeat-prefix  per-game feature prefix for LZ-family checkpoints (default: the checkpoint's --gfeat); the file read is
                  PREFIX[t]_{own,opp}.npy ("t" for the test bundle, "_opp" with --side opp)
OUT.npz: games, emb float16 [G, emb], rank_logp float16 [G, 10], side_ok (the first row was played by the expected side) [+ cls_*].
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from aicup_go.games import load_meta, load_test_bundle, sgf_color
from aicup_go.paths import ensure_parent, path, resolve

from .data import GameRows, cap_vram, embed_rows, load_embed_cache, load_shape_codes, row_feats
from .model import HSL3Net, model_config

EMBED_VRAM_GB = 2.5   # the competition embedder's fixed cap


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt"); ap.add_argument("src", choices=["train", "test"]); ap.add_argument("prefix"); ap.add_argument("out")
    ap.add_argument("--side", default="own", choices=["own", "opp"]); ap.add_argument("--classes", type=int, default=0)
    ap.add_argument("--gamefold", default="", help="k/K"); ap.add_argument("--gfeat-prefix", default="")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--vram", type=float, default=EMBED_VRAM_GB, help="GPU memory cap in GB")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv); dev = a.device; flip = a.side == "opp"
    cap_vram(dev, a.vram)
    ck = torch.load(resolve(a.ckpt), map_location="cpu", weights_only=False); A = ck["args"]; cfg = model_config(A); L = cfg["L"]; npat3 = int(ck["npat3"])
    gamefold = tuple(map(int, a.gamefold.split("/"))) if a.gamefold else None
    gid, off, T, X = load_embed_cache(resolve(a.prefix), cfg["nohsl"], a.src, gamefold)
    if a.src == "test":
        B = load_test_bundle(); moves, moffs, hd, scol = np.asarray(B["moves"]), np.asarray(B["offs"]), np.asarray(B["hd"]), np.asarray(B["scol"])
    else:
        m = load_meta(); hd = m["hd"]; scol = sgf_color(m["color"], hd); moves = np.load(path("moves"), mmap_mode="r"); moffs = np.load(path("offs"))
    EX, _ = load_shape_codes(a.src)
    cnt = np.diff(off); I, mover = row_feats(gid, cnt, T, moves, moffs, EX); pcol = (1 - scol[gid]) if flip else scol[gid]; side_ok = mover[off[:-1]] == pcol
    net = HSL3Net(cfg, ck["mu"], ck["sd"], npat3).to(dev); net.load_state_dict(ck["model"]); net.eval()
    gf = None
    if cfg["gdim"]:
        gpre = resolve(a.gfeat_prefix or A["gfeat"]) + ("t" if a.src == "test" else "") + ("_opp.npy" if flip else "_own.npy")
        gf = torch.from_numpy(np.ascontiguousarray(np.load(gpre, mmap_mode="r")[gid])); assert gf.shape[1] == cfg["gdim"]
        print("per-game features", gpre, tuple(gf.shape), "all-zero rows", int((gf == 0).all(1).sum()), flush=True)
    rows = GameRows(X, I, off[:-1].astype(np.int64), np.minimum(cnt, L), pcol.astype(np.int64), np.minimum(hd[gid], 2).astype(np.int64), L, gf)
    E, RL = embed_rows(net, rows, np.arange(len(gid)), dev, cfg["emb"])
    extra = {}
    if a.classes:
        W = F.normalize(ck["W"].float(), dim=-1).to(dev); tops, args, probs = [], [], []
        for i in range(0, len(gid), 8192):
            c = torch.from_numpy(E[i:i + 8192].astype(np.float32)).to(dev) @ W.T; v, j = c.topk(a.classes, dim=1); tops.append(v.cpu().numpy()); args.append(j.cpu().numpy().astype(np.int32))
            probs.append(torch.softmax(float(A["scale"]) * c, -1).gather(1, j).cpu().numpy().astype(np.float32))
        extra = dict(cls_top=np.concatenate(tops), cls_arg=np.concatenate(args), cls_p=np.concatenate(probs), cls_players=np.asarray(ck["cls_players"]))
    np.savez(ensure_parent(resolve(a.out)), games=gid, emb=E, rank_logp=RL, side_ok=side_ok, **extra)
    print("saved", a.out, E.shape, "side_ok", round(float(side_ok.mean()), 4))


if __name__ == "__main__":
    main()
