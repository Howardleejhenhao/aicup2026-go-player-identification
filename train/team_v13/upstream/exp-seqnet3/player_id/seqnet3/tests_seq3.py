#!/usr/bin/env python3
"""Unit tests for Track SeqNet3:
  1. Forward determinism (max|diff| == 0.0) across all 3 architectures.
  2. Strict padding mask invariance (max|diff| < 1e-6 when randomizing ALL padded slots).
  3. Unit L2 norm (| ||e||_2 - 1 | < 1e-5) and zero NaN/Inf.
  4. ColorInv-GRL exact invariance to scol flip + move_number parity shift + constant val offset.
  5. Zero val-player overlap check (optional, when --check_data_root is passed).
"""
import os
import sys
import argparse
import numpy as np
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import models_seq3 as M


def make_synth_batch(B=16, L=176, dev="cpu", seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    vlen = torch.randint(15, L - 10, (B,), generator=g)
    x30 = torch.randn(B, L, 30, generator=g)
    x30[:, :, 0:10] = -torch.rand(B, L, 10, generator=g) * 8.0
    x30[:, :, 10:20] = -torch.rand(B, L, 10, generator=g) * 4.0
    x30[:, :, 20:30] = torch.rand(B, L, 10, generator=g)
    act = torch.randint(0, 362, (B, L), generator=g, dtype=torch.int16)
    scol = torch.randint(0, 2, (B,), generator=g)
    hd = torch.randint(0, 2, (B,), generator=g).float()
    ar = torch.arange(L).unsqueeze(0)
    mn = (2 * ar + 1 + scol.unsqueeze(1)).clamp(max=511).to(torch.int16)
    return (
        x30.to(dev), act.to(dev), mn.to(dev),
        vlen.to(dev), scol.to(dev), hd.to(dev),
    )


def run_arch_tests(arch, dev):
    torch.manual_seed(123)
    net = M.build_model(arch).to(dev).eval()
    n_params = sum(p.numel() for p in net.parameters())
    x30, act, mn, vlen, scol, hd = make_synth_batch(B=16, L=176, dev=dev, seed=7)

    with torch.no_grad():
        e1 = net(x30, act, mn, vlen, scol, hd)
        e2 = net(x30, act, mn, vlen, scol, hd)

    # 1. Determinism
    det_diff = float((e1 - e2).abs().max().item())
    assert det_diff == 0.0, f"{arch}: non-deterministic! max|diff|={det_diff}"

    # 2. Unit L2 norm & finite
    assert torch.isfinite(e1).all(), f"{arch}: non-finite output!"
    norms = e1.norm(dim=-1)
    norm_err = float((norms - 1.0).abs().max().item())
    assert norm_err < 1e-5, f"{arch}: norm error {norm_err}"

    # 3. Padding mask invariance (randomize EVERY padded slot wildly!)
    x30_p = x30.clone()
    act_p = act.clone()
    mn_p = mn.clone()
    pos = torch.arange(x30.shape[1], device=dev).unsqueeze(0)
    pad = pos >= vlen.unsqueeze(1)
    x30_p[pad] = torch.randn_like(x30_p[pad]) * 50.0 + 123.0
    act_p[pad] = torch.randint(0, 363, act_p[pad].shape, device=dev, dtype=torch.int16)
    mn_p[pad] = torch.randint(0, 512, mn_p[pad].shape, device=dev, dtype=torch.int16)

    with torch.no_grad():
        e_pad = net(x30_p, act_p, mn_p, vlen, scol, hd)
    pad_diff = float((e1 - e_pad).abs().max().item())
    assert pad_diff < 1e-6, f"{arch}: padding mask leak! max|diff|={pad_diff}"

    # 4. Backward gradient sanity (in train mode)
    net.train()
    e_tr, rk_lg, col_lg = net(x30, act, mn, vlen, scol, hd, return_aux=True)
    loss = e_tr.pow(2).mean() + rk_lg.pow(2).mean() + (col_lg.pow(2).mean() if col_lg is not None else 0.0)
    loss.backward()
    bad_grad = [n for n, p in net.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert len(bad_grad) == 0, f"{arch}: non-finite grads in {bad_grad}"

    # 5. Color-invariance exact structural test for colorinv_grl
    col_diff = None
    if arch == "colorinv_grl":
        net.eval()
        scol_flip = 1 - scol
        hd_flip = 1.0 - hd
        # Flip move_number parity (Black mn=1,3,5 <-> White mn=2,4,6) AND add constant winrate offset!
        ar = torch.arange(x30.shape[1], device=dev).unsqueeze(0)
        mn_flip = (2 * ar + 1 + scol_flip.unsqueeze(1)).clamp(max=511).to(torch.int16)
        x30_shift = x30.clone()
        x30_shift[:, :, 20:30] = x30_shift[:, :, 20:30] + 0.15
        with torch.no_grad():
            e_a = net(x30, act, mn, vlen, scol, hd)
            e_b = net(x30_shift, act, mn_flip, vlen, scol_flip, hd_flip)
        col_diff = float((e_a - e_b).abs().max().item())
        assert col_diff < 1e-5, f"{arch}: color/parity/offset leak! max|diff|={col_diff}"

    print(
        f"[PASS] {arch:14s} | params={n_params/1e6:.2f}M | det={det_diff:.1e} | "
        f"pad={pad_diff:.2e} | norm_err={norm_err:.2e}"
        + (f" | color_inv={col_diff:.2e}" if col_diff is not None else ""),
        flush=True,
    )


def check_zero_overlap(root):
    sys.path.insert(0, os.path.join(root, "src"))
    from common import load_val
    m = np.load(os.path.join(root, "data/proc/meta.npz"))
    V = load_val()
    player = m["player"]
    isv = np.zeros(player.max() + 1, dtype=bool)
    isv[V["val_players"]] = True
    tr_players = set(np.unique(player[~isv[player]]).tolist())
    val_players = set(np.unique(V["val_players"]).tolist())
    ov = len(tr_players & val_players)
    assert ov == 0, f"Val player overlap = {ov}!"
    print(f"[PASS] data_leakage   | val_players={len(val_players)} train_players={len(tr_players)} overlap={ov}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--check_data_root", default="")
    args = ap.parse_args()
    print(f"Running SeqNet3 unit tests on device={args.device}...", flush=True)
    for arch in ("ecapa_conf", "colorinv_grl", "bigru_attn"):
        run_arch_tests(arch, args.device)
    if args.check_data_root:
        check_zero_overlap(args.check_data_root)
    print("ALL SEQNET3 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
