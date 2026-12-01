"""Per-move teacher annotation: for every move of the target player run each teacher network on the position
before the move and store

  actual  = teacher probability of the move actually played   (unmasked softmax, pass included)
  maximum = teacher's largest move probability                (same softmax)
  value   = teacher's pre-move win probability for the player to move

-> OUT/part_{first_gidx:07d}_{end_gidx:07d}.npz with gidx, move_number (1-based ply), action, actual, maximum,
value ([positions, n_teachers] float32) and OUT/models.json (column order = teacher order given).
Chunks of --chunk-games consecutive selected games; existing chunks are skipped (resumable, shardable).

Teachers come from assets/teachers.json (--set base35 / extra10 / f35 / m45, or --teachers ID ...).
Precision: base35 were produced in FP32 (TF32 off); extra10 with CUDA FP16 autocast + FP32 softmax/value
(--precision fp16, CUDA only). Use the same precision as the existing columns you combine with.

usage: python -m strength_predict.annotate --cache work/cache --models-dir models --set base35 \
           --out work/annotations/base35 --device cuda:0
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import gofeat
from .lz_policy import Policy
from .teachers import load_registry, resolve, weight_path


def prepare(game_ids, off, acts, colors):
    """Input planes for every move of the target colour in the given games."""
    batches, ids, moves, actions = [], [], [], []
    for g in game_ids:
        game = np.asarray(acts[off[g]:off[g + 1]], dtype=np.int16)
        c = np.where(np.arange(len(game)) % 2 == 0, 1, -1).astype(np.int8)
        boards, illegal = gofeat.replay(c, game)
        if illegal:
            raise ValueError(f'illegal game {g}: {illegal}')
        turn = colors[g]; ix = np.flatnonzero(c == turn); n = len(ix)
        x = np.zeros((n, 18, 361), dtype=np.uint8)
        for h in range(8):
            valid = ix >= h
            b = boards[ix[valid] - h]
            x[valid, h] = b == turn; x[valid, 8 + h] = b == -turn
        x[:, 16 if turn == 1 else 17] = 1
        batches.append(x.reshape(-1, 18, 19, 19)); ids.append(np.full(n, g, np.int32))
        moves.append((ix + 1).astype(np.int16)); actions.append(game[ix])
    return np.concatenate(batches), np.concatenate(ids), np.concatenate(moves), np.concatenate(actions)


def select_games(meta, games, ranks):
    m = meta
    if games == 'train':
        m = m[m.split == 'train']
    elif games == 'test':
        m = m[m.split == 'test']
    if ranks:
        from .questions import RANKS
        m = m[m.rank_idx.isin([RANKS.index(r) for r in ranks])]
    return np.sort(m.gidx.to_numpy())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', required=True, type=Path, help='output dir of strength_predict.prep')
    p.add_argument('--models-dir', required=True, type=Path, help='root that holds the teacher weight files')
    p.add_argument('--registry', type=Path, help='teacher registry (default assets/teachers.json)')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--set', help='feature set / registry set: base35, extra10, f35, m45, test_only')
    g.add_argument('--teachers', nargs='+', help='explicit teacher ids (registry order is NOT applied)')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--precision', choices=['fp32', 'fp16'], default='fp32')
    p.add_argument('--games', choices=['all', 'train', 'test'], default='all')
    p.add_argument('--ranks', nargs='+', help='restrict training games to these ranks')
    p.add_argument('--limit-games', type=int, help='only the first N selected games (smoke tests)')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--chunk-games', type=int, default=32)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--no-verify', action='store_true', help='skip sha256 check of weight files')
    a = p.parse_args(argv)
    if a.shards < 1 or not 0 <= a.shard < a.shards:
        p.error('invalid shard')
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False

    meta = pd.read_parquet(a.cache / 'games_meta.parquet')
    off = np.load(a.cache / 'games_off.npy', mmap_mode='r'); acts = np.load(a.cache / 'games_acts.npy', mmap_mode='r')
    colors = meta.color.to_numpy()
    if (not np.array_equal(meta.gidx.to_numpy(), np.arange(len(meta))) or len(off) != len(meta) + 1
            or off[-1] != len(acts) or meta.illegal.ne(0).any() or not np.isin(colors, [1, -1]).all()):
        raise ValueError(f'invalid cache {a.cache} (gidx order, offsets, illegal games or colours)')
    sel = select_games(meta, a.games, a.ranks)
    if a.limit_games:
        sel = sel[:a.limit_games]
    if not len(sel):
        raise ValueError('no games selected')

    entries = resolve(a.teachers, a.set, load_registry(a.registry))
    paths = [weight_path(e, a.models_dir, verify=not a.no_verify) for e in entries]
    a.out.mkdir(parents=True, exist_ok=True)
    models_meta = [{k: e[k] for k in ('id', 'name', 'sha256_weights')} | {'precision': a.precision} for e in entries]
    config = {'games': int(len(sel)), 'selection_sha256': hashlib.sha256(sel.astype(np.int64).tobytes()).hexdigest(),
              'chunk_games': a.chunk_games, 'models': models_meta,
              'value': 'pre-move current-player win probability', 'policy': 'unmasked softmax, max includes pass'}
    for name, data in (('config.json', config), ('models.json', [e['id'] for e in entries])):
        path = a.out / name
        if path.exists():
            if json.loads(path.read_text()) != data:
                raise ValueError(f'{path} differs from this run (different games/teachers/precision?); use a new --out')
        else:
            path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n')

    chunks = []
    for ci, s in enumerate(range(0, len(sel), a.chunk_games)):
        ids = sel[s:s + a.chunk_games]
        dest = a.out / f'part_{ids[0]:07d}_{ids[-1] + 1:07d}.npz'
        if ci % a.shards == a.shard and not dest.exists():
            chunks.append((ids, dest))
    print(f'{len(entries)} teachers, {len(sel)} games, {len(chunks)} chunks to do on {a.device} ({a.precision})', flush=True)
    if not chunks:
        return
    models = [Policy(pth, a.device) for pth in paths]
    run = (lambda m, x: m.policy_and_value_fp16(x)) if a.precision == 'fp16' else (lambda m, x: m.policy_and_value(x))
    start = time.monotonic(); done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare, chunks[0][0], off, acts, colors)
        for ci, (ids_c, dest) in enumerate(chunks):
            x, ids, move, action = future.result()
            future = pool.submit(prepare, chunks[ci + 1][0], off, acts, colors) if ci + 1 < len(chunks) else None
            outs = [[], [], []]
            for i in range(0, len(x), a.batch):
                features = torch.from_numpy(x[i:i + a.batch]).to(device=a.device, dtype=torch.float32)
                ix = torch.as_tensor(action[i:i + a.batch].astype(np.int64), device=a.device).unsqueeze(1)
                aa, mm, vv = [], [], []
                for model in models:
                    pol, val = run(model, features)
                    aa.append(pol.gather(1, ix)); mm.append(pol.max(1, keepdim=True).values); vv.append(val[:, None])
                for dst, cols in zip(outs, (aa, mm, vv)):
                    dst.append(torch.cat(cols, dim=1).cpu().numpy())
            actual, maximum, value = (np.concatenate(z) for z in outs)
            if (not all(np.isfinite(z).all() for z in (actual, maximum, value)) or np.any(actual > maximum + 1e-6)
                    or np.any((value < 0) | (value > 1))):
                raise ValueError(f'invalid teacher output in {dest.name}')
            tmp = dest.with_suffix('.tmp.npz')
            np.savez(tmp, gidx=ids, move_number=move, action=action, actual=actual, maximum=maximum, value=value)
            os.replace(tmp, dest)
            done += len(ids)
            print(f'{dest.name} positions={len(ids)} total={done} {time.monotonic() - start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
