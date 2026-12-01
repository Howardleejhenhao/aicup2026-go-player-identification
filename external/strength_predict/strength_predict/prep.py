"""Parse the competition CSVs (training + test SGFs) into a compact game cache.

Outputs in --out:
  games_acts.npy      int16 concatenated moves of all games (0..360, 361 = pass; black moves at even index)
  games_off.npy       int64 offsets (n_games + 1)
  games_meta.parquet  gidx, split (train/test), player_id, rank_idx (-1 test), color (+1 B / -1 W), qid, qpos,
                      src_game_id, hd, nmov, illegal, fold (0..4 = sha256 player hash, player-disjoint; -1 test)

gidx order: train_D, train_C, ..., train_6D (rank order), then the test CSVs in the order given
(default public, private). Downstream artefacts are keyed by gidx, so keep inputs and order fixed.

usage: python -m strength_predict.prep --train-dir data/train --test-dir data/test --out work/cache
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import gofeat
from .questions import RANKS


def fold_of(pid):
    return int(hashlib.sha256(('aicup2026-fold:' + pid).encode()).hexdigest()[:8], 16) % 5


def build(train_dir, test_csvs, out):
    out = Path(out)
    rows = []
    for ri, r in enumerate(RANKS):
        f = Path(train_dir) / f'train_{r}.csv'
        if not f.is_file():
            raise FileNotFoundError(f'missing training file {f} (expected train_<RANK>.csv for ranks {RANKS})')
        d = pd.read_csv(f, dtype=str)
        assert (d['rank'] == r).all(), f'{f}: rank column is not {r}'
        rows.append(pd.DataFrame({'split': 'train', 'player_id': d.player_id, 'rank_idx': ri,
                                  'color': np.where(d.color == 'B', 1, -1), 'sgf': d.sgf_content,
                                  'qid': '', 'qpos': -1, 'src_game_id': d.game_id}))
    for f in test_csvs:
        if not Path(f).is_file():
            raise FileNotFoundError(f'missing test file {f}')
        t = pd.read_csv(f, dtype=str, keep_default_na=False)
        for _, q in t.iterrows():
            for i in range(1, int(q.num_games) + 1):
                rows.append(pd.DataFrame({'split': ['test'], 'player_id': [''], 'rank_idx': [-1],
                                          'color': [1 if q[f'color_{i}'] == 'B' else -1], 'sgf': [q[f'sgf_{i}']],
                                          'qid': [q.question_id], 'qpos': [i - 1], 'src_game_id': ['']}))
    df = pd.concat(rows, ignore_index=True)
    acts_list = []
    hds = np.zeros(len(df), np.int8); nm = np.zeros(len(df), np.int32); ill = np.zeros(len(df), np.int16)
    for i, s in enumerate(df.sgf.values):
        cols, acts, hd = gofeat.parse(s)
        assert len(cols) and (cols[0::2] == 1).all() and (cols[1::2] == -1).all(), f'game {i}: moves do not alternate B/W'
        _, il = gofeat.replay(cols, acts)
        acts_list.append(acts); hds[i] = hd; nm[i] = len(acts); ill[i] = il
        if i % 100000 == 0:
            print(i, file=sys.stderr, flush=True)
    off = np.zeros(len(df) + 1, np.int64); off[1:] = np.cumsum(nm)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'games_acts.npy', np.concatenate(acts_list).astype(np.int16))
    np.save(out / 'games_off.npy', off)
    df = df.drop(columns='sgf')
    df['hd'] = hds; df['nmov'] = nm; df['illegal'] = ill
    df['fold'] = [fold_of(p) if p else -1 for p in df.player_id]
    df.insert(0, 'gidx', np.arange(len(df)))
    df.to_parquet(out / 'games_meta.parquet')
    print(df.groupby('split').size().to_string(), '\nillegal games', int((df.illegal > 0).sum()))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-dir', required=True, help='directory with train_D.csv ... train_6D.csv')
    ap.add_argument('--test-dir', help='directory with rank_prediction_test_public.csv / _private.csv')
    ap.add_argument('--test-csv', nargs='*', help='explicit test CSVs (overrides --test-dir), in gidx order')
    ap.add_argument('--out', required=True, help='cache directory to write')
    a = ap.parse_args(argv)
    tests = a.test_csv if a.test_csv is not None else (
        [Path(a.test_dir) / f'rank_prediction_test_{s}.csv' for s in ('public', 'private')] if a.test_dir else [])
    if not tests:
        ap.error('give --test-dir or --test-csv (test games are needed for prediction)')
    build(a.train_dir, tests, a.out)


if __name__ == '__main__':
    main()
