"""Small synthetic stand-ins for the real inputs (no competition data, no real weights):

* competition-format CSVs (train_<RANK>.csv, public/private test CSVs, sample submission) with random legal games;
  game length grows with rank so the models have a learnable signal;
* random-weight Leela Zero text networks (real file format, tiny size) and a matching teacher registry;

[Trimmed copy: the SE stand-in (se_go.pt) of the original is removed; SE is not used by this repository.]
They exercise file formats, paths, alignment and model plumbing only; scores on them say nothing about real data.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strength_predict import gofeat
from strength_predict.prep import fold_of
from strength_predict.questions import RANKS

LETTERS = 'abcdefghijklmnopqrs'


def _game(rng, n_moves):
    while True:
        pts = rng.choice(361, n_moves, replace=False)
        cols = np.where(np.arange(n_moves) % 2 == 0, 1, -1).astype(np.int8)
        acts = pts.astype(np.int16)
        _, illegal = gofeat.replay(cols, acts)
        if not illegal:
            break
    moves = []
    for i, p in enumerate(pts):  # index (18 - y) * 19 + x  <->  SGF "xy"
        r, x = divmod(int(p), 19)
        moves.append(f";{'BW'[i % 2]}[{LETTERS[x]}{LETTERS[18 - r]}]")
    return '(;SZ[19]HD[0]' + ''.join(moves) + ')'


def _player_ids(rng, fold):
    while True:
        pid = ''.join(rng.choice(list('0123456789abcdef'), 16))
        if fold_of(pid) == fold:
            return pid


def make_competition_data(root, games_per_colour=21, players_per_fold=1, n_test=(10, 10), seed=0):
    """root/train/train_<R>.csv and root/test/*.csv. Every (rank, fold) gets players_per_fold players."""
    rng = np.random.default_rng(seed)
    root = Path(root); (root / 'train').mkdir(parents=True, exist_ok=True); (root / 'test').mkdir(exist_ok=True)
    gid = 0
    for ri, r in enumerate(RANKS):
        rows = []
        for f in range(5):
            for _ in range(players_per_fold):
                pid = _player_ids(rng, f)
                for col in 'BW':
                    for _ in range(games_per_colour):
                        gid += 1
                        n = int(np.clip(rng.normal(24 + 4 * ri, 4), 12, 90))
                        rows.append(dict(player_id=pid, game_id=f'g_{gid:07d}', rank=r, color=col,
                                         sgf_content=_game(rng, n)))
        pd.DataFrame(rows).to_csv(root / 'train' / f'train_{r}.csv', index=False)
    sample = []
    for split, prefix, nq in (('public', 'pub', n_test[0]), ('private', 'priv', n_test[1])):
        rows = []
        for q in range(nq):
            k = [5, 10, 15, 20][q % 4]; col = 'BW'[q % 2]; ri = int(rng.integers(10))
            row = {'question_id': f'{prefix}_q_{q + 1:04d}', 'num_games': k}
            for i in range(1, 21):
                row[f'sgf_{i}'] = _game(rng, int(np.clip(rng.normal(24 + 4 * ri, 4), 12, 90))) if i <= k else ''
            for i in range(1, 21):
                row[f'color_{i}'] = col if i <= k else ''
            rows.append(row); sample.append((row['question_id'], '1D'))
        pd.DataFrame(rows).to_csv(root / 'test' / f'rank_prediction_test_{split}.csv', index=False)
    pd.DataFrame(sample, columns=['question_id', 'pred_rank']).to_csv(root / 'test' / 'sample_submission_rank.csv',
                                                                       index=False)
    return root


def write_lz_weights(path, channels=4, blocks=1, seed=0, version=1):
    """Random Leela Zero v1/v2 text network (valid format, meaningless weights)."""
    rng = np.random.default_rng(seed)
    C = channels
    fmt = lambda a: ' '.join(f'{x:.6g}' for x in a)  # noqa: E731

    def convbn(cin, cout, k):
        return [fmt(rng.normal(0, 0.3, cout * cin * k * k)), fmt(np.zeros(cout)), fmt(rng.normal(0, 0.1, cout)),
                fmt(rng.uniform(0.5, 1.5, cout))]

    lines = [str(version)] + convbn(18, C, 3)
    for _ in range(blocks):
        lines += convbn(C, C, 3) + convbn(C, C, 3)
    lines += convbn(C, 2, 1) + [fmt(rng.normal(0, 0.05, 362 * 722)), fmt(rng.normal(0, 0.1, 362))]
    lines += convbn(C, 1, 1) + [fmt(rng.normal(0, 0.05, 256 * 361)), fmt(rng.normal(0, 0.1, 256)),
                                fmt(rng.normal(0, 0.1, 256)), fmt(rng.normal(0, 0.1, 1))]
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') as f:
        f.write('\n'.join(lines) + '\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_registry(models_dir, path, n_base=3, n_extra=2):
    """Synthetic teachers.json: n_base 'base35' + n_extra 'extra10' random networks with real hashes."""
    teachers = []
    for i in range(n_base + n_extra):
        s = 'base35' if i < n_base else 'extra10'
        tid = f'{"D" if s == "base35" else "LZ"}/syn{i}'
        rel = f'teachers/syn{i}.txt.gz'
        sha = write_lz_weights(Path(models_dir) / rel, seed=i)
        teachers.append(dict(id=tid, set=s, name=f'synthetic {i}', rating_group='D', file=rel, url=None,
                             sha256_compressed=sha, sha256_weights=None,
                             precision='fp32', aliases=[]))
    reg = {'feature_sets': {'f35': [t['id'] for t in teachers[:n_base]], 'm45': [t['id'] for t in teachers]},
           'teachers': teachers}
    Path(path).write_text(json.dumps(reg, indent=1))
    return reg
