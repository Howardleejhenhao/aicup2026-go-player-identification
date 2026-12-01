"""v2 per-game features from per-move teacher annotations (p = actual, q = maximum, v = value).

23 statistics per teacher (names in STATS); exact formulas, normalisation order, phases and NaN rules are in
docs/features.md (single source of truth -- update it together with stats() below).
The cross-model statistics depend on WHICH teachers are aggregated together -> always recompute the whole
feature file when the teacher set changes (per-teacher statistics stay identical).

Several annotation dirs can be combined (columns concatenated in the given order). Rows are aligned per game
on (gidx, move_number, action); games missing from any dir are dropped (count reported), e.g. base35 (all
games) + extra10 snapshot (subset) -> snapshot games only. Annotation dirs may be nested (per-rank sub-dirs).
Column names come from models.json, model_names.json or config.json['models'][*]['name'] of each dir.

-> parquet: gidx, nply (target-player moves), {stat}_{teacher id} float32 (23 x n_teachers columns)
usage: python -m strength_predict.aggregate --ann work/annotations/base35 --out work/features/v2_f35.parquet
       python -m strength_predict.aggregate --ann work/annotations/base35 work/annotations/extra10 \
              --teachers-set m45 --out work/features/v2_m45.parquet
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PHASES = [(0, 60), (61, 150), (151, 10 ** 6)]
KEYS = ('gidx', 'move_number', 'action', 'actual', 'maximum', 'value')
STATS = ['a', 'la', 'las', 'lr', 'top1', 'la_p1', 'la_p2', 'la_p3', 'q', 'lq', 'lqs', 'pn', 'qn', 'v', 'vs',
         'v_p1', 'v_p2', 'v_p3', 'dv', 'adv', 'vrel', 'sm', 'smq']


def dir_names(d):
    d = Path(d)
    if (d / 'models.json').exists():
        return json.loads((d / 'models.json').read_text())
    if (d / 'model_names.json').exists():
        return json.loads((d / 'model_names.json').read_text())
    cfgs = sorted(d.rglob('config.json'))
    names = None
    for c in cfgs:
        n = [m['name'] if isinstance(m, dict) else m for m in json.loads(c.read_text()).get('models', [])]
        if n and names is not None and n[:len(names)] != names[:len(n)]:
            raise ValueError(f'model order differs between config files under {d}')
        if n and (names is None or len(n) < len(names)):
            names = n  # shortest common prefix (e.g. TEST sub-dirs that carry extra test-only columns)
    if not names:
        raise FileNotFoundError(f'{d}: no models.json / model_names.json / config.json with model names')
    return names


def part_files(d):
    return sorted(p for p in Path(d).rglob('part_*.npz') if not p.name.endswith('.tmp.npz'))


def segmean(x, st, cnt):
    return np.add.reduceat(x, st, axis=0) / cnt[:, None]


def phase_mean(x, mv, st):
    out = []
    for lo, hi in PHASES:
        w = ((mv >= lo) & (mv <= hi)).astype(np.float64)
        c = np.add.reduceat(w, st)
        s = np.add.reduceat(x * w[:, None], st, axis=0)
        out.append(np.where(c[:, None] > 0, s / np.maximum(c, 1)[:, None], np.nan))
    return out


def stats(g, mv, actual, maximum, value):
    o = np.lexsort((mv, g)); g, mv = g[o], mv[o]
    p = np.clip(actual[o].astype(np.float64), 1e-6, 1); q = np.clip(maximum[o].astype(np.float64), 1e-6, 1)
    v = value[o].astype(np.float64)
    ug, st, cnt = np.unique(g, return_index=True, return_counts=True)
    lp, lq = np.log(p), np.log(q)
    R = {}
    R['a'] = segmean(p, st, cnt); R['la'] = segmean(lp, st, cnt)
    R['las'] = np.sqrt(np.maximum(segmean(lp ** 2, st, cnt) - R['la'] ** 2, 0))
    R['lr'] = segmean(lp - lq, st, cnt); R['top1'] = segmean((p >= q - 1e-7).astype(np.float64), st, cnt)
    R['la_p1'], R['la_p2'], R['la_p3'] = phase_mean(lp, mv, st)
    R['q'] = segmean(q, st, cnt); R['lq'] = segmean(lq, st, cnt)
    R['lqs'] = np.sqrt(np.maximum(segmean(lq ** 2, st, cnt) - R['lq'] ** 2, 0))
    R['pn'] = segmean(p / p.sum(1, keepdims=True), st, cnt); R['qn'] = segmean(q / q.sum(1, keepdims=True), st, cnt)
    R['v'] = segmean(v, st, cnt)
    R['vs'] = np.sqrt(np.maximum(segmean(v ** 2, st, cnt) - R['v'] ** 2, 0))
    R['v_p1'], R['v_p2'], R['v_p3'] = phase_mean(v, mv, st)
    dvv = np.diff(v, axis=0, prepend=v[:1])
    first = np.zeros(len(v), bool); first[st] = True
    dvv[first] = 0.0  # no difference across game boundaries / at a game's first move
    n1 = np.maximum(cnt - 1, 1)[:, None]
    R['dv'] = np.add.reduceat(dvv, st, axis=0) / n1
    R['adv'] = np.add.reduceat(np.abs(dvv), st, axis=0) / n1
    R['vrel'] = segmean(v - v.mean(1, keepdims=True), st, cnt)
    return ug, cnt, R


def _load(f, cols=None):
    with np.load(f) as z:
        d = {k: z[k] for k in KEYS}
    if cols is not None:
        for k in ('actual', 'maximum', 'value'):
            d[k] = d[k][:, cols]
    return d


_CTX = {}


def _init(ctx):
    _CTX.update(ctx)


def one(f):
    """Aggregate one primary part file, joining the other annotation dirs for the same games."""
    base = _load(f, _CTX['cols'][0])
    o = np.lexsort((base['move_number'], base['gidx'])); base = {k: v[o] for k, v in base.items()}
    keep = np.unique(base['gidx'])
    others = []
    for j, index in enumerate(_CTX['index'], start=1):
        files = sorted({index[g] for g in keep if g in index})
        if not files:
            return None, 0, len(keep)
        parts = [_load(x, _CTX['cols'][j]) for x in files]
        d = {k: np.concatenate([p_[k] for p_ in parts]) for k in KEYS}
        keep = np.intersect1d(keep, d['gidx'])
        others.append(d)
    m = np.isin(base['gidx'], keep)
    out = {k: v[m] for k, v in base.items()}
    blocks = {k: [out[k]] for k in ('actual', 'maximum', 'value')}
    for d in others:
        mm = np.isin(d['gidx'], keep)
        d = {k: v[mm] for k, v in d.items()}
        o = np.lexsort((d['move_number'], d['gidx'])); d = {k: v[o] for k, v in d.items()}
        for k in ('gidx', 'move_number', 'action'):
            if not np.array_equal(d[k], out[k]):
                raise ValueError(f'{f}: annotation dirs disagree on {k} (different games/moves for the same gidx)')
        for k in blocks:
            blocks[k].append(d[k])
    dropped = len(np.unique(base['gidx'])) - len(keep)
    if not len(keep):
        return None, 0, dropped
    arr = {k: np.concatenate(v, axis=1) for k, v in blocks.items()}
    return stats(out['gidx'], out['move_number'], arr['actual'], arr['maximum'], arr['value']), len(keep), dropped


def build_index(d):
    idx = {}
    for f in part_files(d):
        with np.load(f) as z:
            for g in np.unique(z['gidx']):
                if g in idx and idx[g] != f:
                    raise ValueError(f'game {g} appears in two files of {d}: {idx[g]} and {f}')
                idx[g] = f
    return idx


def aggregate(ann_dirs, teacher_ids=None, procs=2):
    names_per = [dir_names(d) for d in ann_dirs]
    allnames = [n for ns in names_per for n in ns]
    if len(set(allnames)) != len(allnames):
        raise ValueError(f'duplicate teacher columns across annotation dirs: {allnames}')
    want = teacher_ids or allnames
    missing = [t for t in want if t not in allnames]
    if missing:
        raise KeyError(f'teachers {missing} are not in the annotation dirs (have {allnames})')
    # which columns of each dir, and the final order
    cols, order = [], []
    for ns in names_per:
        c = [i for i, n in enumerate(ns) if n in want]
        cols.append(c); order += [ns[i] for i in c]
    perm = [order.index(t) for t in want]
    if not part_files(ann_dirs[0]):
        raise FileNotFoundError(f'no part_*.npz in {ann_dirs[0]}')
    ctx = dict(cols=cols, index=[build_index(d) for d in ann_dirs[1:]])
    files = part_files(ann_dirs[0])
    if procs <= 1:
        _init(ctx); parts = [one(f) for f in files]
    else:
        with Pool(procs, initializer=_init, initargs=(ctx,)) as pool:
            parts = pool.map(one, files, chunksize=8)
    frames, n_drop = [], 0
    for res, n, dropped in parts:
        n_drop += dropped
        if res is None:
            continue
        ug, cnt, R = res
        d = {'gidx': ug, 'nply': cnt}
        for k, M in R.items():
            M = M[:, perm]
            for j, n_ in enumerate(want):
                d[f'{k}_{n_}'] = M[:, j].astype(np.float32)
        frames.append(pd.DataFrame(d))
    if not frames:
        raise ValueError('no game is annotated by all requested teachers')
    df = pd.concat(frames, ignore_index=True).sort_values('gidx').reset_index(drop=True)
    assert df.gidx.is_unique
    for src, dst in [('la', 'sm'), ('lq', 'smq')]:
        L = df[[f'{src}_{n}' for n in want]].to_numpy()
        z = np.exp(L - L.max(1, keepdims=True)); z /= z.sum(1, keepdims=True)
        df = pd.concat([df, pd.DataFrame(z.astype(np.float32), columns=[f'{dst}_{n}' for n in want])], axis=1)
    return df, n_drop


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ann', nargs='+', required=True, type=Path, help='annotation dirs; the first defines the chunks')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--teachers', nargs='+', help='teacher ids to keep, in output order (default: all, dir order)')
    g.add_argument('--teachers-set', help='feature set from assets/teachers.json (f35, m45, ...)')
    ap.add_argument('--registry', type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--procs', type=int, default=2)
    a = ap.parse_args(argv)
    ids = a.teachers
    if a.teachers_set:
        from .teachers import load_registry
        ids = load_registry(a.registry)['feature_sets'][a.teachers_set]
    df, n_drop = aggregate(a.ann, ids, a.procs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out)
    nt = (df.shape[1] - 2) // len(STATS)
    print(f'{a.out}: {len(df)} games, {nt} teachers, {df.shape[1] - 2} features; '
          f'{n_drop} games dropped (not annotated by every dir)', flush=True)


if __name__ == '__main__':
    main()
