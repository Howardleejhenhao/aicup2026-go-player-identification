"""opponent_cache.py (our helper, not part of the original package): on synthetic data, annotating the opponent view must give, for
every game, exactly the moves of the other colour (nply_target + nply_opponent = number of moves), with the cache otherwise unchanged.
CPU only.     python tests/test_opponent_cache.py      (or: pytest -q tests)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tests'))

from strength_predict import aggregate, annotate, prep  # noqa: E402
import synthetic  # noqa: E402


def run(tmp):
    tmp = Path(tmp)
    data, models, work = tmp / 'data', tmp / 'models', tmp / 'work'
    synthetic.make_competition_data(data, games_per_colour=6)
    reg_path = tmp / 'teachers.json'
    reg = synthetic.make_registry(models, reg_path, n_base=2, n_extra=0)
    prep.main(['--train-dir', str(data / 'train'), '--test-dir', str(data / 'test'), '--out', str(work / 'cache')])
    subprocess.run([sys.executable, str(ROOT / 'opponent_cache.py'), str(work / 'cache'), str(work / 'cache_opp')], check=True)
    m, mo = pd.read_parquet(work / 'cache/games_meta.parquet'), pd.read_parquet(work / 'cache_opp/games_meta.parquet')
    assert (mo.color == -m.color).all() and m.drop(columns='color').equals(mo.drop(columns='color'))
    common = ['--models-dir', str(models), '--registry', str(reg_path), '--device', 'cpu', '--set', 'base35', '--chunk-games', '8']
    annotate.main(['--cache', str(work / 'cache'), '--out', str(work / 'ann/tgt')] + common)
    annotate.main(['--cache', str(work / 'cache_opp'), '--out', str(work / 'ann/opp')] + common)
    t, _ = aggregate.aggregate([work / 'ann/tgt'], reg['feature_sets']['f35'], procs=1)
    o, _ = aggregate.aggregate([work / 'ann/opp'], reg['feature_sets']['f35'], procs=1)
    assert list(t.columns) == list(o.columns) and (t.gidx.to_numpy() == o.gidx.to_numpy()).all()
    assert (t.nply.to_numpy() + o.nply.to_numpy() == m.nmov.to_numpy()[t.gidx.to_numpy()]).all()
    nb = (m.nmov.to_numpy() + 1) // 2                                # black moves (black first, strict alternation)
    assert (o.nply.to_numpy() == np.where(m.color.to_numpy() == 1, m.nmov.to_numpy() - nb, nb)[o.gidx.to_numpy()]).all()
    return dict(games=len(m), columns=t.shape[1])


def test_opponent_cache(tmp_path):
    run(tmp_path)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        print('OK', run(d))
