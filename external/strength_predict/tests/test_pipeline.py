"""End-to-end smoke test on synthetic data (see tests/synthetic.py): prep -> annotate (base teacher set) ->
v2 aggregation, plus the error paths for missing / corrupt assets.
[Trimmed copy: only the steps of the final pipeline of this repository (base35 / f35 features) are kept; the
extra10 / m45, SE and train / evaluate / predict parts of the original test are removed because that code is not part
of this repository.  The kept lines are unchanged; imports that became unused are dropped.]

Runs on CPU in a temporary directory; no competition data or real weights are needed.
    python tests/test_pipeline.py            (or: pytest -q tests)
It checks plumbing (paths, formats, alignment, column order, fold handling); it does NOT check that real teacher /
SE weights reproduce the experiment numbers (see docs/status.md for what was verified on real data).
"""
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tests'))

from strength_predict import aggregate, annotate, assets, prep  # noqa: E402
import synthetic  # noqa: E402


def expect(exc, fn, *args, match=''):
    try:
        fn(*args)
    except exc as e:
        assert match in str(e), f'{exc.__name__} raised but message lacks {match!r}: {e}'
        return
    raise AssertionError(f'{exc.__name__} not raised')


def run(tmp):
    tmp = Path(tmp)
    data, models, work = tmp / 'data', tmp / 'models', tmp / 'work'
    synthetic.make_competition_data(data)
    reg_path = tmp / 'teachers.json'
    reg = synthetic.make_registry(models, reg_path)

    # 1. prep
    prep.main(['--train-dir', str(data / 'train'), '--test-dir', str(data / 'test'), '--out', str(work / 'cache')])
    meta = pd.read_parquet(work / 'cache/games_meta.parquet')
    assert set(meta.fold[meta.split == 'train']) == {0, 1, 2, 3, 4} and (meta.illegal == 0).all()
    assert meta.groupby('player_id').fold.nunique().max() == 1, 'players must be fold-disjoint'

    # 2. annotate base (all games)
    common = ['--cache', str(work / 'cache'), '--models-dir', str(models), '--registry', str(reg_path),
              '--device', 'cpu', '--chunk-games', '8', '--batch', '256']
    annotate.main(common + ['--set', 'base35', '--out', str(work / 'ann/base')])
    annotate.main(common + ['--set', 'base35', '--out', str(work / 'ann/base')])  # resumable: nothing to do
    # a resumed run with a different teacher set into the same dir must refuse
    expect(ValueError, annotate.main, common + ['--set', 'm45', '--out', str(work / 'ann/base')], match='differs')

    # 3. aggregation: f35 (base only)
    f35, _ = aggregate.aggregate([work / 'ann/base'], reg['feature_sets']['f35'])
    assert len(f35) == len(meta)
    expect(KeyError, aggregate.aggregate, [work / 'ann/base'], ['no-such-teacher'], match='not in the annotation')
    feats = work / 'features'; feats.mkdir()
    aggregate.main(['--ann', str(work / 'ann/base'), '--teachers-set', 'f35', '--registry', str(reg_path),
                    '--out', str(feats / 'v2_f35.parquet')])

    # 6. missing / corrupt assets and inputs fail loudly
    shutil.move(models / 'teachers/syn0.txt.gz', tmp / 'moved.gz')
    expect(FileNotFoundError, annotate.main, common + ['--set', 'base35', '--out', str(work / 'ann/x')], match='weight file not found')
    (models / 'teachers/syn0.txt.gz').write_bytes(b'corrupt')
    expect(ValueError, annotate.main, common + ['--set', 'base35', '--out', str(work / 'ann/y')], match='sha256 mismatch')
    expect(SystemExit, assets.main, ['check', '--dest', str(models), '--registry', str(reg_path), '--only', 'base35'])
    expect(FileNotFoundError, prep.main, ['--train-dir', str(tmp / 'nope'), '--test-dir', str(data / 'test'),
                                          '--out', str(work / 'c2')], match='missing training file')
    return dict(games=len(meta), f35_games=len(f35))


def test_end_to_end(tmp_path):
    run(tmp_path)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        print('OK', run(d))
