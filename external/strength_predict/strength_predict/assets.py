"""Download / check the external assets (teacher weights, SE model, competition data) against sha256.

  list                                   show every asset, its source and status
  fetch --dest models [--only GROUP]     download the assets that have a public URL into --dest, verify sha256
  check --dest models --data-dir data    verify what is present; list missing / user-provided items

GROUP: base35, teachers (= base35). Competition data is never downloaded
(no public direct URL; terms restrict it to the competition): put it under --data-dir as listed and run `check`.
Downloads are cached in --cache (default: <dest>/.download_cache) and re-verified on every run.

usage: python -m strength_predict.assets fetch --dest models --only teachers
       python -m strength_predict.assets check --dest models --data-dir data
"""
import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from .teachers import load_registry, sha256_file

ASSETS = Path(__file__).resolve().parent.parent / 'assets' / 'assets.json'
UA = {'User-Agent': 'strength-predict-assets/1.0'}  # zero.sjeng.org rejects urllib's default user agent


def all_assets(registry=None, assets=None):
    out = []
    for t in load_registry(registry)['teachers']:
        out.append(dict(name=t['id'], kind='teacher', group=t['set'], dest=t['file'], sha256=t['sha256_compressed'],
                        url=t['url'], status='downloadable', root='dest',
                        purpose=f"teacher network ({t['name']}, GoAIRatings {t['rating_group']})",
                        license='Leela Zero network weights from zero.sjeng.org; no explicit weight license found'))
    for e in json.loads(Path(assets or ASSETS).read_text())['assets']:
        out.append(dict(e, group='se' if e['kind'] == 'se_model' else 'data',
                        root='data' if e['kind'] == 'competition_data' else 'dest'))
    return out


def pick(assets, only, names=None):
    if names:
        unknown = set(names) - {e['name'] for e in assets}
        if unknown:
            raise SystemExit(f'unknown asset names: {sorted(unknown)} (see `list`)')
        assets = [e for e in assets if e['name'] in names]
    if not only:
        return assets
    groups = set(only)
    if 'teachers' in groups:
        groups |= {'base35', 'extra10'}
    return [e for e in assets if e['group'] in groups]


def download(url, cache):
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / (hashlib.sha1(url.encode()).hexdigest()[:12] + '_' + url.rstrip('/').split('/')[-1])
    if not out.exists():
        print(f'  download {url}', flush=True)
        tmp = out.with_name(out.name + '.part')
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, 'wb') as f:
            shutil.copyfileobj(r, f, 1 << 20)
        tmp.rename(out)
    return out


def extract(archive, member, dest):
    name = archive.name
    if name.endswith('.zip'):
        with zipfile.ZipFile(archive) as z:
            hits = [n for n in z.namelist() if n.rsplit('/', 1)[-1] == member]
            if len(hits) != 1:
                raise RuntimeError(f'{name}: member {member!r} not found exactly once')
            with z.open(hits[0]) as src, open(dest, 'wb') as f:
                shutil.copyfileobj(src, f, 1 << 20)
    else:
        with tarfile.open(archive) as t:
            hits = [m for m in t.getmembers() if m.isfile() and m.name.rsplit('/', 1)[-1] == member]
            if len(hits) != 1:
                raise RuntimeError(f'{name}: member {member!r} not found exactly once')
            with t.extractfile(hits[0]) as src, open(dest, 'wb') as f:
                shutil.copyfileobj(src, f, 1 << 20)


def target(e, dest, data_dir):
    return Path(data_dir if e['root'] == 'data' else dest) / e['dest']


def cmd_list(a):
    for e in pick(all_assets(a.registry), a.only, a.names):
        src = e.get('url') or e.get('source_page') or '-'
        print(f"{e['status']:13s} {e['group']:9s} {e['name'][:34]:34s} {e['dest']:52s} {src}")


def cmd_fetch(a):
    cache = Path(a.cache) if a.cache else Path(a.dest) / '.download_cache'
    ok = fail = skip = 0
    for e in pick(all_assets(a.registry), a.only, a.names):
        if e['status'] != 'downloadable':
            skip += 1
            continue
        p = target(e, a.dest, a.data_dir or '.')
        if p.exists() and sha256_file(p) == e['sha256']:
            ok += 1
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + '.fetch')
        try:
            got = download(e['url'], cache)
            if e.get('archive_member'):
                extract(got, e['archive_member'], tmp)
            else:
                shutil.copyfile(got, tmp)
            h = sha256_file(tmp)
            if h != e['sha256']:
                raise RuntimeError(f'sha256 mismatch {h} != {e["sha256"]}')
            tmp.replace(p); ok += 1
            print(f'OK    {p}', flush=True)
        except Exception as exc:  # report every failure, keep going
            fail += 1
            print(f'FAIL  {p}: {exc}', flush=True)
        finally:
            tmp.unlink(missing_ok=True)
    print(dict(ok=ok, failed=fail, skipped_not_downloadable=skip))
    sys.exit(1 if fail else 0)


def cmd_check(a):
    miss = bad = ok = 0
    for e in pick(all_assets(a.registry), a.only, a.names):
        if e['root'] == 'data' and not a.data_dir:
            continue
        p = target(e, a.dest, a.data_dir)
        if not p.exists():
            miss += 1
            how = f"fetch --only {e['group']}" if e['status'] == 'downloadable' else \
                f"user-provided: obtain it ({e.get('source_page') or e.get('notes') or 'see docs/assets.md'})"
            print(f'MISSING  {p}  -> {how}')
        elif sha256_file(p) != e['sha256']:
            bad += 1
            print(f'BADHASH  {p}  (expected {e["sha256"]})')
        else:
            ok += 1
    print(dict(ok=ok, missing=miss, bad_hash=bad))
    sys.exit(1 if miss or bad else 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('list', 'fetch', 'check'):
        s = sub.add_parser(name)
        s.add_argument('--only', nargs='+', choices=['base35', 'teachers', 'data'])
        s.add_argument('--names', nargs='+', help='only these asset names (teacher ids / file names)')
        s.add_argument('--registry', type=Path)
        if name != 'list':
            s.add_argument('--dest', required=True, help='models directory (teacher weights, SE model)')
            s.add_argument('--data-dir', help='competition data directory (train/, test/)')
        if name == 'fetch':
            s.add_argument('--cache', help='download cache (default <dest>/.download_cache)')
    a = ap.parse_args(argv)
    {'list': cmd_list, 'fetch': cmd_fetch, 'check': cmd_check}[a.cmd](a)


if __name__ == '__main__':
    main()
