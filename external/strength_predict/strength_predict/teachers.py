"""Teacher registry (assets/teachers.json): ids, feature-column order, weight files and hashes."""
import hashlib
import json
from pathlib import Path

REGISTRY = Path(__file__).resolve().parent.parent / 'assets' / 'teachers.json'


def load_registry(path=None):
    return json.loads(Path(path or REGISTRY).read_text())


def resolve(ids=None, feature_set=None, registry=None):
    """Return registry entries in the requested order (explicit ids, or a named feature set such as f35 / m45 /
    base35 / extra10)."""
    reg = registry or load_registry()
    by_id = {t['id']: t for t in reg['teachers']}
    if ids:
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise KeyError(f'unknown teacher ids {missing}; add them to assets/teachers.json first')
        return [by_id[i] for i in ids]
    if feature_set in reg['feature_sets']:
        return [by_id[i] for i in reg['feature_sets'][feature_set]]
    sel = [t for t in reg['teachers'] if t['set'] == feature_set]
    if not sel:
        raise KeyError(f'unknown feature set {feature_set!r}; known: {list(reg["feature_sets"])} or a "set" value')
    return sel


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def weight_path(entry, models_dir, verify=True):
    """Locate a teacher weight file under models_dir and (optionally) check its sha256."""
    p = Path(models_dir) / entry['file']
    if not p.is_file():
        raise FileNotFoundError(
            f"teacher {entry['id']!r}: weight file not found: {p}\n"
            f"  fetch it with: python -m strength_predict.assets fetch --dest {models_dir} --only teachers "
            f"(source {entry.get('url')}) or place the file there yourself")
    if verify and entry.get('sha256_compressed'):
        got = sha256_file(p)
        if got != entry['sha256_compressed']:
            raise ValueError(f"teacher {entry['id']!r}: sha256 mismatch for {p}: {got} != {entry['sha256_compressed']}")
    return p
