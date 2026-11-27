"""Download the released model files / intermediates listed in configs/weights_manifest.csv into AICUP_GO_ROOT and check their sha256.

The Hugging Face repository is configs/weights_source.json "hf_repo_id" (one value; a private repository: log in first with
`huggingface-cli login` or set HF_TOKEN / HF_TOKEN_PATH).  Files are fetched into the Hugging Face cache (HF_HUB_CACHE, else
$HF_HOME/hub, else AICUP_GO_ROOT/.hf_cache) and symlinked to their path below AICUP_GO_ROOT; every sha256 is checked.
Xet transfers are disabled by default (HF_HUB_DISABLE_XET=1; they fail on some network / Windows file systems).
Rows with distributable != yes (derived from team-restricted or official data; see the 'note' column) need --include-restricted.
Third-party files (KataGo) are not in the manifest: external/katago/download.sh.

usage: python scripts/download_weights.py [--set task1_reproduce|task1_heads|task1_models|all] [--include-restricted] [--dry-run]
       python scripts/download_weights.py --verify      (only check the sha256 of the files already in AICUP_GO_ROOT)
"""
import argparse
import csv
import hashlib
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aicup_go.paths import CONFIGS, data_root, load_config  # noqa: E402


def sha256(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="all", choices=['task1_reproduce', 'task1_heads', 'task1_models', 'all']); ap.add_argument("--include-restricted", action="store_true")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(); src = load_config("weights_source.json"); root = data_root()
    rows = list(csv.DictReader(open(os.path.join(CONFIGS, "weights_manifest.csv"))))
    rows = [r for r in rows if a.set == "all" or a.set in r["sets"].split(";")]
    lost = [r["path"] for r in rows if not r["sha256"]]; rows = [r for r in rows if r["sha256"]]
    if lost: print(f"{len(lost)} files not kept at the competition (no download):", " ".join(lost))
    skipped = 0 if a.include_restricted or a.verify else sum(r["distributable"] != "yes" for r in rows)
    if not a.include_restricted and not a.verify: rows = [r for r in rows if r["distributable"] == "yes"]
    if skipped: print(f"{skipped} files with distributable != yes skipped (use --include-restricted with team access)")
    bad = 0
    if not a.verify and not a.dry_run:
        if src["hf_repo_id"].startswith("<"): raise SystemExit("configs/weights_source.json: hf_repo_id is still a placeholder")
        from huggingface_hub import hf_hub_download
        cache = os.environ.get("HF_HUB_CACHE") or (os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else os.path.join(root, ".hf_cache"))
    for r in rows:
        dst = os.path.join(root, r["path"])
        if a.dry_run: print(f"{r['hf_path']} -> {r['path']} ({int(r['bytes']) / 2**20:.1f} MiB)"); continue
        if not a.verify and not (os.path.exists(dst) and os.path.getsize(dst) == int(r["bytes"])):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            f = hf_hub_download(src["hf_repo_id"], r["hf_path"], repo_type=src["hf_repo_type"], revision=src["hf_revision"], cache_dir=cache)
            if os.path.lexists(dst): os.remove(dst)
            os.symlink(os.path.realpath(f), dst)
        ok = os.path.exists(dst) and sha256(dst) == r["sha256"]; bad += not ok
        print("OK  " if ok else "BAD ", r["path"])
    print(f"{len(rows)} files, {bad} missing or different"); sys.exit(1 if bad and not a.dry_run else 0)


if __name__ == "__main__":
    main()
