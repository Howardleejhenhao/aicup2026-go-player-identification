#!/usr/bin/env python3
"""Build / refresh the T1FUSE "shadow root": a symlink farm that has the repo
layout the team code expects (<root>/.worktrees/<wt>/player_id/..., <root>/player_id,
<root>/.bot/artifacts/..., <root>/work/.cache/..., <root>/.worktrees/<wt>/.cache_data/...)
without touching the team's own tree.

Why a farm and not the original tree:
  * every chain module derives REPO_ROOT from os.path.abspath(__file__) (abspath does
    NOT resolve symlinks), so code imported through the farm reads and writes below
    <root>, i.e. below runs/T1FUSE/.
  * directories are real, files are symlinks -> anything the chain (re)builds or
    writes (split_seed31.npz, clean_sub_*.npz, __pycache__, outputs) lands in the
    farm, never in the original code / artifact tree.

Usage (idempotent, re-run whenever new artifacts appear):
  python make_root.py --code $REPO/team_v13 --root $AICUP_GO_ROOT/runs/T1FUSE/root \
        [--art DIR_WITH_.bot_AND_work [--art ...]] [--local-fill]

  --art         a directory that contains the unpacked archive (.bot/, work/, .cache_data/,
                .worktrees/*/.cache_data/). May be repeated; earlier ones win. If omitted the
                code root itself is scanned (in case the archive was unpacked there).
  --local-fill  for files of .worktrees/exp-rerank/.cache_data and
                .worktrees/v7-submit/.cache_data/test that are still missing, link the
                local equivalents ($AICUP_GO_ROOT/data/proc, runs/HSL_*). These are
                listed in <root>/LOCAL_SUBSTITUTES.json and are NOT verified to be
                byte-identical to the team's files (only used for contract tests).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from aicup_go.paths import data_root

ART_SUBTREES = (".bot", "work", ".cache_data")
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ipynb_checkpoints"}

# chain path (relative to root) -> local candidate (relative to $AICUP_GO_ROOT)
LOCAL_EQUIV = {
    ".worktrees/exp-rerank/.cache_data/meta.npz": "data/proc/meta.npz",
    ".worktrees/exp-rerank/.cache_data/offs.npy": "data/proc/offs.npy",
    ".worktrees/exp-rerank/.cache_data/val.pkl": "data/proc/val.pkl",
    ".worktrees/exp-rerank/.cache_data/cache31.npz": "runs/HSL_fuse/cache31.npz",
    ".worktrees/exp-rerank/.cache_data/cache32.npz": "runs/HSL_fuse/cache32.npz",
    ".worktrees/exp-rerank/.cache_data/emb/seqH_big_v2.npz": "runs/HSL_final/seqH_big_v2.npz",
    ".worktrees/exp-rerank/.cache_data/emb/mlp_f2_v2.npz": "runs/HSL_final/mlp_f2_v2.npz",
    ".worktrees/exp-rerank/.cache_data/emb/valemb_A_large.npz": "runs/HSL_feats/valemb_A_large.npz",
    ".worktrees/exp-rerank/.cache_data/emb/f_s0.npz": "runs/HSL_v5/final/f_s0.npz",
    ".worktrees/exp-rerank/.cache_data/emb/f_s1.npz": "runs/HSL_v5/final/f_s1.npz",
    ".worktrees/exp-rerank/.cache_data/emb/f_s2.npz": "runs/HSL_v5/final/f_s2.npz",
    ".worktrees/exp-rerank/.cache_data/emb/f_s3mn.npz": "runs/HSL_v5/final/f_s3mn.npz",
    ".worktrees/exp-rerank/.cache_data/D_fuse_weights.pkl": "runs/D_fuse_weights.pkl",
    ".worktrees/exp-rerank/.cache_data/dbg.npz": "runs/HSL_feats/dbg.npz",
    ".worktrees/exp-rerank/.cache_data/dbg_Xval.npz": "runs/HSL_feats/dbg_Xval.npz",
    ".worktrees/v7-submit/.cache_data/test/test.pkl": "data/proc/test.pkl",
    ".worktrees/v7-submit/.cache_data/test/gf2_target.npz": "runs/HSL_feats/gf2_target.npz",
    ".worktrees/v7-submit/.cache_data/test/test_gf2.npz": "runs/HSL_final/test_gf2.npz",
    ".worktrees/v7-submit/.cache_data/test/test_out.npz": "runs/A_large/test_out.npz",
}


def _link(src: str, dst: str, stats: dict, replace_substitute: bool = True) -> None:
    """Create dst -> src (absolute). Never clobber a real file (something the chain wrote)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(dst):
        cur = os.readlink(dst)
        if cur == src:
            stats["kept"] += 1
            return
        if not replace_substitute:
            stats["kept"] += 1
            return
        os.remove(dst)
        stats["relinked"] += 1
    elif os.path.exists(dst):
        stats["real_file_kept"] += 1
        return
    else:
        stats["new"] += 1
    os.symlink(src, dst)


def mirror_tree(src_dir: str, dst_dir: str, stats: dict, only_ext: tuple[str, ...] | None = None) -> None:
    for cur, dirs, files in os.walk(src_dir, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = os.path.relpath(cur, src_dir)
        tgt = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        os.makedirs(tgt, exist_ok=True)
        for fn in files:
            if only_ext is not None and not fn.endswith(only_ext):
                continue
            if fn.endswith((".pyc", ".pyo")):
                continue
            _link(os.path.realpath(os.path.join(cur, fn)), os.path.join(tgt, fn), stats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--art", action="append", default=None)
    ap.add_argument("--local-fill", action="store_true")
    ap.add_argument("--local-base", default=data_root())  # [refactor] $AICUP_GO_ROOT
    args = ap.parse_args()

    code = os.path.abspath(os.path.expanduser(args.code))
    root = os.path.abspath(os.path.expanduser(args.root))
    arts = [os.path.abspath(os.path.expanduser(a)) for a in (args.art or [code])]
    WT = ".worktrees" if os.path.isdir(os.path.join(code, ".worktrees")) else "worktrees"  # [repo] team_v13/ keeps the tree as worktrees/ (see CHANGES.md)
    assert os.path.isdir(os.path.join(code, WT)), f"no .worktrees under {code}"
    assert not (root + os.sep).startswith(code + os.sep), "the shadow root must not live inside the team code tree"
    os.makedirs(root, exist_ok=True)

    stats = dict(new=0, kept=0, relinked=0, real_file_kept=0)

    # 1. code: <code>/player_id and every <code>/.worktrees/<wt>/player_id (python sources only)
    if os.path.isdir(os.path.join(code, "player_id")):  # [repo] team_v13/ has no top-level player_id/ (not imported by the chain)
        mirror_tree(os.path.join(code, "player_id"), os.path.join(root, "player_id"), stats, only_ext=(".py",))
    wts = sorted(os.listdir(os.path.join(code, WT)))
    for wt in wts:
        src = os.path.join(code, WT, wt, "player_id")
        if os.path.isdir(src):
            mirror_tree(src, os.path.join(root, ".worktrees", wt, "player_id"), stats, only_ext=(".py",))
    n_code = dict(stats)

    # 2. artifacts (later --art entries never overwrite earlier ones: reverse order + relink)
    art_found = []
    for art in reversed(arts):
        for sub in ART_SUBTREES:
            s = os.path.join(art, sub)
            if os.path.isdir(s):
                mirror_tree(s, os.path.join(root, sub), stats)
                art_found.append(s)
        wdir = os.path.join(art, ".worktrees")
        if os.path.isdir(wdir):
            for wt in sorted(os.listdir(wdir)):
                s = os.path.join(wdir, wt, ".cache_data")
                if os.path.isdir(s):
                    mirror_tree(s, os.path.join(root, ".worktrees", wt, ".cache_data"), stats)
                    art_found.append(s)

    # 3. optional local substitutes for still-missing files
    subs_p = os.path.join(root, "LOCAL_SUBSTITUTES.json")
    subs = {}
    for rel, loc in LOCAL_EQUIV.items():
        dst = os.path.join(root, rel)
        src = os.path.join(args.local_base, loc)
        if os.path.islink(dst) and os.readlink(dst) == os.path.realpath(src):
            subs[rel] = src  # still a substitute
            continue
        if os.path.lexists(dst):
            continue  # a real artifact (or chain-built file) is present
        if args.local_fill and os.path.exists(src):
            _link(os.path.realpath(src), dst, stats)
            subs[rel] = src
    if subs or os.path.exists(subs_p):
        with open(subs_p, "w") as f:
            json.dump(subs, f, indent=1, sort_keys=True)

    os.makedirs(os.path.join(root, ".bot", "artifacts"), exist_ok=True)
    os.makedirs(os.path.join(root, "work", ".cache"), exist_ok=True)
    print(f"[make_root] root={root}")
    print(f"[make_root] code={code}: {len(wts)} worktrees, links new/kept={n_code['new']}/{n_code['kept']}")
    print(f"[make_root] artifact subtrees mirrored: {len(art_found)}")
    for s in art_found:
        print(f"    {s}")
    print(f"[make_root] totals: {stats}")
    print(f"[make_root] local substitutes in place: {len(subs)}" + (f" (see {subs_p})" if subs else ""))


if __name__ == "__main__":
    main()
