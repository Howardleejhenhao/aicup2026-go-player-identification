#!/usr/bin/env python3
"""Resumable pure-HTTP pre-uploader for read-only Stage 1 shards onto g2a-l4-s2.

Uploads missing files from `$TEAM_CODE_ROOT/.cache_data/g2a_full/shards/`
(val_00..04, test_00..01, tr_s1_00..19 = 27 files, STRICTLY READ-ONLY) to `/tmp/g2a_s2/s1_shards/`
using pure HTTP `colab ls` + `colab upload` (zero Jupyter websocket contention).
Once all 27 files are present remotely, uploads `/tmp/g2a_s2/S1_SHARDS_READY.flag` so
`watch_and_train_s2.sh` can immediately chain into 845,946-game training upon shard 64 completion.
"""
import os
import re
import time
import tempfile
import argparse
import subprocess


EXPECTED = (
    [f"val_{i:02d}.npz" for i in range(5)]
    + [f"test_{i:02d}.npz" for i in range(2)]
    + [f"tr_s1_{i:02d}.npz" for i in range(20)]
)


def run_cmd(cmd, timeout=110):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return p.returncode, p.stdout


def list_remote_s1(colab_bin, session, remote_dir):
    rc, out = run_cmd([colab_bin, "ls", "-s", session, remote_dir], timeout=45)
    if rc != 0:
        raise RuntimeError(f"colab ls failed (rc={rc}): {out}")
    return set(re.findall(r"\b(?:val_\d{2}|test_\d{2}|tr_s1_\d{2})\.npz\b", out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="g2a-l4-s2")
    ap.add_argument("--colab_bin", default=os.environ.get("COLAB_BIN", "colab"))
    ap.add_argument("--local_s1_dir", default=os.path.join(os.environ.get("TEAM_CODE_ROOT", "."), ".cache_data/g2a_full/shards"))
    ap.add_argument("--remote_dir", default="/tmp/g2a_s2/s1_shards")
    ap.add_argument("--ready_flag", default="/tmp/g2a_s2/S1_SHARDS_READY.flag")
    ap.add_argument("--max_uploads", type=int, default=2)
    ap.add_argument("--time_budget", type=float, default=85.0)
    args = ap.parse_args()

    t_start = time.time()
    present = list_remote_s1(args.colab_bin, args.session, args.remote_dir)
    missing = [f for f in EXPECTED if f not in present]
    print(f"[S1-PREUPLOAD] remote present={len(present)}/{len(EXPECTED)}, missing={len(missing)}", flush=True)

    uploaded = 0
    for name in missing:
        if uploaded >= args.max_uploads or (time.time() - t_start) > args.time_budget:
            break
        src = os.path.join(args.local_s1_dir, name)
        assert os.path.exists(src), f"Missing local Stage 1 shard: {src}"
        t0 = time.time()
        try:
            rc, out = run_cmd(
                [args.colab_bin, "upload", "-s", args.session, src, f"{args.remote_dir}/{name}"],
                timeout=100,
            )
            if rc == 0:
                uploaded += 1
                present.add(name)
                print(f"  [OK] {name} uploaded ({os.path.getsize(src)/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
            else:
                print(f"  [WARN] {name} failed (rc={rc}): {out.strip()[-200:]}", flush=True)
                break
        except subprocess.TimeoutExpired:
            print(f"  [WARN] {name} timed out after 100s", flush=True)
            break

    present = list_remote_s1(args.colab_bin, args.session, args.remote_dir)
    remaining = [f for f in EXPECTED if f not in present]
    print(f"[S1-PREUPLOAD SUMMARY] present={len(present)}/{len(EXPECTED)} | newly_uploaded={uploaded} | remaining={len(remaining)}", flush=True)

    if len(remaining) == 0:
        with tempfile.NamedTemporaryFile("w", delete=False) as tf:
            tf.write(f"ALL_27_S1_SHARDS_VERIFIED {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
            tf_path = tf.name
        try:
            rc, out = run_cmd([args.colab_bin, "upload", "-s", args.session, tf_path, args.ready_flag], timeout=45)
            assert rc == 0, f"Failed to upload ready flag: {out}"
            print(f"[S1-PREUPLOAD] Uploaded {args.ready_flag} -> ALL 27 STAGE 1 SHARDS READY!", flush=True)
        finally:
            os.remove(tf_path)


if __name__ == "__main__":
    main()
