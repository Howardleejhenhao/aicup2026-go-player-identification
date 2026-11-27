#!/usr/bin/env python3
"""Download the team's KataGo HumanSL shards (private team Hugging Face dataset; read access needed) - Task 1 step S3 input.

Many small LFS files: one listing call, CDN URLs through the Git-LFS batch API, threaded GETs.  The token is read from the standard
Hugging Face token file (huggingface-cli login); it is never stored in this repository.
usage: python -m external.humansl.download_team_shards PREFIX [PREFIX ...]   (dataset paths, e.g. humansl10_target/shard3/)
       -> $AICUP_GO_ROOT/ext/strength_predict-artifacts/<path>"""
import os, sys, json, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from aicup_go.paths import load_config, path
REPO = load_config("weights_source.json")["team_dataset"]; DEST = path("team_hf_dir")
tok = Path(os.environ.get("HF_TOKEN_PATH", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token")).read_text().strip(); H = {"Authorization": f"Bearer {tok}"}
data = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/datasets/{REPO}?blobs=true", headers=H), timeout=120).read())
todo = []
for s in data["siblings"]:
    fn = s["rfilename"]
    if any(fn.startswith(p) for p in sys.argv[1:]):
        size = (s.get("lfs") or {}).get("size", s.get("size")); d = os.path.join(DEST, fn)
        if not (os.path.exists(d) and os.path.getsize(d) == size): todo.append((fn, (s.get("lfs") or {}).get("sha256"), size))
print("to download", len(todo), "files", round(sum(t[2] for t in todo) / 2**30, 2), "GiB", flush=True)
small = [t for t in todo if t[1] is None]; lfs = [t for t in todo if t[1] is not None]; t0 = time.time(); done = [0]; fail = []


def get(url, dest, size, headers):
    for attempt in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60).read()
            if size is None or len(b) == size:
                os.makedirs(os.path.dirname(dest), exist_ok=True); open(dest + ".tmp", "wb").write(b); os.replace(dest + ".tmp", dest); done[0] += 1
                if done[0] % 500 == 0: print(done[0], "files", round(done[0] / (time.time() - t0), 1), "files/s", flush=True)
                return
        except Exception:
            time.sleep(1 + attempt)
    fail.append(dest)


for fn, _, size in small: get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{fn}", os.path.join(DEST, fn), size, H)
LH = dict(H, **{"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"})
for a in range(0, len(lfs), 2000):                      # resolve and fetch in chunks so that the signed URLs do not expire
    chunk = lfs[a:a + 2000]; urls = {}
    for b in range(0, len(chunk), 200):
        sub = chunk[b:b + 200]; payload = json.dumps({"operation": "download", "transfers": ["basic"], "objects": [{"oid": o, "size": s} for _, o, s in sub]}).encode()
        for attempt in range(5):
            try:
                res = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/datasets/{REPO}.git/info/lfs/objects/batch", data=payload, headers=LH), timeout=60).read())
                for o in res.get("objects", []):
                    href = o.get("actions", {}).get("download", {}).get("href")
                    if href: urls[o["oid"]] = href
                break
            except Exception as e:
                print("batch retry", type(e).__name__, flush=True); time.sleep(2 + 2 * attempt)
    with ThreadPoolExecutor(32) as ex:
        for fn, oid, size in chunk:
            if oid in urls: ex.submit(get, urls[oid], os.path.join(DEST, fn), size, {})
            else: fail.append(fn)
print("done", done[0], "failed", len(fail), round(time.time() - t0), "s", flush=True)
