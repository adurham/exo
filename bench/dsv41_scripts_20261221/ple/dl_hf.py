#!/usr/bin/env python3
"""Download one Hugging Face repo into a directory (resumable). Runs on a Studio with the lane's interpreter.

  dl_hf.py REPO DEST        e.g. dl_hf.py mlx-community/Qwen4-35B-A3B-oQ6e-mtp ~/llm/offload-view/dl/oQ6e

Refuses to start when the free disk would drop under 8 GiB after the repo's own file sizes; prints DONE <path> <seconds> at the end, FAILED <why> otherwise.
"""
import json
import os
import shutil
import sys
import time
import urllib.request

repo, dest = sys.argv[1], os.path.expanduser(sys.argv[2])
os.environ.pop("HF_HUB_OFFLINE", None)
with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=60) as r:
    info = json.load(r)
need = sum((s.get("size") or 0) for s in info["siblings"])
os.makedirs(dest, exist_ok=True)
have = sum(os.path.getsize(os.path.join(dp, f)) for dp, _d, fs in os.walk(dest) for f in fs)
free = shutil.disk_usage(dest).free
print(f"{repo}: {need / 2**30:.1f} GiB wanted, {have / 2**30:.1f} GiB already here, {free / 2**30:.1f} GiB free", flush=True)
if free + have - need < 8 * 2**30:
    print("FAILED not enough disk (keeping 8 GiB spare)", flush=True)
    sys.exit(3)
from huggingface_hub import snapshot_download

t0 = time.time()
path = snapshot_download(repo_id=repo, local_dir=dest, max_workers=int(os.environ.get("DL_WORKERS", "8")))
print(f"DONE {path} {time.time() - t0:.0f}s", flush=True)
