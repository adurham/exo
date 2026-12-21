#!/usr/bin/env python3
"""Verify the vault archive of the old DSv4.1 lane against the live HF LFS sha256 values AND against the Studio's own file list.
usage: verify_archive.py /mnt/vault/dsv41-old-lane [dirname ...]   (exit 1 on any mismatch; no dirname = both)
Checks per directory: (1) every file that HF lists with an LFS sha256 and that exists here hashes to it; (2) every file in manifest.<dir>.txt
(written by archive_old_lane_chunk.sh from the Studio: "<size> <name>" per line) exists here with the same size. Hashing runs on 4 processes."""
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import urllib.request

PAIRS = {
    "dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw": "dealignai/DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw",
    "deepseek-ai--DeepSeek-V4.1-Flash-engram": "deepseek-ai/DeepSeek-V4.1-Flash",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(16 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    root = sys.argv[1]
    only = set(sys.argv[2:])
    checked = bad = 0
    for d, repo in PAIRS.items():
        if only and d not in only:
            continue
        meta = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=60))
        want = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") for s in meta["siblings"]}
        base = os.path.join(root, d)
        todo = []
        for dirpath, _, names in os.walk(base):
            for n in sorted(names):
                p = os.path.join(dirpath, n)
                rel = os.path.relpath(p, base)
                if want.get(rel):
                    todo.append((rel, p, want[rel]))
        # ONE reader by default: the vault is a single spinning disk, and several readers on different files turn sequential reads into seeks.
        # One core hashes at >1 GB/s, far above the disk, so nothing is lost. VERIFY_WORKERS=N overrides (SSD sources).
        with cf.ProcessPoolExecutor(max_workers=int(os.environ.get("VERIFY_WORKERS", "1"))) as ex:
            for (rel, _p, w), got in zip(todo, ex.map(sha, [t[1] for t in todo])):
                ok = got == w
                checked += 1
                bad += not ok
                print("OK  " if ok else "FAIL", d, rel, flush=True)
        mf = os.path.join(root, f"manifest.{d}.txt")
        if os.path.exists(mf):
            for line in open(mf):
                size, name = line.rstrip("\n").split(" ", 1)
                p = os.path.join(base, name)
                ok = os.path.isfile(p) and os.path.getsize(p) == int(size)
                checked += 1
                bad += not ok
                print("OK  " if ok else "FAIL", d, name, "present, size equals the Studio copy" if ok else "MISSING or wrong size versus the Studio copy", flush=True)
        else:
            print("WARN no manifest for", d, "- completeness not checked", flush=True)
    print(f"verified {checked} files, {bad} mismatches", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
