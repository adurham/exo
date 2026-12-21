#!/usr/bin/env python3
"""verify_archive_fast: sha256 of every file of ONE archived directory against Hugging Face's LFS hashes, plus a completeness check against the
Studio's own file list. Same checks and output lines as verify_archive.py, but built for the vault's spinning USB disk:
  * ONE sequential reader using O_DIRECT 4 MiB blocks (about 2x the throughput of buffered reads on this disk: 89 vs 38 MB/s measured),
  * the read and the hashing overlap (reader thread + hasher, 4 rotating buffers),
  * --prior LOG: files with an "OK" line in an earlier log of the slower verifier count as verified (same sha256-vs-HF check), so a restart
    loses only the file that was in flight.
usage: verify_archive_fast.py ROOT DIRNAME [--prior LOG ...] [--only a,b] [--bs-mib 4]     exit 1 on any FAIL / missing file
"""
import argparse
import hashlib
import json
import mmap
import os
import queue
import sys
import threading
import time
import urllib.request

PAIRS = {
    "dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw": "dealignai/DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw",
    "deepseek-ai--DeepSeek-V4.1-Flash-engram": "deepseek-ai/DeepSeek-V4.1-Flash",
}


def hash_direct(path, bs, nbuf=4):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        size = os.fstat(fd).st_size
        bufs = [mmap.mmap(-1, bs) for _ in range(nbuf)]          # page-aligned, as O_DIRECT needs
        free, full, err = queue.Queue(), queue.Queue(), []
        for i in range(nbuf):
            free.put(i)

        def reader():
            off = 0
            try:
                while off < size:
                    i = free.get()
                    n = os.preadv(fd, [bufs[i]], off)
                    if n <= 0:
                        break
                    full.put((i, n))
                    off += n
            except Exception as e:  # noqa: BLE001
                err.append(e)
            full.put(None)

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        h, got = hashlib.sha256(), 0
        while True:
            item = full.get()
            if item is None:
                break
            i, n = item
            h.update(memoryview(bufs[i])[:n])
            got += n
            free.put(i)
        t.join()
        if err:
            raise err[0]
        if got != size:
            raise IOError("short read: %d of %d bytes" % (got, size))
        return h.hexdigest(), size
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("dirname")
    ap.add_argument("--prior", action="append", default=[])
    ap.add_argument("--only", default="")
    ap.add_argument("--bs-mib", type=int, default=4)
    a = ap.parse_args()
    d, repo = a.dirname, PAIRS[a.dirname]
    meta = json.load(urllib.request.urlopen("https://huggingface.co/api/models/%s?blobs=true" % repo, timeout=60))
    want = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") for s in meta["siblings"]}
    base = os.path.join(a.root, d)
    prior_ok = set()
    for p in a.prior:
        for line in open(p):
            f = line.split()
            # Only a line that records a sha256 comparison counts: "<n> GB at <n> MB/s" (hashed in that run) or "(sha256 verified by the earlier run)".
            # The completeness lines ("present, size equals the Studio copy") also start with "OK <dir> <name>" and must NOT count: they did once
            # (2026-12-16) and a final pass rubber-stamped six repaired shards it never read.
            if len(f) >= 3 and f[0] == "OK" and f[1] == d and want.get(f[2]) and ("GB at" in line or "sha256 verified" in line):
                prior_ok.add(f[2])
    names = sorted(n for n in os.listdir(base) if want.get(n) and os.path.isfile(os.path.join(base, n)))
    if a.only:
        names = [n for n in names if n in set(a.only.split(","))]
    checked = bad = 0
    t_all, gb = time.time(), 0.0
    for n in names:
        checked += 1
        if n in prior_ok:
            print("OK  ", d, n, "(sha256 verified by the earlier run)", flush=True)
            continue
        t0 = time.time()
        got, size = hash_direct(os.path.join(base, n), a.bs_mib << 20)
        ok = got == want[n]
        bad += not ok
        gb += size / 1e9
        print("OK  " if ok else "FAIL", d, n, "%.1f GB at %.0f MB/s" % (size / 1e9, size / (time.time() - t0) / 1e6), flush=True)
    mf = os.path.join(a.root, "manifest.%s.txt" % d)
    if os.path.exists(mf) and not a.only:
        for line in open(mf):
            size, name = line.rstrip("\n").split(" ", 1)
            p = os.path.join(base, name)
            ok = os.path.isfile(p) and os.path.getsize(p) == int(size)
            checked += 1
            bad += not ok
            print("OK  " if ok else "FAIL", d, name, "present, size equals the Studio copy" if ok else "MISSING or wrong size versus the Studio copy", flush=True)
    elif not a.only:
        print("WARN no manifest for", d, "- completeness not checked", flush=True)
    print("verified %d files (%d by the earlier run), %d mismatches; read %.1f GB in %.0f s" % (checked, len(prior_ok & set(names)), bad, gb, time.time() - t_all), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
