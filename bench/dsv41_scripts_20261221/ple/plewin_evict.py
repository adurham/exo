#!/usr/bin/env python3
"""Evict the OS page cache without root (macOS has `purge`, which needs root): fill anonymous memory with incompressible bytes until the file-backed pages
are nearly gone, verify, release. Run ONLY with no lane resident (it deliberately creates memory pressure).

  plewin_evict.py PROBE_FILE [MAX_GIB=100]

PROBE_FILE: a large file whose cache state is checked before and after with 1500 random 16 KiB buffered preads (warm ~ a few us each, cold ~ 80+ us).
Safety: stops allocating when swap used grows by more than 1 GiB or when the file-backed page count is under 1.5 GiB; always frees at exit.
"""
import os
import re
import subprocess
import sys
import time

import numpy as np

PAGE = 16384


def vm():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    d = {}
    for line in out.splitlines():
        m = re.match(r"(.+?):\s+(\d+)\.", line)
        if m:
            d[m.group(1).strip()] = int(m.group(2))
    return d


def swap_used_mib():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) if m else 0.0


def probe(path, n=1500, seed=5):
    fd = os.open(path, os.O_RDONLY)
    size = os.fstat(fd).st_size
    rng = np.random.default_rng(seed)
    offs = (rng.integers(0, size // PAGE - 1, n) * PAGE).tolist()
    t = time.perf_counter()
    for o in offs:
        os.pread(fd, PAGE, o)
    us = (time.perf_counter() - t) / n * 1e6
    os.close(fd)
    return us


path = sys.argv[1]
max_gib = int(float(sys.argv[2])) if len(sys.argv) > 2 else 100
v = vm()
s0 = swap_used_mib()
fb = lambda: vm().get("File-backed pages", 0) * PAGE / 2**30  # noqa: E731
print(f"start: file-backed {fb():.1f} GiB, free {v.get('Pages free', 0) * PAGE / 2**30:.1f} GiB, swap used {s0:.0f} MiB", flush=True)
warm_us = probe(path, seed=5)
print(f"probe BEFORE (same 1500 offsets, buffered): {warm_us:.1f} us per 16 KiB read", flush=True)
pattern = np.frombuffer(os.urandom(1 << 20), dtype=np.uint8)
chunks = []
t0 = time.time()
why = "reached the cap"
while len(chunks) < max_gib:
    a = np.empty(1 << 30, dtype=np.uint8)
    a.reshape(-1, 1 << 20)[:] = pattern  # incompressible: the compressor cannot hide it
    chunks.append(a)
    if swap_used_mib() - s0 > 1024:
        why = "swap grew by more than 1 GiB"
        break
    if len(chunks) % 8 == 0 and fb() < 1.5:
        why = "file-backed pages are gone"
        break
print(f"held {len(chunks)} GiB for {time.time() - t0:.0f} s ({why}); file-backed now {fb():.1f} GiB, swap used {swap_used_mib():.0f} MiB", flush=True)
del chunks
time.sleep(2)
cold_us = probe(path, seed=6)  # different offsets: pages the first probe pulled into the cache do not count
print(f"probe AFTER (1500 fresh offsets, buffered): {cold_us:.1f} us per 16 KiB read; file-backed {fb():.1f} GiB, free {vm().get('Pages free', 0) * PAGE / 2**30:.1f} GiB", flush=True)
print("EVICTED" if cold_us > 8 * warm_us or cold_us > 60 else "NOT EVICTED (still warm)")
