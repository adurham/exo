#!/usr/bin/env python3
"""Sequential read speed of one file with O_DIRECT and N-MiB blocks, no hashing: does the vault disk do better with big requests?
usage: direct_read_test.py FILE BLOCK_MIB SECONDS [SKIP_MIB]"""
import mmap
import os
import sys
import time

path, bs_mib, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
skip = int(sys.argv[4]) if len(sys.argv) > 4 else 0
bs = bs_mib << 20
fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
buf = mmap.mmap(-1, bs)            # page-aligned, as O_DIRECT needs
off = skip << 20
t0 = last = time.time()
tot = lastb = 0
while time.time() - t0 < secs:
    n = os.preadv(fd, [buf], off)
    if n <= 0:
        break
    off += n
    tot += n
    now = time.time()
    if now - last >= 5:
        print("   %4.0f MB/s" % ((tot - lastb) / (now - last) / 1e6), flush=True)
        last, lastb = now, tot
dt = time.time() - t0
print("%2d MiB blocks: %4.0f MB/s over %.0f s (%.1f GB)" % (bs_mib, tot / dt / 1e6, dt, tot / 1e9), flush=True)
