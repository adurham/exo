#!/usr/bin/env python3
"""Per-block sha256 of one file, to locate WHERE two copies of a big file differ.
usage: blockhash.py FILE BLOCK_MIB [direct]        prints "<index> <first 16 hex of sha256> <zero|data>" per block
'direct' = O_DIRECT reads with page-aligned buffers (Linux, for the spinning vault disk); without it plain buffered reads (macOS Studios)."""
import hashlib
import mmap
import os
import sys

path, bs_mib = sys.argv[1], int(sys.argv[2])
direct = len(sys.argv) > 3 and sys.argv[3] == "direct"
bs = bs_mib << 20
step = 4 << 20 if direct else bs          # one direct read of 4 MiB at a time, block hashes cover bs_mib
flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
fd = os.open(path, flags)
size = os.fstat(fd).st_size
buf = mmap.mmap(-1, step)
off, idx = 0, 0
while off < size:
    h = hashlib.sha256()
    zero = True
    got = 0
    while got < bs and off + got < size:
        if direct:
            n = os.preadv(fd, [buf], off + got)
            if n <= 0:
                break
            chunk = memoryview(buf)[:min(n, bs - got)]
        else:
            chunk = os.pread(fd, min(step, bs - got), off + got)
            n = len(chunk)
            if not n:
                break
        if zero and any(chunk[i:i + 4096].count(0) != len(chunk[i:i + 4096]) for i in range(0, len(chunk), 4096)):
            zero = False
        h.update(chunk)
        got += len(chunk)
    print(idx, h.hexdigest()[:16], "zero" if zero else "data", flush=True)
    off += got
    idx += 1
