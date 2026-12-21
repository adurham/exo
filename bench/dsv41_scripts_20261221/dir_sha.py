#!/usr/bin/env python3
"""sha256 of every regular file under DIR (recursive), on several processes. Runs on a Mac Studio (CLT python 3.9: no new syntax).
Writes "<sha256> <size> <relpath>" lines to OUT (atomically, biggest files first) and prints a DONE line.
usage: dir_sha.py DIR OUT [workers]        run it under `nice -n 19` next to a live lane"""
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor


def digest(path):
    d = hashlib.sha256()
    buf = bytearray(16 << 20)
    mv = memoryview(buf)
    with open(path, "rb", buffering=0) as f:
        while True:
            n = f.readinto(buf)
            if not n:
                break
            d.update(mv[:n])
    return d.hexdigest()


def main():
    root, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    files = []
    for dp, _dn, fn in os.walk(root):
        for n in sorted(fn):
            p = os.path.join(dp, n)
            if os.path.isfile(p) and not os.path.islink(p):
                files.append((os.path.getsize(p), os.path.relpath(p, root), p))
    files.sort(reverse=True)
    t0 = time.time()
    total = sum(f[0] for f in files)
    with ProcessPoolExecutor(max_workers=workers) as ex, open(out + ".tmp", "w") as o:
        for (size, rel, _p), h in zip(files, ex.map(digest, [f[2] for f in files])):
            o.write("%s %d %s\n" % (h, size, rel))
            o.flush()
    os.replace(out + ".tmp", out)
    print("DONE %d files %.1f GB in %.0f s" % (len(files), total / 1e9, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
