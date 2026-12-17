"""SSD read sweep over the real DSv4.1 EXL3 shards: what request size / thread count / F_NOCACHE setting reads fastest on this Studio?

Random 16 KiB-aligned reads of SIZE bytes from the checkpoint's shards (one fd per thread, buffers reused, ctypes pread so the GIL is released), for each
(size, threads, nocache) cell: aggregate GB/s and the median latency of one read. Reads only; run it with the Qwen4 lane idle or accept its noise.

    python bench/dsv41_ssd_read_sweep.py --model-dir ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw [--seconds 2.0]
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import fcntl
import glob
import os
import random
import resource
import statistics
import threading
import time

import numpy as np

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.pread.argtypes = [
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_longlong,
]
_libc.pread.restype = ctypes.c_ssize_t
ALIGN = 16384
F_NOCACHE = 48


def worker(paths, sizes, size, nocache, stop, out, seed):
    rng = random.Random(seed)
    fds = []
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        if nocache:
            fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", F_NOCACHE), 1)
        fds.append(fd)
    buf = np.empty(size, np.uint8)
    lat = []
    nbytes = 0
    while not stop.is_set():
        i = rng.randrange(len(paths))
        off = rng.randrange(0, max(1, (sizes[i] - size) // ALIGN)) * ALIGN
        t0 = time.perf_counter()
        got = _libc.pread(fds[i], buf.ctypes.data, size, off)
        lat.append(time.perf_counter() - t0)
        if got != size:
            raise OSError(f"short read {got} != {size}")
        nbytes += got
    for fd in fds:
        os.close(fd)
    out.append((nbytes, lat))


def cell(paths, sizes, size, threads, nocache, seconds):
    stop = threading.Event()
    out: list = []
    ts = [
        threading.Thread(
            target=worker, args=(paths, sizes, size, nocache, stop, out, 1000 + k)
        )
        for k in range(threads)
    ]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    time.sleep(seconds)
    stop.set()
    for t in ts:
        t.join()
    wall = time.perf_counter() - t0
    nbytes = sum(o[0] for o in out)
    lat = [x for o in out for x in o[1]]
    return nbytes / wall / 1e9, statistics.median(lat) * 1e3, len(lat)


def main() -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(
        resource.RLIMIT_NOFILE, (min(8192, hard) if hard > 0 else 8192, hard)
    )  # one fd per thread per shard
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--seconds", type=float, default=2.0)
    a = ap.parse_args()
    paths = sorted(
        glob.glob(os.path.join(os.path.expanduser(a.model_dir), "*.safetensors"))
    )
    sizes = [os.path.getsize(p) for p in paths]
    print(f"{len(paths)} shards, {sum(sizes) / 2**30:.0f} GiB; {a.seconds}s per cell")
    print(
        f"{'size':>8} {'thr':>4} {'nocache':>8} {'GB/s':>7} {'med ms':>8} {'reads':>7}"
    )
    for nocache in (1, 0):
        for size in (12 << 20, 6 << 20, 3 << 20, 1 << 20, 256 << 10):
            for threads in (1, 2, 4, 8, 16):
                gbps, med, n = cell(paths, sizes, size, threads, nocache, a.seconds)
                print(
                    f"{size / 2**20:7.2f}M {threads:4d} {nocache:8d} {gbps:7.2f} {med:8.2f} {n:7d}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
