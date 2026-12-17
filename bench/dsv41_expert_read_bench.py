"""How fast can ONE routed expert of the DSv4.1 EXL3 checkpoint be read from NVMe? (stream engine, decode-miss path)

The decode path reads each missing expert with one ``os.pread`` of its whole 12.7 MiB range (3-bit layers) on the calling thread, one expert after the other (a pool
miss list has fewer than 12 entries almost always, and the thread pool only starts at 12). R2 measured the SSD at 5.2-5.7 GB/s for ONE stream but 11.3 GB/s with 4-12
threads, so this compares, on real expert ranges of the real checkpoint (F_NOCACHE, random layer and expert, spread over every shard):

  base      ExpertSource._pread as it is: one os.pread, a fresh bytes object per read
  ctypes    one pread into a reused buffer (no allocation, no page faults on a fresh buffer)
  stripes   the same range cut in S aligned pieces read by S threads at once into the reused buffer (S = 2, 4, 8)
  multi     M experts at once, each cut in S pieces (what a layer with several misses would issue)

    python bench/dsv41_expert_read_bench.py --model-dir ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw [--n 150]
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from exo.worker.engines.mlx.dsv41.expert_source import (  # noqa: E402
    _ALIGN,
    _NEEDED,
    ExpertSource,
)

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.pread.argtypes = [
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_longlong,
]
_libc.pread.restype = ctypes.c_ssize_t


def span(src: ExpertSource, layer: int, expert: int):
    pre = f"layers.{layer}.ffn.experts.{expert}."
    sh = src._shard(pre + "w1.trellis")
    spans = [sh.header[pre + t]["data_offsets"] for t in _NEEDED]
    lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)
    a0, a1 = sh.base + lo, sh.base + hi
    a0 -= a0 % _ALIGN
    a1 += -a1 % _ALIGN
    return sh.fd, a0, a1


def pread_into(fd: int, buf: np.ndarray, off: int, n: int, file_off: int) -> None:
    got = 0
    while got < n:
        r = _libc.pread(fd, buf.ctypes.data + off + got, n - got, file_off + got)
        if r <= 0:
            raise OSError(ctypes.get_errno(), "pread failed or short")
        got += r


def stripe_bounds(n: int, stripes: int) -> list[tuple[int, int]]:
    per = -(-n // stripes)
    per += -per % _ALIGN
    return [(s, min(n, s + per)) for s in range(0, n, per)]


def bench(name: str, picks, fn, reps: int) -> dict:
    lat = []
    nbytes = 0
    t_all = time.perf_counter()
    for group in picks[:reps]:
        t0 = time.perf_counter()
        nbytes += fn(group)
        lat.append(time.perf_counter() - t0)
    wall = time.perf_counter() - t_all
    out = dict(
        name=name,
        calls=len(lat),
        ms_median=statistics.median(lat) * 1e3,
        ms_p90=sorted(lat)[int(len(lat) * 0.9)] * 1e3,
        gbps=nbytes / wall / 1e9,
        mib_per_call=nbytes / len(lat) / 2**20,
    )
    print(
        f"{name:34s} {out['calls']:4d} calls  median {out['ms_median']:6.2f} ms  p90 {out['ms_p90']:6.2f} ms  {out['gbps']:5.2f} GB/s  ({out['mib_per_call']:.1f} MiB/call)",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--n", type=int, default=150, help="calls per variant")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    src = ExpertSource(a.model_dir, rank=0, world=2)
    rng = random.Random(a.seed)
    layers = src.layers

    def draw(per_call: int, n: int):
        out = []
        for _ in range(n):
            grp = []
            for _ in range(per_call):
                layer = rng.choice(layers)
                grp.append((layer, rng.randrange(src.n_experts(layer))))
            out.append(grp)
        return out

    maxbuf = 16 * 2**20
    bufs = [np.empty(maxbuf, np.uint8) for _ in range(4)]
    pool = ThreadPoolExecutor(16)

    def f_base(grp):
        tot = 0
        for layer, e in grp:
            fd, a0, a1 = span(src, layer, e)
            tot += len(os.pread(fd, a1 - a0, a0))
        return tot

    def f_ctypes(grp):
        tot = 0
        for layer, e in grp:
            fd, a0, a1 = span(src, layer, e)
            pread_into(fd, bufs[0], 0, a1 - a0, a0)
            tot += a1 - a0
        return tot

    def f_stripes(stripes: int):
        def run(grp):
            jobs = []
            tot = 0
            for i, (layer, e) in enumerate(grp):
                fd, a0, a1 = span(src, layer, e)
                for s0, s1 in stripe_bounds(a1 - a0, stripes):
                    jobs.append(
                        pool.submit(
                            pread_into, fd, bufs[i % len(bufs)], s0, s1 - s0, a0 + s0
                        )
                    )
                tot += a1 - a0
            for j in jobs:
                j.result()
            return tot

        return run

    print(
        f"checkpoint {a.model_dir}; {len(layers)} layers; F_NOCACHE reads; {a.n} random calls per variant"
    )
    # warm the python side (shard headers, fds) so the first variant is not charged for opening 45 shards
    for layer in layers[:3]:
        span(src, layer, 0)
    res = []
    res.append(bench("base: os.pread, 1 expert", draw(1, a.n), f_base, a.n))
    res.append(bench("ctypes into reused buf, 1 expert", draw(1, a.n), f_ctypes, a.n))
    for s in (2, 4, 8):
        res.append(bench(f"stripes x{s}, 1 expert", draw(1, a.n), f_stripes(s), a.n))
    for m, s in ((2, 4), (3, 4), (4, 2)):
        res.append(
            bench(f"multi: {m} experts x stripes {s}", draw(m, a.n), f_stripes(s), a.n)
        )
    pool.shutdown()
    src.close()


if __name__ == "__main__":
    main()
