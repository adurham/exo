#!/usr/bin/env python3
"""alloc_bench.py -- what does a FRESH Metal buffer cost compared with a recycled one? (run ON a Studio with the DeepSeek lane DOWN)

  ~/repos/exo/.venv/bin/python alloc_bench.py [--mb 32,112,224,449] [--reps 6]

For each size: allocate + fill (mx.ones, one GPU write of every page) + synchronize, then free, repeated:
  recycled   cache enabled: rep 1 is a fresh buffer, reps 2.. come back from MLX's buffer cache (same size)
  fresh      mx.set_cache_limit(0): every rep allocates a new Metal buffer (the cache is emptied on free)
The difference per MB is the allocation + first-touch (page zero-fill / GPU fault) cost that a delta prefill pays for every cache miss (11-15 GB of fresh buffers per prefill at 491K).
Also prints the fill alone (second touch of a live buffer) so the bandwidth-bound part can be subtracted.
"""
import argparse
import statistics as st
import sys
import time

import mlx.core as mx


def once(n, dtype):
    t = time.perf_counter()
    a = mx.ones((n,), dtype=dtype)
    mx.eval(a)
    mx.synchronize()
    return (time.perf_counter() - t) * 1e3, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", default="32,112,224,449")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--ballast-gb", type=float, default=0.0, help="hold this much live GPU memory first (the lane runs with ~105 GiB active and 0.6-6 GB free): fresh allocations then compete for memory like they do in the lane")
    a = ap.parse_args()
    ballast = []
    if a.ballast_gb > 0:
        step = 2 << 30
        for _ in range(int(a.ballast_gb * (1 << 30) // step)):
            x = mx.ones((step // 2,), dtype=mx.bfloat16)
            mx.eval(x)
            ballast.append(x)
        mx.synchronize()
        print("ballast %.1f GB held; active %.2f GB" % (a.ballast_gb, mx.get_active_memory() / 1e9), flush=True)
    print("mlx %s %s  active %.2f GB" % (mx.__version__, mx.device_info().get("device_name"), mx.get_active_memory() / 1e9), flush=True)
    print("%6s | %-34s | %-34s | %s" % ("MB", "recycled (cache on): rep1 / median rest", "fresh (cache limit 0): median", "fresh - recycled per MB"))
    for mb in [int(x) for x in a.mb.split(",")]:
        n = mb * (1 << 20) // 2
        mx.set_cache_limit(1 << 33)
        mx.clear_cache()
        rec = []
        for _ in range(a.reps):
            ms, buf = once(n, mx.bfloat16)
            rec.append(ms)
            del buf
        mx.clear_cache()
        mx.set_cache_limit(0)
        fr = []
        for _ in range(a.reps):
            ms, buf = once(n, mx.bfloat16)
            fr.append(ms)
            del buf
        mx.set_cache_limit(1 << 33)
        mx.clear_cache()
        # fill alone: a live buffer written a second time
        buf = mx.ones((n,), dtype=mx.bfloat16)
        mx.eval(buf)
        t = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            b2 = buf + 1
            mx.eval(b2)
            mx.synchronize()
            t.append((time.perf_counter() - t0) * 1e3)
            del b2
        del buf
        print("%6d | rep1 %7.2f ms / rest %7.2f ms         | %7.2f ms                          | %.3f ms/MB  (touch of a recycled buffer %.2f ms)" % (
            mb, rec[0], st.median(rec[1:]), st.median(fr), (st.median(fr) - st.median(rec[1:])) / mb, st.median(t)), flush=True)


if __name__ == "__main__":
    sys.exit(main())
