#!/usr/bin/env python3
"""jaccl_bench.py -- standalone 2-rank JACCL all_sum microbench over the Thunderbolt RDMA link (lane STOPPED on both Studios).

Each rank runs this script with the env the exo runner would give it:
  MLX_RANK=<0|1>  MLX_IBV_DEVICES=<json file: [[null, "rdma_en4"], ["rdma_en3", null]]>  MLX_JACCL_COORDINATOR=<rank-0 ip:port>  (+ the MLX_JACCL_* knobs and JACCL_TRACE_CALLS/JACCL_TRACE_TIMING)
Prints (rank 0) per payload: wall ms per call (median / mean / min), the effective GB/s per direction, and a correctness check of the sum. The per-phase breakdown inside jaccl (pre / loop / reduce)
is in the JACCL_TRACE_TIMING trace file of the rank (/tmp/jaccl_trace_rank_<r>_color0_pid<pid>.log) -- the launcher copies it back.
"""
import os
import statistics as st
import sys
import time

import mlx.core as mx


def verify():
    """BENCH_VERIFY=1: every call gets DISTINCT random data (a pool of VERIFY_POOL tensors per rank and size, cycled) and every result is compared BITWISE with the sum both ranks can compute locally, so a stale byte
    from an earlier call (a persistent-buffer / re-armed-frame bug, a racy reduce) cannot hide behind identical data. Runs each size twice: a plain input and a donated one (x * 1: MLX hands the temporary to the
    collective, in == out inside JACCL, as the model's collectives do). Prints one sha256 over all results per (size, donate): it must be identical across MLX_JACCL_V2_OPT arms.
    Env: VERIFY_ELEMS (default 5120,20480,102400,1048576,9098240), VERIFY_REPS (0 = by size), VERIFY_POOL (6)."""
    import hashlib

    import numpy as np

    g = mx.distributed.init(backend="jaccl", strict=True)
    rank = g.rank()
    sizes = [int(x) for x in os.environ.get("VERIFY_ELEMS", "5120,20480,102400,1048576,9098240").split(",")]
    pool = int(os.environ.get("VERIFY_POOL", "6"))
    dt = mx.bfloat16
    total_bad = 0
    for si, n in enumerate(sizes):
        reps = int(os.environ.get("VERIFY_REPS", "0")) or max(60, min(3000, int(3e7 / n)))
        xs = [[None] * pool for _ in range(2)]
        for r in range(2):
            for p in range(pool):
                rng = np.random.default_rng(1000003 * (si + 1) + 7919 * p + r)
                a = rng.standard_normal(n, dtype=np.float32) * np.float32(3.0)
                a[::97] = 0.0
                xs[r][p] = mx.array(a).astype(dt)
        expect = [(xs[0][p].astype(mx.float32) + xs[1][p].astype(mx.float32)).astype(dt) for p in range(pool)]
        mx.eval(expect, xs[0], xs[1])
        for donate in (0, 1):
            h = hashlib.sha256()
            bad, first = 0, -1
            for it in range(reps):
                p = it % pool
                mine = xs[rank][p]
                y = mx.distributed.all_sum(mine * 1 if donate else mine, group=g)
                same = mx.array_equal(y, expect[p])
                mx.eval(y, same)
                if not same.item():
                    bad += 1
                    first = it if first < 0 else first
                h.update(np.array(y.view(mx.uint16)).tobytes())
            total_bad += bad
            print("VERIFY rank=%d n=%d donate=%d reps=%d bad=%d first_bad=%d sha=%s" % (rank, n, donate, reps, bad, first, h.hexdigest()[:16]), flush=True)
    mx.eval(mx.distributed.all_sum(mx.zeros(1), group=g))
    print("VERIFY_DONE rank=%d total_bad=%d" % (rank, total_bad), flush=True)
    return 0 if total_bad == 0 else 3


def main():
    if os.environ.get("BENCH_VERIFY", "0") == "1":
        return verify()
    g = mx.distributed.init(backend="jaccl", strict=True)
    rank, size = g.rank(), g.size()
    sizes_mb = [float(x) for x in os.environ.get("BENCH_MB", "1,4,9.1,18.2,18.2").split(",")]
    reps = int(os.environ.get("BENCH_REPS", "60"))
    donate = os.environ.get("BENCH_DONATE", "0") == "1"      # 1: feed all_sum a fresh temporary (x * 1) so MLX can DONATE it (in == out inside JACCL), as the model's collectives do
    dt = mx.bfloat16
    out = []
    for mb in sizes_mb:
        n = int(mb * 1e6 / 2)
        n -= n % 5120
        base = (mx.arange(n) % 61).astype(mx.float32)
        x = (base * float(rank + 1)).astype(dt)          # rank r contributes (r+1) * pattern: the sum is 3 * pattern <= 180, exact in bf16
        mx.eval(x)
        # warm
        for _ in range(5):
            mx.eval(mx.distributed.all_sum(x * 1 if donate else x, group=g))
        ts = []
        for _ in range(reps):
            mx.synchronize()
            t = time.perf_counter()
            y = mx.distributed.all_sum(x * 1 if donate else x, group=g)
            mx.eval(y)
            ts.append((time.perf_counter() - t) * 1e3)
        ok = bool(mx.all(y.astype(mx.float32) == base * 3.0).item())
        ts.sort()
        med = st.median(ts)
        out.append((mb, n * 2 / 1e6, med, st.mean(ts), ts[0], ok))
        if rank == 0:
            print("%6.1f MB (%d elems): median %7.3f ms  mean %7.3f  min %7.3f  p90 %7.3f | %.2f GB/s per direction | sum ok=%s" % (
                n * 2 / 1e6, n, med, st.mean(ts), ts[0], ts[int(0.9 * len(ts))], (n * 2 / 1e9) / (med / 1e3), ok), flush=True)
    # barrier-skew check: rank 1 sleeps 3 ms before the call; rank 0's call time must grow by ~3 ms (the wait is attributed to the early rank)
    if os.environ.get("BENCH_SKEW", "0") == "1":
        x = mx.ones((5120 * 1826,), dtype=dt)
        mx.eval(x)
        ts = []
        for _ in range(30):
            mx.synchronize()
            if rank == 1:
                time.sleep(0.003)
            t = time.perf_counter()
            mx.eval(mx.distributed.all_sum(x, group=g))
            ts.append((time.perf_counter() - t) * 1e3)
        if rank == 0:
            print("skew 3 ms (rank 1 late): rank0 median %.3f ms" % st.median(ts), flush=True)
    mx.eval(mx.distributed.all_sum(mx.zeros(1), group=g))
    return 0 if all(o[-1] for o in out) else 3


if __name__ == "__main__":
    sys.exit(main())
