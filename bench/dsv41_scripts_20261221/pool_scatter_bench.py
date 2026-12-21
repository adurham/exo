#!/usr/bin/env python3
"""Does writing experts into a stacked EXL3 pool update it in place, and what does it cost? Runs on a Studio with the exo venv (a pool of ~1 GiB, GPU, seconds).
  pool_scatter_bench.py [slots=226]
Layout under test (one layer, one TP rank): gate/up trellis (in_tiles=320, 2*S*hpt, packed=48) uint16, the gate columns of slot s at [s*hpt:(s+1)*hpt] and the up
columns at [(S+s)*hpt:...]. Three ways to write M experts: (a) one array-indexed scatter for all M, (b) M contiguous slice updates, (c) one slice update per expert but
evaluated once. Reports ms and the PEAK memory above the pool (a full copy of the pool shows up as ~1x pool)."""
import sys
import time

import mlx.core as mx
import numpy as np

S = int(sys.argv[1]) if len(sys.argv) > 1 else 226
IN_TILES, HPT, PACKED = 320, 72, 48
rng = np.random.default_rng(0)


def fresh():
    p = mx.zeros((IN_TILES, 2 * S * HPT, PACKED), dtype=mx.uint16)
    mx.eval(p)
    return p


def blk(m):
    a = mx.array(rng.integers(0, 65535, (IN_TILES, m * HPT, PACKED), dtype=np.uint16))
    mx.eval(a)
    return a


pool0 = fresh()
pool_mib = pool0.nbytes / 2**20
print(f"pool {tuple(pool0.shape)} uint16 = {pool_mib:.0f} MiB; one expert's gate block = {IN_TILES * HPT * PACKED * 2 / 2**20:.2f} MiB")
del pool0
print(f"{'method':34} {'M':>3} {'ms (median of 7)':>17} {'peak above pool MiB':>20}")
for m in (1, 4, 16, 40):
    slots = rng.choice(S, m, replace=False)
    cols = (slots[:, None] * HPT + np.arange(HPT)).reshape(-1)
    b = blk(m)
    for name in ("array-indexed scatter", "slice update per expert"):
        times, peaks = [], []
        for _ in range(7):
            pool = fresh()
            base = mx.get_active_memory()
            mx.reset_peak_memory()
            t = time.perf_counter()
            if name == "array-indexed scatter":
                pool[:, mx.array(cols), :] = b
            else:
                for i, s in enumerate(slots.tolist()):
                    pool[:, s * HPT : (s + 1) * HPT, :] = b[:, i * HPT : (i + 1) * HPT, :]
            mx.eval(pool)
            times.append((time.perf_counter() - t) * 1e3)
            peaks.append((mx.get_peak_memory() - base) / 2**20)
            del pool
        print(f"{name:34} {m:>3} {sorted(times)[3]:>17.2f} {sorted(peaks)[3]:>20.0f}")
# correctness: both methods put the same bytes where they belong
pool_a, pool_b = fresh(), fresh()
slots = rng.choice(S, 5, replace=False)
b = blk(5)
cols = (slots[:, None] * HPT + np.arange(HPT)).reshape(-1)
pool_a[:, mx.array(cols), :] = b
for i, s in enumerate(slots.tolist()):
    pool_b[:, s * HPT : (s + 1) * HPT, :] = b[:, i * HPT : (i + 1) * HPT, :]
mx.eval(pool_a, pool_b)
print("both methods identical:", bool(mx.array_equal(pool_a, pool_b).item()), "| untouched columns still zero:", bool((pool_a.sum() == b.astype(mx.uint32).sum()).item()))
