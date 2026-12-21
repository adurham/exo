#!/usr/bin/env python3
"""moe_combine_bench.py -- the fused top-k combine kernel against the three-kernel reference at the prefill shape ([rows, 6, 5120] 16-bit expert outputs, fp32 route weights) on a Studio (lane STOPPED).
Prints max|diff| (expected 0.0: same products, same order, no fma), ms per call for both, and MOE_COMBINE_OK when the two agree exactly.
"""
import argparse
import time

import mlx.core as mx
import numpy as np

from mlx_lm.models.deepseek_v41 import moe_combine as C


def timeit(fn, reps):
    for _ in range(2):
        mx.eval(fn())
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append(time.perf_counter() - t)
    ts.sort()
    return ts[len(ts) // 2] * 1e3, ts[0] * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1826)
    ap.add_argument("--dim", type=int, default=5120)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    ok = True
    for dt in (mx.bfloat16, mx.float16):
        rng = np.random.default_rng(7)
        y = mx.array(rng.standard_normal((a.rows, a.k, a.dim)).astype(np.float32) * 3.0).astype(dt)
        w = mx.array(np.abs(rng.standard_normal((a.rows, a.k)).astype(np.float32)) * 0.3)
        mx.eval(y, w)
        assert C.supported(y, w)
        ref = C.reference(y, w)
        got = C.combine(y, w)
        mx.eval(ref, got)
        diff = float(mx.max(mx.abs(ref - got)).item())
        same = bool(mx.array_equal(ref, got).item())
        rm, rmin = timeit(lambda: C.reference(y, w), a.reps)
        km, kmin = timeit(lambda: C.combine(y, w), a.reps)
        print("%-9s rows %d k %d dim %d: max|diff| %.3e identical %s | reference %.3f ms (min %.3f) | kernel %.3f ms (min %.3f) | %.2fx" % (str(dt).split(".")[-1], a.rows, a.k, a.dim, diff, same, rm, rmin, km, kmin, rm / km), flush=True)
        ok = ok and same
    print("MOE_COMBINE_OK" if ok else "MOE_COMBINE_DIFFERS")


if __name__ == "__main__":
    main()
