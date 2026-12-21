#!/usr/bin/env python3
"""idx_decode_kt_bench.py -- the fused SMALL-n indexer score kernel (the decode / verify path, indexer_fused.scores) at 1..8 query rows over a 123K / 246K / 491K key pool, per KT (key tiles per simdgroup) / SGS.
Run ON a Studio with the lane DOWN. Decode is key-bandwidth bound in principle (keys 128 bf16 = 256 B each): the report prints ms and the effective key-read GB/s next to the 546 GB/s DRAM ceiling.
"""
import argparse
import statistics as st
import sys
import time

import mlx.core as mx
from mlx_lm.models.deepseek_v41 import indexer_fused as F

NH, D = 32, 128


def timeit(fn, reps):
    ts = []
    for _ in range(reps + 1):
        mx.synchronize()
        t = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append(time.perf_counter() - t)
    return st.median(ts[1:]) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="122824,245649,491298")
    ap.add_argument("--rows", default="1,4,6")
    ap.add_argument("--kt", default="1,2,3,4")
    ap.add_argument("--sgs", default="2,4,8")
    ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    mx.random.seed(2)
    ok = True
    for nb in [int(x) for x in a.nb.split(",")]:
        k = (mx.random.normal((nb, D)) * 0.5).astype(mx.bfloat16)
        mx.eval(k)
        ref = {}
        for n in [int(x) for x in a.rows.split(",")]:
            q = (mx.random.normal((n, NH, D)) * 0.5).astype(mx.bfloat16)
            w = mx.random.uniform(shape=(n, NH)).astype(mx.float32)
            mx.eval(q, w)
            for kt in [int(x) for x in a.kt.split(",")]:
                for sgs in [int(x) for x in a.sgs.split(",")]:
                    F._KT, F._SGS = kt, sgs
                    F._KERNELS.clear()
                    try:
                        ms = timeit(lambda: F.scores(q, k, w), a.reps)
                        out = F.scores(q, k, w)
                        mx.eval(out)
                    except Exception as e:  # noqa: BLE001
                        print("nb=%d n=%d KT=%d SGS=%d FAILED %s" % (nb, n, kt, sgs, str(e)[:100]), flush=True)
                        continue
                    if (n, "ref") not in ref:
                        ref[(n, "ref")] = out
                    same = bool(mx.array_equal(out, ref[(n, "ref")]).item())
                    gbs = nb * D * 2 / (ms / 1e3) / 1e9
                    print("nb=%-7d n=%d KT=%d SGS=%d  %7.3f ms  keys %6.1f GB/s%s" % (nb, n, kt, sgs, ms, gbs, "" if same else "  (differs from the first config: fp32 sum order)"), flush=True)
    print("DECODE_KT_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
