#!/usr/bin/env python3
"""dense_prefill_bench.py -- where does the time of the DENSE EXL3 linears go at prefill (1826 rows), per TP=2 rank shape? Run ON a Studio with the lane DOWN.

The path (exl3_linear.EXL3Linear.__call__, rows > 64): prepare_xh (x * suh, 128-point Hadamard, fp16)  ->  decode_full_mlx (trellis -> fp16 W, written to memory)  ->  x @ W (MLX native fp16 GEMM)  ->  finish_y
(Hadamard + svh). For each shape print ms of every stage, the total, and the GEMM's TFLOP/s next to the 15.7 TFLOP/s simdgroup-MMA ceiling. A GEMM within ~15 % of the total means the dense path is
GEMM-bound (nothing left but a better GEMM); a large decode / Hadamard share is a fusion target.

Shapes (hidden 5120, per rank): wq_a 5120->1024, wq_b 1024->16384, wkv 5120->512, wo_b 4096->5120, shared w1/w3 5120->1152, shared w2 1152->5120. Random trellis words (timing only).
"""
import argparse
import statistics as st
import time

import mlx.core as mx
from mlx_lm.models.exl3 import gemv_metal as G
from mlx_lm.models.exl3.layer_state import _had_fn

SHAPES = [("wq_a", 5120, 1024), ("wq_b", 1024, 16384), ("wkv", 5120, 512), ("wo_b", 4096, 5120), ("sh_w1/w3", 5120, 1152), ("sh_w2", 1152, 5120)]


def timeit(fn, reps):
    mx.eval(fn())
    ts = []
    for _ in range(reps):
        mx.synchronize()
        t = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append(time.perf_counter() - t)
    return st.median(ts) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1826)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    mx.random.seed(3)
    print("rows %d  k=%d  (MMA ceiling 15.7 TFLOP/s)" % (a.rows, a.k), flush=True)
    tot_all = 0.0
    for name, kin, nout in SHAPES:
        x = (mx.random.normal((a.rows, kin)) * 0.5).astype(mx.float16)
        trellis = mx.random.randint(0, 65535, (kin // 16, nout // 16, 16 * a.k)).astype(mx.uint16)
        suh = mx.where(mx.random.uniform(shape=(kin,)) > 0.5, 1.0, -1.0).astype(mx.float16)
        svh = mx.where(mx.random.uniform(shape=(nout,)) > 0.5, 1.0, -1.0).astype(mx.float16)
        cb = G.CodebookMode(0) if hasattr(G, "CodebookMode") else 0
        mx.eval(x, trellis, suh, svh)
        try:
            w = G.decode_full_mlx(trellis, a.k, cb)
            mx.eval(w)
        except Exception as e:  # noqa: BLE001
            print("%-9s decode failed: %s" % (name, str(e)[:120]), flush=True)
            continue
        pre = _had_fn("pre_scaled")
        post = _had_fn("post_scaled")
        t_pre = timeit(lambda: pre(x, suh), a.reps)
        t_dec = timeit(lambda: G.decode_full_mlx(trellis, a.k, cb), a.reps)
        xh = pre(x, suh)
        mx.eval(xh)
        t_mm = timeit(lambda: (xh @ w).astype(mx.float16), a.reps)
        y = (xh @ w).astype(mx.float16)
        mx.eval(y)
        t_post = timeit(lambda: post(y, svh), a.reps)
        t_all = timeit(lambda: post((pre(x, suh) @ G.decode_full_mlx(trellis, a.k, cb)).astype(mx.float16), svh), a.reps)
        flop = 2.0 * a.rows * kin * nout
        tot_all += t_all
        print("%-9s %4d->%-5d  pre-had %5.2f | decode %5.2f | gemm %6.2f (%5.2f TF/s) | post-had+svh %5.2f | sum %6.2f | whole call %6.2f ms  (GEMM share %2.0f%%)" % (
            name, kin, nout, t_pre, t_dec, t_mm, flop / t_mm / 1e9, t_post, t_pre + t_dec + t_mm + t_post, t_all, 100.0 * t_mm / t_all), flush=True)
    print("sum of the whole calls over the shapes: %.2f ms (one of each)" % tot_all)
    print("DENSE_BENCH_DONE")


if __name__ == "__main__":
    main()
