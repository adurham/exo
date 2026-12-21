#!/usr/bin/env python3
"""idx_prefill_bench.py -- standalone micro-benchmark of the PREFILL indexer's coarse scoring at the production shape. Run ON a Studio with the DeepSeek lane DOWN (it needs the GPU and ~2 GB to itself):

  ~/repos/exo/.venv/bin/python idx_prefill_bench.py [--n 913] [--nb 122800] [--reps 3] [--fused-n 16,32,64] [--kt 4]

Shape (DeepSeek-V4.1 Flash at 491K depth, query rows split over 2 ranks): q [1, n, 32, 128], index keys [1, nb, 128] bf16, w [1, n, 32]; n = rows this rank scores (913 = half of an 1826-row delta).
Production (indexer_hierarchical.coarse_block_scores): per 4096-key strip  einsum -> relu -> *w -> sum over heads, mx.eval per strip, block max over 8 keys.

Variants (wall time, mx.synchronize, median of --reps; TFLOPS = 2*n*32*128*nb / time):
  prod       the production function (bf16, strip 4096)
  gemm       the bare matmul q[n*32,128] @ keys[strip,128].T per strip, output discarded (the ceiling any fused kernel can approach)
  compiled   the same expression under mx.compile (elementwise fusion; should be bit-equal to prod)
  fusedN     indexer_fused.scores (the decode kernel) with N rows per launch and KT key tiles per simdgroup over the whole pool + block max, compared with prod
"""
import argparse
import statistics as st
import sys
import time

import mlx.core as mx
from mlx_lm.models.deepseek_v41 import indexer_fused as F
from mlx_lm.models.deepseek_v41 import indexer_hierarchical as H

NH, D = 32, 128


def timeit(fn, reps):
    ts, out = [], None
    for _ in range(reps + 1):
        mx.synchronize()
        t = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        ts.append(time.perf_counter() - t)
    return st.median(ts[1:]) * 1e3, out


def blockmax(s, block=8):
    t = s.shape[-1]
    nt = -(-t // block)
    pad = nt * block - t
    if pad:
        s = mx.concatenate([s, mx.full((*s.shape[:-1], pad), -mx.inf, dtype=s.dtype)], axis=-1)
    return s.reshape(*s.shape[:-1], nt, block).max(axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=913)
    ap.add_argument("--nb", type=int, default=122800)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--fused-n", default="16,32,64")
    ap.add_argument("--kt", default="4")
    a = ap.parse_args()
    n, nb = a.n, a.nb
    print("mlx %s  %s  indexer_fused from %s" % (mx.__version__, mx.device_info().get("device_name"), F.__file__), flush=True)
    mx.random.seed(1)
    q = (mx.random.normal((1, n, NH, D)) * 0.5).astype(mx.float32)
    k = (mx.random.normal((1, nb, D)) * 0.5).astype(mx.bfloat16)
    w = mx.random.uniform(shape=(1, n, NH)).astype(mx.float32)
    lens = mx.full((n, 1), nb, dtype=mx.int32)
    mx.eval(q, k, w, lens)
    flop = 2.0 * n * NH * D * nb
    print("n=%d nb=%d  FLOP %.2f T  active %.2f GB" % (n, nb, flop / 1e12, mx.get_active_memory() / 1e9), flush=True)

    ms, ref = timeit(lambda: H.coarse_block_scores(q, k, w, lens, block=8, strip=4096, dtype=mx.bfloat16), a.reps)
    print("%-12s %8.1f ms  %5.2f TFLOPS" % ("prod", ms, flop / ms / 1e9), flush=True)

    qb = q.astype(mx.bfloat16).reshape(n * NH, D)

    def gemm():
        outs = []
        for c0 in range(0, nb, 4096):
            s = qb @ k[0, c0:c0 + 4096].T
            mx.eval(s)
            outs.append(s[:1, :1])
        return mx.concatenate(outs, axis=-1)

    ms, _ = timeit(gemm, a.reps)
    print("%-12s %8.1f ms  %5.2f TFLOPS   (bare matmul per strip, output discarded)" % ("gemm", ms, flop / ms / 1e9), flush=True)

    qc, wc = q.astype(mx.bfloat16), w.astype(mx.bfloat16)

    @mx.compile
    def strip_fn(qs, keys, ws):
        s = mx.einsum("bshd,btd->bsht", qs, keys)
        s = mx.maximum(s, 0.0) * ws[..., None]
        return mx.sum(s, axis=2)

    def compiled():
        bm = []
        for c0 in range(0, nb, 4096):
            s = strip_fn(qc, k[:, c0:c0 + 4096], wc)
            mx.eval(s)
            bm.append(blockmax(s).astype(mx.float32))
        return mx.concatenate(bm, axis=-1)

    ms, got = timeit(compiled, a.reps)
    print("%-12s %8.1f ms  %5.2f TFLOPS   bit-equal to prod: %s" % ("compiled", ms, flop / ms / 1e9, bool(mx.array_equal(got, ref).item())), flush=True)

    for kt in [int(x) for x in a.kt.split(",")]:
        F._KT = kt
        F._KERNELS.clear()
        for fn_ in [int(x) for x in a.fused_n.split(",")]:
            qf, wf, kf = q[0].astype(mx.bfloat16), w[0], k[0]

            def fused():
                outs = []
                for r0 in range(0, n, fn_):
                    r1 = min(r0 + fn_, n)
                    outs.append(blockmax(F.scores(qf[r0:r1], kf, wf[r0:r1])))
                return mx.concatenate(outs, axis=0)[None]

            try:
                ms, got = timeit(fused, a.reps)
            except Exception as e:  # noqa: BLE001
                print("fused KT=%d N=%d failed: %r" % (kt, fn_, e), flush=True)
                continue
            diff = float(mx.max(mx.abs(got - ref)).item())
            rel = diff / max(float(mx.max(mx.abs(ref)).item()), 1e-9)
            print("fused KT=%d N=%-3d %6.1f ms  %5.2f TFLOPS   max|diff| vs prod %.4g (rel %.2g; prod rounds to bf16)" % (kt, fn_, ms, flop / ms / 1e9, diff, rel), flush=True)


if __name__ == "__main__":
    sys.exit(main())
