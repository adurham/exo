"""engram_wkv_bench.py -- does the engram's wkv (nn.Linear 12288 -> 25600, bf16 weight, 600 MiB) copy its weight on every 4-row call?

Measures, for x [1, M, 12288] bf16 @ W.T (what nn.Linear does) and alternatives: time per call (dependent chain, so launch overhead is real), transient peak memory above the live set
(a copy of W shows as ~600 MiB), and bit-equality of every alternative against the current result.
"""
import sys
import time

import mlx.core as mx

IN, OUT = 12288, 25600
M = int(sys.argv[1]) if len(sys.argv) > 1 else 4
mx.random.seed(0)
W = (mx.random.normal((OUT, IN)) * 0.02).astype(mx.bfloat16)
x0 = mx.random.normal((1, M, IN)).astype(mx.bfloat16)
mx.eval(W, x0)
print("W %.0f MiB, x %s" % (W.nbytes / 2**20, x0.shape))


def peak_of(fn):
    mx.eval(fn(x0))
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(fn(x0))
    return (mx.get_peak_memory() - base) / 2**20


def timeit(fn, n=60):
    # dependent chain: feed a slice of the output (a bf16 [1, M, IN]-shaped surrogate) back in so every call waits for the previous one
    x = x0
    for _ in range(3):
        mx.eval(fn(x))
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        y = x
        for _ in range(n):
            o = fn(y)
            y = (y + o[..., :IN] * 0).astype(mx.bfloat16)
        mx.eval(y)
        ts.append((time.perf_counter() - t0) / n * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def current(x):
    return x @ W.T


Wt = mx.contiguous(W.T)
mx.eval(Wt)


def pre_t(x):
    return x @ Wt


def quant_free_gemv(x):                      # mx.matmul with the 2-D weight on the left of a transposed product
    return (W @ x.reshape(-1, IN).T).T.reshape(1, -1, OUT)


ref = current(x0)
mx.eval(ref)
for name, fn in (("current  x @ W.T", current), ("pre-transposed x @ Wt", pre_t), ("W @ x.T (gemv layout)", quant_free_gemv)):
    out = fn(x0)
    mx.eval(out)
    same = bool(mx.array_equal(out.astype(mx.float32), ref.astype(mx.float32)).item())
    print("%-26s time %.3f ms/call  transient peak %+7.1f MiB  bit-identical to current: %s" % (name, timeit(fn), peak_of(fn), same))
