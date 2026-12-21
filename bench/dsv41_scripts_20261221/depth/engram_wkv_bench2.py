"""engram_wkv_bench2.py -- the REAL engram wkv: weight F16 [25600, 6144] (300 MiB), activations bf16 -> MLX promotes the matmul to fp32 and casts the weight every call.

Compares, for M rows (decode / verify = 1..8): the current bf16 x @ W16.T; a one-time pre-cast fp32 weight; and fp16 variants. Prints time per call (dependent chain), the transient peak
above the live set, and bit-equality of the fp32 results against the current path (the owner's rule: outputs must not change).
"""
import sys
import time

import mlx.core as mx

OUT, IN = 25600, 6144
M = int(sys.argv[1]) if len(sys.argv) > 1 else 4
mx.random.seed(0)
W16 = (mx.random.normal((OUT, IN)) * 0.02).astype(mx.float16)
x0 = mx.random.normal((1, M, IN)).astype(mx.bfloat16)
mx.eval(W16, x0)
W32 = W16.astype(mx.float32)
mx.eval(W32)


def peak_of(fn):
    mx.eval(fn(x0))
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(fn(x0))
    return (mx.get_peak_memory() - base) / 2**20


def timeit(fn, n=50):
    for _ in range(3):
        mx.eval(fn(x0))
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        y = x0
        for _ in range(n):
            o = fn(y)
            y = (y + o[..., :IN].astype(mx.bfloat16) * 0).astype(mx.bfloat16)
        mx.eval(y)
        ts.append((time.perf_counter() - t0) / n * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def current(x):                                   # what Engram does: bf16 activations, fp16 weight -> promoted to fp32
    return x @ W16.T


def cast32(x):                                    # weight cast ONCE at load (W32 resident), activations cast per call
    return x.astype(mx.float32) @ W32.T


def fp16_act(x):                                  # NOT bit-identical (activations rounded to fp16, fp16 output): shown for the speed bound only
    return x.astype(mx.float16) @ W16.T


ref = current(x0)
mx.eval(ref)
print("M=%d  out dtype of current: %s" % (M, ref.dtype))
for name, fn in (("current  bf16 x @ f16 W.T", current), ("pre-cast f32 weight", cast32), ("f16 activations (not exact)", fp16_act)):
    out = fn(x0)
    mx.eval(out)
    same = bool(mx.array_equal(out.astype(mx.float32), ref.astype(mx.float32)).item())
    print("%-30s %.3f ms/call   transient peak %+8.1f MiB   bit-identical to current: %s" % (name, timeit(fn), peak_of(fn), same))
