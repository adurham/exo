#!/usr/bin/env python3
"""EXL3 MoE decode: stock vs CW_FAST (single 64-bit shift per 4 weights) -- bit identity + time. Runs ON a Studio, lane IDLE."""
import argparse, statistics as st, sys, time
import mlx.core as mx
import numpy as np
sys.path.insert(0, "/Users/adam.durham/exo-r1-traces/bin")
import moe_dedup_bench as B

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--experts", type=int, default=96)
    ap.add_argument("--iters", type=int, default=24)
    a = ap.parse_args()
    M, glu = B.build(a.experts, a.k)
    rng = np.random.default_rng(2)
    x = (mx.random.normal((4, glu.input_dims)) * 0.5).astype(mx.float16)
    sets = B.make_sets(rng, a.experts, 4, 6, 0.31, 24)
    print(f"mlx {mx.__version__}  k={a.k}  stock vs EXL3_CW_FAST", flush=True)
    outs = {}
    for fast in (False, True, False, True):                       # repeat to see run-to-run drift
        M._CW_FAST = fast
        M._MOE_KERNELS.clear()
        for dd in (False, True):
            fn = glu._decode_fused2_dedup if dd else glu._decode_fused2
            ys = [fn(x, mx.array(s)) for s in sets[:6]]
            mx.eval(*ys)
            h = b"".join(np.array(y.view(mx.uint16)).tobytes() for y in ys)
            outs.setdefault((dd,), set()).add(hash(h))
            t = B.time_fn(fn, sets, x, a.iters)
            print(f"  CW_FAST={int(fast)} {'dedup[a]' if dd else 'stock   '}: {t[0]:6.3f} ms (min {t[1]:6.3f})", flush=True)
    print("bit-identical across CW_FAST on/off:", all(len(v) == 1 for v in outs.values()), flush=True)

main()
