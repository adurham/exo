#!/usr/bin/env python3
"""topk_bench.py -- the radix-select top-k kernel (mlx_lm/models/deepseek_v41/topk_select.py) against argpartition(+sort) at the live indexer shapes. Studio, lane STOPPED, PYTHONPATH = an mlx-lm tree.
Prints ms per call for both, whether the position sets are equal on continuous random data, and a tie-heavy check against the NumPy reference. Last line TOPK_OK when every check passed."""
import time

import numpy as np

import mlx.core as mx

from mlx_lm.models.deepseek_v41 import topk_select as T

SHAPES = [("top_blocks L02/08/14", 913, 30706, 536), ("top_blocks L20", 913, 61412, 536), ("candidates L20", 913, 61412, 2048),
          ("exact stage", 913, 4288, 512), ("consumer exact", 913, 16384, 512)]


def timeit(fn, reps=10):
    for _ in range(3):
        mx.eval(fn())
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ok = True
    tot = [0.0, 0.0]
    for name, n, nb, k in SHAPES:
        x = mx.array(np.random.default_rng(nb + k).standard_normal((1, n, nb)).astype(np.float32))
        mx.eval(x)

        def base():
            return mx.sort(mx.argpartition(-x, k - 1, axis=-1)[..., :k].astype(mx.int32), axis=-1)

        def part():
            return mx.argpartition(-x, k - 1, axis=-1)[..., :k]

        def kern():
            return T.topk_positions(x, k)

        a, b = np.array(base()), np.array(kern())
        eq = bool(np.array_equal(a, b))
        ok &= eq
        tb, tp, tk = timeit(base), timeit(part), timeit(kern)
        tot[0] += tb
        tot[1] += tk
        print("%-22s n=%d nb=%5d k=%4d  sets equal=%s | argpartition+sort %7.2f ms | argpartition %7.2f ms | kernel %6.2f ms  (x%.1f)" % (name, n, nb, k, eq, tb, tp, tk, tb / max(tk, 1e-6)), flush=True)
    # tie-heavy rows against the NumPy reference (the kernel's rule: lowest positions among exact ties)
    xt = np.round(np.random.default_rng(5).standard_normal((1, 64, 20000)).astype(np.float32) * 2) / 2
    got = np.array(T.topk_positions(mx.array(xt), 536))
    ref = T.reference_positions(xt, 536)
    teq = bool(np.array_equal(got, ref))
    ok &= teq
    # -inf rows (blocks with no visible column) and a row shorter than the tail chunk
    xi = np.full((1, 8, 5000), -np.inf, dtype=np.float32)
    xi[0, :, 100:140] = np.random.default_rng(6).standard_normal((8, 40)).astype(np.float32)
    xi[0, 3, 4990:] = 7.0
    got = np.array(T.topk_positions(mx.array(xi), 60))
    ref = T.reference_positions(xi, 60)
    ieq = bool(np.array_equal(got, ref))
    ok &= ieq
    print("tie-heavy rows equal reference: %s | -inf rows equal reference: %s | per-forward (4 source layers + 4 consumers) estimate: argpartition path %.0f ms vs kernel %.0f ms per set of the five shapes" % (teq, ieq, tot[0], tot[1]))
    print("TOPK_OK" if ok else "TOPK_FAIL")


if __name__ == "__main__":
    main()
