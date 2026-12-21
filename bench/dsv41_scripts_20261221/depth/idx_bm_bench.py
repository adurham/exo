#!/usr/bin/env python3
"""idx_bm_bench.py -- the PREFILL coarse score with the fused block-max epilogue (indexer_fused.scores_blockmax) against the current fused path (scores + where + reshape/max), at the production shape,
with a (KT, simdgroups, rows-per-launch) geometry sweep. Run ON a Studio with the lane DOWN:

  PYTHONPATH=<mlx-lm checkout> ~/repos/exo/.venv/bin/python idx_bm_bench.py [--n 913] [--nb 245649] [--reps 3] [--rows 32,64,128] [--kt 2,4,8] [--sgs 2,4,8] [--sweep]

Prints per config ms / TFLOP/s (2*n*32*128*nb / time) for  base (scores -> masked block max, what DSV41_HIER_FUSED_COARSE=1 runs today)  and  bm (the epilogue variant), and whether the block maxima are
BIT-IDENTICAL (they must be: same accumulation order, max is exact). Ends with BM_OK when every compared config is identical.
"""
import argparse
import statistics as st
import sys
import time

import mlx.core as mx
from mlx_lm.models.deepseek_v41 import indexer_fused as F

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


def base_blockmax(s, lens, nb, block=8):
    cols = mx.arange(nb, dtype=mx.int32)
    s = mx.where(cols[None, :] < lens[:, None], s, -mx.inf)
    nt = -(-nb // block)
    pad = nt * block - nb
    if pad:
        s = mx.concatenate([s, mx.full((s.shape[0], pad), -mx.inf, dtype=s.dtype)], axis=-1)
    return s.reshape(s.shape[0], nt, block).max(axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=913)
    ap.add_argument("--nb", type=int, default=245649)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rows", default="64")
    ap.add_argument("--kt", default="4")
    ap.add_argument("--sgs", default="4")
    ap.add_argument("--sweep", action="store_true", help="the geometry sweep: rows 32,64,128 x kt 2,4,6,8 x sgs 2,4,8")
    a = ap.parse_args()
    if a.sweep:
        a.rows, a.kt, a.sgs = "32,64,128", "2,4,6,8", "2,4,8"
    n, nb = a.n, a.nb
    print("mlx %s  %s" % (mx.__version__, mx.device_info().get("device_name")), flush=True)
    mx.random.seed(1)
    q = (mx.random.normal((n, NH, D)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((nb, D)) * 0.5).astype(mx.bfloat16)
    w = mx.random.uniform(shape=(n, NH)).astype(mx.float32)
    # causal-style visible lengths: row r sees (nb - n + r + 1) keys, so the last blocks of every row are partly / fully invisible
    lens = (mx.arange(n, dtype=mx.int32) + (nb - n + 1)).astype(mx.int32)
    mx.eval(q, k, w, lens)
    flop = 2.0 * n * NH * D * nb
    print("n=%d nb=%d  FLOP %.2f T" % (n, nb, flop / 1e12), flush=True)
    ok = True
    for kt in [int(x) for x in a.kt.split(",")]:
        for sgs in [int(x) for x in a.sgs.split(",")]:
            F._KT, F._SGS = kt, sgs
            F._KERNELS.clear()
            for R in [int(x) for x in a.rows.split(",")]:
                def base():
                    outs = []
                    for r0 in range(0, n, R):
                        r1 = min(r0 + R, n)
                        outs.append(base_blockmax(F.scores(q[r0:r1], k, w[r0:r1]), lens[r0:r1], nb))
                    return mx.concatenate(outs, axis=0)

                def bm():
                    outs = []
                    for r0 in range(0, n, R):
                        r1 = min(r0 + R, n)
                        outs.append(F.scores_blockmax(q[r0:r1], k, w[r0:r1], lens[r0:r1]))
                    return mx.concatenate(outs, axis=0)

                try:
                    tb, ob = timeit(base, a.reps)
                    tm, om = timeit(bm, a.reps)
                except Exception as e:  # noqa: BLE001
                    print("KT=%d SGS=%d R=%-3d FAILED: %s" % (kt, sgs, R, str(e)[:160]), flush=True)
                    continue
                same = bool(mx.array_equal(ob, om).item())
                ok = ok and same
                print("KT=%d SGS=%d R=%-3d  base %7.1f ms (%5.2f TF) | bm %7.1f ms (%5.2f TF) | %.2fx | identical %s" % (
                    kt, sgs, R, tb, flop / tb / 1e9, tm, flop / tm / 1e9, tb / tm, same), flush=True)
    print("BM_OK" if ok else "BM_DIFFERS")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
