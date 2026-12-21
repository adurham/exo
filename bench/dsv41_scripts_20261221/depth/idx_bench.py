#!/usr/bin/env python3
"""Decode-time indexer microbenchmark (runs ON a Studio, one process, no cluster, stdlib + mlx): the real production small-n path of
mlx_lm.models.deepseek_v41.indexer (n = 4 verify rows, 32 index heads, head_dim 128, top-k 512) at pool sizes nb = depth / ratio, timed per call and per stage.

  ~/repos/exo/.venv/bin/python idx_bench.py [--nb 50000,100000,250000,500000] [--n 4] [--reps 8] [--stages]

Per nb it prints: the production call (Indexer small-n path: untiled einsum + argpartition when the 128 MB budget allows, else the tiled buffer path with its host fences),
and with --stages each stage alone (K cast to fp32, score einsum, relu*w + head sum, mask, argpartition top-k, sort + take) so the cost can be attributed.
All timings end with mx.eval of the result (a full pipeline drain), median of --reps after one warm call.
"""
import argparse
import statistics as st
import sys
import time

import mlx.core as mx
from mlx_lm.models.deepseek_v41 import indexer as ix
from mlx_lm.models.deepseek_v41.config import ModelArgs


def med(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(1000 * (time.perf_counter() - t0))
    return st.median(ts), min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="50000,100000,250000,500000")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--stages", action="store_true")
    a = ap.parse_args()
    n, H, D, K = a.n, 32, 128, 512
    print(f"mlx {mx.__version__}  device {mx.device_info()['device_name']}  n={n} heads={H} d={D} k={K}  gate: SMALLN_WIDE_TILE={ix._SMALLN_WIDE_TILE} TILE_BUDGET={ix._TILE_BUDGET >> 20} MiB L2_FULL={ix._L2_FULL} FENCE_MIN_ROWS={ix._FENCE_MIN_ROWS}")
    mx.random.seed(0)
    for nb in [int(x) for x in a.nb.split(",")]:
        index_k = (mx.random.normal((1, nb, D)) * 2.0).astype(mx.bfloat16)
        q = (mx.random.normal((1, n, H, D))).astype(mx.float32)
        w = mx.abs(mx.random.normal((1, n, H))).astype(mx.float32) * 0.1
        lens = (mx.full((n, 1), nb, dtype=mx.int32))
        mx.eval(index_k, q, w, lens)
        k = min(K, nb)
        tile = ix.tiled(1, n, H, nb, 1)
        route = "untiled" if tile >= nb else f"tiled(tile={tile}, {-(-nb // tile)} fences)"

        def production():
            if tile < nb:
                v, i, _ = ix._tiled_scores_buffer(q, index_k, w, lens, nb, k, tile)
            else:
                scores = mx.einsum("bshd,btd->bsht", q, index_k.astype(mx.float32))
                scores = mx.maximum(scores, 0.0) * w[..., None]
                scores = mx.sum(scores, axis=2).astype(ix._row_dtype(n))
                vis = mx.arange(nb)[None, :] < lens
                scores = mx.where(vis[None], scores, ix.NEG_INF)
                idx = mx.argpartition(-scores, k - 1, axis=-1)[..., :k].astype(mx.int32)
                i = mx.sort(idx, axis=-1)
            mx.eval(i)

        m, b = med(production, a.reps)
        print(f"nb={nb:>7}  route {route:34} production call: median {m:7.2f} ms  min {b:7.2f} ms")
        if a.stages:
            kf = None

            def s_cast():
                nonlocal kf
                kf = index_k.astype(mx.float32)
                mx.eval(kf)
            sc = None

            def s_einsum():
                nonlocal sc
                sc = mx.einsum("bshd,btd->bsht", q, kf)
                mx.eval(sc)
            red = None

            def s_reduce():
                nonlocal red
                r = mx.maximum(sc, 0.0) * w[..., None]
                red = mx.sum(r, axis=2)
                mx.eval(red)

            def s_mask_top():
                vis = mx.arange(nb)[None, :] < lens
                s2 = mx.where(vis[None], red, ix.NEG_INF)
                idx = mx.argpartition(-s2, k - 1, axis=-1)[..., :k].astype(mx.int32)
                mx.eval(idx)

            def s_sort():
                idx = mx.argpartition(-red, k - 1, axis=-1)[..., :k].astype(mx.int32)
                mx.eval(idx)
                t0 = time.perf_counter()
                mx.eval(mx.sort(idx, axis=-1))
                return 1000 * (time.perf_counter() - t0)

            if nb * n * H * 4 < (6 << 30):
                for nm, fn in (("K -> fp32 cast", s_cast), ("einsum scores [n,h,nb] fp32", s_einsum), ("relu*w + head sum", s_reduce), ("where + argpartition top-k", s_mask_top)):
                    m, b = med(fn, a.reps)
                    print(f"          {nm:32} median {m:7.2f} ms  min {b:7.2f} ms")
        del index_k, q, w
        mx.clear_cache()


if __name__ == "__main__":
    sys.exit(main())
