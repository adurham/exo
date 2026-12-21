#!/usr/bin/env python3
"""idx_exact_bench.py [--dump FILE.npz] [--nb N] [--reps 5] -- the gathered exact kernel vs the streamed exact pass at the production shape.

Needs a Studio with the DeepSeek lane STOPPED (~3 GB of GPU memory). PYTHONPATH must point at an mlx-lm tree that has indexer_exact_kernel.py (rsync ~/repos/mlx-lm-streaming to the Studio).
With --dump (a DSV41_DUMP_INDEXER_DIR capture) it runs on the REAL q / keys / weights / row lengths and compares the kernel's selection with the production selection stored in the dump;
without it, on random data of the same shape (n=913 rows, nb keys, 32 heads x 128, 528 candidate blocks per row from the real coarse pass).
Prints: max |score diff|, selection equality, ms per call for both paths.
"""
import argparse
import time

import numpy as np

import mlx.core as mx

from mlx_lm.models.deepseek_v41 import indexer_exact_kernel as EK
from mlx_lm.models.deepseek_v41 import indexer_hierarchical as H


def timeit(fn, reps):
    mx.eval(*fn())
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(*fn())
        mx.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=None)
    ap.add_argument("--nb", type=int, default=245649)
    ap.add_argument("--n", type=int, default=913)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--exact-strip", type=int, default=192)
    ap.add_argument("--cand", action="store_true", help="also bench the consumer candidate kernel against the staged consumer pipeline")
    a = ap.parse_args()
    print("metal:", EK.available(), flush=True)
    if a.dump:
        z = mx.load(a.dump)
        q32, index_k, w32, lens = z["q32"], z["index_k"], z["w32"], z["lens"]
        prod_i = z["top_i"]
        k, block, over = [int(x) for x in np.array(z["meta"])]
        n, nb = q32.shape[1], index_k.shape[1]
    else:
        n, nb, k, block, over = a.n, a.nb, 512, 8, 16
        rng = np.random.default_rng(1)
        sig = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], np.float32)
        q32 = mx.array(rng.choice(sig, size=(1, n, 32, 128)))
        index_k = mx.array(rng.standard_normal((1, nb, 128)).astype(np.float32)).astype(mx.bfloat16)
        w32 = mx.array(rng.standard_normal((1, n, 32)).astype(np.float32))
        lens = (mx.arange(n)[:, None] + (nb - n + 1)).astype(mx.int32)
        prod_i = None
    mx.eval(q32, index_k, w32, lens)
    print("n=%d nb=%d k=%d block=%d overfetch=%d" % (n, nb, k, block, over), flush=True)
    bm = H.coarse_block_scores(q32, index_k, w32, lens, block=block, strip=4096)
    blocks = H.top_blocks(bm, min(bm.shape[-1], k + over), block_size=block)
    mx.eval(blocks)

    H._EXACT_KERNEL = False
    ref = lambda: H.exact_rescore_streaming(q32, index_k, w32, lens, blocks, strip=a.exact_strip, k=k, block=block)
    ker = lambda: H._exact_rescore_kernel(q32, index_k, w32, lens, blocks, k, block, None)
    rv, ri = ref()
    kv, ki = ker()
    mx.eval(rv, ri, kv, ki)
    rv_, ri_, kv_, ki_ = (np.array(x) for x in (rv, ri, kv, ki))
    same = float(np.mean([np.array_equal(ri_[0, r], ki_[0, r]) for r in range(n)]))
    fin = np.isfinite(rv_) & np.isfinite(kv_)
    print("rows with the identical top-k index set (kernel vs streamed): %.4f ; max |score diff| %.3e ; finite pattern equal: %s" % (same, float(np.abs(rv_[fin] - kv_[fin]).max()), bool(np.array_equal(np.isfinite(rv_), np.isfinite(kv_)))), flush=True)
    if prod_i is not None:
        pi = np.array(prod_i)
        print("kernel vs the production selection in the dump: identical rows %.4f ; streamed vs production: %.4f" % (
            float(np.mean([np.array_equal(ki_[0, r], pi[0, r]) for r in range(n)])), float(np.mean([np.array_equal(ri_[0, r], pi[0, r]) for r in range(n)]))), flush=True)
    t_ref = timeit(ref, a.reps)
    t_ker = timeit(ker, a.reps)
    print("streamed exact pass: median %.1f ms (min %.1f) | gathered kernel: median %.1f ms (min %.1f) | speedup x%.1f" % (t_ref + t_ker + (t_ref[0] / t_ker[0],)), flush=True)
    ok = same >= 0.999 and t_ker[0] < t_ref[0]
    if a.cand:
        # consumer layer: the staged pipeline (coarse over the candidate blocks -> top blocks -> exact) vs the one-dispatch candidate kernel, same candidate set (top-2048 blocks of this dump's coarse maxima)
        ids = []
        mask = H.candidate_mask_from_block_maxima(bm, lens, 2048, block, ids)
        mx.eval(mask, ids[0][0], ids[0][1])
        estrip = a.exact_strip
        stg = lambda: H.hierarchical_topk_prod(q32, index_k, w32, lens, k, block, 4096, estrip, over, cand_mask=mask, consumer_skip=True)[:2]
        knl = lambda: H._consumer_topk_kernel(q32, index_k, w32, lens, ids[0], k, block)
        sv, si = stg()
        cv, ci = knl()
        mx.eval(sv, si, cv, ci)
        si_, ci_ = np.array(si), np.array(ci)
        csame = float(np.mean([np.array_equal(si_[0, r], ci_[0, r]) for r in range(n)]))
        print("consumer: rows with the identical top-k index set (candidate kernel vs staged pipeline): %.4f" % csame, flush=True)
        t_stg = timeit(stg, a.reps)
        t_knl = timeit(knl, a.reps)
        print("consumer staged pipeline: median %.1f ms (min %.1f) | candidate kernel: median %.1f ms (min %.1f) | speedup x%.1f" % (t_stg + t_knl + (t_stg[0] / t_knl[0],)), flush=True)
        ok = ok and csame >= 0.999 and t_knl[0] < t_stg[0]
    s = mx.metal.get_peak_memory() / 2**30 if hasattr(mx.metal, "get_peak_memory") else float("nan")
    print("peak memory %.2f GiB" % s)
    print("VERDICT", "OK" if ok else "FAIL")
    raise SystemExit(0 if ok else 3)


if __name__ == "__main__":
    main()
