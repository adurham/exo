#!/usr/bin/env python3
"""idx_stage_bench.py -- per-stage cost of the hierarchical PREFILL indexer at the production shape (run ON a Studio, lane DOWN).

  ~/repos/exo/.venv/bin/python - --n 913 --nb 122800 --cand-blocks 2048 --lags 0,2 < idx_stage_bench.py

n = query rows this rank scores (913 = half of an 1826-row delta after the qsplit), nb = compressed keys (491K / 4), k = 512, overfetch 16, block 8.
Stages, wall each (synchronized): coarse (all keys), top_blocks (argpartition over [n, nb/8]), candidate mask (L20 source), exact re-score (streamed, strip from the 128 MiB key budget),
consumer coarse (only candidate blocks), and the two composed entry points (source with cand_src, consumer with cand_mask). --lags sweeps H.LAG_EXACT / LAG_CAND / LAG_COARSE together.
"""
import argparse
import statistics as st
import sys
import time

import mlx.core as mx
from mlx_lm.models.deepseek_v41 import indexer as IX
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=913)
    ap.add_argument("--nb", type=int, default=122800)
    ap.add_argument("--cand-blocks", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--lags", default="0")
    a = ap.parse_args()
    n, nb, K, BLOCK, OF = a.n, a.nb, 512, 8, 16
    mx.random.seed(2)
    q = (mx.random.normal((1, n, NH, D)) * 0.5).astype(mx.float32)
    k = (mx.random.normal((1, nb, D)) * 0.5).astype(mx.bfloat16)
    w = mx.random.uniform(shape=(1, n, NH)).astype(mx.float32)
    lens = mx.full((n, 1), nb, dtype=mx.int32)
    mx.eval(q, k, w, lens)
    estrip = IX.hier_strip_for_budget(1, n, D, 128 << 20, block=BLOCK)
    cstrip = H.coarse_gather_strip(4096, NH, D, BLOCK)
    nbb = -(-nb // BLOCK)
    print("n=%d nb=%d  exact strip %d cols (%d strips), consumer gather strip %d cols" % (n, nb, estrip, -(-(K + OF) // (estrip // BLOCK)), cstrip), flush=True)
    for lag in [int(x) for x in a.lags.split(",")]:
        H.LAG_COARSE, H.LAG_CAND, H.LAG_EXACT = (lag, lag, lag * 2) if lag else (0, 0, 0)
        print("--- lag coarse/cand/exact = %d/%d/%d" % (H.LAG_COARSE, H.LAG_CAND, H.LAG_EXACT), flush=True)
        ms, bm = timeit(lambda: H.coarse_block_scores(q, k, w, lens, block=BLOCK, strip=4096), a.reps)
        print("  coarse (all %d keys)                %8.1f ms" % (nb, ms), flush=True)
        ms, blocks = timeit(lambda: H.top_blocks(bm, K + OF, block_size=BLOCK), a.reps)
        print("  top_blocks (argpartition %d of %d)   %8.1f ms" % (K + OF, nbb, ms), flush=True)
        ms, mask = timeit(lambda: H.candidate_mask_from_block_maxima(bm, lens, a.cand_blocks, BLOCK), a.reps)
        print("  candidate mask (top %d blocks)     %8.1f ms" % (a.cand_blocks, ms), flush=True)
        ms, _ = timeit(lambda: H.exact_rescore_streaming(q, k, w, lens, blocks, strip=estrip, k=K, block=BLOCK)[1], a.reps)
        print("  exact re-score (streamed)           %8.1f ms" % ms, flush=True)
        mask = mask[:, :, :nb]
        ms, _ = timeit(lambda: H.coarse_block_scores_candidates(q, k, w, lens, mask, block=BLOCK, strip=cstrip), a.reps)
        print("  consumer coarse (candidate blocks)  %8.1f ms" % ms, flush=True)
        ms, _ = timeit(lambda: H.hierarchical_topk_prod(q, k, w, lens, K, BLOCK, 4096, estrip, OF, cand_src=(a.cand_blocks, BLOCK))[1], a.reps)
        print("  SOURCE layer end to end             %8.1f ms" % ms, flush=True)
        ms, _ = timeit(lambda: H.hierarchical_topk_prod(q, k, w, lens, K, BLOCK, 4096, estrip, OF, cand_mask=mask, consumer_skip=True)[1], a.reps)
        print("  CONSUMER layer end to end           %8.1f ms" % ms, flush=True)
        print("  peak %.2f GB" % (mx.get_peak_memory() / 1e9), flush=True)


if __name__ == "__main__":
    sys.exit(main())
