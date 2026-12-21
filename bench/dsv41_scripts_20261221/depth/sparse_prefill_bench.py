#!/usr/bin/env python3
"""sparse_prefill_bench.py [--rows 1826] [--pool 245600] [--heads 32] [--window 128] [--topk 512] [--reps 10] [--chunk 256] -- the fused prefill sparse-attention kernels
(mlx_lm/models/deepseek_v41/sparse_prefill.py) against the tiled MLX path (sparse_attention.sparse_attn) at the lane shape; run on a Studio with the lane STOPPED, PYTHONPATH = an mlx-lm tree.
Prints ms per call for both, the agreement (max |diff|, fraction of values that differ, bf16-ulp histogram) and SPF_OK when the outputs agree to bf16 rounding noise."""
import argparse
import time

import numpy as np

import mlx.core as mx

from mlx_lm.models.deepseek_v41 import sparse_attention as SA
from mlx_lm.models.deepseek_v41 import sparse_prefill as SP


def timeit(fn, reps):
    for _ in range(3):
        mx.eval(fn())
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1826)
    ap.add_argument("--pool", type=int, default=245600)
    ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--topk", type=int, default=512)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--no-ref-time", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--sweep2", action="store_true")
    ap.add_argument("--sweep4", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    m, h, d = a.rows, a.heads, 512
    wp = a.window                                         # previous window rows in kv_all
    n1 = wp + m
    split = n1
    scale = d ** -0.5
    q = mx.array(rng.standard_normal((1, m, h, d)).astype(np.float32) * 0.8).astype(mx.bfloat16)
    kv = mx.array(rng.standard_normal((1, n1, d)).astype(np.float32)).astype(mx.bfloat16)
    kv2 = mx.array(rng.standard_normal((1, a.pool, d)).astype(np.float32)).astype(mx.bfloat16)
    sink = mx.array(rng.standard_normal((h,)).astype(np.float32) * 0.5)
    ii = np.arange(m)[:, None]
    jj = np.arange(a.window)[None, :]
    start = np.maximum(ii + wp - a.window + 1, 0)
    widx = start + jj
    widx = np.where(widx > ii + wp, -1, widx).astype(np.int32)
    cidx = np.sort(rng.integers(0, a.pool, size=(m, a.topk)), axis=1).astype(np.int32) + split
    cidx[rng.random(cidx.shape) < 0.03] = -1             # masked entries
    cidx[m // 2, :] = -1                                  # a row with no compressed key
    idx = mx.array(np.concatenate([widx, cidx], axis=1)[None])
    kdim = idx.shape[-1]
    print("rows %d heads %d K %d (window %d + top-k %d) pool %d" % (m, h, kdim, a.window, a.topk, a.pool), flush=True)

    def ref():
        return SA.sparse_attn(q, kv, sink, idx, scale, chunk=a.chunk, kv2=kv2, split=split)

    def new():
        return SP.sparse_attn_prefill(q, kv, sink, idx, scale, kv2=kv2, split=split)

    assert SP.supported(q, kv, kv2, idx)
    r = ref()
    n = new()
    mx.eval(r, n)
    rn, nn = np.array(r.astype(mx.float32)), np.array(n.astype(mx.float32))
    diff = np.abs(rn - nn)
    ne = np.mean(diff > 0)
    mag = np.maximum(np.abs(rn), 1e-6)
    rel = diff / mag
    print("agreement: max|diff| %.3e  max rel %.3e  frac differing %.3e  frac rel>1e-2 %.3e  nan new %d ref %d" % (diff.max(), rel.max(), ne, np.mean(rel > 1e-2), int(np.isnan(nn).sum()), int(np.isnan(rn).sum())), flush=True)
    ok = (not np.isnan(nn).any()) and np.mean(rel > 1e-2) < 1e-3 and diff.max() < 0.05
    if not a.no_ref_time:
        tr, tr0 = timeit(ref, a.reps)
        print("tiled MLX path : %7.2f ms (min %.2f)" % (tr, tr0), flush=True)
    # kernel split + configuration sweep: logits alone, pv alone (fixed logits), over the same row chunks as the wrapper
    def split_time(tag):
        c = SP._prep(q, kv, kv2, split, idx, sink, scale)
        bounds = [(r0, min(r0 + SP._ROWS, m)) for r0 in range(0, m, SP._ROWS)]
        lgs = [SP.run_logits(c, r0, r1) for r0, r1 in bounds]
        mx.eval(*lgs)
        ta, _ = timeit(lambda: mx.concatenate([SP.run_logits(c, r0, r1) for r0, r1 in bounds], axis=0), a.reps)
        tb, _ = timeit(lambda: mx.concatenate([SP.run_pv(c, lg, r0, r1) for lg, (r0, r1) in zip(lgs, bounds)], axis=0), a.reps)
        print("  %-34s logits %6.2f ms | pv %6.2f ms | sum %6.2f ms (rows/launch %d)" % (tag, ta, tb, ta + tb, SP._ROWS), flush=True)
        return ta, tb

    split_time("default")
    if a.sweep2:
        for tag, la, pb, rws in [
            ("A dc=64 kc=64", dict(kc=64, dc=64), None, None), ("A dc=32 kc=64", dict(kc=64, dc=32), None, None), ("A dc=64 kc=32", dict(kc=32, dc=64), None, None),
            ("A dc=32 kc=32", dict(kc=32, dc=32), None, None), ("A dc=32 kc=128", dict(kc=128, dc=32), None, None), ("A dc=16 kc=64", dict(kc=64, dc=16), None, None),
            ("B kcb=32 sw=128", None, dict(kcb=32, sw=128), None), ("B kcb=16 sw=128", None, dict(kcb=16, sw=128), None), ("B kcb=8 sw=128", None, dict(kcb=8, sw=128), None),
            ("B kcb=32 sw=256", None, dict(kcb=32, sw=256), None), ("B kcb=16 sw=256", None, dict(kcb=16, sw=256), None), ("B kcb=16 sw=512", None, dict(kcb=16, sw=512), None),
            ("B kcb=16 sw=64", None, dict(kcb=16, sw=64), None),
            ("A dc=64 kc=64 sgn=8", dict(kc=64, dc=64, sgn=8), None, None), ("A dc=32 kc=64 sgn=8", dict(kc=64, dc=32, sgn=8), None, None), ("A dc=32 kc=128 sgn=8", dict(kc=128, dc=32, sgn=8), None, None),
            ("A dc=64 kc=128 sgn=8", dict(kc=128, dc=64, sgn=8), None, None), ("A dc=32 kc=64 sgn=16", dict(kc=128, dc=32, sgn=16), None, None),
            ("B kcb=32 sw=128 sgn=8", None, dict(kcb=32, sw=128, sgn=8), None), ("B kcb=16 sw=128 sgn=8", None, dict(kcb=16, sw=128, sgn=8), None), ("B kcb=32 sw=256 sgn=8", None, dict(kcb=32, sw=256, sgn=8), None),
            ("B kcb=16 sw=256 sgn=8", None, dict(kcb=16, sw=256, sgn=8), None), ("B kcb=32 sw=256 sgn=16", None, dict(kcb=32, sw=256, sgn=16), None),
        ]:
            SP.configure(logits=la or {}, pv=pb or {}, rows=rws or 256)
            try:
                split_time(tag)
            except Exception as e:  # noqa: BLE001
                print("  %-34s FAILED: %s" % (tag, str(e)[:160]), flush=True)
        SP.configure(logits={}, pv={}, rows=256)
    if a.sweep4:
        for tag, la, pb, rws in [
            ("defaults", None, None, None),
            ("A ablate nogather", dict(abl="nogather"), None, None), ("A ablate nommas", dict(abl="nommas"), None, None),
            ("B ablate nogather", None, dict(abl="nogather"), None), ("B ablate nommas", None, dict(abl="nommas"), None),
            ("A dc=64 kc=64 sgn=8", dict(kc=64, dc=64, sgn=8), None, None), ("A dc=32 kc=32 sgn=2", dict(kc=32, dc=32, sgn=2), None, None),
            ("A dc=16 kc=32", dict(kc=32, dc=16), None, None), ("A dc=32 kc=16 sgn=2", dict(kc=16, dc=32, sgn=2), None, None),
            ("B kcb=32 sw=128 sgn=4", None, dict(kcb=32, sw=128, sgn=4), None), ("B kcb=16 sw=128 sgn=8", None, dict(kcb=16, sw=128, sgn=8), None),
            ("B kcb=32 sw=256 sgn=16", None, dict(kcb=32, sw=256, sgn=16), None), ("B kcb=64 sw=256 sgn=16", None, dict(kcb=64, sw=256, sgn=16), None),
            ("B kcb=24 sw=128 sgn=8", None, dict(kcb=24, sw=128, sgn=8), None), ("B kcb=48 sw=128 sgn=8", None, dict(kcb=48, sw=128, sgn=8), None),
        ]:
            SP.configure(logits=la or {}, pv=pb or {}, rows=rws or 256)
            try:
                split_time(tag)
            except Exception as e:  # noqa: BLE001
                print("  %-34s FAILED: %s" % (tag, str(e)[:160]), flush=True)
        SP.configure(logits={}, pv={}, rows=256)
    if a.sweep:
        for tag, la, pb, rws in [
            ("rows/launch 128", None, None, 128), ("rows/launch 512", None, None, 512), ("rows/launch 1024", None, None, 1024), ("rows/launch 256", None, None, 256),
            ("A dc=64 kc=64", dict(kc=64, dc=64), None, None), ("A dc=64 kc=128", dict(kc=128, dc=64), None, None), ("A dc=128 kc=64 (default)", dict(kc=64, dc=128), None, None),
            ("A ablate nogather", dict(abl="nogather"), None, None), ("A ablate nommas", dict(abl="nommas"), None, None), ("A ablate both", dict(abl="nogather,nommas"), None, None),
            ("B kcb=32 sw=128", None, dict(kcb=32, sw=128), None), ("B kcb=64 sw=64", None, dict(kcb=64, sw=64), None), ("B kcb=128 sw=64", None, dict(kcb=128, sw=64), None),
            ("B ablate nogather", None, dict(abl="nogather"), None), ("B ablate nommas", None, dict(abl="nommas"), None), ("B ablate both", None, dict(abl="nogather,nommas"), None),
        ]:
            SP.configure(logits=la or {}, pv=pb or {}, rows=rws or 256)
            try:
                split_time(tag)
            except Exception as e:  # noqa: BLE001
                print("  %-34s FAILED: %s" % (tag, str(e)[:160]), flush=True)
        SP.configure(logits={}, pv={}, rows=256)
    tn, tn0 = timeit(new, a.reps)
    print("fused kernels  : %7.2f ms (min %.2f)" % (tn, tn0), flush=True)
    print("SPF_OK" if ok else "SPF_FAIL", flush=True)


if __name__ == "__main__":
    main()
