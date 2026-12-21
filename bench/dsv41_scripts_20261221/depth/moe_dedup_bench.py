#!/usr/bin/env python3
"""EXL3 MoE decode: stock A2/B2 vs the DEDUP kernels (EXL3_MOE_DEDUP) at the real DSv4.1 geometry. Runs ON a Studio (GPU), lane IDLE.

  PYTHONPATH=<mlx-lm checkout> <venv>/bin/python moe_dedup_bench.py [--k 3] [--experts 96] [--rows 4] [--iters 30]

Layer geometry as the engine builds it per TP rank: D=5120, hidden H=1152 (moe_inter_dim 2304 / 2), top-6, codebook mul1, activation silu_clamp. Trellis bits are random (the decode
ALU work does not depend on the data); E is smaller than 384 only to bound memory, the kernels index by expert id exactly as with 384.

1. CORRECTNESS: the dedup output must equal the stock output BIT FOR BIT for every row count 2..4 and every overlap pattern (none / partial / all rows the same experts / the same
   expert twice in non-adjacent rows).
2. TIME: median ms of one full layer call (rotation prep + A2 + B2) for several overlap levels; each level reports the distinct experts U of its index sets so it can be read
   against the measured U ~ 16.7 of 24 slots (code, 491K, adjacent-row overlap 31%).
"""
import argparse
import os
import statistics as st
import sys
import time

import mlx.core as mx
import numpy as np


def build(E, k, D=5120, H=1152, seed=0):
    from mlx_lm.models.exl3 import exl3_moe as M
    from mlx_lm.models.exl3.ref.codebook import CodebookMode
    in_tiles, gu_tiles, dn_tiles = D // 16, H // 16, D // 16
    P = k * 16
    mx.random.seed(seed)
    rnd = lambda shape: mx.random.randint(0, 65536, shape).astype(mx.uint16)          # noqa: E731
    sign = lambda shape: (mx.random.randint(0, 2, shape) * 2 - 1).astype(mx.float16)  # noqa: E731
    glu = M.EXL3SwitchGLU(
        gu_trellis=rnd((in_tiles, E * 2 * gu_tiles, P)), gu_suh=sign((E, 2, D)), gu_svh=sign((E, 2 * H)),
        dn_trellis=rnd((H // 16, E * dn_tiles, P)), dn_suh=sign((E, H)), dn_svh=sign((E, D)),
        k=k, cb=CodebookMode.MUL1, activation="silu_clamp")
    mx.eval(glu._gu_trellis, glu._gu_suh, glu._gu_svh, glu._dn_trellis, glu._dn_suh, glu._dn_svh)
    return M, glu


def make_sets(rng, E, rows, kk, p_reuse, n):
    """n index sets [rows, kk]: each row re-takes each of the previous row's experts with probability p_reuse, otherwise a fresh random one (distinct within a row)."""
    out = []
    for _ in range(n):
        sets = [list(rng.choice(E, kk, replace=False))]
        for _r in range(1, rows):
            prev = sets[-1]
            row = [e for e in prev if rng.random() < p_reuse]
            while len(row) < kk:
                e = int(rng.integers(E))
                if e not in row:
                    row.append(e)
            rng.shuffle(row)
            sets.append(row)
        out.append(np.array(sets, dtype=np.int32))
    return out


def time_fn(fn, sets, x, iters, warm=4):
    for i in range(warm):
        mx.eval(fn(x, mx.array(sets[i % len(sets)])))
    ts = []
    for i in range(iters):
        idx = mx.array(sets[i % len(sets)])
        mx.eval(idx)
        t0 = time.perf_counter()
        mx.eval(fn(x, idx))
        ts.append((time.perf_counter() - t0) * 1e3)
    return st.median(ts), min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--experts", type=int, default=96)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    M, glu = build(a.experts, a.k)
    print(f"mlx {mx.__version__} {mx.default_device()}  k={a.k} E={a.experts} D={glu.input_dims} H={glu.hidden_dims} A2_TILES={M._A2_TILES} DEDUP_NR={M._DEDUP_NR}", flush=True)
    rng = np.random.default_rng(1)
    kk = 6

    print("\n== correctness (bit-identical to the stock kernels)", flush=True)
    ok_all = True
    for R in (2, 3, 4):
        x = (mx.random.normal((R, glu.input_dims)) * 0.5).astype(mx.float16)
        cases = {"disjoint": make_sets(rng, a.experts, R, kk, 0.0, 3), "partial": make_sets(rng, a.experts, R, kk, 0.4, 3), "heavy": make_sets(rng, a.experts, R, kk, 0.8, 3)}
        same = np.tile(rng.choice(a.experts, kk, replace=False).astype(np.int32), (R, 1))
        cases["all-same"] = [same]
        nonadj = np.array([rng.choice(a.experts, kk, replace=False) for _ in range(R)], dtype=np.int32)
        nonadj[R - 1, 0] = nonadj[0, 0]                      # the same expert in the first and the last row only
        cases["non-adjacent"] = [nonadj]
        for name, sets in cases.items():
            for idx_np in sets:
                idx = mx.array(idx_np)
                ref = glu._decode_fused2(x, idx)
                got = glu._decode_fused2_dedup(x, idx)
                mx.eval(ref, got)
                same_bits = bool(mx.all(ref.view(mx.uint16) == got.view(mx.uint16)))
                U = len(np.unique(idx_np))
                if not same_bits:
                    ok_all = False
                    diff = int(mx.sum(ref.view(mx.uint16) != got.view(mx.uint16)))
                    print(f"  R={R} {name:12s} U={U:2d}: MISMATCH ({diff} of {ref.size} elements differ)", flush=True)
                else:
                    print(f"  R={R} {name:12s} U={U:2d}: identical", flush=True)
    print("CORRECTNESS:", "PASS" if ok_all else "FAIL", flush=True)
    if not ok_all:
        return 1

    print(f"\n== stock kernel cost vs slot count ({a.rows} rows, k experts per row, random distinct experts)", flush=True)
    x4 = (mx.random.normal((a.rows, glu.input_dims)) * 0.5).astype(mx.float16)
    base = None
    for k_ in (6, 5, 4, 3, 2):
        sets = make_sets(rng, a.experts, a.rows, k_, 0.0, 24)
        t = time_fn(glu._decode_fused2, sets, x4, a.iters)
        base = base or t[0]
        print(f"  k={k_} ({a.rows * k_:2d} slots): {t[0]:6.3f} ms  (-{base - t[0]:5.3f} ms vs 24 slots; x40 layers = -{40 * (base - t[0]):5.1f} ms/round)", flush=True)
    print(f"\n== time per layer call, {a.rows} rows x {kk} slots (median / min ms of {a.iters})", flush=True)
    x = (mx.random.normal((a.rows, glu.input_dims)) * 0.5).astype(mx.float16)
    for p in (0.0, 0.2, 0.31, 0.41, 0.6, 1.0):
        sets = make_sets(rng, a.experts, a.rows, kk, p, 24)
        U = st.mean(len(np.unique(s)) for s in sets)
        t_stock = time_fn(glu._decode_fused2, sets, x, a.iters)
        row = f"  reuse {p:4.2f} -> U={U:5.1f}/{a.rows * kk}: stock {t_stock[0]:6.3f}"
        for parts in ("a", "b", "ab"):
            M._DEDUP_PARTS = parts
            t_dd = time_fn(glu._decode_fused2_dedup, sets, x, a.iters)
            row += f" | dedup[{parts:2s}] {t_dd[0]:6.3f} ({100 * (1 - t_dd[0] / t_stock[0]):+5.1f}%)"
        M._DEDUP_PARTS = "ab"
        print(row, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())