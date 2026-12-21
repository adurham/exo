#!/usr/bin/env python3
"""Does a decode-round KV pool write copy the whole pool? (runs ON a Studio, one small MLX process, stdlib + mlx)

The engine writes each closed compressor group into the shared pool with an in-place slice assignment (`lc.comp_kv[:bsz, g0:g0+g] = latents`) and, a few lines earlier in the same
round, takes a LAZY snapshot of the rows it is about to overwrite (`spec.snap` -> `mx.array(lc.comp_kv[:, g0:g1])`, deliberately not evaluated). A lazy node that still references the
old pool buffer makes the buffer non-donatable, so the slice update has to COPY the whole pool (cap x 512 bf16 = 512 MiB per ratio-1 layer at capacity 524,288).

  ~/repos/exo/.venv/bin/python donation_bench.py [--caps 65536,262144,524288] [--steps 12]

Prints, per capacity and variant: ms per step and the allocator's extra peak over the steps, max(peak - active_before, 0) (0 = nothing was allocated, every write donated the pool's buffer; a copy shows up as ~one pool, or two while the previous step's snapshot is still held).
"""
import argparse
import statistics as st
import time

import mlx.core as mx


def run(cap, steps, variant):
    d = 512
    lat = (mx.random.normal((1, 2, d))).astype(mx.bfloat16)
    pool = mx.zeros((1, cap, d), dtype=mx.bfloat16)
    mx.eval(pool, lat)
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()          # the peak restarts at 0 and is raised by the next allocation
    ts = []
    held = []
    for i in range(steps):
        g0 = 1000 + 2 * i
        t0 = time.perf_counter()
        snap = None
        if variant in ("lazy_snapshot", "lazy_snapshot_eval_after"):
            snap = mx.array(pool[:, g0:g0 + 2])          # lazy copy node holding a reference to the current pool buffer
        pool[:, g0:g0 + 2] = lat                         # the in-place write
        mx.eval(pool)                                    # the round's eval
        if variant == "lazy_snapshot_eval_after":
            mx.eval(snap)                                # a rollback would evaluate it after the verify
        elif variant == "snapshot_eval_before":
            snap = mx.array(pool[:, g0:g0 + 2])          # (taken and evaluated BEFORE the write below)
        ts.append(1000 * (time.perf_counter() - t0))
        held.append(snap)
        held = held[-1:]
    peak = max(mx.get_peak_memory() - base, 0) / 2 ** 20     # 0 = nothing was allocated (every write donated)
    return st.median(ts), peak


def run_eval_before(cap, steps):
    d = 512
    lat = (mx.random.normal((1, 2, d))).astype(mx.bfloat16)
    pool = mx.zeros((1, cap, d), dtype=mx.bfloat16)
    mx.eval(pool, lat)
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    ts = []
    for i in range(steps):
        g0 = 1000 + 2 * i
        t0 = time.perf_counter()
        snap = mx.array(pool[:, g0:g0 + 2])
        mx.eval(snap)                                    # the snapshot is evaluated BEFORE the write: no lazy reference survives
        pool[:, g0:g0 + 2] = lat
        mx.eval(pool)
        ts.append(1000 * (time.perf_counter() - t0))
    return st.median(ts), max(mx.get_peak_memory() - base, 0) / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="65536,262144,524288")
    ap.add_argument("--steps", type=int, default=12)
    a = ap.parse_args()
    print(f"mlx {mx.__version__}")
    for cap in [int(x) for x in a.caps.split(",")]:
        pool_mib = cap * 512 * 2 / 2 ** 20
        for variant in ("no_snapshot", "lazy_snapshot", "lazy_snapshot_eval_after"):
            ms, peak = run(cap, a.steps, variant)
            print(f"cap {cap:>7} (pool {pool_mib:6.0f} MiB)  {variant:26} {ms:8.2f} ms/step   peak growth {peak:8.1f} MiB")
        ms, peak = run_eval_before(cap, a.steps)
        print(f"cap {cap:>7} (pool {pool_mib:6.0f} MiB)  {'snapshot_eval_before_write':26} {ms:8.2f} ms/step   peak growth {peak:8.1f} MiB")


if __name__ == "__main__":
    main()
