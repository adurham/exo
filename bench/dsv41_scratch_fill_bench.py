#!/usr/bin/env python3
"""Scratch fill (prefill staging) of ONE layer on a real layer of the 1214 checkpoint: time of fill_runs (slice updates of consecutive slots) and a byte check against the checkpoint.

  PYTHONPATH=<src>:<mlx-lm> python bench/dsv41_scratch_fill_bench.py --model ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw [--layer 3] [--rank 0] [--world 2] [--pool 226] [--reps 4]

The pool is filled with experts 0..pool-1; a chunk then needs ``resident`` of them plus ``fresh`` experts it does not hold. Reads come from the page cache after a first pass (nocache off), so the
timings are the staging work (host concatenation, array writes, GPU gather/scatter), not the SSD. The slots must hold exactly the checkpoint's bytes.
"""

from __future__ import annotations

import argparse
import os
import time

import mlx.core as mx
import numpy as np

from exo.worker.engines.mlx.dsv41.expert_pool import PooledExperts, ScratchExperts
from exo.worker.engines.mlx.dsv41.expert_source import ExpertSource

FIELDS = ("gate", "up", "down", "gu_suh", "gu_svh", "dn_suh", "dn_svh")


def timed(fn, reps):
    best, tot = 1e9, 0.0
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        dt = time.perf_counter() - t
        best, tot = min(best, dt), tot + dt
    return best, tot / reps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--pool", type=int, default=226)
    ap.add_argument("--reps", type=int, default=4)
    a = ap.parse_args()
    mx.set_default_device(mx.gpu)
    model = os.path.expanduser(a.model)
    with ExpertSource(model, rank=a.rank, world=a.world, nocache=False) as src:
        n = src.n_experts(a.layer)
        pool = PooledExperts(src, a.layer, a.pool)
        res = pool.cache.resolve(0, np.arange(a.pool))
        for i in range(0, len(res.misses), 48):
            pool.stage(res.misses[i : i + 48])
        scratch = ScratchExperts(src.geometry(a.layer), n)
        print(
            f"layer {a.layer} rank {a.rank}/{a.world}: pool {a.pool} slots, scratch {n} slots, expert {src.geometry(a.layer).rank_bytes / 2**20:.2f} MiB",
            flush=True,
        )
        ok = True
        for resident, fresh in ((138, 74), (100, 100), (226, 158), (30, 40)):
            experts = np.sort(
                np.concatenate([np.arange(resident), np.arange(a.pool, a.pool + fresh)])
            )
            scratch.fill_runs(pool, experts)  # warm the page cache and the kernels
            best, mean = timed(
                lambda experts=experts: scratch.fill_runs(pool, experts), a.reps
            )
            slots, _, _ = scratch.fill_runs(pool, experts)
            probe = range(0, len(experts), max(1, len(experts) // 12))
            same = all(
                np.array_equal(
                    scratch.slot_tensors(int(slots[j]))[f],
                    getattr(src.read(a.layer, int(experts[j])), f),
                )
                for j in probe
                for f in FIELDS
            )
            ok &= same
            print(
                f"resident {resident:3d} fresh {fresh:3d}: fill_runs best {best * 1e3:7.1f} ms mean {mean * 1e3:7.1f} | same bytes as the checkpoint {same}",
                flush=True,
            )
        print("RESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
