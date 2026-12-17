#!/usr/bin/env python3
"""The pooled experts on ONE real layer of the 1214 EXL3 checkpoint, against the real full stack (a Mac Studio, the exo venv; ~5 GiB of memory, ~1 min).

  PYTHONPATH=<checkout>/src:<checkout>/mlx-lm  <venv>/bin/python bench/dsv41_pool_real_layer.py --model ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
        [--layer 3] [--rank 0] [--world 2] [--slots 226] [--calls 300] [--out result.json]

1. builds the real full stack of the layer with mlx_lm's own loader (384 experts, this rank's cut: ~2.4 GiB) and a pool of --slots slots over the same checkpoint;
2. replays --calls router-like decode calls (1 row, top-6, Zipf-skewed with a slowly drifting hot set) and a few speculative-verify calls (4-8 rows) through both and
   requires BIT-IDENTICAL outputs, while timing the pieces: SSD read of a miss (uncached, aligned), writing it into the pool, the expert kernels on the pool and on
   the full stack;
3. measures the raw uncached read speed of whole experts, sequential and with a few threads.

The router is synthetic here (the point is the mechanism and its costs at the real dimensions, not the miss rate: that is the tap study's job).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np


def zipf_router(rng: np.random.Generator, n: int, a: float):
    order = rng.permutation(n)
    p = 1.0 / np.arange(1, n + 1) ** a
    p /= p.sum()

    def draw(rows: int, topk: int = 6) -> np.ndarray:
        nonlocal order
        if (
            rng.random() < 0.05
        ):  # the hot set drifts: swap a few popular experts with random ones
            for _ in range(3):
                i, j = int(rng.integers(0, n // 3)), int(rng.integers(0, n))
                order[i], order[j] = order[j], order[i]
        out = np.empty((rows, topk), np.int64)
        for r in range(rows):
            out[r] = order[rng.choice(n, topk, replace=False, p=p)]
        return out[None]

    return draw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--slots", type=int, default=226)
    ap.add_argument("--calls", type=int, default=300)
    ap.add_argument("--zipf", type=float, default=0.9)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model = os.path.expanduser(a.model)

    from mlx_lm.models.exl3.loader import Exl3Checkpoint, load_experts

    from exo.worker.engines.mlx.dsv41.expert_pool import PooledExperts
    from exo.worker.engines.mlx.dsv41.expert_source import ExpertSource

    mx.set_default_device(mx.gpu)
    t0 = time.perf_counter()
    with Exl3Checkpoint(model) as ck:
        full = load_experts(ck, a.layer, rank=a.rank, world=a.world)
    mx.eval(full._gu_trellis, full._dn_trellis)
    print(
        f"full stack built in {time.perf_counter() - t0:.1f} s; active memory {mx.get_active_memory() / 2**30:.2f} GiB",
        flush=True,
    )

    src = ExpertSource(model, rank=a.rank, world=a.world, nocache=True)
    g = src.geometry(a.layer)
    print(
        f"layer {a.layer}: {src.n_experts(a.layer)} experts, in_tiles {g.in_tiles}, gu_tiles {g.gu_tiles}, packed {g.packed} (k={g.packed * 16 // 256}); "
        f"rank {a.rank}/{a.world} slot = {g.rank_bytes / 2**20:.2f} MiB; pool of {a.slots} slots = {a.slots * g.rank_bytes / 2**30:.2f} GiB "
        f"({100 * a.slots / src.n_experts(a.layer):.0f}% of the layer)",
        flush=True,
    )
    pooled = PooledExperts(src, a.layer, a.slots, protected_share=0.7)
    rng = np.random.default_rng(1)
    draw = zipf_router(rng, src.n_experts(a.layer), a.zipf)

    rows_plan = [1] * a.calls + [4, 6, 8] * 8
    rng.shuffle(rows_plan)
    rec = []  # (rows, misses, read_ms, write_ms, pooled_kernel_ms, full_kernel_ms)
    bad = 0
    for i, rows in enumerate(rows_plan):
        idx = draw(rows)
        x = mx.array(rng.standard_normal((1, rows, g.hidden)).astype(np.float16))
        mi = mx.array(idx.astype(np.int32))
        r0, w0, m0 = pooled.stats.read_s, pooled.stats.write_s, pooled.stats.misses
        slots, _ = pooled.resolve(
            mi
        )  # host sync + resolve + the staging, timed separately below
        t1 = time.perf_counter()
        yp = pooled.switch(x, mx.array(slots.astype(np.int32)))
        mx.eval(yp)
        t2 = time.perf_counter()
        yf = full(x, mi)
        mx.eval(yf)
        t3 = time.perf_counter()
        if not bool(mx.array_equal(yp, yf).item()):
            bad += 1
            print(f"MISMATCH at call {i} rows {rows}", flush=True)
        if i >= 30:  # skip the first calls: kernel compilation, cold pool
            rec.append(
                (
                    rows,
                    pooled.stats.misses - m0,
                    1e3 * (pooled.stats.read_s - r0),
                    1e3 * (pooled.stats.write_s - w0),
                    1e3 * (t2 - t1),
                    1e3 * (t3 - t2),
                )
            )
    r = np.array(rec)
    dec, ver = r[r[:, 0] == 1], r[r[:, 0] > 1]
    st = pooled.cache
    out = {
        "layer": a.layer,
        "rank": a.rank,
        "world": a.world,
        "slots": a.slots,
        "experts": src.n_experts(a.layer),
        "calls": len(rows_plan),
        "mismatches": bad,
        "hits": st.hits,
        "misses": st.misses,
        "evictions": st.evictions,
        "miss_rate": st.misses / max(1, st.hits + st.misses),
        "decode": {
            "calls": len(dec),
            "misses_per_call": float(dec[:, 1].mean()),
            "read_ms_per_miss": float(dec[:, 2].sum() / max(1, dec[:, 1].sum())),
            "write_ms_per_miss": float(dec[:, 3].sum() / max(1, dec[:, 1].sum())),
            "pooled_kernel_ms": float(np.median(dec[:, 4])),
            "full_kernel_ms": float(np.median(dec[:, 5])),
        },
        "verify": {
            "calls": len(ver),
            "pooled_kernel_ms": float(np.median(ver[:, 4])),
            "full_kernel_ms": float(np.median(ver[:, 5])),
            "misses_per_call": float(ver[:, 1].mean()),
        },
        "bytes_read_per_miss": pooled.stats.bytes_read / max(1, pooled.stats.misses),
    }
    print(json.dumps(out, indent=1), flush=True)

    # raw uncached read speed of whole experts (what a miss costs on the SSD side), sequential and threaded; experts the replay did not touch
    cold = [e for e in range(src.n_experts(a.layer)) if (0, e) not in pooled.cache][:64]
    speeds = {}
    for threads in (1, 4, 8):
        sub = cold[:32] if threads == 1 else cold[:64]
        s0 = src.bytes_read
        t = time.perf_counter()
        if threads == 1:
            for e in sub:
                src.read(a.layer, e)
        else:
            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(lambda e: src.read(a.layer, e), sub))
        dt = time.perf_counter() - t
        speeds[threads] = {
            "experts": len(sub),
            "ms_per_expert": 1e3 * dt / len(sub),
            "GB_per_s": (src.bytes_read - s0) / dt / 1e9,
        }
        cold = cold[
            ::-1
        ]  # different experts for the next round: no page cache anyway (F_NOCACHE), but keep the SSD honest
    print("raw read speed:", json.dumps(speeds), flush=True)
    out["read_speed"] = speeds
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
