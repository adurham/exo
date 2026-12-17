#!/usr/bin/env python3
"""Build two real MoE layers of the 1214 checkpoint with STREAMED experts through the loader hook, and run their MoE blocks against the all-resident experts (a Mac Studio).

  PYTHONPATH=<checkout>/src:<mlx-lm with EXPERTS_FACTORY>  <exo venv>/bin/python bench/dsv41_stream_build_smoke.py --model ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
        [--layers 3,4] [--rank 0] [--world 2] [--slots 226] [--calls 40]

``exl3_build.build_model(layers=...)`` is the loader's own entry; EXO_DSV41_STREAM_SLOTS (here --slots) switches the routed experts to ``PooledExperts`` through
``expert_stream.streamed_experts``. Then for each layer the block's real ``MoE`` module (router, routed experts, shared expert, combine) runs on random hidden
states once with the streamed experts and once with the stock stacked experts of the same rank, and the outputs must be bit-identical. Reports how long the build took
(no 100 GB read) and the pool statistics.
"""

from __future__ import annotations

import argparse
import os
import time

import mlx.core as mx
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default="3,4")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--slots", type=int, default=226)
    ap.add_argument("--calls", type=int, default=40)
    a = ap.parse_args()
    model_dir = os.path.expanduser(a.model)
    layers = [int(x) for x in a.layers.split(",")]

    from mlx_lm.models.deepseek_v41 import exl3_build
    from mlx_lm.models.exl3.loader import Exl3Checkpoint, load_experts

    from exo.worker.engines.mlx.dsv41.expert_stream import (
        collect_stream_stats,
        streamed_experts,
    )

    mx.set_default_device(mx.gpu)
    env = {"EXO_DSV41_STREAM_SLOTS": str(a.slots)}
    t0 = time.perf_counter()
    with streamed_experts(exl3_build, model_dir, env) as slots:
        assert slots == a.slots
        model, report = exl3_build.build_model(
            model_dir, layers=layers, rank=a.rank, world=a.world, group=None
        )
    print(
        f"built layers {sorted(report['layers'])} with {slots} streamed slots in {time.perf_counter() - t0:.1f} s; active memory {mx.get_active_memory() / 2**30:.2f} GiB",
        flush=True,
    )
    assert exl3_build.EXPERTS_FACTORY is None, (
        "the hook must be restored after the build"
    )

    rng = np.random.default_rng(5)
    bad = 0
    for layer, blk in zip(
        layers, model.layers, strict=True
    ):  # a layer subset keeps only the built layers, in order
        streamed = blk.ffn.experts
        pooled = streamed._sg
        with Exl3Checkpoint(model_dir) as ck:
            stock = exl3_build.Exl3Experts(
                load_experts(ck, layer, rank=a.rank, world=a.world)
            )
        dim = blk.ffn.dim
        for i in range(a.calls):
            rows = 1 if i % 5 else 4
            x = mx.array(rng.standard_normal((1, rows, dim)).astype(np.float16))
            y_stream = blk.ffn(x)
            mx.eval(y_stream)
            blk.ffn.experts = stock
            y_stock = blk.ffn(x)
            mx.eval(y_stock)
            blk.ffn.experts = streamed
            if not bool(mx.array_equal(y_stream, y_stock).item()):
                bad += 1
                print(f"MISMATCH layer {layer} call {i}", flush=True)
        print(
            f"layer {layer}: {a.calls} MoE calls, {pooled.cache.misses} misses, {pooled.cache.hits} hits, {pooled.cache.evictions} evictions; mismatches so far {bad}",
            flush=True,
        )
    print("stats:", collect_stream_stats(model), flush=True)
    print("RESULT:", "PASS (bit-identical)" if not bad else f"FAIL ({bad} mismatches)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
