#!/usr/bin/env python3
"""How fast can whole experts of the 1214 EXL3 checkpoint be read from this Mac's SSD, cold (a Mac Studio; no MLX needed).

  <python> bench/dsv41_expert_read_speed.py --model ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw [--layers 30,31,32,33,34,35] [--experts 64]

Each configuration (threads, F_NOCACHE on/off) reads --experts DIFFERENT experts of its OWN layer, so no configuration can be served by pages another one just read;
pick layers the machine has not touched lately. Reports ms per expert and GB/s of bytes actually requested (aligned reads pad to 16 KiB). A result far above the SSD's
5-6 GB/s means the pages were already cached, not that the disk is fast.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from exo.worker.engines.mlx.dsv41.expert_source import ExpertSource


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default="30,31,32,33,34,35")
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--world", type=int, default=2)
    a = ap.parse_args()
    model = os.path.expanduser(a.model)
    layers = [int(x) for x in a.layers.split(",")]
    configs = [(1, True), (4, True), (8, True), (16, True), (4, False), (1, False)]
    res = []
    for (threads, nocache), layer in zip(configs, layers, strict=False):
        with ExpertSource(model, rank=0, world=a.world, nocache=nocache) as src:
            ids = list(range(a.experts))
            t = time.perf_counter()
            if threads == 1:
                for e in ids:
                    src.read(layer, e)
            else:
                with ThreadPoolExecutor(threads) as ex:
                    list(
                        ex.map(lambda e, src=src, layer=layer: src.read(layer, e), ids)
                    )
            dt = time.perf_counter() - t
            row = {
                "layer": layer,
                "threads": threads,
                "nocache": nocache,
                "experts": len(ids),
                "ms_per_expert": round(1e3 * dt / len(ids), 3),
                "GB_per_s": round(src.bytes_read / dt / 1e9, 2),
                "MiB_per_read": round(src.bytes_read / src.reads / 2**20, 2),
            }
            res.append(row)
            print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
