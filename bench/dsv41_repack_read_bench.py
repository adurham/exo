"""What does one pool miss cost through ``ExpertSource.read`` with and without the per-rank repack? (real checkpoint, F_NOCACHE, random experts of the repacked layers)

Same call the pool makes (read one expert, already cut to the rank), timed per call: median and p90 in ms, and the bytes each read pulled from the SSD.

    python bench/dsv41_repack_read_bench.py --model-dir ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw --repack ~/dsv41-repack --rank 0 --world 2 [--n 400]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from exo.worker.engines.mlx.dsv41.expert_source import ExpertSource  # noqa: E402


def run(
    src: ExpertSource, picks: list[tuple[int, int]]
) -> tuple[float, float, float, float]:
    lat = []
    b0 = src.bytes_read
    t_all = time.perf_counter()
    for layer, e in picks:
        t0 = time.perf_counter()
        src.read(layer, e)
        lat.append(time.perf_counter() - t0)
    wall = time.perf_counter() - t_all
    lat.sort()
    return (
        statistics.median(lat) * 1e3,
        lat[int(len(lat) * 0.9)] * 1e3,
        (src.bytes_read - b0) / len(picks) / 2**20,
        (src.bytes_read - b0) / wall / 1e9,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--repack", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    manifest = json.loads(
        (Path(os.path.expanduser(a.repack)) / "manifest.json").read_text()
    )
    repacked = sorted(int(k) for k in manifest["layers"])
    rng = random.Random(7)
    with (
        ExpertSource(a.model_dir, rank=a.rank, world=a.world) as plain,
        ExpertSource(
            a.model_dir,
            rank=a.rank,
            world=a.world,
            repack_dir=a.repack,
            repack_strict=True,
        ) as packed,
    ):
        # the checkpoint side reads 3-bit layers the repack does NOT cover: a checkpoint read of a layer the build just compared is served from memory, which flatters it
        three_bit = [layer for layer in plain.layers if not 18 <= layer <= 22]
        sides = (
            ("checkpoint", plain, [x for x in three_bit if x not in repacked]),
            ("repack    ", packed, [x for x in three_bit if x in repacked]),
        )
        print(
            f"rank {a.rank} of {a.world}; {a.n} random reads per side per round, F_NOCACHE; "
            f"checkpoint layers {sides[0][2][0]}..{sides[0][2][-1]}, repack layers {sides[1][2]}"
        )
        for rep in range(
            4
        ):  # alternate so neither side owns a warm or cold stretch of the SSD
            for name, src, pool in sides:
                picks = [
                    (rng.choice(pool), rng.randrange(plain.n_experts(pool[0])))
                    for _ in range(a.n)
                ]
                med, p90, mib, gbps = run(src, picks)
                print(
                    f"round {rep} {name}: median {med:5.2f} ms  p90 {p90:5.2f} ms  {mib:5.2f} MiB/read  {gbps:4.2f} GB/s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
