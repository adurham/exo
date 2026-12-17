#!/usr/bin/env python3
"""Read-only (shard headers only): do all 40 layers of the EXL3 checkpoint share one expert geometry (tiles, packed words = bit width)?
expert_geometry_all_layers.py CHECKPOINT_DIR"""

import collections
import json
import os
import re
import struct
import sys

ck = os.path.expanduser(sys.argv[1])
with open(f"{ck}/model.safetensors.index.json") as f:
    idx = json.load(f)["weight_map"]
layers = sorted(
    {
        int(m.group(1))
        for k in idx
        if (m := re.match(r"^layers\.(\d+)\.ffn\.experts\.0\.w1\.trellis$", k))
    }
)
hdrs = {}
rows = []
for layer in layers:
    fn = idx[f"layers.{layer}.ffn.experts.0.w1.trellis"]
    if fn not in hdrs:
        with open(f"{ck}/{fn}", "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdrs[fn] = json.loads(f.read(n))
    h = hdrs[fn]
    w1 = h[f"layers.{layer}.ffn.experts.0.w1.trellis"]["shape"]
    w2 = h[f"layers.{layer}.ffn.experts.0.w2.trellis"]["shape"]
    n_exp = len(
        {
            k.split(".")[4]
            for k in h
            if k.startswith(f"layers.{layer}.ffn.experts.")
            and k.endswith(".w1.trellis")
        }
    )
    rows.append((layer, tuple(w1), tuple(w2), n_exp, fn))
geoms = collections.Counter((r[1], r[2], r[3]) for r in rows)
print(f"{len(rows)} layers with routed experts: {layers[0]}..{layers[-1]}")
for g, c in geoms.items():
    print(
        f"  {c:>2} layers: w1 {g[0]} w2 {g[1]} experts {g[2]}  (k = {g[0][2] * 16 // 256} bits)"
    )
print(
    "layers whose geometry differs from layer",
    rows[0][0],
    ":",
    [r[0] for r in rows if (r[1], r[2], r[3]) != (rows[0][1], rows[0][2], rows[0][3])]
    or "none",
)
print("shards by layer:", {r[0]: r[4].split("-")[1] for r in rows[:6]}, "...")
