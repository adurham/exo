#!/usr/bin/env python3
"""Read-only: how one MoE layer's experts are laid out inside an EXL3 shard (header only, no tensor bytes are read).
  expert_layout_peek.py CHECKPOINT_DIR [layer=3]
Prints, for expert 0 and a few others: tensor shapes/dtypes, whether the 12 tensors of an expert sit in ONE contiguous byte range, that range's size, and
whether consecutive experts are adjacent in the file (the layout a single pread per expert needs)."""
import json
import os
import struct
import sys

ck = os.path.expanduser(sys.argv[1])
layer = int(sys.argv[2]) if len(sys.argv) > 2 else 3
idx = json.load(open(f"{ck}/model.safetensors.index.json"))["weight_map"]
pre = f"layers.{layer}.ffn.experts."
shard = idx[pre + "0.w1.trellis"]
with open(f"{ck}/{shard}", "rb") as f:
    (n,) = struct.unpack("<Q", f.read(8))
    hdr = json.loads(f.read(n))
base = 8 + n
print(f"{shard}: header {n} bytes, data starts at {base}")
e0 = {k: v for k, v in hdr.items() if k.startswith(pre + "0.")}
for k in sorted(e0, key=lambda k: e0[k]["data_offsets"][0]):
    v = e0[k]
    print(f"  {k[len(pre):]:18} {v['dtype']:5} {str(v['shape']):22} offsets {v['data_offsets']}  {v['data_offsets'][1] - v['data_offsets'][0]:>10} B")

spans = {}
for k, v in hdr.items():
    if k.startswith(pre) and k != "__metadata__":
        e = int(k[len(pre):].split(".", 1)[0])
        lo, hi = v["data_offsets"]
        a = spans.setdefault(e, [lo, hi, 0, 0])
        a[0], a[1] = min(a[0], lo), max(a[1], hi)
        a[2] += hi - lo
        a[3] += 1
print(f"\nexperts in this layer: {len(spans)}; tensors per expert: {sorted({a[3] for a in spans.values()})}")
sizes = sorted({a[2] for a in spans.values()})
print(f"bytes of tensor data per expert: min {sizes[0]:,} max {sizes[-1]:,} (distinct {len(sizes)}); MiB {sizes[0] / 2**20:.2f}-{sizes[-1] / 2**20:.2f}")
holes = [e for e, a in spans.items() if a[1] - a[0] != a[2]]
print(f"experts whose 12 tensors are NOT one contiguous range: {len(holes)} of {len(spans)}")
order = sorted(spans, key=lambda e: spans[e][0])
adj = sum(1 for a, b in zip(order, order[1:]) if spans[a][1] == spans[b][0])
print(f"adjacent expert pairs in file order: {adj} of {len(order) - 1}; file order of the first 12 experts by id: {order[:12]}")
print(f"layer span in the shard: {spans[order[0]][0]:,} .. {spans[order[-1]][1]:,} ({(spans[order[-1]][1] - spans[order[0]][0]) / 2**30:.2f} GiB)")
