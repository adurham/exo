#!/usr/bin/env python3
"""Independent check of an offload view's n-gram rows. Runs on a Studio with the lane's interpreter, ~0.5 GiB, safe beside a live lane.

  plewin_pleverify.py VIEW_DIR [ROWS_PER_SHARD=300]

The rows returned by the table (the fork's stock mmap path AND the patched pread path) must equal mx.dequantize() of the same rows taken directly from the
checkpoint tensors, which are located BY NAME in the safetensors headers of the view directory (not through the manifest the loaders use). Compared exactly
(bf16 bit patterns). Shards checked: first, last and 6 random ones. Prints PASS/FAIL per path.
"""
import importlib.util
import json
import os
import re
import struct
import sys

import mlx.core as mx
import numpy as np

view = os.path.expanduser(sys.argv[1])
n_per = int(sys.argv[2]) if len(sys.argv) > 2 else 300
D = os.path.expanduser("~/llm/offload-view")

import mlx_vlm.models.qwen4_exp.ple_storage as stock  # noqa: E402

spec = importlib.util.spec_from_file_location("ple_storage_threaded", f"{D}/ple_storage_threaded.py")
patched = importlib.util.module_from_spec(spec)
sys.modules["ple_storage_threaded"] = patched
spec.loader.exec_module(patched)

man = json.load(open(f"{view}/ple-store.json"))
bits, gs = int(man["quantization"]["bits"]), int(man["quantization"]["group_size"])
row_width = int(man["row_width"])

# every tensor of the n-gram shards, located by NAME in the headers of the shard files present in the view directory
pat = re.compile(r"ngram_embedding\.shards\.(\d+)\.(weight|scales|biases)$")
found = {}
for fn in sorted(os.listdir(view)):
    if not fn.endswith(".safetensors"):
        continue
    with open(f"{view}/{fn}", "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        header = json.loads(h.read(n))
    for key, v in header.items():
        m = pat.search(key) if key != "__metadata__" else None
        if m:
            found[(int(m.group(1)), m.group(2))] = (f"{view}/{fn}", v["dtype"], v["shape"], 8 + n + v["data_offsets"][0])
n_shards = 1 + max(i for i, _ in found)
print(f"view {view}: {bits}-bit, group {gs}, row width {row_width}; {len(found)} n-gram tensors found by name in {n_shards} shards", flush=True)
assert len(man["shards"]) == n_shards, (len(man["shards"]), n_shards)

DT = {"U32": np.dtype("<u4"), "BF16": np.dtype("<u2")}


def read_rows(i, name, local):
    path, dtype, shape, off = found[(i, name)]
    arr = np.memmap(path, dtype=DT[dtype], mode="r", offset=off, shape=tuple(shape))
    return np.array(arr[local])


def to_bf16(raw_u16):
    return mx.array((raw_u16.astype(np.uint32) << 16).view(np.float32)).astype(mx.bfloat16)


rng = np.random.default_rng(11)
shards = sorted({0, n_shards - 1, *[int(x) for x in rng.integers(1, n_shards - 1, 6)]})
stock_t = stock.QuantizedMMapNGramEmbedding(f"{view}/ple-store.json", cache_rows=0)
patched_t = patched.QuantizedMMapNGramEmbedding(f"{view}/ple-store.json", cache_rows=0, read_threads=16)
ok = {"stock mmap path": True, "patched pread path": True}
checked = 0
for i in shards:
    start, count = int(man["shards"][i]["row_start"]), int(man["shards"][i]["row_count"])
    local = np.unique(rng.integers(0, count, n_per))
    w = mx.array(read_rows(i, "weight", local))
    s = to_bf16(read_rows(i, "scales", local))
    b = to_bf16(read_rows(i, "biases", local))
    want = mx.dequantize(w, s, b, group_size=gs, bits=bits)
    ids = (start + local).astype(np.int64)
    for name, table in (("stock mmap path", stock_t), ("patched pread path", patched_t)):
        got = table(ids)
        same = bool(mx.array_equal(want, got).item()) and got.dtype == want.dtype and got.shape == want.shape
        if not same:
            diff = mx.abs(want.astype(mx.float32) - got.astype(mx.float32))
            print(f"  MISMATCH shard {i} {name}: max abs diff {float(mx.max(diff).item()):.6f}, {int((diff > 0).sum().item())} of {diff.size} values differ", flush=True)
        ok[name] &= same
    checked += len(local)
print(f"shards {shards}: {checked} rows each through two table paths")
for name, v in ok.items():
    print(f"  {name:20} {'PASS (identical to dequantize of the raw checkpoint rows)' if v else 'FAIL'}")
sys.exit(0 if all(ok.values()) else 1)
