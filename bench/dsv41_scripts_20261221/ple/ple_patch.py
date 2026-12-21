#!/usr/bin/env python3
"""Builds ple_storage_threaded.py from the INSTALLED mlx_vlm/models/qwen4_exp/ple_storage.py (string edits, every anchor must match exactly once) and the unified diff.

The patch reads the quantized n-gram (PLE) rows with os.preadv from a thread pool instead of faulting them through ~460 mmaps one at a time:
  * bit-identical row tensors (proved by --selftest on random ids over the whole 160M-row table, through _read_rows, _read_row and __call__)
  * one file descriptor per shard FILE (99 open descriptors instead of ~463; the lanes' soft limit is 256)
  * switched on by the manifest key `read_threads` or the environment variable PLE_READ_THREADS (>1); without either, behaviour is the stock one.
Nothing installed is touched; the lane picks the patched module up through sitecustomize.py (PYTHONPATH + PLE_THREADED_FILE set by lane_b.sh only).

  ple_patch.py --out DIR [--selftest VIEW_DIR]   (run with the lane's interpreter, ~/llm/current/bin/python)
"""
import argparse
import difflib
import importlib.util
import os
import sys

import numpy as np

INIT_PREAD = '''    def _init_pread_ranges(self, manifest, source_root):
        """read_threads > 1: explicit preads instead of one mmap per tensor per shard (about 400 file descriptors); one descriptor per distinct file."""
        starts, fds, offsets = [], [], []
        opened = {}
        expected_start = 0
        groups = self.row_width // self._group_size
        for entry in manifest["shards"]:
            start = int(entry["row_start"])
            count = int(entry["row_count"])
            if start != expected_start or count <= 0:
                raise ValueError("PLE shards must be positive, contiguous, and ordered")
            shard_fds, shard_offsets = [], []
            for name, expected_dtype in self._tensor_layout:
                tensor = entry[name]
                if tensor["dtype"] != expected_dtype:
                    raise ValueError(f"unexpected {name} dtype: {tensor['dtype']}")
                file_name = Path(tensor["file"])
                if file_name.is_absolute() or file_name.name != str(file_name):
                    raise ValueError("tensor files must be filenames under source_root")
                path = source_root / file_name
                offset = int(tensor["offset"])
                shape = tuple(int(dim) for dim in tensor["shape"])
                if shape[0] != count:
                    raise ValueError(f"{name} row count does not match shard")
                if offset < 0 or path.stat().st_size < offset + int(np.prod(shape)) * _DTYPES[expected_dtype].itemsize:
                    raise ValueError(f"{name} byte range exceeds {path}")
                width = self._packed_bytes // 4 if name == "weight" else groups
                if shape[1:] != (width,):
                    raise ValueError(f"{name} row width does not match the quantization layout")
                if path not in opened:
                    opened[path] = os.open(path, os.O_RDONLY)
                shard_fds.append(opened[path])
                shard_offsets.append(offset)
            starts.append(start)
            fds.append(shard_fds)
            offsets.append(shard_offsets)
            expected_start += count
        self._shards = []
        self.row_count = expected_start
        self._pread = {
            "starts": np.asarray(starts, dtype=np.int64),
            "fds": np.asarray(fds, dtype=np.int64),
            "offsets": np.asarray(offsets, dtype=np.int64),
            "row_bytes": [self._packed_bytes if name == "weight" else groups * _DTYPES[dtype].itemsize for name, dtype in self._tensor_layout],
            "dtypes": [_DTYPES[dtype] for _name, dtype in self._tensor_layout],
        }

    def _pread_rows(self, row_ids):
        """One tuple (weight, scales, biases) per row id, read with os.preadv from read_threads threads; the buffers are filled in place."""
        plan = self._pread
        ids = np.asarray(row_ids, dtype=np.int64)
        shard = np.searchsorted(plan["starts"], ids, side="right") - 1
        local = ids - plan["starts"][shard]
        count = len(ids)
        outputs = [np.empty((count, rb // dtype.itemsize), dtype=dtype) for rb, dtype in zip(plan["row_bytes"], plan["dtypes"])]
        raw = [out.view(np.uint8).reshape(count, -1) for out in outputs]
        targets = []
        for tensor_index, row_bytes in enumerate(plan["row_bytes"]):
            targets.append(
                (
                    plan["fds"][shard, tensor_index].tolist(),
                    (plan["offsets"][shard, tensor_index] + local * row_bytes).tolist(),
                    row_bytes,
                )
            )

        def work(span):
            low, high = span
            for tensor_index, (fds, offsets, row_bytes) in enumerate(targets):
                buffer = raw[tensor_index]
                for index in range(low, high):
                    if os.preadv(fds[index], [buffer[index]], offsets[index]) != row_bytes:
                        raise OSError("short read from the PLE table")

        step = max(1, -(-count // (self.read_threads * 4)))
        spans = [(low, min(low + step, count)) for low in range(0, count, step)]
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.read_threads)
        list(self._pool.map(work, spans))
        self._bytes += sum(out.nbytes for out in outputs)
        return list(zip(*outputs))

'''

EDITS = [
    ("from collections import OrderedDict\n", "from collections import OrderedDict\nfrom concurrent.futures import ThreadPoolExecutor\n"),
    ("    def __init__(self, manifest_path, *, cache_rows=None):\n        manifest_path = Path(manifest_path)\n", "    def __init__(self, manifest_path, *, cache_rows=None, read_threads=None):\n        manifest_path = Path(manifest_path)\n"),
    (
        '        self.quantization = manifest["quantization"]\n',
        '        self.quantization = manifest["quantization"]\n'
        "        # read_threads > 1 reads rows with os.preadv from a thread pool instead of faulting them through mmaps (manifest key or PLE_READ_THREADS)\n"
        '        self.read_threads = int(manifest.get("read_threads", os.environ.get("PLE_READ_THREADS", 0)) if read_threads is None else read_threads)\n'
        "        self._pool = None\n"
        "        self._pread = None\n",
    ),
    (
        "            self._init_safetensors_ranges(manifest, source_root)\n",
        "            if self.read_threads > 1:\n                self._init_pread_ranges(manifest, source_root)\n            else:\n                self._init_safetensors_ranges(manifest, source_root)\n",
    ),
    ("    def _read_row(self, row_id):\n", INIT_PREAD + "    def _read_row(self, row_id):\n"),
    (
        "        for start, end, arrays in self._shards:\n            if start <= row_id < end:\n",
        "        if self._pread is not None:\n            return self._pread_rows([row_id])[0]\n        for start, end, arrays in self._shards:\n            if start <= row_id < end:\n",
    ),
    (
        "        if missing_ids and self._interleaved is not None:\n            raw = np.array(self._interleaved[np.asarray(missing_ids)], copy=True)\n",
        "        if missing_ids and self._pread is not None:\n            loaded = self._pread_rows(missing_ids)\n        elif missing_ids and self._interleaved is not None:\n            raw = np.array(self._interleaved[np.asarray(missing_ids)], copy=True)\n",
    ),
]


def build(out_dir):
    import mlx_vlm.models.qwen4_exp.ple_storage as orig

    src = open(orig.__file__).read()
    new = src
    for old, rep in EDITS:
        assert new.count(old) == 1, f"edit anchor not found exactly once:\n{old[:120]}"
        new = new.replace(old, rep)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "ple_storage_threaded.py")
    open(path, "w").write(new)
    diff = "".join(difflib.unified_diff(src.splitlines(True), new.splitlines(True), "a/mlx_vlm/models/qwen4_exp/ple_storage.py", "b/mlx_vlm/models/qwen4_exp/ple_storage.py"))
    open(os.path.join(out_dir, "ple-threaded-gather.diff"), "w").write(diff)
    return orig, path, diff


def load_as_module(path, name="ple_storage_threaded"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def selftest(orig, thr, view):
    import mlx.core as mx

    manifest = os.path.join(view, "ple-store.json")
    base = orig.QuantizedMMapNGramEmbedding(manifest, cache_rows=0)
    rng = np.random.default_rng(3)
    ok = True
    for n in (7, 64, 5000, 40000):
        ids = np.unique(rng.integers(0, base.row_count, n))
        ref = base._read_rows(ids)
        for threads in (2, 4, 16, 32):
            got = thr.QuantizedMMapNGramEmbedding(manifest, cache_rows=0, read_threads=threads)._read_rows(ids)
            ok &= all(np.array_equal(r, g) and r.dtype == g.dtype and r.shape == g.shape for r, g in zip(ref, got))
    ok &= all(np.array_equal(a, b) for a, b in zip(base._read_row(12345), thr.QuantizedMMapNGramEmbedding(manifest, cache_rows=0, read_threads=8)._read_row(12345)))
    ids2 = rng.integers(0, base.row_count, (3, 50))
    ok &= bool(mx.array_equal(base(ids2), thr.QuantizedMMapNGramEmbedding(manifest, cache_rows=1000, read_threads=16)(ids2)).item())
    os.environ["PLE_READ_THREADS"] = "16"  # the env default must switch the pread path on without any kwarg
    env_t = thr.QuantizedMMapNGramEmbedding(manifest, cache_rows=0)
    ok &= env_t.read_threads == 16 and env_t._pread is not None
    del os.environ["PLE_READ_THREADS"]
    off = thr.QuantizedMMapNGramEmbedding(manifest, cache_rows=0)
    ok &= off.read_threads == 0 and off._pread is None  # without the switch it is the stock path
    print(f"SELFTEST {'PASS' if ok else 'FAIL'}: bit-identical rows (7..40,000 ids; 2/4/16/32 threads), _read_row, __call__, env switch, stock path when off")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--selftest", metavar="VIEW")
    a = ap.parse_args()
    orig, path, diff = build(os.path.expanduser(a.out))
    changed = sum(1 for ln in diff.splitlines() if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")))
    print(f"built {path}; diff {changed} changed lines")
    if a.selftest:
        return selftest(orig, load_as_module(path), os.path.expanduser(a.selftest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
