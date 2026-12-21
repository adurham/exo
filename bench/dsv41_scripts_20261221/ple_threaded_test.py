#!/usr/bin/env python3
"""A pread-based threaded gather for the fork's PLE row store: patch, bit-identity proof, end-to-end timing. Runs on a Studio with the lane's interpreter.

Why pread and not threads over the memmap: a first version spread np.take over a thread pool and got SLOWER with more threads (1.0 s serial -> 4.0 s at 16
threads -> 8.2 s at 32 per 2,048-token chunk): concurrent page faults on one memory map contend on macOS. Explicit pread() calls scale (cold 16 KiB reads:
86 us each at queue depth 1, 6-7 us per read at 16-32 threads), so the patch reads rows with os.preadv into preallocated buffers. It also needs one file
descriptor per distinct shard FILE instead of one mmap (descriptor) per tensor per shard (~400 against the lanes' 256 soft limit).

1. builds ple_storage_threaded.py from the INSTALLED mlx_vlm/models/qwen4_exp/ple_storage.py (string edits, each anchor must match exactly once) and writes the
   unified diff next to it (ple-threaded-gather.diff). Nothing installed is touched. The manifest key (or kwarg) `read_threads` > 1 switches it on.
2. proves the pread _read_rows returns BIT-IDENTICAL row tensors to the original on random id sets over the whole 160M-row table, and through __call__.
3. times original vs patched _read_rows on real chunks, each configuration on its OWN region of the corpus so none reads rows another one warmed.

  ple_threaded_test.py --view ~/llm/offload-view/qwen4-oQ8e-ple --corpus corpus.jsonl
"""
import argparse
import difflib
import importlib.util
import json
import os
import statistics as st
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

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
        '        # read_threads > 1 reads rows with os.preadv from a thread pool instead of faulting them through mmaps (the manifest may carry the key)\n'
        '        self.read_threads = int(manifest.get("read_threads", 0) if read_threads is None else read_threads)\n'
        '        self._pool = None\n'
        '        self._pread = None\n',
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


def build_patched(out_dir):
    import mlx_vlm.models.qwen4_exp.ple_storage as orig

    src = open(orig.__file__).read()
    new = src
    for old, rep in EDITS:
        assert new.count(old) == 1, f"edit anchor not found exactly once:\n{old[:120]}"
        new = new.replace(old, rep)
    path = os.path.join(out_dir, "ple_storage_threaded.py")
    open(path, "w").write(new)
    diff = "".join(difflib.unified_diff(src.splitlines(True), new.splitlines(True), "a/mlx_vlm/models/qwen4_exp/ple_storage.py", "b/mlx_vlm/models/qwen4_exp/ple_storage.py"))
    open(os.path.join(out_dir, "ple-threaded-gather.diff"), "w").write(diff)
    spec = importlib.util.spec_from_file_location("ple_storage_threaded", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ple_storage_threaded"] = mod
    spec.loader.exec_module(mod)
    return orig, mod, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--decode-steps", type=int, default=30)
    ap.add_argument("--threads", default="16,32")
    ap.add_argument("--base", type=int, default=40000, help="first token of the first configuration's region; use a base no earlier run touched, pages stay cached across runs")
    ap.add_argument("--stride", type=int, default=70000)
    ap.add_argument("--out")
    a = ap.parse_args()
    view = os.path.expanduser(a.view)
    sys.path.insert(0, HERE)
    orig, thr, diff = build_patched(HERE)
    print(f"patched module built; diff has {sum(1 for ln in diff.splitlines() if ln.startswith(('+', '-')) and not ln.startswith(('+++', '---')))} changed lines", flush=True)
    manifest = f"{view}/ple-store.json"

    # ---- 2. bit identity on random id sets over the whole table, and through __call__
    base = orig.QuantizedMMapNGramEmbedding(manifest, cache_rows=0)
    rng = np.random.default_rng(3)
    ok = True
    for n in (7, 64, 5000, 40000):
        ids = np.unique(rng.integers(0, base.row_count, n))
        ref = base._read_rows(ids)
        for T in (2, 4, 16, 32):
            t = thr.QuantizedMMapNGramEmbedding(manifest, cache_rows=0, read_threads=T)
            got = t._read_rows(ids)
            same = all(np.array_equal(r, g) and r.dtype == g.dtype and r.shape == g.shape for r, g in zip(ref, got))
            ok &= same
            if not same:
                print(f"  MISMATCH n={n} threads={T}", flush=True)
    single = thr.QuantizedMMapNGramEmbedding(manifest, cache_rows=0, read_threads=8)._read_row(12345)
    ok &= all(np.array_equal(a_, b_) for a_, b_ in zip(base._read_row(12345), single))
    import mlx.core as mx

    ids2 = rng.integers(0, base.row_count, (3, 50))
    t = thr.QuantizedMMapNGramEmbedding(manifest, cache_rows=1000, read_threads=16)
    ok &= bool(mx.array_equal(base(ids2), t(ids2)).item())
    print(f"bit-identical to the original on random ids (n = 7, 64, 5000, 40000; threads 2, 4, 16, 32), on _read_row and through __call__: {'YES' if ok else 'NO'}", flush=True)
    nfd_orig = len(os.listdir("/dev/fd"))
    del base
    print(f"open descriptors now: {len(os.listdir('/dev/fd'))} (the original range layout alone held ~{nfd_orig - 20})", flush=True)
    if not ok:
        return 1

    # ---- 3. timing: real chunks, one corpus region per configuration
    from ple_bench import ids_from_corpus
    from ple_io_bench import capture_ids
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(view, trust_remote_code=True)
    everything = ids_from_corpus(tok, os.path.expanduser(a.corpus), 10**9)
    need = a.chunk * a.chunks + a.decode_steps * 4 + 8
    configs = [("original (serial mmap)", orig.QuantizedMMapNGramEmbedding, {})] + [(f"pread x{T}", thr.QuantizedMMapNGramEmbedding, {"read_threads": int(T)}) for T in a.threads.split(",")]
    res = []
    for k, (label, cls, kw) in enumerate(configs):
        start = a.base + k * a.stride  # disjoint regions of the corpus, none read by an earlier run (the page cache outlives a run)
        cap, _ = capture_ids(view, everything[start : start + need], a.chunk, a.chunks, a.decode_steps, 4)
        table = cls(manifest, cache_rows=0, **kw)
        pre, dec = [], []
        for u in cap["prefill"]:
            t0 = time.perf_counter()
            table._read_rows(u)
            pre.append((time.perf_counter() - t0, len(u)))
        for u in cap["decode"]:
            t0 = time.perf_counter()
            table._read_rows(u)
            dec.append(time.perf_counter() - t0)
        ms = [p[0] * 1000 for p in pre]
        per_row = sum(p[0] for p in pre) / sum(p[1] for p in pre) * 1e6
        line = dict(config=label, prefill_chunk_ms=st.median(ms), us_per_unique_row=per_row, unique_rows=[p[1] for p in pre], decode_step_ms=st.median(dec) * 1000, decode_p95_ms=sorted(dec)[int(0.95 * (len(dec) - 1))] * 1000)
        res.append(line)
        print(f"  {label:24} prefill chunk median {line['prefill_chunk_ms']:7.0f} ms ({per_row:5.1f} us per unique row, rows {line['unique_rows']})   decode step median {line['decode_step_ms']:6.2f} ms (p95 {line['decode_p95_ms']:.2f})", flush=True)
    if a.out:
        json.dump(dict(identical=ok, rows=res), open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
