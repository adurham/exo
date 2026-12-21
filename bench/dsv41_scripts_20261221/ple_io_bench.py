#!/usr/bin/env python3
"""How fast can the unique n-gram rows of a prefill chunk be fetched COLD from SSD if the reads are threaded? (companion of ple_bench.py; run with the lane's python)

The real row ids come from the real Qwen4ExpNGramEmbedding: its table is replaced by a recorder after construction, so the hashing code runs on real tokens and
nothing big is loaded. The reads then go through F_NOCACHE preads (they bypass and do not fill the page cache, so every repetition is honestly cold):

  range layout   3 reads per row (weights 128 B, scales 8 B, biases 8 B from three regions of the shard files)       <- what the fork's range manifest does
  interleaved    1 read per row (one 144 B record), the same random-read pattern over the same files                   <- ple_storage.materialize_interleaved_ple_store

each at 1 thread (what the fork does today) and at 8/16/32/64 threads, per 2,048-token chunk and per decode step (4 positions).

  ple_io_bench.py --view ~/llm/offload-view/qwen4-oQ8e-ple --corpus corpus.jsonl [--chunks 3] [--threads 1,8,16,32,64]
"""
import argparse
import fcntl
import json
import os
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

ITEM = {"U32": 4, "BF16": 2, "U8": 1}


def capture_ids(view, ids, chunk, n_chunks, decode_steps, width):
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpNGramEmbedding

    raw = json.load(open(f"{view}/config.json"))["text_config"]
    raw["ple_storage"] = {"manifest": f"{view}/ple-store.json", "cache_rows": 0}
    cfg = TextConfig.from_dict(raw)
    emb = Qwen4ExpNGramEmbedding(cfg, cfg.ple_embed_dim, cfg.ple_layer_ids[0] - 1, 0)
    row_width = emb.ngram_embedding.row_width
    seen = []

    class Recorder:
        def __call__(self, row_ids):
            seen.append(np.asarray(row_ids).reshape(-1))
            return mx.zeros(tuple(row_ids.shape) + (row_width,), dtype=mx.bfloat16)

    emb.ngram_embedding = Recorder()
    out = {"prefill": [], "decode": []}
    for i in range(n_chunks):
        seen.clear()
        mx.eval(emb(mx.array(ids[i * chunk : (i + 1) * chunk][None], dtype=mx.int64), None))
        out["prefill"].append(np.unique(np.concatenate(seen)))
    base = n_chunks * chunk
    for i in range(decode_steps):
        seen.clear()
        mx.eval(emb(mx.array(ids[base + i * width : base + (i + 1) * width][None], dtype=mx.int64), None))
        out["decode"].append(np.unique(np.concatenate(seen)))
    return out, cfg


class Rows:
    """Maps row ids to the byte ranges of the fork's range manifest."""

    def __init__(self, view):
        man = json.load(open(f"{view}/ple-store.json"))
        root = os.path.normpath(os.path.join(view, man["source_root"]))
        self.shards = man["shards"]
        self.starts = np.array([s["row_start"] for s in self.shards], dtype=np.int64)
        self.fds = {}
        self.plan = []
        for s in self.shards:
            items = []
            for name in ("weight", "scales", "biases"):
                t = s[name]
                rb = int(np.prod(t["shape"][1:])) * ITEM[t["dtype"]]
                items.append((self.fd(os.path.join(root, t["file"])), int(t["offset"]), rb))
            self.plan.append(items)
        self.row_stride = sum(rb for _, _, rb in self.plan[0])

    def fd(self, path):
        if path not in self.fds:
            fd = os.open(path, os.O_RDONLY)
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            self.fds[path] = fd
        return self.fds[path]

    def range_reads(self, rows):
        k = np.searchsorted(self.starts, rows, side="right") - 1
        out = []
        for r, si in zip(rows.tolist(), k.tolist()):
            local = r - int(self.starts[si])
            for fd, off, rb in self.plan[si]:
                out.append((fd, off + local * rb, rb))
        return out

    def interleaved_reads(self, rows):
        """One record per row at a random place of the first shard file: same random-read pattern, 1 read per row."""
        fd = next(iter(self.fds.values()))
        size = os.fstat(fd).st_size - self.row_stride
        rng = np.random.default_rng(7)
        offs = rng.integers(0, size // self.row_stride, len(rows)) * self.row_stride
        return [(fd, int(o), self.row_stride) for o in offs.tolist()]


def run(reads, threads):
    def work(batch):
        for fd, off, n in batch:
            os.pread(fd, n, off)

    t = time.perf_counter()
    if threads <= 1:
        work(reads)
    else:
        step = max(1, len(reads) // (threads * 4))  # small lists (a decode step) still spread over every thread
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(work, [reads[i : i + step] for i in range(0, len(reads), step)]))
    return time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--decode-steps", type=int, default=20)
    ap.add_argument("--threads", default="1,8,16,32,64")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    view = os.path.expanduser(a.view)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ple_bench import ids_from_corpus
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(view, trust_remote_code=True)
    need = a.chunk * a.chunks + a.decode_steps * 4 + 8
    if a.skip:  # text far from anything an earlier run read: its rows are not in the page cache
        everything = ids_from_corpus(tok, os.path.expanduser(a.corpus), 10**9)
        start = min(a.skip, max(0, len(everything) - need))
        print(f"corpus has {len(everything)} tokens; using tokens {start}..{start + need}", flush=True)
        ids = everything[start : start + need]
    else:
        ids = ids_from_corpus(tok, os.path.expanduser(a.corpus), need)
    cap, cfg = capture_ids(view, ids, a.chunk, a.chunks, a.decode_steps, 4)
    rows = Rows(view)
    n_pre = [len(u) for u in cap["prefill"]]
    n_dec = [len(u) for u in cap["decode"]]
    print(f"{len(ids)} tokens; unique rows per {a.chunk}-token chunk {n_pre} (of {a.chunk * 16} lookups), per 4-position decode step median {st.median(n_dec):.0f}", flush=True)
    res = {"unique_rows_prefill": n_pre, "unique_rows_decode_median": st.median(n_dec)}
    for layout, make in (("range (3 reads/row)", rows.range_reads), ("interleaved (1 read/row)", rows.interleaved_reads)):
        for T in [int(x) for x in a.threads.split(",")]:
            pre = [run(make(u), T) for u in cap["prefill"]]
            dec = [run(make(u), T) for u in cap["decode"]]
            nreads = len(make(cap["prefill"][0]))
            line = dict(layout=layout, threads=T, prefill_chunk_ms=st.median(pre) * 1000, decode_step_ms=st.median(dec) * 1000, reads_per_chunk=nreads)
            res.setdefault("rows", []).append(line)
            print(f"  {layout:26} threads {T:3}: prefill chunk {line['prefill_chunk_ms']:8.0f} ms ({nreads} reads, {line['prefill_chunk_ms'] * 1000 / nreads:5.1f} us per read)   decode step {line['decode_step_ms']:7.2f} ms", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
