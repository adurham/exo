#!/usr/bin/env python3
"""What does keeping Qwen4's n-gram (PLE) table on SSD cost per token? Runs on a Studio with the lane's interpreter (~/llm/current/bin/python).

Builds the REAL Qwen4ExpNGramEmbedding of the fork with config.ple_storage pointing at an offload view (ple_storage.prepare_external_ple_model), feeds it
the REAL tokenizer's ids of real agent transcripts, and times what the lane would add per prefill chunk and per decode step. No backbone is loaded: the
whole benchmark holds a few GB at most, so it is safe beside a live lane.

  ple_bench.py --view ~/llm/offload-view/qwen4-oQ8e-ple --corpus corpus.jsonl [--chunk 2048] [--chunks 6] [--decode-steps 80] [--cache-rows 0,2000000]

The OS page cache is NOT controlled (purge needs root): a pass over text the process has never seen touches rows this process never read, but a row may still
be in the page cache from the lane's own load of the shards, so the first-pass numbers are a lower bound of the cold cost; `--ssd-floor` measures the
uncached random-read latency of the same file regions (F_NOCACHE) to bracket the cold cost.
"""
import argparse
import fcntl
import json
import os
import statistics as st
import sys
import time

import mlx.core as mx
import numpy as np


def ids_from_corpus(tok, path, want):
    out = []
    for line in open(path):
        d = json.loads(line)
        for b in d.get("blocks", []):
            t = b.get("text") or ""
            if t:
                out.extend(tok.encode(t))
                out.append(tok.eos_token_id if tok.eos_token_id is not None else 0)
        if len(out) >= want:
            break
    return np.asarray(out[:want], dtype=np.int64)


def build(view, cache_rows):
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpNGramEmbedding

    raw = json.load(open(f"{view}/config.json"))["text_config"]
    raw["ple_storage"] = {"manifest": f"{view}/ple-store.json", "cache_rows": int(cache_rows)}
    cfg = TextConfig.from_dict(raw)
    layer_idx = cfg.ple_layer_ids[0] - 1  # one-indexed in the config
    return cfg, Qwen4ExpNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx, 0)


def delta(a, b):
    return dict(rows=b.rows - a.rows, hits=b.cache_hits - a.cache_hits, misses=b.cache_misses - a.cache_misses, mib=(b.bytes_read - a.bytes_read) / 2**20, lookup_s=b.elapsed_seconds - a.elapsed_seconds)


def stats_of(table):
    s = table.stats  # a property in the fork; tolerate a method too
    return s() if callable(s) else s


def timed(emb, ids, lo, n):
    x = mx.array(ids[lo : lo + n][None], dtype=mx.int64)
    s0 = stats_of(emb.ngram_embedding)
    t = time.perf_counter()
    y = emb(x, None)
    mx.eval(y)
    dt = time.perf_counter() - t
    return dt, delta(s0, stats_of(emb.ngram_embedding))


def summarize(label, runs):
    ts = [r[0] * 1000 for r in runs]
    rows = sum(r[1]["rows"] for r in runs)
    hits = sum(r[1]["hits"] for r in runs)
    miss = sum(r[1]["misses"] for r in runs)
    mib = sum(r[1]["mib"] for r in runs)
    print(f"  {label:34} median {st.median(ts):9.2f} ms  mean {st.mean(ts):9.2f}  p95 {sorted(ts)[int(0.95 * (len(ts) - 1))]:9.2f}  max {max(ts):9.2f}  (calls {len(ts)}; rows {rows}, cache hit {hits}, miss {miss}, read {mib:.0f} MiB)", flush=True)
    return dict(label=label, median_ms=st.median(ts), mean_ms=st.mean(ts), p95_ms=sorted(ts)[int(0.95 * (len(ts) - 1))], max_ms=max(ts), calls=len(ts), rows=rows, hits=hits, misses=miss, mib=mib)


def ssd_floor(view, n=3000, seed=1):
    """Uncached (F_NOCACHE) random 16 KiB reads inside the table's weight region: the latency a cold row costs, queue depth 1 and 8."""
    from concurrent.futures import ThreadPoolExecutor

    man = json.load(open(f"{view}/ple-store.json"))
    root = os.path.normpath(os.path.join(view, man["source_root"]))
    sh = man["shards"][0]["weight"]
    path = os.path.join(root, sh["file"])
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    rng = np.random.default_rng(seed)
    offs = (rng.integers(0, size // 16384 - 1, n) * 16384).tolist()
    t = time.perf_counter()
    for o in offs[:1000]:
        os.pread(fd, 16384, o)
    qd1 = (time.perf_counter() - t) / 1000 * 1e6
    t = time.perf_counter()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda o: os.pread(fd, 16384, o), offs))
    qd8 = (time.perf_counter() - t) / len(offs) * 1e6
    os.close(fd)
    return dict(qd1_us=qd1, qd8_us_per_read=qd8, file=sh["file"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--decode-steps", type=int, default=80)
    ap.add_argument("--decode-width", type=int, default=4)
    ap.add_argument("--cache-rows", default="0")
    ap.add_argument("--skip", type=int, default=0, help="start this many tokens into the stream (a different region = different rows)")
    ap.add_argument("--ssd-floor", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    view = os.path.expanduser(a.view)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(view, trust_remote_code=True)
    need = a.skip + a.chunk * a.chunks + a.decode_steps * a.decode_width + 8
    ids = ids_from_corpus(tok, os.path.expanduser(a.corpus), need)
    print(f"{len(ids)} tokens from the corpus; view {view}", flush=True)
    results = dict(args=vars(a))
    for cr in [int(x) for x in a.cache_rows.split(",")]:
        cfg, emb = build(view, cr)
        e = emb.ngram_embedding
        print(f"\ncache_rows={cr}: table rows {e.row_count}, row width {e.row_width}, {cfg.ple_embed_dim}-dim PLE, ple_layer_ids {cfg.ple_layer_ids}, heads {emb.ngram_heads}", flush=True)
        base = a.skip
        res = []
        pre = [timed(emb, ids, base + i * a.chunk, a.chunk) for i in range(a.chunks)]
        res.append(summarize(f"prefill {a.chunk} tokens (1st pass)", pre))
        dbase = base + a.chunk * a.chunks
        dec = [timed(emb, ids, dbase + i * a.decode_width, a.decode_width) for i in range(a.decode_steps)]
        res.append(summarize(f"decode {a.decode_width} positions", dec))
        pre2 = [timed(emb, ids, base + i * a.chunk, a.chunk) for i in range(a.chunks)]
        res.append(summarize(f"prefill {a.chunk} tokens (2nd pass)", pre2))
        dec2 = [timed(emb, ids, dbase + i * a.decode_width, a.decode_width) for i in range(a.decode_steps)]
        res.append(summarize(f"decode {a.decode_width} positions (2nd pass)", dec2))
        results[f"cache_rows={cr}"] = res
        del emb, e
    if a.ssd_floor:
        r = ssd_floor(view)
        print(f"\nuncached random 16 KiB reads from {r['file']}: {r['qd1_us']:.0f} us each at queue depth 1, {r['qd8_us_per_read']:.0f} us per read with 8 threads", flush=True)
        results["ssd_floor"] = r
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
