#!/usr/bin/env python3
"""engram_gather_bench.py [--rows 37000] [--threads 32] [--reps 5] -- the prefill engram read (the layer-1 stall) three ways, on the REAL table file of this Studio:
  py     LazyEngramTable._read as shipped (32-thread pool, one os.pread per row per tensor, GIL held between preads)
  cgather  the same preads from C (engram_gather.c via ctypes: the slice loop runs without the GIL), T threads x slices
  mmap   numpy fancy-index gather from a memmap (MADV_RANDOM), T threads
Rows: sorted unique random ids of the table, a fresh set per rep (cold: 384M rows, nothing repeats). Run with the lane STOPPED, PYTHONPATH = an mlx-lm tree.
"""
import argparse
import ctypes
import json
import mmap
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HOME = os.path.expanduser("~")
CK = os.environ.get("ENGRAM_NATIVE", HOME + "/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-engram")      # the native release dir that holds layers.N.engram.embed.{weight,scale}
HERE = os.path.dirname(os.path.abspath(__file__))


def build_lib():
    src = os.path.join(HERE, "engram_gather.c")
    lib = os.path.join("/tmp", "libengram_gather.dylib")
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        subprocess.check_call(["cc", "-O2", "-shared", "-fPIC", "-o", lib, src])
    L = ctypes.CDLL(lib)
    L.gather_rows.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    L.gather_rows.restype = ctypes.c_int
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=37000)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None, help="rng seed for the row sets (default: time-based, so every run reads rows no earlier run has cached)")
    a = ap.parse_args()
    from mlx_lm.models.deepseek_v41 import exl3_build as B
    from mlx_lm.models.exl3.loader import Exl3Checkpoint

    ck = Exl3Checkpoint(CK)
    tbl = B.LazyEngramTable(ck, a.layer)
    fw, bw, ww = tbl._loc(tbl._w)
    fs, bs, ws = tbl._loc(tbl._s)
    nrows = int(ck.header(tbl._w)["shape"][0])
    L = build_lib()
    rng = np.random.default_rng(a.seed if a.seed is not None else int(time.time() * 1000) % (2 ** 31))
    res = {"rows": a.rows, "threads": a.threads, "table_rows": nrows, "ww": ww, "ws": ws, "py": [], "cgather": [], "mmap": []}
    # mmap views of the two tensors (read-only), random-access advice
    fsize = os.fstat(fw).st_size
    mm = mmap.mmap(fw, 0, access=mmap.ACCESS_READ)
    try:
        mm.madvise(mmap.MADV_RANDOM)
    except Exception:
        pass
    mmv = np.frombuffer(mm, dtype=np.uint8)
    for rep in range(a.reps):
        uniq = np.sort(rng.choice(nrows, size=a.rows, replace=False)).astype(np.int64)
        t = time.perf_counter()
        w1, s1 = tbl._read(uniq)
        res["py"].append((time.perf_counter() - t) * 1e3)
        uniq = np.sort(rng.choice(nrows, size=a.rows, replace=False)).astype(np.int64)
        n = len(uniq)
        wo = np.empty((n, ww), np.uint8)
        so = np.empty((n, ws), np.uint8)
        step = -(-n // a.threads)
        rp = uniq.ctypes.data
        t = time.perf_counter()
        with ThreadPoolExecutor(a.threads) as ex:
            futs = []
            for i in range(a.threads):
                lo, hi = i * step, min((i + 1) * step, n)
                if lo >= hi:
                    continue
                futs.append(ex.submit(L.gather_rows, fw, bw, ww, rp, lo, hi, wo.ctypes.data))
                futs.append(ex.submit(L.gather_rows, fs, bs, ws, rp, lo, hi, so.ctypes.data))
            assert all(f.result() == 0 for f in futs)
        res["cgather"].append((time.perf_counter() - t) * 1e3)
        ref_w = np.empty((n, ww), np.uint8)
        for i in range(0, n, max(1, n // 50)):                      # spot-check against plain pread
            ref_w[i] = np.frombuffer(os.pread(fw, ww, bw + int(uniq[i]) * ww), np.uint8)
            assert np.array_equal(ref_w[i], wo[i])
        uniq = np.sort(rng.choice(nrows, size=a.rows, replace=False)).astype(np.int64)
        n = len(uniq)
        wo2 = np.empty((n, ww), np.uint8)
        step = -(-n // a.threads)
        offs = bw + uniq * ww

        def gather(lo, hi):
            idx = offs[lo:hi, None] + np.arange(ww, dtype=np.int64)[None, :]
            wo2[lo:hi] = mmv[idx]

        t = time.perf_counter()
        with ThreadPoolExecutor(a.threads) as ex:
            list(ex.map(lambda i: gather(i * step, min((i + 1) * step, n)), range(a.threads)))
        res["mmap"].append((time.perf_counter() - t) * 1e3)
    for k in ("py", "cgather", "mmap"):
        v = sorted(res[k])
        res[k + "_median_ms"] = v[len(v) // 2]
    print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, list)}))
    print(json.dumps({k: [round(x, 1) for x in res[k]] for k in ("py", "cgather", "mmap")}))


if __name__ == "__main__":
    main()
