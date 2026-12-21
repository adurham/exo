
import os, sys, time, statistics as st
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from mlx_lm.models.exl3.loader import Exl3Checkpoint
from mlx_lm.models.deepseek_v41 import exl3_build as B

ck = Exl3Checkpoint("~/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-engram")
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 1
tbl = B.LazyEngramTable(ck, LAYER)
nrows = ck.header(tbl._w)["shape"][0]
fw, bw, ww = tbl._loc(tbl._w)
fs, bs, ws = tbl._loc(tbl._s)
print(f"layer {LAYER}: {nrows} rows, weight width {ww} B, scale width {ws} B; pool workers {B._engram_pool()._max_workers}, ENGRAM_SLICES={B._ENGRAM_SLICES} READ={B._ENGRAM_READ}", flush=True)
rng = np.random.default_rng(7)
def fresh(n=96):
    return np.unique(rng.integers(0, nrows, size=n))

def timeit(fn, trials=20):
    ts = []
    for _ in range(trials):
        u = fresh()
        t0 = time.perf_counter(); fn(u); ts.append((time.perf_counter() - t0) * 1e3)
    return st.median(ts), min(ts), max(ts)

print("\n96 random (cold) rows, wall ms median/min/max over 20 fresh draws:")
print("  serial preads in the calling thread (pure I/O latency, 2 preads/row): %.2f / %.2f / %.2f" % timeit(
    lambda u: [(os.pread(fw, ww, bw + int(r) * ww), os.pread(fs, ws, bs + int(r) * ws)) for r in u]))
for k in (64, 32, 16, 8, 4):
    B._ENGRAM_SLICES = k
    print("  stock _read, ENGRAM_SLICES=%2d (%3d pool tasks): %.2f / %.2f / %.2f" % ((k, 2 * min(k, 96)) + timeit(tbl._read)))

pool = B._engram_pool()
def merged(u, k):
    n = len(u); step = -(-n // k)
    wb = bytearray(n * ww); sb = bytearray(n * ws); mw, ms = memoryview(wb), memoryview(sb)
    def slurp(lo, hi):
        for i in range(lo, hi):
            r = int(u[i])
            mw[i * ww:(i + 1) * ww] = os.pread(fw, ww, bw + r * ww)
            ms[i * ws:(i + 1) * ws] = os.pread(fs, ws, bs + r * ws)
    futs = [pool.submit(slurp, i * step, min((i + 1) * step, n)) for i in range(k)]
    for f in futs: f.result()
    return np.frombuffer(bytes(wb), np.uint8).reshape(n, ww), np.frombuffer(bytes(sb), np.uint8).reshape(n, ws)
for k in (32, 16, 8):
    print("  MERGED tasks (weights+scales in one task), %2d tasks: %.2f / %.2f / %.2f" % ((k,) + timeit(lambda u, k=k: merged(u, k))))

# bit identity of the merged reader against the stock reader
u = fresh()
B._ENGRAM_SLICES = 64
w0, s0 = tbl._read(u)
w1, s1 = merged(u, 16)
print("\nmerged reader bytes identical to stock:", bool((w0 == w1).all() and (s0 == s1).all()))

# warm reads (page cache hot) = the Python/thread overhead alone
u = fresh()
tbl._read(u)
for k in (64, 16):
    B._ENGRAM_SLICES = k
    ts = []
    for _ in range(20):
        t0 = time.perf_counter(); tbl._read(u); ts.append((time.perf_counter() - t0) * 1e3)
    print("  WARM re-read of the same rows, stock ENGRAM_SLICES=%2d: median %.2f ms (pure task overhead)" % (k, st.median(ts)))
ts = []
for _ in range(20):
    t0 = time.perf_counter(); merged(u, 16); ts.append((time.perf_counter() - t0) * 1e3)
print("  WARM re-read, merged 16 tasks: median %.2f ms" % st.median(ts))
