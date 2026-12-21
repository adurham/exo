
import os, sys, time, mmap, fcntl, struct, statistics as st
import numpy as np
from mlx_lm.models.exl3.loader import Exl3Checkpoint
from mlx_lm.models.deepseek_v41 import exl3_build as B

ck = Exl3Checkpoint("~/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-engram")
tbl = B.LazyEngramTable(ck, 1)
nrows = ck.header(tbl._w)["shape"][0]
fw, bw, ww = tbl._loc(tbl._w)
fs, bs, ws = tbl._loc(tbl._s)
PAGE = mmap.PAGESIZE
print("rows", nrows, "ww", ww, "ws", ws, "pagesize", PAGE, "same fd:", fw == fs, flush=True)
B._ENGRAM_SLICES_SMALL = 16
rng = np.random.default_rng(11)
def fresh(n=97):
    return np.unique(rng.integers(0, nrows, size=n))

def timeit(fn, trials=25):
    ts = []
    for _ in range(trials):
        u = fresh(); t0 = time.perf_counter(); fn(u); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return "%.2f med / %.2f min / %.2f max" % (st.median(ts), ts[0], ts[-1])

print("A  pool read (stock, 16 slices):            ", timeit(tbl._read), flush=True)

mmw = mmap.mmap(fw, 0, access=mmap.ACCESS_READ)
mms = mmap.mmap(fs, 0, access=mmap.ACCESS_READ) if fs != fw else mmw
aw = np.frombuffer(mmw, dtype=np.uint8)
as_ = aw if mms is mmw else np.frombuffer(mms, dtype=np.uint8)
def advise_mm(mm, base, width, u, flag):
    for r in u.tolist():
        off = base + r * width
        a = off - (off % PAGE)
        ln = (off + width - a + PAGE - 1) // PAGE * PAGE
        mm.madvise(flag, a, ln)

def gather_mm(a, base, width, u):
    out = np.empty((len(u), width), np.uint8)
    for i, r in enumerate(u.tolist()):
        o = base + r * width
        out[i] = a[o:o + width]
    return out

def B_variant(u, flag=mmap.MADV_WILLNEED):
    advise_mm(mmw, bw, ww, u, flag); advise_mm(mms, bs, ws, u, flag)
    return gather_mm(aw, bw, ww, u), gather_mm(as_, bs, ws, u)
print("B  madvise(WILLNEED) all, then mmap gather:  ", timeit(B_variant), flush=True)

def B_split(u):
    t0 = time.perf_counter()
    advise_mm(mmw, bw, ww, u, mmap.MADV_WILLNEED); advise_mm(mms, bs, ws, u, mmap.MADV_WILLNEED)
    t1 = time.perf_counter()
    r = gather_mm(aw, bw, ww, u), gather_mm(as_, bs, ws, u)
    t2 = time.perf_counter()
    B_split.adv.append((t1 - t0) * 1e3); B_split.gat.append((t2 - t1) * 1e3)
    return r
B_split.adv, B_split.gat = [], []
timeit(B_split)
print("   B split: advise %.2f ms, gather (waits for the pages) %.2f ms (medians)" % (st.median(B_split.adv), st.median(B_split.gat)), flush=True)

def C_variant(u):
    for r in u.tolist():
        fcntl.fcntl(fw, 44, struct.pack("qi4x", bw + r * ww, ww))      # F_RDADVISE = 44
        fcntl.fcntl(fs, 44, struct.pack("qi4x", bs + r * ws, ws))
    w = np.empty((len(u), ww), np.uint8); s = np.empty((len(u), ws), np.uint8)
    for i, r in enumerate(u.tolist()):
        w[i] = np.frombuffer(os.pread(fw, ww, bw + r * ww), np.uint8)
        s[i] = np.frombuffer(os.pread(fs, ws, bs + r * ws), np.uint8)
    return w, s
try:
    print("C  F_RDADVISE all, then serial pread:       ", timeit(C_variant), flush=True)
except Exception as e:
    print("C  failed:", repr(e), flush=True)

# correctness: variants return the same bytes as the stock reader
u = fresh()
w0, s0 = tbl._read(u)
w1, s1 = B_variant(u)
print("B bytes identical to stock:", bool((w0 == w1).all() and (s0 == s1).all()), flush=True)
