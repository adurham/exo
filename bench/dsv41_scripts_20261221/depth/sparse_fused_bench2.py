
import time, numpy as np, mlx.core as mx
from mlx_lm.models.deepseek_v41 import sparse_fused as SF
rng = np.random.default_rng(1)
M, H, D, W, TOPK, POOL = 4, 16, 512, 128, 512, 491000
kv = mx.array((rng.normal(size=(1, W + M, D)) * 0.8).astype(np.float32)).astype(mx.bfloat16)
pool = mx.array((rng.normal(size=(1, POOL, D)) * 0.8).astype(np.float32)).astype(mx.bfloat16)
q = mx.array((rng.normal(size=(1, M, H, D)) * 0.7).astype(np.float32)).astype(mx.bfloat16)
sink = mx.array(rng.normal(size=(H,)).astype(np.float32))
split = W + M
idx = mx.array(np.concatenate([rng.integers(0, split, size=(1, M, W)), split + rng.integers(0, POOL, size=(1, M, TOPK))], axis=-1).astype(np.int32))
mx.eval(kv, pool, q, sink, idx)
K = W + TOPK
k1, k2 = SF._kernels(M, H, K)
idx32 = idx.reshape(M, K); splitv = mx.array([split, POOL], dtype=mx.int32); scale = mx.array([512 ** -0.5], dtype=mx.float32)
q3 = q.reshape(M, H, D); kv_2d = kv[0]; kv2_2d = pool[0]
nch = (K + 31) // 32
def logits():
    return k1(inputs=[q3, kv_2d, kv2_2d, idx32, scale, splitv], grid=(M * nch * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(M, H, K)], output_dtypes=[mx.float32])[0]
lg = logits(); mx.eval(lg)
def pv(l):
    return k2(inputs=[l, kv_2d, kv2_2d, idx32, sink, splitv], grid=(M * 8 * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(M, H, D)], output_dtypes=[mx.bfloat16])[0]
def timeit(label, fn, n=40):
    for _ in range(3): mx.eval(fn())
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        outs = [fn() for _ in range(n)]       # independent launches queued back to back
        mx.eval(outs)
        ts.append((time.perf_counter() - t0) * 1e3 / n * 1e3)
    ts.sort()
    print("%-28s %8.1f us per call (min %.1f)" % (label, ts[len(ts) // 2], ts[0]))
timeit("kernel 1 (logits) alone", logits)
timeit("kernel 2 (softmax+PV) alone", lambda: pv(lg))
