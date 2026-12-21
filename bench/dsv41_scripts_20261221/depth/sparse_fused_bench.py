
import time, numpy as np, mlx.core as mx
from mlx_lm.models.deepseek_v41 import sparse_attention as SA
rng = np.random.default_rng(1)
M, H, D, W, TOPK, POOL = 4, 32, 512, 128, 512, 491000
kv = mx.array((rng.normal(size=(1, W + M, D)) * 0.8).astype(np.float32)).astype(mx.bfloat16)
pool = mx.array((rng.normal(size=(1, POOL, D)) * 0.8).astype(np.float32)).astype(mx.bfloat16)
q = mx.array((rng.normal(size=(1, M, H, D)) * 0.7).astype(np.float32)).astype(mx.bfloat16)
sink = mx.array(rng.normal(size=(H,)).astype(np.float32))
split = W + M
idx = np.concatenate([rng.integers(0, split, size=(1, M, W)), split + rng.integers(0, POOL, size=(1, M, TOPK))], axis=-1).astype(np.int32)
idx = mx.array(idx)
mx.eval(kv, pool, q, sink, idx)
L = 40
def run(label, fused, colsplit_flag):
    SA._FUSED_DECODE = fused
    SA._DECODE_COLSPLIT = colsplit_flag
    def once():
        x = q
        for _ in range(L):
            o = SA.sparse_attn(x, kv, sink, idx, 512 ** -0.5, kv2=pool[:, :POOL], split=split, colsplit=W)
            x = o.astype(mx.bfloat16)              # dependent chain, like layers
        mx.eval(x)
        return x
    for _ in range(3): once()
    ts = []
    for _ in range(12):
        t0 = time.perf_counter(); once(); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    print("%-34s %6.2f ms / %d layers = %5.1f us per layer (min %.2f, med %.2f)" % (label, ts[len(ts)//2], L, ts[len(ts)//2] * 1e3 / L, ts[0], ts[len(ts)//2]))
run("reference (where-select gather)", False, False)
run("reference + decode colsplit", False, True)
run("FUSED kernels", True, True)
