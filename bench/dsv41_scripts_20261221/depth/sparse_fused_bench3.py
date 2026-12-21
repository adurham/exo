
import time, numpy as np, mlx.core as mx
from mlx_lm.models.deepseek_v41 import sparse_fused as SF
rng = np.random.default_rng(1)
M, H, D, W, TOPK, POOL = 4, 32, 512, 128, 512, 491000
CAP = 741982
kv = mx.array((rng.normal(size=(1, W + M, D)) * 0.8).astype(np.float32)).astype(mx.bfloat16)
pool = mx.array((rng.normal(size=(1, CAP, D)) * 0.8).astype(np.float32)).astype(mx.bfloat16)   # capacity > length, like comp_kv
q = mx.array((rng.normal(size=(1, M, H, D)) * 0.7).astype(np.float32)).astype(mx.bfloat16)
sink = mx.array(rng.normal(size=(H,)).astype(np.float32))
split = W + M
idx = mx.array(np.concatenate([rng.integers(0, split, size=(1, M, W)), split + rng.integers(0, POOL, size=(1, M, TOPK))], axis=-1).astype(np.int32))
mx.eval(kv, pool, q, sink, idx)
L = 40
def chain(label, call):
    def once():
        x = q
        for _ in range(L):
            x = call(x).astype(mx.bfloat16)
        mx.eval(x)
    for _ in range(2): once()
    ts = []
    for _ in range(8):
        t0 = time.perf_counter(); once(); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    print("%-46s %7.1f us per layer" % (label, ts[len(ts)//2] * 1e3 / L))
sl = pool[:, :POOL]; mx.eval(sl)
chain("fused, kv2 = pool[:, :POOL] (fresh slice/call)", lambda x: SF.fused_decode(x, kv, sink, idx, 512 ** -0.5, kv2=pool[:, :POOL], split=split))
chain("fused, kv2 = pre-sliced + eval'd view", lambda x: SF.fused_decode(x, kv, sink, idx, 512 ** -0.5, kv2=sl, split=split))
# kernels called directly with prebuilt small inputs (no per-call mx.array construction)
k1, k2 = SF._kernels(M, H, W + TOPK)
idx32 = idx.reshape(M, W + TOPK); splitv = mx.array([split, POOL], dtype=mx.int32); scale = mx.array([512 ** -0.5], dtype=mx.float32)
kv_2d = kv[0]; kv2_2d = pool[0][:POOL]; mx.eval(kv2_2d)
nch = (W + TOPK + 31) // 32
def direct(x):
    lg = k1(inputs=[x.reshape(M, H, D), kv_2d, kv2_2d, idx32, scale, splitv], grid=(M * nch * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(M, H, W + TOPK)], output_dtypes=[mx.float32])[0]
    return k2(inputs=[lg, kv_2d, kv2_2d, idx32, sink, splitv], grid=(M * 8 * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(M, H, D)], output_dtypes=[mx.bfloat16])[0].reshape(1, M, H, D)
chain("direct kernels, prebuilt arrays, kv2 pre-sliced", direct)
kv2_lazy = pool[0][:POOL]
def direct2(x):
    lg = k1(inputs=[x.reshape(M, H, D), kv_2d, pool[0][:POOL], idx32, scale, splitv], grid=(M * nch * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(M, H, W + TOPK)], output_dtypes=[mx.float32])[0]
    return k2(inputs=[lg, kv_2d, pool[0][:POOL], idx32, sink, splitv], grid=(M * 8 * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(M, H, D)], output_dtypes=[mx.bfloat16])[0].reshape(1, M, H, D)
chain("direct kernels, kv2 = pool[0][:POOL] lazy slice", direct2)
