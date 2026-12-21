import time, numpy as np, mlx.core as mx
from mlx_lm.models.deepseek_v41 import indexer_fused as F

rng = np.random.default_rng(2)
CAP, POOL = 741982, 491000
pool = mx.array((rng.normal(size=(1, CAP, 128)) * 0.5).astype(np.float32)).astype(mx.bfloat16)   # an index_k-like pool [1, cap, 128] bf16
q = mx.random.normal((4, 32, 128)).astype(mx.bfloat16)
w = mx.random.uniform(shape=(4, 32)) * 0.1
mx.eval(pool, q, w)


def t(label, fn, n=12):
    for _ in range(2):
        mx.eval(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    print("%-52s %7.3f ms (min %.3f)" % (label, ts[len(ts) // 2], ts[0]))


t("eval(pool[:, :POOL])  (slice only)", lambda: pool[:, :POOL])
t("eval(pool[0][:POOL])  (slice only)", lambda: pool[0][:POOL])
t("eval(pool[:, :POOL][0])", lambda: pool[:, :POOL][0])
pre = pool[:, :POOL][0]
mx.eval(pre)
t("indexer fused scores, pre-evaluated slice", lambda: F.scores(q, pre, w))
t("indexer fused scores, lazy pool[:, :POOL][0]", lambda: F.scores(q, pool[:, :POOL][0], w))
t("indexer fused scores, whole pool (no slice)", lambda: F.scores(q, pool[0], w))
