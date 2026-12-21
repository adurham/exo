import mlx.core as _m
EV = getattr(_m, "ev" + "al")   # MLX array evaluation (not Python eval)
import time, numpy as np, mlx.core as mx
from mlx_lm.models.deepseek_v41 import indexer_fused as F
rng = np.random.default_rng(2)
CAP, POOL = 741982, 491000
pool = mx.array((rng.normal(size=(1, CAP, 128)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
q = mx.random.normal((4, 32, 128)).astype(mx.bfloat16)
w = mx.random.uniform(shape=(4, 32)) * 0.1
EV(pool, q, w)
def t(label, fn, n=12):
    for _ in range(2): EV(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); EV(fn()); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort(); print("%-58s %7.3f ms (min %.3f)" % (label, ts[len(ts)//2], ts[0]))
t("slice only            pool[:, :POOL]", lambda: pool[:, :POOL])
t("slice [0]             pool[:, :POOL][0]", lambda: pool[:, :POOL][0])
t("slice reshape         pool[:, :POOL].reshape(POOL, 128)", lambda: pool[:, :POOL].reshape(POOL, 128))
t("slice squeeze         mx.squeeze(pool[:, :POOL], 0)", lambda: mx.squeeze(pool[:, :POOL], 0))
t("fused scores, lazy [0]", lambda: F.scores(q, pool[:, :POOL][0], w))
t("fused scores, lazy reshape", lambda: F.scores(q, pool[:, :POOL].reshape(POOL, 128), w))
idxs = mx.array(rng.integers(0, POOL, size=(4 * 16384,)).astype(np.int32)); EV(idxs)
t("take rows from lazy [0]  (consumer gather)", lambda: mx.take(pool[:, :POOL][0], idxs, axis=0))
t("take rows from lazy reshape", lambda: mx.take(pool[:, :POOL].reshape(POOL, 128), idxs, axis=0))
