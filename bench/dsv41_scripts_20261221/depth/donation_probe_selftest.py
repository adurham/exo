import os
os.environ["DSV41_DONATION_PROBE"] = "1"
import mlx.core as mx
from mlx_lm.models.deepseek_v41 import donation_probe as dp
N, D_ = 400000, 512                       # 410 MB bf16 pool
rows = mx.ones((1, 8, D_), dtype=mx.bfloat16)
mx.eval(rows)
pool = mx.zeros((1, N, D_), dtype=mx.bfloat16); mx.eval(pool)
print("pool %.0f MB" % (pool.nbytes / 1e6))
# 1. donated: nothing else holds the buffer
pool[:, 100:108] = rows
dp.check("selftest-donated", pool, 8)
# 2. copy: a lazy view of the pre-write array stays pending (what the default rollback snapshot did)
view = mx.array(pool[:, 200:208])          # lazy, holds `pool`'s buffer
pool[:, 300:308] = rows
dp.check("selftest-lazy-view", pool, 8)
mx.eval(view)
# 3. donated again after the view is gone
del view
pool[:, 400:408] = rows
dp.check("selftest-donated-again", pool, 8)
print("done")
