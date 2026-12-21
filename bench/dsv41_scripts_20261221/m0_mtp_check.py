#!/usr/bin/env python3
"""Does the real DSpark draft head (mtp.0-2) of the LibertAI 1214 rev-2 checkpoint build through the fork's loader, for both TP ranks?
The engine treats the head as optional (a failed build silently falls back to plain decoding, ~25% slower), so a quiet failure at launch would
cost a window; this checks it beforehand. Run on a Studio:  cd ~/repos/exo && .venv/bin/python /tmp/m0_mtp_check.py MODEL_DIR"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "repos/exo/src"))
import mlx.core as mx  # noqa: E402
from mlx_lm.models.deepseek_v41 import exl3_build  # noqa: E402
from mlx_lm.models.exl3.loader import Exl3Checkpoint  # noqa: E402

from exo.worker.engines.mlx.dsv41.load import read_args  # noqa: E402

path = Path(sys.argv[1])
args = read_args(path)
ck = Exl3Checkpoint(str(path))
keys = sorted(k for k in ck.index if k.startswith("mtp."))
print("mtp.* tensor groups in the index:", len(keys), keys[:4], "...", keys[-2:])
ok = True
for rank in (0, 1):
    t0 = time.time()
    try:
        head = exl3_build.build_mtp(ck, args, rank=rank, world=2, group=None)
        print("rank %d: MTP OK stages=%d block=%s markov_rank=%s taps=%s in %.1fs, active %.1f GB" % (
            rank, len(head.stages), head.block_size, head.markov_rank, list(head.args.dspark_target_layer_ids), time.time() - t0, mx.get_active_memory() / 1e9))
    except Exception as e:  # noqa: BLE001
        ok = False
        print("rank %d: MTP BUILD FAILED: %s: %s" % (rank, type(e).__name__, str(e)[:600]))
    del head
print("MTPCHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
