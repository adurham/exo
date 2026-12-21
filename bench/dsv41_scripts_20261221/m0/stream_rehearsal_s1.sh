#!/bin/bash
# Studio 1 rehearsal before the streaming window (CPU only, the live Qwen4 lane is not touched): the loader imports, the whole dsv41 test directory passes (CPU tests),
# and the GPU tests of the pooled experts pass on the real kernels.   bash stream_rehearsal_s1.sh
S1="$HOME/.hermes/bin/s1"
"$S1" 'cd ~/repos/exo && echo "lane before: $(pgrep -f "[m]lx_vlm.server.*52600" | head -1)" && .venv/bin/python -c "import exo.worker.engines.mlx.dsv41.load as L; print(\"load.py imports; stats env:\", L.ENV_STATS_DIR)" 2>&1 | grep -v -i warn | tail -2; .venv/bin/python -m pytest src/exo/worker/engines/mlx/dsv41/tests -q -p no:cacheprovider -W ignore -x 2>&1 | tail -6; echo "--- GPU tests of the pooled experts"; .venv/bin/python -m pytest -m "slow or not slow" src/exo/worker/engines/mlx/dsv41/tests/test_expert_pool.py -q -p no:cacheprovider -W ignore 2>&1 | tail -3; echo "lane after: $(pgrep -f "[m]lx_vlm.server.*52600" | head -1)"'
