#!/bin/bash
# Which dsv41 modules does the KV-fingerprint guard flag on Studio 1's checkout (and on the M0 commit, for comparison)?
S1="$HOME/.hermes/bin/s1"
"$S1" 'cd ~/repos/exo && .venv/bin/python - <<"PYEOF" 2>&1 | grep -v -i "warn\|indexer qsplit"
import exo.worker.engines.mlx.dsv41.fingerprint as fp
for p in fp.allowlist_problems():
    print("PROBLEM", p)
PYEOF
git log -1 --format="HEAD %h"; git log --oneline -3 -- src/exo/worker/engines/mlx/dsv41/sampling.py | cut -c1-100; git show 9d3a899cb:src/exo/worker/engines/mlx/dsv41/sampling.py >/dev/null 2>&1 && echo "sampling.py exists at the M0 commit" || echo "sampling.py is NOT in the M0 commit"; git status --short src/exo/worker/engines/mlx/dsv41 | head'
