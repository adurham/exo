#!/bin/bash
# Mutation check of the streaming expert modules on Studio 1 (the exo-stream worktree): sync the test and mutation files, run mut_expert.py, print the verdicts.
#   bash run_mut_s1.sh
D=src/exo/worker/engines/mlx/dsv41
R="$HOME/repos/exo-tap"
S1="$HOME/.hermes/bin/s1"
S1PUT="$HOME/.hermes/bin/s1put"
for f in $D/expert_pool.py $D/expert_source.py $D/expert_stream.py $D/expert_repack.py $D/tests/test_expert_pool.py $D/tests/test_expert_source.py $D/tests/test_expert_stream.py $D/tests/test_expert_repack.py $D/tests/_expert_fixture.py; do
  "$S1PUT" "$R/$f" "repos/exo-stream/$f" || { echo "copy of $f failed"; exit 1; }
done
"$S1PUT" "$HOME/.hermes/scripts/dsv41/mut_expert.py" /tmp/mut_expert.py || exit 1
"$S1" 'cd ~/repos/exo-stream && export PYTHONPATH=$HOME/repos/exo-stream/src:$HOME/repos/exo-stream/mlx-lm && echo "lane before: $(pgrep -f "[m]lx_vlm.server.*52600" | head -1)" && timeout 900 ~/repos/exo/.venv/bin/python /tmp/mut_expert.py ~/repos/exo-stream > /tmp/mut_out.txt 2>&1; echo "script rc=$?"; grep -v -i warn /tmp/mut_out.txt | cut -c1-200; rm -f /tmp/mut_expert.py /tmp/mut_out.txt; echo "lane after: $(pgrep -f "[m]lx_vlm.server.*52600" | head -1)"'
