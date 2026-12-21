#!/bin/bash
# Run plewin_logits.py with the patched n-gram loader injected (needed to load an offload view without ~460 file descriptors).
# The name starts with plewin_ on purpose: the dead-man's restore kills any process whose command line matches it.
#   plewin_run.sh run --model DIR --tokens tokens.npz --out out.npz [--ref ref.npz]
D="$HOME/llm/offload-view"
export PYTHONPATH="$D/inject" PLE_THREADED_FILE="$D/ple_storage_threaded.py" PLE_READ_THREADS=32
exec nice -n 5 "$HOME/llm/current/bin/python" -u "$D/plewin_logits.py" "$@"
