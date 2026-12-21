#!/bin/bash
# Build a self-contained offload view of a downloaded Qwen4 checkpoint (hard links, no copy of the weights):
#   mkview.sh SRC_DIR VIEW_DIR [CACHE_ROWS]
# 1. the fork's own prepare_external_ple_model (config without the n-gram quantization keys, index without the n-gram tensors, ple-store.json),
# 2. prep_view.py (hard-link the shard files that hold only n-gram tensors, manifest source_root='.').
D="$HOME/llm/offload-view"
SRC="$1"; VIEW="$2"; CR="${3:-0}"
PY="$HOME/llm/current/bin/python"
[ -f "$SRC/model.safetensors.index.json" ] || { echo "FAIL: $SRC has no index"; exit 1; }
rm -rf "$VIEW"
"$PY" -c "
import sys
from mlx_vlm.models.qwen4_exp.ple_storage import prepare_external_ple_model
r = prepare_external_ple_model(sys.argv[1], sys.argv[2], cache_rows=int(sys.argv[3]))
print('prepared', r['external_ple_manifest'], len(r['linked_weight_files']), 'weight files linked')
" "$SRC" "$VIEW" "$CR" 2>&1 | grep -v -iE "warn|deprecat" || exit 1
"$PY" "$D/prep_view.py" --orig "$SRC" --view "$VIEW" --cache-rows "$CR"
