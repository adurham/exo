#!/bin/bash
# Build (part of) the per-rank expert repack on THIS Studio.   repack_build_studio.sh RANK [LAYERS] [MIN_FREE_GIB]
# RANK is the tensor-parallel rank this Studio serves (EXO_STABLE_RANK_ORDER=1: Studio 1 = rank 0, Studio 2 = rank 1). Reads the checkpoint, writes ~/dsv41-repack, compares every record
# with the checkpoint from disk, records each finished layer; resumable. Safe next to a live Qwen4 lane (F_NOCACHE I/O, nice 19).
set -u
RANK=${1:?rank}; LAYERS=${2:-10-17,20}; FLOOR=${3:-15}
cd "$HOME/repos/exo" || exit 1
echo "$(date '+%T') host $(hostname) rank $RANK layers $LAYERS floor ${FLOOR} GiB; exo $(git rev-parse --short HEAD); free before: $(df -g / | tail -1 | awk '{print $4}') GiB"
nice -n 19 .venv/bin/python -m exo.worker.engines.mlx.dsv41.expert_repack build \
  --model-dir "$HOME/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw" --out "$HOME/dsv41-repack" \
  --rank "$RANK" --world 2 --layers "$LAYERS" --workers 4 --min-free-gib "$FLOOR" 2>&1 | grep -v "^$" | tail -n 14
echo "$(date '+%T') rc=${PIPESTATUS[0]}; free after: $(df -g / | tail -1 | awk '{print $4}') GiB; Qwen4 lane: $(pgrep -f '[m]lx_vlm.server.*52600' | head -1)"
