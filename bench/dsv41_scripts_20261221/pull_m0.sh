#!/usr/bin/env bash
# Stage the M0 assets on the vault (never on the Studios): the integer-K 1214 EXL3 2.9 bpw build (loader-compatible with the fork's EXL3
# lane: K=3 on every layer except 18-22 at K=2, like today's 1017 build) and the official 1214 Engram shards 47-48 (FP8 tables, the
# layout the fork's engine reads today). Same rate schedule as hf_pull.py: 3 MB/s by day, 7 MB/s 23:00-07:00; override with
# echo off > /mnt/vault/dsv41-1214-m0/<dir>/.rate
set -euo pipefail
PY="${PY:-python3}"
ROOT=/mnt/vault/dsv41-1214-m0
mkdir -p "$ROOT"
"$PY" "$HOME/.hermes/scripts/dsv41/hf_pull.py" LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw main "$ROOT/libertai-exl3-2.9bpw" --day-mbps 3 --night-mbps 7 \
  --include '^(model-[0-9]+-of-[0-9]+\.safetensors|[^/]+\.(json|md|jinja|txt)|LICENSE|\.gitattributes)$'
"$PY" "$HOME/.hermes/scripts/dsv41/hf_pull.py" deepseek-ai/DeepSeek-V4.1-Flash-1214 main "$ROOT/deepseek-ai--DeepSeek-V4.1-Flash-1214-engram" --day-mbps 3 --night-mbps 7 \
  --include '^(config\.json|model\.safetensors\.index\.json|model-0004[78]-of-00048\.safetensors)$'
echo "$(date -Is) M0 ASSETS COMPLETE"
