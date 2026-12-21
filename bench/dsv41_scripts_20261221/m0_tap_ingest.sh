#!/usr/bin/env bash
# Pull the tap dump from Studio 2 into the vault: ONE sequential stream feeds the raw archive copy and the per-layer files (m0_tap_transpose.py).
#   m0_tap_ingest.sh first  N      ingest the first N bytes (N = the end of a finished request/phase)
#   m0_tap_ingest.sh rest          append everything the dump has grown since the last ingest (resumes at meta.json source_bytes)
# Read-only on the Studio (head/tail of the file); safe while the lane runs. Output dataset: $V/tap_t (per-layer files), $V/tap_dump/tap_rank0.bin (raw archive).
set -euo pipefail
V=/mnt/vault/dsv41-1214-m0/window
T=${TDIR:-$V/tap_t}
RAW=${RAWFILE:-$V/tap_dump/tap_rank0.bin}
PY=${PYTHON:-python3}
TR=$HOME/.hermes/scripts/dsv41/m0_tap_transpose.py
S2="ssh -o BatchMode=yes -o ConnectTimeout=10 macstudio-m4-2"
FILE='~/exo-r1-traces/tap_rank0.bin'
mkdir -p "$V/tap_dump"
case "${1:-}" in
  first)
    N=${2:?bytes}
    $S2 "head -c $N $FILE" | $PY -I "$TR" --out "$T" --raw-out "$RAW" ;;
  rest)
    START=$(jq -r .source_bytes "$T/meta.json")
    echo "resuming at byte $START"
    $S2 "tail -c +$((START + 1)) $FILE" | $PY -I "$TR" --out "$T" --raw-out "$RAW" --append ;;
  *) echo "usage: $0 first N | rest" >&2; exit 2 ;;
esac
