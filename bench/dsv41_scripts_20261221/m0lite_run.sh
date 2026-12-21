#!/bin/bash
# Runs m0lite.py on a Mac Studio with a memory guard so the live Qwen4 lane is never starved: kills the test if system-wide free memory drops under 15%.
#   m0lite_run.sh [LAYERS=0,1,2,3] [GEN_TOKENS=12]        output: /tmp/m0lite.out
LAYERS=${1:-0,1,2,3}
GEN=${2:-12}
cd "$HOME/repos/exo" || exit 1
OUT=/tmp/m0lite.out
: > "$OUT"
nohup .venv/bin/python /tmp/m0lite.py "$HOME/.exo/staging/exl3-1214" "$HOME/.exo/staging/engram-1214" "$LAYERS" "$GEN" >> "$OUT" 2>&1 &
PID=$!
echo "started pid $PID at $(date '+%T'), layers $LAYERS" >> "$OUT"
while kill -0 "$PID" 2>/dev/null; do
  F=$(memory_pressure 2>/dev/null | awk '/free percentage/ {gsub("%", "", $NF); print $NF}')
  if [ -n "$F" ] && [ "$F" -lt 15 ]; then
    echo "MEMGUARD: system-wide free memory ${F}% < 15%: killing the test to protect the Qwen4 lane" >> "$OUT"
    kill -9 "$PID"
    break
  fi
  sleep 4
done
wait "$PID" 2>/dev/null
echo "exit status $? at $(date '+%T')" >> "$OUT"
