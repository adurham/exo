#!/bin/bash
# sample_on_turn.sh OUTDIR [N=3]
# Studio-side. For each of the next N delta-prefill turns (a "turn reuse" log line with prefill>0), CPU-sample the runner process for 1 s the moment the line appears (the first decode round starts
# 1-5 ms later, so the window covers it), then again 7 s later (steady rounds) for contrast. `sample` output = call-tree with per-function sample counts (2 ms interval).
OUT=${1:?outdir}; N=${2:-3}
mkdir -p "$OUT"
k=0
tail -n 0 -F "$HOME/exo.log" 2>/dev/null | grep --line-buffered "turn reuse" | while read -r line; do
  case "$line" in *"prefill=0 "*) continue;; esac
  PID=$(pgrep -f "multiprocessing.spawn" | tail -n 1)
  [ -z "$PID" ] && continue
  k=$((k + 1))
  sample "$PID" 1 2 -file "$OUT/first_$k.txt" >/dev/null 2>&1 &
  ( sleep 7; sample "$PID" 1 2 -file "$OUT/steady_$k.txt" >/dev/null 2>&1 ) &
  [ "$k" -ge "$N" ] && break
done
wait
