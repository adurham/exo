#!/usr/bin/env bash
# lane_stop.sh -- graceful stop of the DeepSeek lane on BOTH Studios at the same moment (the park-on-shutdown checkpoint is a coordinated exchange between the two runners), then print what the stop released.
# Same commands as dev_launch.sh's first half; use it to run something on an empty Studio between two launches.
set -u
for n in 1 2; do
  if [ "$n" = 1 ]; then H="$HOME/.hermes/bin/s1"; else H="ssh -o BatchMode=yes macstudio-m4-2"; fi
  ( $H 'bash ~/exo-r1-traces/bin/exo_graceful_shutdown.sh 20 2>&1 | tail -2; rm -f ~/exo-r1-traces/HOOK ~/exo-r1-traces/DSV_READY' ) &
done
wait
sleep 5
for n in 1 2; do
  if [ "$n" = 1 ]; then H="$HOME/.hermes/bin/s1"; else H="ssh -o BatchMode=yes macstudio-m4-2"; fi
  $H 'echo "$(hostname -s): runners=$(pgrep -f multiprocessing.spawn | wc -l) $(vm_stat | awk "/Pages free/ {f=\$3} /Pages wired down/ {w=\$4} END {gsub(/\./,\"\",f); gsub(/\./,\"\",w); printf \"wired %.1f GB free %.1f GB\", w*16384/1e9, f*16384/1e9}")"'
done
