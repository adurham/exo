#!/bin/bash
# Runs ON a Studio. Every INTERVAL s: epoch, the exo runner's physical footprint (GiB, vmmap; the largest of the exo python processes), swap used (MiB), free+inactive memory (GiB),
# appended to OUT.   mem_watch.sh SECONDS INTERVAL OUT
total=${1:-3600}; every=${2:-30}; out=${3:-$HOME/exo-r1-traces/mem_watch.csv}
end=$(( $(date +%s) + total ))
echo "epoch,footprint_gib,swap_used_mib,free_inactive_gib" > "$out"
while [ "$(date +%s)" -lt "$end" ]; do
  best=0
  for pid in $(pgrep -f "multiprocessing|python -m exo"); do
    cmd=$(ps -o command= -p "$pid" | cut -c1-80)
    case "$cmd" in *mlx_vlm*|*resource_tracker*) continue;; esac
    f=$(vmmap -summary "$pid" 2>/dev/null | grep -a "Physical footprint:" | head -1 | awk '{print $3}')
    case "$f" in *G) f=${f%G};; *M) f=$(echo "scale=2; ${f%M}/1024" | bc);; *) f=0;; esac
    best=$(echo "if (${f:-0} > $best) ${f:-0} else $best" | bc)
  done
  sw=$(sysctl -n vm.swapusage | sed 's/.*used = \([0-9.]*\)M.*/\1/')
  fi=$(vm_stat | awk '/page size of/{ps=$8} /^Pages free/{f=$3} /^Pages inactive/{i=$3} END{printf "%.1f", (f+i)*ps/1073741824}')
  echo "$(date +%s),${best},${sw:-},${fi:-}" >> "$out"
  sleep "$every"
done
