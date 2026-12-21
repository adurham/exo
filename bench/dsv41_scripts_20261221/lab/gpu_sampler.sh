#!/bin/bash
# Runs ON a Studio: one line per second "epoch device_util renderer_util" (percent) from the AGX accelerator's PerformanceStatistics. No root needed.
#   gpu_sampler.sh SECONDS OUTFILE
end=$(( $(date +%s) + ${1:-300} ))
out=${2:-$HOME/exo-r1-traces/gpu_util.txt}
: > "$out"
while [ "$(date +%s)" -lt "$end" ]; do
  s=$(ioreg -r -d 1 -w0 -c AGXAccelerator 2>/dev/null | tr ',' '\n' | grep -E '"(Device|Renderer) Utilization %"' | sed 's/[^0-9]*\([0-9]*\)$/\1/' | tr '\n' ' ')
  echo "$(date +%s) $s" >> "$out"
  sleep 1
done
