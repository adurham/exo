#!/bin/bash
# first_round_report.sh LABEL   -- after a lane_probe.sh LABEL run: lane table, first-3-round wall per turn (rank 1), [PRECLEAR] / final-chunk [PREFILLMEM] / cache-limit lines.
L=${1:?label}
D=~/.hermes/cache/scratch/stall
mkdir -p "$D"
echo "=== $L lane table"; tail -n +2 ~/.hermes/cache/scratch/lane_$L.txt | grep -v "^DONE" | cut -c1-120
~/.hermes/bin/s1 'sed -e "s/\x1b\[[0-9;]*m//g" ~/exo.log | grep -a -E "ROUNDMEM|turn reuse|PREFILLMEM|PRECLEAR|mlx cache limit" | sed -e "s/.*Runner stderr: //"' > "$D/${L,,}_s1_lines.txt"
echo "=== $L first rounds (rank 1)"
python3 ~/.hermes/scripts/dsv41/depth/gamma_ab_report.py "$D/${L,,}_s1_lines.txt" --labels code,agent,prose 2>&1 | grep -E "start off|g=3 " | cut -c1-200
echo "=== $L PRECLEAR / PREFILLMEM(final chunk) / cache limit"
grep -a -E "PRECLEAR|mlx cache limit" "$D/${L,,}_s1_lines.txt" | sed -e 's/^\[ [^]]*\] //' | cut -c1-170
grep -a "PREFILLMEM" "$D/${L,,}_s1_lines.txt" | grep -a -E "rows=1[0-9]{3}/1[0-9]{3} " | sed -e 's/.*PREFILLMEM\] //' | cut -c1-170
