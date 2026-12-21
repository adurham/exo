#!/usr/bin/env bash
# After the window: merge every traced run into one dataset, regenerate the simulation with the measured inputs, and write ANALYSIS.md.
#   r1_finish.sh [--wait]      --wait: block until $R1_VAULT/DONE exists (up to 45 min)
set -u
source "$(dirname "$0")/r1_env.sh"
V="$R1_VAULT"
if [ "${1:-}" = "--wait" ]; then
  for _ in $(seq 1 270); do [ -e "$V/DONE" ] && break; sleep 10; done
fi
log "FINISH: building the merged dataset"
FINAL="$V/final/trace_rank0.bin"
[ -s "$FINAL" ] || { log "FINISH: $FINAL missing, trying the pass-B copy from the Studio"; mkdir -p "$V/final"; scp -q -o BatchMode=yes macstudio-m4-2:exo-r1-traces/trace_rank0.bin "$FINAL" 2>/dev/null; }
cat "$V/trace100B/requests.jsonl" "$V/traceB/requests.jsonl" > "$V/passB_requests.jsonl" 2>/dev/null
specs=("$V/traceA/trace_rank0.bin:$V/traceA/requests.jsonl")
[ -s "$FINAL" ] && [ -s "$V/passB_requests.jsonl" ] && specs+=("$FINAL:$V/passB_requests.jsonl:c1k-02,c1k-03")
python3 "$R1_BIN/r1_merge.py" "$V/all" "${specs[@]}" > "$V/all_merge.log" 2>&1
cat "$V/all_merge.log" | while IFS= read -r l; do log "  $l"; done
python3 "$R1_BIN/r1_post.py" --data-dir all > "$V/all_post.log" 2>&1
python3 "$R1_BIN/r1_variance.py" "$V/all/trace_rank0.bin" "$V/all/requests.jsonl" --fracs 0.3,0.4,0.5,0.6,0.7 > "$V/all_variance.txt" 2>&1
python3 "$R1_BIN/decision_surface_v3.py" > "$V/all_decision_surface.txt" 2>&1
{
  echo "# R1 analysis (auto-generated $(date '+%F %T'))"
  echo
  echo "## Inputs"; sed 's/^/    /' "$V/all_merge.log"; echo; sed 's/^/    /' "$V/POST.md" 2>/dev/null
  echo; echo "## Miss curve variance across conversations"; echo; sed 's/^/    /' "$V/all_variance.txt"
  echo; echo "## Decision surface on the measured curve"; echo; sed 's/^/    /' "$V/all_decision_surface.txt"
  echo; echo "## Simulation tables"; echo; echo "see $V/all/sim.md (and sim_extended.md); the pass-A table traceA/sim_slowchannel.md used a compute time measured on a slow control channel and is superseded"
} > "$V/ANALYSIS.md"
log "FINISH: wrote $V/ANALYSIS.md"
