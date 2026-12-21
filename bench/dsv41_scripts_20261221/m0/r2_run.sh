#!/usr/bin/env bash
# R2 orchestrator (runs on the workstation): measure what Studio 1's SSD really delivers for the DSv4.1 expert-miss access pattern.
#   r2_run.sh [--quick]      --quick: 3 conditions each, 60 s caps (smoke test)
# Replays the real miss schedule (r2_schedule.py) layer-serially with uncached reads of Studio 1's own old-lane weight files, idle and with a
# Qwen4 stream decoding on Studio 1 at the same time, then writes $R1_VAULT/r2/R2_SUMMARY.md. Touch $R1_VAULT/r2/STOP to end it early.
# Nothing on the Studios is stopped, started or written except ~/exo-r1-traces/r2/ (schedules, one results file).
set -u
source "$(dirname "$0")/r1_env.sh"
R2="$R1_VAULT/r2"; mkdir -p "$R2"
SD=/Users/adam.durham/exo-r1-traces/r2
MODELDIR='/Users/adam.durham/.exo/models/dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw'
QAPI="http://$S1_IP:$Q4_PORT"
QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1
CAP=120; [ "$QUICK" = 1 ] && CAP=60
r2log() { echo "$(date '+%F %T') [r2] $*" | tee -a "$R2/r2.log" >&2; }
[ -e "$R2/STOP" ] && mv "$R2/STOP" "$R2/STOP.old.$(date +%s)"
QSTOP="$R2/QWEN_STOP"; [ -e "$QSTOP" ] && mv "$QSTOP" "$QSTOP.old.$(date +%s)"
cleanup() { : > "$QSTOP"; s1 "touch $SD/STOP" >/dev/null 2>&1; }
trap cleanup EXIT

# ---- preflight
[ "$(q4_up 1)" = 200 ] || { r2log "ABORT: Qwen4 on Studio 1 does not answer"; exit 2; }
n=$(s1 "ls $MODELDIR/*.safetensors 2>/dev/null | wc -l | tr -d ' '"); [ "${n:-0}" -ge 30 ] || { r2log "ABORT: old-lane shards missing on Studio 1 ($n)"; exit 2; }
if s1 'ls ~/.exo/hold-local-llm >/dev/null 2>&1'; then r2log "ABORT: a hold file is present on Studio 1"; exit 2; fi
if exo_running 1; then r2log "ABORT: the cluster lane is running on Studio 1"; exit 2; fi
r2log "preflight ok: $n shards, Qwen4 up, no hold, no cluster lane; CAP=${CAP}s per run"
python3 "$R1_BIN/r2_schedule.py" --out "$R2" --fracs 0.49,0.59 2>&1 | while IFS= read -r l; do r2log "  $l"; done
s1 "mkdir -p $SD && rm -f $SD/STOP" >/dev/null 2>&1
scp -q -o BatchMode=yes -i "$HOME/.ssh/id_mac_fleet" -o HostKeyAlias=macstudio-m4-1 "$R2"/schedule_f*.npz "$R1_BIN/remote/r2_replay.py" "adam.durham@$S1_IP:$SD/" || { r2log "ABORT: copy failed"; exit 3; }

# ---- Qwen4 alone (baseline decode speed on Studio 1)
r2log "Qwen4 baseline: 75 s of one decoding stream"
python3 "$R1_BIN/r2_qwen_load.py" "$QAPI" "$R2/qwen_baseline.jsonl" "$QSTOP" 75 >/dev/null 2>&1
r2log "baseline done: $(jq -s -c '[.[] | select(.decode_tok_s != null) | .decode_tok_s] | {n: length, median: (sort | .[(length/2|floor)] // null)}' "$R2/qwen_baseline.jsonl")"

# ---- conditions
conds=()
if [ "$QUICK" = 1 ]; then
  conds=("8.0 1 0.59" "6.0 4 0.59" "6.0 4 0.49")
else
  for share in 8.0 6.0; do for split in 1 4; do for f in 0.49 0.59; do conds+=("$share $split $f"); done; done; done
fi
run_matrix() {  # $1 = tag (idle|qwen)
  local tag=$1 c share split f label out
  for c in "${conds[@]}"; do
    [ -e "$R2/STOP" ] && { r2log "STOP file: ending"; return 1; }
    read -r share split f <<<"$c"
    label="${tag}_f${f}_read${share}_split${split}"
    out=$(s1 "$VENV_PY $SD/r2_replay.py --schedule $SD/schedule_f${f}.npz --dir $MODELDIR --read-mib $share --split $split --passes 400 --label $label --out $SD/results.jsonl --max-seconds $CAP --stopfile $SD/STOP" 2>&1 | tail -1)
    echo "$out" >> "$R2/results.jsonl"
    r2log "$label: $(echo "$out" | jq -c '{passes, io_ms_tok: .io_ms_per_token_mean, p95: .io_ms_per_token_p95, gbps: .gbps_effective, tps100k: .tps_at_100k, tps100k_p95: .tps_at_100k_p95}' 2>/dev/null || echo "$out" | cut -c1-160)"
    sleep 4
  done
}
r2log "idle matrix (${#conds[@]} runs)"
run_matrix idle
[ -e "$R2/STOP" ] && exit 0
r2log "Qwen4 decoding on Studio 1 beside the replay"
python3 "$R1_BIN/r2_qwen_load.py" "$QAPI" "$R2/qwen_during.jsonl" "$QSTOP" 3000 >/dev/null 2>&1 &
LOADPID=$!
sleep 25
t_load_start=$(date +%s)
run_matrix qwen
: > "$QSTOP"; wait "$LOADPID" 2>/dev/null
r2log "Qwen4 during replay: $(jq -s -c --argjson t0 "$t_load_start" '[.[] | select(.decode_tok_s != null and .start >= $t0) | .decode_tok_s] | {n: length, median: (sort | .[(length/2|floor)] // null)}' "$R2/qwen_during.jsonl")"

# ---- summary
{
  echo "# R2: Studio 1 SSD under the DSv4.1 miss schedule ($(date '+%F %T'))"
  echo
  echo "Replay of the real decode miss schedule (LRU at f resident, 14 conversations), layer-serial, uncached reads at random offsets of the old lane's 198 GiB of weights on Studio 1. read = MiB per missed expert per rank (8.0 = today's 67% read, 6.0 = per-rank files); split = parallel sub-reads per expert. tok/s = 1000 / (compute + 3.3 hook + measured blocking IO per token), compute 33.6 ms (100K) / 30.4 ms (pooled)."
  echo
  echo "| condition | passes | IO ms/token mean | p95 | GB/s while blocked | tok/s @100K | tok/s @100K at p95 IO | tok/s pooled |"
  echo "|---|---|---|---|---|---|---|---|"
  jq -r '[.label, (.passes|tostring), (.io_ms_per_token_mean|tostring), (.io_ms_per_token_p95|tostring), (.gbps_effective|tostring), (.tps_at_100k|tostring), (.tps_at_100k_p95|tostring), (.tps_pooled|tostring)] | "| " + join(" | ") + " |"' "$R2/results.jsonl" 2>/dev/null
  echo
  echo "Qwen4 on Studio 1 (median decode tok/s of one stream): alone $(jq -s -r '[.[] | select(.decode_tok_s != null) | .decode_tok_s] | sort | .[(length/2|floor)] // "n/a"' "$R2/qwen_baseline.jsonl"), beside the replay $(jq -s -r --argjson t0 "${t_load_start:-0}" '[.[] | select(.decode_tok_s != null and .start >= $t0) | .decode_tok_s] | sort | .[(length/2|floor)] // "n/a"' "$R2/qwen_during.jsonl" 2>/dev/null)"
} > "$R2/R2_SUMMARY.md"
r2log "wrote $R2/R2_SUMMARY.md"
touch "$R2/DONE"
