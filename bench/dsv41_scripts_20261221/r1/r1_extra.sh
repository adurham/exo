#!/usr/bin/env bash
# Extra trace runs while the lane is still up, started beside the orchestrator. The orchestrator's final fetch waits for $R1_VAULT/HOLD_FINAL,
# which this script removes when it is done (or fails, or runs out of time), so the restore is only ever delayed, never skipped.
#   r1_extra.sh <deadline_epoch>
#
#   1. wait for pass B's untraced 100K timing run (base100B) to finish
#   2. trace100B: the same 100K conversation, same salt, so the prefix cache answers the 97K prompt: decode at 100K depth (the target scenario)
#      is traced, plus the ~4K new tokens of the follow-up. Prefill of the 97K itself was timed untraced in base100B.
#   3. traceB: more conversations, cold (new salt), at the fast control channel's decode speed, for the miss-rate statistics
set -u
source "$(dirname "$0")/r1_env.sh"
DEADLINE=${1:?deadline epoch}
HOLD="$R1_VAULT/HOLD_FINAL"
trap 'rm -f "$HOLD"; log "EXTRA: finished, hold released"' EXIT
API=$(cat "$R1_VAULT/api_url" 2>/dev/null || echo "http://$S1_IP:52415")
log "EXTRA: waiting for base100B (deadline $(date -d @"$DEADLINE" '+%H:%M'))"
for i in $(seq 1 120); do
  n=$(wc -l < "$R1_VAULT/base100B/requests.jsonl" 2>/dev/null || echo 0)
  [ "${n:-0}" -ge 2 ] && break
  [ "$(date +%s)" -ge "$DEADLINE" ] && { log "EXTRA: deadline reached while waiting"; exit 0; }
  sleep 15
done
[ -e "$R1_VAULT/RIG_ABORT" ] && { log "EXTRA: rig abort marker present, not tracing"; exit 0; }
sleep 3
replay() {   # label salt mode chains max_followups max_tokens
  local out="$R1_VAULT/$1"; mkdir -p "$out"
  python3 "$R1_BIN/r1_replay.py" --api "$API" --model "$MODEL" --corpus "$R1_VAULT/corpus/corpus.jsonl" --out "$out" --mode trace \
    --chains "$4" --max-tokens "$6" --max-followups "$5" --label "$1" --ssh1 "$S1_SSH" --ssh2 "$S2_SSH" --salt "$2" \
    --timeout 1200 --stop-at "$DEADLINE" 2> "$out/replay.log"
}
log "EXTRA: trace100B start"
replay trace100B base100B trace c100k-01 1 400
log "EXTRA: trace100B rc=$?; traceB start"
replay traceB traceB trace c8k-04,c8k-05,c8k-06,c1k-02,c1k-03,c32k-02,c8k-07,c8k-08 99 400
log "EXTRA: traceB rc=$?"
