#!/usr/bin/env bash
# (Re)launch the resident DeepSeek-V4.1 cluster lane (TP=2, both Studios) during a dev session in which the Qwen4 lanes are already paused (`dsv-mode on`, idle watcher stopped).
# Stops a running lane first (graceful, SIGTERM only), launches with the given extra env, proves the uncensor hook on both ranks and prints the API.
#   dev_launch.sh TAG [ENV=VAL ...]        e.g.  dev_launch.sh BD1 EXO_DSV41_ROUND_MEM=1 EXO_DSV41_PREFILL_MEM=8
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
R1="$HERE/../m0"
export R1_BRANCH="${DSV_BRANCH:-stream/engine-20261217}"
source "$R1/r1_env.sh"
TAG=${1:-BD}; shift || true

if [ "$(q4_up 1)" = 200 ] || [ "$(q4_up 2)" = 200 ]; then echo "dev_launch: a Qwen4 lane is answering: run 'dsv-mode on' first" >&2; exit 3; fi
# Both ranks must get SIGTERM at the same moment: the park-on-shutdown checkpoint (EXO_DSV41_SHUTDOWN_PARK=1) is a coordinated all-or-nothing exchange between the two runners,
# and a rank that is signalled seconds before its peer hits "[jaccl] Send failed errno=32" and parks nothing.
SHUT_PIDS=""
for n in 1 2; do
  if exo_running "$n"; then
    log "dev_launch: lane up on Studio $n: stopping it first"
    ( on "$n" 'bash ~/exo-r1-traces/bin/exo_graceful_shutdown.sh 20 2>&1 | tail -2; rm -f ~/exo-r1-traces/HOOK ~/exo-r1-traces/DSV_READY' ) &
    SHUT_PIDS="$SHUT_PIDS $!"
  fi
done
[ -n "$SHUT_PIDS" ] && wait $SHUT_PIDS
sleep 3
bash "$R1/r1_launch.sh" "$TAG" "$@"; rc=$?
if [ "$rc" != 0 ] && [ "$rc" != 8 ]; then log "dev_launch: the lane did not come up (rc=$rc)"; exit 4; fi
API_URL=$(cat "$R1_VAULT/api_url" 2>/dev/null)
for n in 1 2; do on "$n" "find ~/exo-r1-traces -name 'hook_calls_rank*.txt' -delete; touch ~/exo-r1-traces/HOOK"; done
sleep 1
python3 "$R1/r1_ping.py" "$API_URL" "$MODEL" > /dev/null 2>&1 || { log "dev_launch: hook ping failed"; exit 5; }
c1=""; c2=""
for _ in 1 2 3 4 5 6 7 8 9 10; do   # the counter file is written a moment after the call
  sleep 1
  c1=$(s1 "find ~/exo-r1-traces -name 'hook_calls_rank*.txt' -exec cat {} + | awk '{print \$1}' | head -1"); c2=$(s2 "find ~/exo-r1-traces -name 'hook_calls_rank*.txt' -exec cat {} + | awk '{print \$1}' | head -1")
  [ -n "$c1" ] && [ -n "$c2" ] && break
done
log "dev_launch: hook calls S1=${c1:-none} S2=${c2:-none}"
[ "${c1:-0}" -ge 1 ] 2>/dev/null && [ "${c2:-0}" -ge 1 ] 2>/dev/null || { log "dev_launch: the hook is not proven on both ranks"; exit 6; }
s1 'touch ~/exo-r1-traces/DSV_READY'
echo "UP $API_URL model $MODEL"
