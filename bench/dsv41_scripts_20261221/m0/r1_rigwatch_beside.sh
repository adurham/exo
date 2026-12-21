#!/usr/bin/env bash
# The --beside variant of r1_rigwatch.sh: the Qwen4 lanes were never paused, so there is nothing to restore. Two reasons to stop the CLUSTER lane (graceful, Qwen-safe) and flag the
# window to abort, polled every ~20 s:
#   1. Studio 2 is also the game-rig box and the rigs always win: the Qwen4 rig guard stops only the mlx_vlm server, so poll the same rig check it uses (twice in a row).
#   2. memory: the cluster lane's pool and the live Qwen4 lane share each Studio's RAM, and Studio 1's lane grows with Hermes traffic (prompt cache). If swap used grows by more than
#      2 GiB over what it was at the start on either Studio (twice in a row), a lane is being squeezed: stop the cluster lane before the production Qwen4 lane suffers.
#   r1_rigwatch_beside.sh [poll_seconds]      runs until killed; exits after triggering
set -u
source "$(dirname "$0")/r1_env.sh"
POLL=${1:-20}
log "RIGWATCH(beside) start (poll ${POLL}s): rig check on Studio 2, swap growth > 2 GiB on either Studio"
swap_used_mb() { on "$1" "sysctl -n vm.swapusage" 2>/dev/null | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p' | cut -d. -f1; }
base1=$(swap_used_mb 1); base2=$(swap_used_mb 2); base1=${base1:-0}; base2=${base2:-0}
log "RIGWATCH(beside): swap used at start S1=${base1}M S2=${base2}M"
bad=0; mem_bad=0
stop_cluster() {
  touch "$R1_VAULT/RIG_ABORT"
  for n in 1 2; do on "$n" 'bash ~/exo-r1-traces/bin/exo_graceful_shutdown.sh 20 2>&1 | tail -2; rm -f ~/exo-r1-traces/ENABLE ~/exo-r1-traces/HOOK; true' >/dev/null 2>&1; done
}
while :; do
  out=$(s2 '~/bin/studio-llm-rig-check.sh 2>&1; echo "rc=$?"' 2>/dev/null | tr '\n' ' ')
  case "$out" in
    *"rc=0"*) bad=0 ;;
    *"rc=1"*|*"rc=2"*) bad=$((bad + 1)); log "RIGWATCH(beside): rig signal on Studio 2 ($bad/2): $out" ;;
    *) : ;;   # ssh hiccup: unknown, neither clear nor present
  esac
  if [ "$bad" -ge 2 ]; then
    log "RIGWATCH(beside): a game rig is active on Studio 2 -> stopping the cluster lane on both Studios now"
    stop_cluster
    exit 0
  fi
  s1u=$(swap_used_mb 1); s2u=$(swap_used_mb 2)
  if [ -n "${s1u:-}" ] && [ -n "${s2u:-}" ] && { [ $((s1u - base1)) -gt 2048 ] || [ $((s2u - base2)) -gt 2048 ]; }; then
    mem_bad=$((mem_bad + 1)); log "RIGWATCH(beside): swap grew (S1 ${base1}->${s1u}M, S2 ${base2}->${s2u}M) ($mem_bad/2)"
  else
    mem_bad=0
  fi
  if [ "$mem_bad" -ge 2 ]; then
    log "RIGWATCH(beside): memory pressure on a Studio -> stopping the cluster lane on both Studios now (the Qwen4 lanes are left alone)"
    stop_cluster
    exit 0
  fi
  sleep "$POLL"
done
