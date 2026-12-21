#!/bin/bash
# Idempotent restore of Studio 2's STOCK Qwen4 lane after (or during) a PLE-offload window. Safe to run any number of times, from the orchestrator
# or from the cron dead-man (ple_guard.sh). It does nothing at all when no window state is left over, so it can never kill a healthy stock lane.
#
#   ple_restore.sh [REASON]        env PLE_DRYRUN=1 only logs what it would do; PLE_ROOT overrides the state directory (tests)
#
# Window state = any of: WINDOW_ACTIVE marker, the hold file, the model path being a symlink, the .REAL directory, a PLE_ test process.
# Restore = stop my processes, stop whatever serves :52600, put the original model directory back, drop the markers, the hold and the cron
# dead-man line, start the stock lane through its own launcher (which re-checks the rig signals itself).
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
D="${PLE_ROOT:-$HOME/llm/offload-view}"
STATE="${PLE_STATE:-$HOME/.exo}"
HOLD="$STATE/hold-local-llm"
ORIG="${PLE_ORIG:-$HOME/.exo/models/mlx-community--Qwen4-35B-A3B-oQ8e-mtp}"
REAL="$ORIG.REAL"
LOGF="$D/window.log"
DRY="${PLE_DRYRUN:-0}"
PORT="${PLE_PORT:-52600}"          # tests use a port nothing listens on
NOSTART="${PLE_NO_START:-0}"        # tests: do not start the stock lane
START_CMD="${PLE_START_CMD:-bash $HOME/bin/studio-llm.sh}"   # tests: a harmless command instead of the lane launcher
SELFKEY="${PLE_SELFSSH_KEY:-$HOME/.ssh/id_ed25519_exo_automation}"
STARTLOG="${PLE_START_LOG:-$HOME/Library/Logs/studio-llm.cron.log}"
PROCPAT="${PLE_PROC_PAT:-[p]lewin_}"  # my probe / eval processes; tests point this at a pattern nothing matches
REASON="${1:-manual}"
mkdir -p "$D"
say() { echo "$(date '+%F %T') [restore] $*" >> "$LOGF"; }
act() { if [ "$DRY" = 1 ]; then say "DRY: $*"; else say "do: $*"; eval "$@" >> "$LOGF" 2>&1; fi; }

# single flight; a lock older than 15 minutes belongs to a dead run
LOCK="$D/restore.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  age=$(( $(date +%s) - $(stat -f %m "$LOCK" 2>/dev/null || echo 0) ))
  [ "$age" -gt 900 ] || { say "another restore is running (lock ${age}s old) - exiting"; exit 0; }
  rmdir "$LOCK" 2>/dev/null; mkdir "$LOCK" 2>/dev/null || exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT INT TERM

has_state=0
[ -f "$D/WINDOW_ACTIVE" ] && has_state=1
[ -L "$ORIG" ] && has_state=1
[ -d "$REAL" ] && has_state=1
crontab -l 2>/dev/null | grep -q PLE-LOCAL-GUARD && has_state=1
pgrep -f "$PROCPAT" >/dev/null 2>&1 && has_state=1
if [ "$has_state" = 0 ]; then
  say "nothing to restore ($REASON): no window marker, no symlink, no .REAL, no guard line, no test process"
  exit 0
fi
say "START ($REASON)"

# 1. my own processes first (probe, eval), then anything serving the lane port: lane B, or a lane that failed to start
for pid in $(pgrep -f "$PROCPAT"); do act "kill -TERM $pid"; done
sleep 1
pat="[m]lx_vlm.server.*$PORT"
pids=$(pgrep -f "$pat")
if [ -n "$pids" ]; then
  act "kill -TERM $pids"
  if [ "$DRY" != 1 ]; then
    for _ in $(seq 1 40); do pgrep -f "$pat" >/dev/null 2>&1 || break; sleep 1; done
    pids=$(pgrep -f "$pat")
    [ -z "$pids" ] || act "kill -KILL $pids"
  fi
fi
for pid in $(pgrep -f "$PROCPAT"); do act "kill -KILL $pid"; done

# 2. the original model directory goes back (the lane's path must be a real directory with its weights)
[ -L "$ORIG" ] && act "rm -f '$ORIG'"
if [ ! -e "$ORIG" ] && [ -d "$REAL" ]; then act "mv '$REAL' '$ORIG'"; fi
if [ "$DRY" != 1 ]; then
  if [ ! -d "$ORIG" ] || [ -L "$ORIG" ] || [ ! -f "$ORIG/model-00001-of-00013.safetensors" ] || [ ! -f "$ORIG/config.json" ]; then
    say "FATAL: the original model directory is not back in place ($ORIG) - NOT starting a lane, fix by hand"
    exit 2
  fi
fi

# 3. window state: markers, hold, the dead-man's own cron line
act "rm -f '$D/WINDOW_ACTIVE' '$D/WINDOW_HEARTBEAT' '$D/rigcount' '$HOLD'"
if crontab -l 2>/dev/null | grep -q PLE-LOCAL-GUARD; then
  if [ "$DRY" = 1 ]; then say "DRY: remove the PLE-LOCAL-GUARD cron line"; else
    crontab -l 2>/dev/null | grep -v PLE-LOCAL-GUARD > "$D/cron.restore.tmp"
    err=$(crontab "$D/cron.restore.tmp" 2>&1)
    if crontab -l 2>/dev/null | grep -q PLE-LOCAL-GUARD; then
      # seen 2026-12-17: a restore fired FROM cron could not edit the crontab and the old message claimed success; the line is inert without WINDOW_ACTIVE
      say "WARNING: the guard cron line is STILL installed (crontab edit failed: ${err:-no message}); remove it from an ssh session: crontab -l | grep -v PLE-LOCAL-GUARD | crontab -"
      echo "$(date '+%F %T') guard cron line left behind" > "$D/CRON_LINE_LEFT"
    else
      rm -f "$D/cron.restore.tmp" "$D/CRON_LINE_LEFT"
      say "cron: guard line removed, $(crontab -l | wc -l | tr -d ' ') lines left"
    fi
  fi
fi

# 4. the stock lane, through its own launcher (it refuses on its own while a rig or a multi-node lane is present)
# A lane started from a cron/launchd context inherits QoS "utility": single-thread CPU work 2.8x slower, decode ~45% slower (measured 2026-12-17,
# plewin_ctxbench.py; taskpolicy cannot undo it). From an ssh session the QoS is "default". From cron the start therefore goes through `ssh localhost` with the
# host's own automation key (authorised on itself, tested from a cron context); if that fails the lane is started directly, a marker says so.
start_lane() {
  if [ -n "${SSH_CONNECTION:-}" ]; then
    rm -f "$D/SLOW_QOS_LANE"
    nohup $START_CMD >> "$STARTLOG" 2>&1 < /dev/null &
    say "stock lane start issued from this ssh session (pid $!)"
    return
  fi
  if [ -r "$SELFKEY" ] && ssh -o BatchMode=yes -o ConnectTimeout=8 -o IdentitiesOnly=yes -i "$SELFKEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null localhost "nohup $START_CMD >> '$STARTLOG' 2>&1 < /dev/null &" 2>/dev/null; then
    rm -f "$D/SLOW_QOS_LANE"
    say "stock lane start issued through ssh localhost (QoS default)"
    return
  fi
  say "WARNING: the self-ssh start did not work; starting from the cron/launchd context: the lane will decode ~45% slower than one started from ssh. Restart it from an ssh session: bash $D/plewin_restart_live.sh"
  echo "$(date '+%F %T') $REASON" > "$D/SLOW_QOS_LANE"
  nohup $START_CMD >> "$STARTLOG" 2>&1 < /dev/null &
  say "stock lane start issued directly (pid $!)"
}
if [ "$DRY" != 1 ] && [ "$NOSTART" != 1 ]; then
  start_lane
else
  say "stock lane start skipped (dry run or test)"
fi
say "DONE ($REASON)"
exit 0
