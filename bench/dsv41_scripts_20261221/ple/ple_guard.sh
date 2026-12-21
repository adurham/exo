#!/bin/bash
# Studio-local dead-man for a PLE-offload window. Installed as ONE cron line (every minute, marker PLE-LOCAL-GUARD) by `ple_ctl.sh arm` and removed by the
# restore. It survives a dead workstation, a dropped link and a reboot, and does NOTHING unless a window is armed (WINDOW_ACTIVE) AND the hold file exists.
#
# It calls ple_restore.sh when
#   * the controller's heartbeat (WINDOW_HEARTBEAT, touched every minute by the workstation) is older than PLE_MAX_STALE seconds (default 900): the
#     controller died, so the lane must come back soon, not at the hard stop;
#   * the window is older than PLE_MAX_AGE seconds (the hard stop);
#   * a game rig is present on two consecutive checks (the rigs always win; the stock rig guard only stops mlx_vlm servers, not my eval processes).
# PLE_DRYRUN=1 only logs; PLE_ROOT / PLE_STATE override the directories (tests).
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
D="${PLE_ROOT:-$HOME/llm/offload-view}"
STATE="${PLE_STATE:-$HOME/.exo}"
HOLD="$STATE/hold-local-llm"
ACTIVE="$D/WINDOW_ACTIVE"
BEAT="$D/WINDOW_HEARTBEAT"
LOGF="$D/window.log"
MAXAGE="${PLE_MAX_AGE:-8100}"
MAXSTALE="${PLE_MAX_STALE:-900}"
RIGCHECK="${PLE_RIGCHECK:-$HOME/bin/studio-llm-rig-check.sh}"
say() { echo "$(date '+%F %T') [guard] $*" >> "$LOGF"; }

[ -f "$ACTIVE" ] || { rm -f "$D/rigcount"; exit 0; }
[ -f "$HOLD" ] || exit 0      # armed but the lane has not been taken down yet (or the hold is someone else's state): nothing to roll back

now=$(date +%s)
age=$(( now - $(stat -f %m "$ACTIVE" 2>/dev/null || echo "$now") ))
beat=$(stat -f %m "$BEAT" 2>/dev/null || stat -f %m "$ACTIVE" 2>/dev/null || echo "$now")
stale=$(( now - beat ))
reason=""
[ "$age" -gt "$MAXAGE" ] && reason="the window is ${age}s old (hard stop ${MAXAGE}s)"
[ -z "$reason" ] && [ "$stale" -gt "$MAXSTALE" ] && reason="no heartbeat from the controller for ${stale}s (limit ${MAXSTALE}s)"
if [ -z "$reason" ] && [ -x "$RIGCHECK" ]; then
  out=$("$RIGCHECK" 2>&1); rc=$?
  if [ "$rc" -ne 0 ]; then
    c=$(( $(cat "$D/rigcount" 2>/dev/null || echo 0) + 1 )); echo "$c" > "$D/rigcount"
    say "rig check rc=$rc ($(echo "$out" | tr '\n' ' ')) count=$c"
    [ "$c" -ge 2 ] && reason="a game rig is present on this Studio ($out)"
  else
    rm -f "$D/rigcount"
  fi
fi
[ -n "$reason" ] || exit 0
say "FIRING: $reason"
echo "$(date '+%F %T') $reason" > "$D/guard_fired"
exec bash "$D/ple_restore.sh" "guard: $reason"
