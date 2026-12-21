#!/usr/bin/env bash
# Start or arm an M0 window (DeepSeek-V4.1-Flash-1214 on both Studios). Creates transient systemd USER units, so it survives this chat session.
#   m0_schedule.sh now [MINUTES=150]        start immediately; no new optional phase after MINUTES; dead-man 35 min later
#   m0_schedule.sh START STOP DEADMAN       arm for later, local times, e.g.  23:00 01:30 02:05
#   m0_schedule.sh --cancel                 remove armed timers; on a RUNNING window this stops it (SIGTERM: it restores both Qwen4 lanes and exits)
# The dead-man (r1_restore.sh, idempotent) is armed BEFORE the window starts, so a window that never gets going is still covered.
# The window pauses nothing until its own preflight passes (disk, files, RDMA, rig check, git state, unit tests, both lanes answering).
set -eu
BIN="$HOME/.hermes/scripts/dsv41/m0"
V=/mnt/vault/dsv41-1214-m0/window
mkdir -p "$V"
clean() {
  systemctl --user stop dsv41-m0-window.timer dsv41-m0-deadman.timer dsv41-m0-window.service dsv41-m0-deadman.service 2>/dev/null || true
  systemctl --user reset-failed 'dsv41-m0-*' 2>/dev/null || true
}
show() { systemctl --user list-timers --all --no-pager 2>/dev/null | grep -E "dsv41-m0|NEXT" | cut -c1-170; systemctl --user is-active dsv41-m0-window.service 2>/dev/null | sed 's/^/window service: /' || true; }
deadman() {   # $1 = epoch
  systemd-run --user --unit=dsv41-m0-deadman --description="M0 dead-man: restore the Qwen4 lanes" \
    --on-calendar="$(date -d "@$1" '+%F %T')" --timer-property=AccuracySec=1s --collect \
    -p StandardOutput=append:"$V/deadman.stdout" -p StandardError=append:"$V/deadman.stdout" -p WorkingDirectory="$HOME" \
    /usr/bin/bash "$BIN/r1_restore.sh" >/dev/null
}

# clean() would SIGTERM a window that is running (it restores the lanes and exits): only --cancel may do that on purpose
busy() {
  if systemctl --user is-active --quiet dsv41-m0-window.service; then
    echo "an M0 window is running (dsv41-m0-window.service): not starting or arming another. Use --cancel to stop it (restores both lanes)." >&2
    exit 2
  fi
}

case "${1:-}" in
  --cancel)
    clean; show; echo "cancelled"; exit 0;;
  now)
    busy
    mins=${2:-150}
    now=$(date +%s); t_stop=$((now + mins * 60)); t_dead=$((t_stop + 35 * 60))
    clean
    deadman "$t_dead"
    only=(); [ -n "${M0_ONLY:-}" ] && only=(--only "$M0_ONLY")      # e.g. M0_ONLY=preflight,quiesce,launch-M0,refusal for a short second window
    systemd-run --user --unit=dsv41-m0-window --description="M0 window: 1214 on both Studios" --collect \
      -p StandardOutput=append:"$V/window.stdout" -p StandardError=append:"$V/window.stdout" -p WorkingDirectory="$HOME" \
      /usr/bin/python3 "$BIN/m0_window.py" --hard-stop "$(date -d "@$t_stop" +%H:%M)" "${only[@]}" >/dev/null
    echo "STARTED $(date -d "@$now" '+%F %T'); no new optional phase after $(date -d "@$t_stop" '+%F %T'); dead-man at $(date -d "@$t_dead" '+%F %T')"
    show;;
  *)
    busy
    START=${1:-23:00}; STOP=${2:-01:30}; DEAD=${3:-02:05}
    now=$(date +%s)
    t_start=$(date -d "today $START" +%s); [ "$t_start" -le "$now" ] && t_start=$(date -d "tomorrow $START" +%s)
    day=$(date -d "@$t_start" +%F)
    t_dead=$(date -d "$day $DEAD" +%s); [ "$t_dead" -le "$t_start" ] && t_dead=$(date -d "$day $DEAD + 1 day" +%s)
    clean
    deadman "$t_dead"
    systemd-run --user --unit=dsv41-m0-window --description="M0 window: 1214 on both Studios" \
      --on-calendar="$(date -d "@$t_start" '+%F %T')" --timer-property=AccuracySec=1s --collect \
      -p StandardOutput=append:"$V/window.stdout" -p StandardError=append:"$V/window.stdout" -p WorkingDirectory="$HOME" \
      /usr/bin/python3 "$BIN/m0_window.py" --hard-stop "$STOP" >/dev/null
    echo "armed: window at $(date -d "@$t_start" '+%F %T') (hard stop $STOP), dead-man at $(date -d "@$t_dead" '+%F %T')"
    show;;
esac
