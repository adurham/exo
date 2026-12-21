#!/usr/bin/env bash
# Start the streaming window (DeepSeek-V4.1-Flash-1214 resident vs streamed experts on both Studios). Creates transient systemd USER units, so it survives this chat session.
#   stream_schedule.sh now MINUTES [SLOTS=226,188] [CONFIGS] [PROBES]   start immediately; no new configuration after MINUTES; dead-man 40 min later
#   stream_schedule.sh --cancel                         stop it: a RUNNING window gets SIGTERM, restores both Qwen4 lanes and exits
# The dead-man (r1_restore.sh, idempotent) is armed BEFORE the window starts. The window pauses nothing until its own preflight passes.
set -eu
BIN="$HOME/.hermes/scripts/dsv41/m0"
V=/mnt/vault/dsv41-1214-m0/window
mkdir -p "$V/stream"
clean() {
  systemctl --user stop dsv41-stream-window.timer dsv41-stream-deadman.timer dsv41-stream-window.service dsv41-stream-deadman.service 2>/dev/null || true
  systemctl --user reset-failed 'dsv41-stream-*' 2>/dev/null || true
}
show() { systemctl --user list-timers --all --no-pager 2>/dev/null | grep -E "dsv41-stream|NEXT" | cut -c1-170; systemctl --user is-active dsv41-stream-window.service 2>/dev/null | sed 's/^/window service: /' || true; }
deadman() {   # $1 = epoch
  systemd-run --user --unit=dsv41-stream-deadman --description="streaming window dead-man: restore the Qwen4 lanes" \
    --on-calendar="$(date -d "@$1" '+%F %T')" --timer-property=AccuracySec=1s --collect \
    -p StandardOutput=append:"$V/stream/deadman.stdout" -p StandardError=append:"$V/stream/deadman.stdout" -p WorkingDirectory="$HOME" \
    /usr/bin/bash "$BIN/r1_restore.sh" >/dev/null
}
case "${1:-}" in
  --cancel) clean; show; echo "cancelled"; exit 0;;
  now)
    if systemctl --user is-active --quiet dsv41-stream-window.service || systemctl --user is-active --quiet dsv41-m0-window.service; then
      echo "a window is running: not starting another (use --cancel to stop the streaming one: it restores both lanes)" >&2; exit 2
    fi
    mins=${2:?minutes}; slots=${3:-226,188}; configs=${4:-}; probes=${5:-}
    extra=(); [ -n "$configs" ] && extra+=(--configs "$configs"); [ -n "$probes" ] && extra+=(--probes "$probes")
    now=$(date +%s); t_stop=$((now + mins * 60)); t_dead=$((t_stop + 40 * 60))
    clean
    deadman "$t_dead"
    systemd-run --user --unit=dsv41-stream-window --description="streaming window: 1214 on both Studios" --collect \
      -p StandardOutput=append:"$V/stream/window.stdout" -p StandardError=append:"$V/stream/window.stdout" -p WorkingDirectory="$HOME" \
      /usr/bin/python3 "$BIN/stream_window.py" --hard-stop "$(date -d "@$t_stop" +%H:%M)" --slots "$slots" "${extra[@]}" >/dev/null
    echo "STARTED $(date -d "@$now" '+%F %T'); no new configuration after $(date -d "@$t_stop" '+%F %T'); dead-man at $(date -d "@$t_dead" '+%F %T')"
    show;;
  *) echo "usage: stream_schedule.sh now MINUTES [SLOTS] | --cancel" >&2; exit 1;;
esac
