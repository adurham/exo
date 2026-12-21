#!/bin/bash
# Workstation-side heartbeat for the Studio 2 window: touch WINDOW_HEARTBEAT on the Studio every 60 s. The Studio-local dead-man (ple_guard.sh, cron) restores the
# stock lane when this stops for 15 minutes (the workstation died) or at its own hard stop. At PLE_DEADLINE_EPOCH (the promised end of the window) THIS script
# restores the lane over ssh instead: a lane started from an ssh session runs at QoS "default", one started from cron at "utility" (decode ~45% slower).
# Run as a transient user unit so it survives a gateway restart:
#   PLE_DEADLINE_EPOCH=$(( $(date +%s) + 5400 )) systemd-run --user --unit=dsv41-ple-heartbeat -E PLE_DEADLINE_EPOCH --collect /usr/bin/bash ~/.hermes/scripts/dsv41/ple/ple_heartbeat.sh
# Stops by itself when the window is over (WINDOW_ACTIVE gone) or after 4 hours.
DEADLINE="${PLE_DEADLINE_EPOCH:-0}"
end=$(( $(date +%s) + 14400 ))
while [ "$(date +%s)" -lt "$end" ]; do
  if [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "$(date '+%F %T') window deadline reached - restoring Studio 2 over ssh"
    ssh -o BatchMode=yes -o ConnectTimeout=15 macstudio-m4-2 'bash ~/llm/offload-view/ple_restore.sh "workstation heartbeat: window deadline"' 2>&1 | tail -3
    exit 0
  fi
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=8 macstudio-m4-2 'if [ -f ~/llm/offload-view/WINDOW_ACTIVE ]; then touch ~/llm/offload-view/WINDOW_HEARTBEAT; echo beat; else echo over; fi' 2>/dev/null)
  case "$out" in
    over) echo "$(date '+%F %T') window is over - heartbeat stops"; exit 0;;
    beat) ;;
    *) echo "$(date '+%F %T') no answer from Studio 2 (will retry)";;
  esac
  sleep 60
done
