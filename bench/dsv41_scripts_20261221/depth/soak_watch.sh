#!/usr/bin/env bash
# soak_watch.sh -- block until the overnight soak's systemd user unit has ended, then print how it ended (used as a tracked background job so the agent is woken when the soak finishes).
UNIT=${1:-dsv41-overnight-soak}
while systemctl --user is-active --quiet "$UNIT"; do sleep 60; done
echo "== unit $UNIT ended at $(date '+%F %T')"
systemctl --user show "$UNIT" -p Result -p ExecMainStatus -p ActiveState 2>/dev/null | tr '\n' ' '; echo
RUN=$(ls -td ~/.hermes/cache/scratch/soak/overnight_* 2>/dev/null | head -1)
echo "== run dir: $RUN"
tail -n 25 "$RUN/harness.log" 2>/dev/null | cut -c1-220
echo "== SUMMARY.md"
cat "$RUN/SUMMARY.md" 2>/dev/null | cut -c1-300
