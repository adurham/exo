#!/usr/bin/env bash
# Sleep until a local HH:MM (today, or tomorrow if already past), then exit 0. Used as an event-driven wake-up.
t=${1:?usage: wake_at.sh HH:MM}
target=$(date -d "today $t" +%s); now=$(date +%s); [ "$target" -le "$now" ] && target=$(date -d "tomorrow $t" +%s)
while [ "$(date +%s)" -lt "$target" ]; do sleep 20; done
echo "WAKE $(date '+%F %T') (target $t)"
