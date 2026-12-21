#!/usr/bin/env bash
# chain_watch.sh UNIT OUTFILE [LINES] -- block until the systemd user unit UNIT has ended, then print the tail of OUTFILE (used as a tracked background job so the agent is woken when a chain finishes).
UNIT=$1
OUT=$2
N=${3:-40}
while systemctl --user is-active --quiet "$UNIT"; do sleep 60; done
echo "== unit $UNIT ended at $(date '+%F %T')"
systemctl --user show "$UNIT" -p Result -p ExecMainStatus 2>/dev/null | tr '\n' ' '
echo
tail -n "$N" "$OUT" 2>/dev/null | cut -c1-260
