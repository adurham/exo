#!/usr/bin/env bash
# wait_for_line.sh FILE REGEX [TAIL_LINES=80] [UNIT] -- block until a line matching REGEX (grep -E) appears in FILE (or UNIT, when given, is no longer active), then print the tail of FILE: a milestone watcher for a chain
# (used as a tracked background job so the agent is woken when a chain reaches a stage, without waiting for its end).
F=$1
RX=$2
N=${3:-80}
UNIT=${4:-}
while ! grep -q -E "$RX" "$F" 2>/dev/null; do
  if [ -n "$UNIT" ] && ! systemctl --user is-active --quiet "$UNIT"; then echo "(unit $UNIT ended before the pattern appeared)"; break; fi
  sleep 20
done
echo "== milestone '$RX' reached at $(date '+%F %T')"
tail -n "$N" "$F" | cut -c1-260
