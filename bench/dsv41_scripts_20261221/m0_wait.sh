#!/usr/bin/env bash
# Block until a NEW line of the M0 window log matches an extended regex; print that line and exit 0, or exit 1 after the time limit.
# Event-driven: tail -F delivers lines as they are written; the 5 s read timeout only lets the loop check the clock.
#   m0_wait.sh REGEX [SECONDS=1500]            (M0_LOG overrides the log path, for tests)
f=${M0_LOG:-/mnt/vault/dsv41-1214-m0/window/window.log}
pat=${1:?usage: m0_wait.sh REGEX [SECONDS]}
limit=${2:-1500}
touch "$f"
coproc TAILER { exec tail -n 0 -F "$f" 2>/dev/null; }
end=$(( $(date +%s) + limit ))
rc=1
while [ "$(date +%s)" -lt "$end" ]; do
  if IFS= read -r -t 5 line <&"${TAILER[0]}"; then
    if printf '%s\n' "$line" | grep -E -q "$pat"; then printf '%s\n' "$line"; rc=0; break; fi
  fi
done
kill "$TAILER_PID" 2>/dev/null || true
[ "$rc" = 0 ] || echo "timeout after ${limit}s waiting for: $pat"
exit "$rc"
