#!/bin/bash
# Runs inside ONE cron firing (see plewin_ctx_run2.sh): the same benchmark under each candidate launch wrapper, one after another, results in ctx_variants.txt.
D="$HOME/llm/offload-view"
PY="$HOME/llm/current/bin/python"
out="$D/ctx_variants.txt"
: > "$out"
run() {
  label="$1"; shift
  echo "### $label" >> "$out"
  "$@" "$PY" "$D/plewin_ctxbench.py" "$label" >> "$out" 2>> "$out.err"
}
run plain /usr/bin/env
run taskpolicy-a /usr/sbin/taskpolicy -a
run taskpolicy-t0-l0 /usr/sbin/taskpolicy -t 0 -l 0
run taskpolicy-a-t0-l0 /usr/sbin/taskpolicy -a -t 0 -l 0
run taskpolicy-B-self /bin/bash -c '/usr/sbin/taskpolicy -B -p $$; exec "$@"' _
echo "DONE" >> "$out"
