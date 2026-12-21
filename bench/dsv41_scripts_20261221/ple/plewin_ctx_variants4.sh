#!/bin/bash
# Inside ONE cron firing: the rendered studio-llm-start.sh (the Ansible wrapper) with the lane command replaced by the benchmark.
#   1 normal            self-ssh with the real key        -> expect QoS default, no fallback message
#   2 no key            key path does not exist           -> expect the direct fallback (QoS utility) and the "no key" log line
#   3 key not accepted  a key that exists but is not authorised on this host, 2 tries -> expect "self-ssh failed 2 times" and the direct fallback
# Results in ctx_variants4.txt, the wrapper's own log lines included; the last line is DONE.
D="$HOME/llm/offload-view"
PY="$HOME/llm/current/bin/python"
W="$D/studio-llm-start.test.sh"
out="$D/ctx_variants4.txt"
: > "$out"
run() {  # label, extra env...
  label="$1"; shift
  rm -f "$D/ctx_w_$label.log"
  env STUDIO_LLM_START_CMD="$PY $D/plewin_ctxbench.py wrapper-$label" STUDIO_LLM_START_LOG="$D/ctx_w_$label.log" "$@" /bin/bash "$W"
  for _ in $(seq 1 60); do grep -q '"label"' "$D/ctx_w_$label.log" 2>/dev/null && break; sleep 1; done
  echo "### $label" >> "$out"
  cat "$D/ctx_w_$label.log" >> "$out" 2>/dev/null
}
run normal STUDIO_LLM_SELFSSH_TRIES=3
run nokey STUDIO_LLM_SELFSSH_KEY=/nonexistent/key STUDIO_LLM_SELFSSH_TRIES=3
run badkey STUDIO_LLM_SELFSSH_KEY="$HOME/.ssh/id_ed25519_ootcopy" STUDIO_LLM_SELFSSH_TRIES=2
echo "DONE" >> "$out"
