#!/bin/bash
# Inside ONE cron firing: does going through ssh-to-itself (an existing, already-authorized key) give the child a normal ssh session's QoS?
#   A: ssh localhost runs the benchmark in the foreground          (what a cron job calling a restart script over ssh would do)
#   B: ssh localhost starts it detached with nohup ... &            (exactly how a lane would be started), output to a file
# Results in ctx_variants3.txt (+ .err); the last line is DONE.
D="$HOME/llm/offload-view"
PY="$HOME/llm/current/bin/python"
KEY="$HOME/.ssh/id_ed25519_exo_automation"
out="$D/ctx_variants3.txt"
: > "$out"; : > "$out.err"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=8 -o IdentitiesOnly=yes -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null localhost"
echo "### plain cron child (baseline)" >> "$out"
"$PY" "$D/plewin_ctxbench.py" cron-plain >> "$out" 2>> "$out.err"
echo "### A: ssh localhost, foreground" >> "$out"
$SSH "$PY $D/plewin_ctxbench.py cron-selfssh-fg" >> "$out" 2>> "$out.err"
echo "### B: ssh localhost, nohup ... & (detached, like a lane start)" >> "$out"
rm -f "$D/ctx_v3b.txt"
$SSH "nohup $PY $D/plewin_ctxbench.py cron-selfssh-nohup > $D/ctx_v3b.txt 2>/dev/null < /dev/null &" >> "$out" 2>> "$out.err"
for _ in $(seq 1 60); do [ -s "$D/ctx_v3b.txt" ] && break; sleep 1; done
cat "$D/ctx_v3b.txt" >> "$out" 2>/dev/null
echo "DONE" >> "$out"
