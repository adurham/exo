#!/bin/bash
# Launch-context experiment on Studio 2. Runs plewin_ctxbench.py (a) from this ssh session and (b) from a one-shot cron job (the context the dead-man and the
# watchdog start the lane from), (c) once more from ssh, and always puts the crontab back byte for byte.
#   plewin_ctx_run.sh
D="$HOME/llm/offload-view"
PY="$HOME/llm/current/bin/python"
cd "$D" || exit 1
crontab -l > "$D/crontab.ctxsave" 2>/dev/null
rm -f "$D/ctx_cron.txt" "$D/ctx_cron.err"
echo "--- (a) ssh session"
"$PY" "$D/plewin_ctxbench.py" ssh-1 2>/dev/null
# (b) one-shot cron job, started detached the way the guard starts the lane (nohup ... &)
{ cat "$D/crontab.ctxsave"; echo "* * * * * nohup $PY $D/plewin_ctxbench.py cron > $D/ctx_cron.txt 2> $D/ctx_cron.err & # PLE-CTXBENCH"; } | crontab -
echo "--- (b) cron one-shot armed at $(date '+%T'); waiting for the next minute boundary"
for _ in $(seq 1 130); do
  [ -s "$D/ctx_cron.txt" ] && break
  sleep 1
done
crontab "$D/crontab.ctxsave"
if diff <(crontab -l) "$D/crontab.ctxsave" >/dev/null; then echo "crontab restored byte for byte"; else echo "CRONTAB DIFFERS - fix by hand"; fi
cat "$D/ctx_cron.txt" 2>/dev/null || echo "cron run produced nothing; stderr: $(head -c 300 "$D/ctx_cron.err" 2>/dev/null)"
echo "--- (c) ssh session again"
"$PY" "$D/plewin_ctxbench.py" ssh-2 2>/dev/null
rm -f "$D/crontab.ctxsave"
