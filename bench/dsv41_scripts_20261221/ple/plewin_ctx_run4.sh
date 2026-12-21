#!/bin/bash
# Arm ONE cron firing of plewin_ctx_variants3.sh on Studio 2, wait for its DONE line, put the crontab back byte for byte, print the results.
D="$HOME/llm/offload-view"
cd "$D" || exit 1
crontab -l > "$D/crontab.ctxsave" 2>/dev/null
rm -f "$D/ctx_variants3.txt" "$D/ctx_variants3.txt.err"
{ cat "$D/crontab.ctxsave"; echo "* * * * * nohup /bin/bash $D/plewin_ctx_variants3.sh > /dev/null 2>&1 & # PLE-CTXBENCH"; } | crontab -
echo "armed at $(date '+%T')"
for _ in $(seq 1 200); do
  grep -q '^DONE' "$D/ctx_variants3.txt" 2>/dev/null && break
  sleep 1
done
crontab "$D/crontab.ctxsave"
if diff <(crontab -l) "$D/crontab.ctxsave" >/dev/null; then echo "crontab restored byte for byte"; else echo "CRONTAB DIFFERS - fix by hand"; fi
rm -f "$D/crontab.ctxsave"
cat "$D/ctx_variants3.txt" 2>/dev/null
[ -s "$D/ctx_variants3.txt.err" ] && { echo "--- stderr"; head -c 600 "$D/ctx_variants3.txt.err"; }
