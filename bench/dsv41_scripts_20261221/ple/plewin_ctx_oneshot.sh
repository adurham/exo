#!/bin/bash
# Arm ONE cron firing of a script on Studio 2, wait for its DONE line in OUTFILE, put the crontab back byte for byte, print OUTFILE.
#   plewin_ctx_oneshot.sh SCRIPT OUTFILE      (both under ~/llm/offload-view)
D="$HOME/llm/offload-view"
S="$D/$1"; O="$D/$2"
cd "$D" || exit 1
crontab -l > "$D/crontab.ctxsave" 2>/dev/null
rm -f "$O"
{ cat "$D/crontab.ctxsave"; echo "* * * * * nohup /bin/bash $S > /dev/null 2>&1 & # PLE-CTXBENCH"; } | crontab -
echo "armed at $(date '+%T')"
for _ in $(seq 1 240); do
  grep -q '^DONE' "$O" 2>/dev/null && break
  sleep 1
done
crontab "$D/crontab.ctxsave"
if diff <(crontab -l) "$D/crontab.ctxsave" >/dev/null; then echo "crontab restored byte for byte"; else echo "CRONTAB DIFFERS - fix by hand"; fi
rm -f "$D/crontab.ctxsave"
cat "$O" 2>/dev/null
