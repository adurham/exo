#!/bin/bash
# How was each lane process started, from the lane log history on this Studio? A start that follows "canary: no answer" (the cron watchdog found the lane dead) or
# an @reboot is a CRON start; the rest are ssh-driven restarts (Ansible, my windows). Prints one line per start with the previous log event.
L="$HOME/Library/Logs/studio-llm.log"
{ for f in "$L".5.gz "$L".4.gz "$L".3.gz "$L".2.gz "$L".1.gz; do [ -f "$f" ] && gunzip -c "$f"; done; cat "$L"; } 2>/dev/null |
  grep -a -E "canary: no answer|hold file present|rig-guard: server stopped|already serving|Uvicorn running|Application startup complete|Language model ready|guard-deadman|stale lock|multi-node lane active" |
  awk '
    /canary: no answer/ {last = $1 " " $2 " watchdog found no answer"; next}
    /rig-guard: server stopped/ {last = $1 " " $2 " rig guard stopped it"; next}
    /guard-deadman/ {last = $1 " " $2 " guard dead-man stopped it"; next}
    /Language model ready/ {print $1 " " $2 "  lane ready; previous trigger: " (last == "" ? "none logged (ssh/Ansible/manual start)" : last); last = ""}
  ' | tail -25
echo "log files: $(ls -la "$L"* 2>/dev/null | wc -l | tr -d ' '), oldest event: $( { for f in "$L".5.gz "$L".4.gz "$L".3.gz "$L".2.gz "$L".1.gz; do [ -f "$f" ] && gunzip -c "$f" | head -1; done; head -1 "$L"; } 2>/dev/null | head -1 | cut -c1-19)"
