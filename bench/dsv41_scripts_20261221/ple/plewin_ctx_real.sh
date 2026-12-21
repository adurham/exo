#!/bin/bash
# Inside ONE cron firing: run the DEPLOYED start wrapper exactly as the crontab line does (real launcher, no overrides) while the lane is up. The launcher must
# answer "already serving" and exit, so this proves cron -> wrapper -> ssh localhost -> studio-llm.sh end to end without touching the lane.
D="$HOME/llm/offload-view"
CRONLOG="$HOME/Library/Logs/studio-llm.cron.log"
LANELOG="$HOME/Library/Logs/studio-llm.log"
out="$D/ctx_real.txt"
: > "$out"
b1=$(wc -l < "$CRONLOG" 2>/dev/null || echo 0)
b2=$(wc -l < "$LANELOG" 2>/dev/null || echo 0)
echo "lane pid before: $(pgrep -f '[m]lx_vlm.server.*52600' | head -1)" >> "$out"
$HOME/bin/studio-llm-start.sh >> "$CRONLOG" 2>&1 &
sleep 15
echo "--- new lines in studio-llm.cron.log:" >> "$out"
tail -n +$((b1 + 1)) "$CRONLOG" 2>/dev/null | cut -c1-200 >> "$out"
echo "--- new launcher lines in studio-llm.log:" >> "$out"
tail -n +$((b2 + 1)) "$LANELOG" 2>/dev/null | grep -a -E "already serving|hold file|rig|lock|not starting|stale" | cut -c1-200 | head -5 >> "$out"
echo "lane pid after: $(pgrep -f '[m]lx_vlm.server.*52600' | head -1)" >> "$out"
echo "lock dir left behind: $([ -d $HOME/.exo/studio-llm.lock ] && echo YES || echo no)" >> "$out"
echo "DONE" >> "$out"
