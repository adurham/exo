#!/bin/bash
# Sequential quality-eval queue on Studio 2 BESIDE THE LIVE stock lane (no window, no pause): for each variant name, download it, build its offload view, score it
# against ref_oQ8e.npz, delete it. Guarded: it scores only while the lane's footprint is <= 75 GiB and no rig signal is present, and aborts the evaluation (never
# the lane) if the lane grows past 88 GiB or a rig appears. Run detached from an ssh session:
#   ( nohup bash plewin_queue.sh oQ5e oQ4e > queue.stdout 2>&1 < /dev/null & )
# Progress: queue.log. Results: q_<name>.npz (compare with plewin_logits.py compare). Marker at the end: QUEUE_DONE.
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
D="$HOME/llm/offload-view"
cd "$D" || exit 1
Q="$D/queue.log"
log() { echo "$(date '+%F %T') [queue] $*" >> "$Q"; }
lane_fp() {  # GiB of the stock lane's physical footprint, empty when there is no lane
  p=$(pgrep -f '[m]lx_vlm.server.*52600' | head -1)
  [ -n "$p" ] || return 0
  vmmap -summary "$p" 2>/dev/null | awk '/^Physical footprint:/{v=$3; if (v ~ /G$/) {sub(/G$/, "", v); print v + 0} else if (v ~ /M$/) {sub(/M$/, "", v); print (v + 0) / 1024} else if (v ~ /T$/) {sub(/T$/, "", v); print (v + 0) * 1024}}'
}
rig_ok() { bash "$HOME/bin/studio-llm-rig-check.sh" >/dev/null 2>&1; }
le() { awk -v f="$1" -v t="$2" 'BEGIN{exit !(f+0 <= t+0)}'; }
rm -f "$D/QUEUE_DONE"
[ -f "$D/WINDOW_ACTIVE" ] && { log "abort: a window is armed"; exit 1; }
log "queue start: $* (lane footprint $(lane_fp) GiB, disk free $(df -h / | tail -1 | awk '{print $4}'))"
for N in "$@"; do
  REPO="mlx-community/Qwen4-35B-A3B-$N-mtp"
  log "== $N: download $REPO"
  "$HOME/llm/current/bin/python" -u dl_hf.py "$REPO" "$D/dl/$N" >> "dl_$N.log" 2>&1 || { log "FAIL download $N: $(tail -c 200 dl_$N.log | tr '\r\n' '  ')"; bash plewin_cleanup.sh "$N" >> "$Q" 2>&1; continue; }
  log "$N downloaded ($(du -sh "$D/dl/$N" | cut -f1))"
  ok=0
  for _ in $(seq 1 40); do
    fp=$(lane_fp)
    if rig_ok && [ -n "$fp" ] && le "$fp" 75; then ok=1; break; fi
    sleep 30
  done
  if [ "$ok" != 1 ]; then log "SKIP scoring $N: lane footprint '${fp}' GiB or a rig signal did not clear in 20 min"; bash plewin_cleanup.sh "$N" >> "$Q" 2>&1; continue; fi
  log "scoring $N (lane footprint ${fp} GiB)"
  ( ./plewin_chain.sh variant "$N" "$D/dl/$N" >> "queue_$N.log" 2>&1 ) &
  cpid=$!
  aborted=0
  while kill -0 "$cpid" 2>/dev/null; do
    fp=$(lane_fp)
    if ! rig_ok || { [ -n "$fp" ] && ! le "$fp" 88; }; then
      log "ABORT scoring $N: rig signal or lane footprint ${fp} GiB > 88"
      for p in $(pgrep -f "[p]lewin_logits.py"); do kill -TERM "$p"; done
      aborted=1
      break
    fi
    sleep 8
  done
  wait "$cpid" 2>/dev/null
  if [ "$aborted" = 0 ] && [ -s "q_$N.npz" ]; then log "scored $N: $(tail -n 1 "queue_$N.log" | cut -c1-160)"; else log "no score for $N"; fi
  bash plewin_cleanup.sh "$N" >> "$Q" 2>&1
done
log "QUEUE DONE; disk free $(df -h / | tail -1 | awk '{print $4}'), lane footprint $(lane_fp) GiB"
touch "$D/QUEUE_DONE"
