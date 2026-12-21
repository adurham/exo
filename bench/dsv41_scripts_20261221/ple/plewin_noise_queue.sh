#!/bin/bash
# Float-noise control, run AFTER plewin_queue.sh has finished (waits for its QUEUE_DONE marker): re-download one variant, score it with the SAME windows as a batch of
# two (--noise batch2: different kernel shapes, identical weights), save q_<name>_b2.npz, delete the download. Same guards as plewin_queue.sh.
#   ( nohup bash plewin_noise_queue.sh oQ4e > noise_queue.stdout 2>&1 < /dev/null & )
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
D="$HOME/llm/offload-view"
cd "$D" || exit 1
N="$1"
Q="$D/noise_queue.log"
log() { echo "$(date '+%F %T') [noise] $*" >> "$Q"; }
lane_fp() { p=$(pgrep -f '[m]lx_vlm.server.*52600' | head -1); [ -n "$p" ] || return 0; vmmap -summary "$p" 2>/dev/null | awk '/^Physical footprint:/{v=$3; if (v ~ /G$/) {sub(/G$/, "", v); print v + 0} else if (v ~ /M$/) {sub(/M$/, "", v); print (v + 0) / 1024}}'; }
rig_ok() { bash "$HOME/bin/studio-llm-rig-check.sh" >/dev/null 2>&1; }
le() { awk -v f="$1" -v t="$2" 'BEGIN{exit !(f+0 <= t+0)}'; }
rm -f "$D/NOISE_DONE"
log "waiting for the first queue to finish"
for _ in $(seq 1 360); do [ -f "$D/QUEUE_DONE" ] && break; sleep 10; done
[ -f "$D/QUEUE_DONE" ] || { log "the first queue never finished - abort"; exit 1; }
[ -f "$D/WINDOW_ACTIVE" ] && { log "abort: a window is armed"; exit 1; }
log "== $N: download"
"$HOME/llm/current/bin/python" -u dl_hf.py "mlx-community/Qwen4-35B-A3B-$N-mtp" "$D/dl/$N" >> "dl_${N}_noise.log" 2>&1 || { log "FAIL download"; bash plewin_cleanup.sh "$N" >> "$Q" 2>&1; exit 1; }
ok=0
for _ in $(seq 1 40); do fp=$(lane_fp); if rig_ok && [ -n "$fp" ] && le "$fp" 75; then ok=1; break; fi; sleep 30; done
[ "$ok" = 1 ] || { log "SKIP: lane footprint '${fp}' GiB or a rig signal did not clear"; bash plewin_cleanup.sh "$N" >> "$Q" 2>&1; exit 1; }
log "building the view and scoring $N with --noise batch2 (lane footprint ${fp} GiB)"
./mkview.sh "$D/dl/$N" "$D/dl/$N-view" 0 >> "noise_$N.log" 2>&1 || { log "FAIL mkview"; bash plewin_cleanup.sh "$N" >> "$Q" 2>&1; exit 1; }
( ./plewin_run.sh run --model "$D/dl/$N-view" --tokens tokens.npz --out "q_${N}_b2.npz" --ref ref_oQ8e.npz --noise batch2 >> "noise_$N.log" 2>&1 ) &
cpid=$!
while kill -0 "$cpid" 2>/dev/null; do
  fp=$(lane_fp)
  if ! rig_ok || { [ -n "$fp" ] && ! le "$fp" 88; }; then log "ABORT: rig signal or lane footprint ${fp} GiB > 88"; for p in $(pgrep -f "[p]lewin_logits.py"); do kill -TERM "$p"; done; break; fi
  sleep 8
done
wait "$cpid" 2>/dev/null
[ -s "q_${N}_b2.npz" ] && log "scored: q_${N}_b2.npz" || log "no score"
bash plewin_cleanup.sh "$N" >> "$Q" 2>&1
log "NOISE DONE"
touch "$D/NOISE_DONE"
