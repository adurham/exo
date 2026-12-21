#!/usr/bin/env bash
# Collect one pass's artifacts from both Studios into the vault and verify the two ranks traced identically.
#   r1_fetch.sh <label> [--no-trace-copy]
set -u
source "$(dirname "$0")/r1_env.sh"
LABEL=${1:?usage: r1_fetch.sh <label>}
# the final fetch (which precedes the restore) waits while extra trace runs hold the lane (see r1_extra.sh); they always release it
if [ "$LABEL" = final ]; then
  for _i in $(seq 1 360); do [ -e "$R1_VAULT/HOLD_FINAL" ] || break; sleep 5; done
fi
OUT="$R1_VAULT/$LABEL"; mkdir -p "$OUT/S1" "$OUT/S2"
log "FETCH $LABEL -> $OUT"

for n in 1 2; do
  on "$n" 'cd ~/exo-r1-traces && for f in trace_rank*.bin; do [ -f "$f" ] && echo "$(stat -f %z "$f") $(shasum -a 256 "$f" | cut -c1-64) $f"; done' > "$OUT/S$n/trace_files.txt" 2>/dev/null
  log "  Studio $n trace files: $(tr '\n' ';' < "$OUT/S$n/trace_files.txt")"
done
# the router is replicated: the file written by rank 0 and by rank 1 hold the same ids, record for record.
# They live on different hosts under different names, so compare sizes + digests of rank0 vs rank1.
python3 - "$OUT" <<'PY'
import sys
out = sys.argv[1]
rows = {}
for n in (1, 2):
    try:
        for ln in open(f"{out}/S{n}/trace_files.txt"):
            sz, sha, name = ln.split()
            rows[name] = (int(sz), sha, n)
    except FileNotFoundError:
        pass
r0, r1 = rows.get("trace_rank0.bin"), rows.get("trace_rank1.bin")
if not r0 or not r1:
    print("RANK-CHECK: missing", [k for k in ("trace_rank0.bin", "trace_rank1.bin") if k not in rows])
else:
    same_sz, same_sha = r0[0] == r1[0], r0[1] == r1[1]
    print(f"RANK-CHECK: rank0 {r0[0]} B (Studio {r0[2]}), rank1 {r1[0]} B (Studio {r1[2]}); sizes equal={same_sz} digests equal={same_sha}")
PY
for n in 1 2; do
  [ "${2:-}" = "--no-trace-copy" ] && break
  # rank0's file is what the simulator reads; copy whichever Studio holds it, plus the small files from both
  if grep -q trace_rank0.bin "$OUT/S$n/trace_files.txt" 2>/dev/null; then
    if [ "$n" = 1 ]; then scp -q -o BatchMode=yes -o HostKeyAlias=macstudio-m4-1 -o IdentitiesOnly=yes -i "$HOME/.ssh/id_mac_fleet" "adam.durham@$S1_IP:exo-r1-traces/trace_rank0.bin" "$OUT/trace_rank0.bin"
    else scp -q -o BatchMode=yes macstudio-m4-2:exo-r1-traces/trace_rank0.bin "$OUT/trace_rank0.bin"; fi
    log "  copied trace_rank0.bin from Studio $n ($(stat -c %s "$OUT/trace_rank0.bin" 2>/dev/null) bytes)"
  fi
done
if [ "$LABEL" = final ]; then
  # safety net: earlier passes' rank-0 files were moved aside by the next launch; bring any that the per-pass fetch missed
  mkdir -p "$OUT/prev"
  for n in 1 2; do
    for f in $(on "$n" 'ls ~/exo-r1-traces/ 2>/dev/null | grep "^trace_rank0.bin.prev-"'); do
      if [ "$n" = 1 ]; then scp -q -o BatchMode=yes -o HostKeyAlias=macstudio-m4-1 -o IdentitiesOnly=yes -i "$HOME/.ssh/id_mac_fleet" "adam.durham@$S1_IP:exo-r1-traces/$f" "$OUT/prev/$f"
      else scp -q -o BatchMode=yes "macstudio-m4-2:exo-r1-traces/$f" "$OUT/prev/$f"; fi
      log "  copied earlier-pass file $f from Studio $n ($(stat -c %s "$OUT/prev/$f" 2>/dev/null) bytes)"
    done
  done
fi
for n in 1 2; do
  on "$n" 'cd ~/exo-r1-traces && tar -cf - trace_meta_rank*.json mem_window.csv 2>/dev/null' | tar -xf - -C "$OUT/S$n" 2>/dev/null
  on "$n" 'grep -a -E "\[R1\]|\[DSV41\] (engine built|load)|RunnerReady|GPU Timeout|killed|SIGKILL|EHOSTUNREACH|Traceback" ~/exo.log | tail -80' > "$OUT/S$n/exo_log_signals.txt" 2>/dev/null
done
log "FETCH $LABEL done"
