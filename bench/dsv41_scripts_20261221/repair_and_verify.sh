#!/usr/bin/env bash
# Repair the vault copy of the old EXL3 lane from Studio 1, then run the full read-back verification (the gate for deleting Studio 1's copy).
# Runs as the unit dsv41-verify-fast (m0_stage.sh waits on that unit name). Up to 3 rounds: repair what the last verify reported as FAIL, verify again.
set -u
D=/mnt/vault/dsv41-old-lane
S=$HOME/.hermes/scripts/dsv41
LOG=$D/verify-exl3-fast.log
cp -n "$LOG" "$D/verify-exl3-fast.run1.log" 2>/dev/null          # the first fast run: its OK lines count as verified, its FAIL lines name the shards to repair
SRC=$D/verify-exl3-fast.run1.log
for round in 1 2 3; do
  echo "$(date -Is) === round $round: repair from $(basename "$SRC")"
  python3 "$S/repair_old_exl3.py" "$SRC" || { echo "$(date -Is) REPAIR FAILED in round $round: not verifying"; exit 1; }
  echo "$(date -Is) === round $round: full verification"
  if bash "$S/verify_old_lane_fast.sh"; then echo "$(date -Is) round $round: clean"; exit 0; fi
  cp "$LOG" "$D/verify-exl3-fast.round$round.log"
  SRC=$D/verify-exl3-fast.round$round.log
  grep -q '^FAIL' "$SRC" || { echo "$(date -Is) verify failed without FAIL lines (see $LOG)"; exit 1; }
done
echo "$(date -Is) still failing after 3 rounds"
exit 1
