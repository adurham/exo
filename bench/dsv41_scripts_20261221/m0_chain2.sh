#!/usr/bin/env bash
# Chain a second, short M0 window behind the first: the corrected refusal probe (v2) only, because v1 inside window 1 could not see answers.
# Runs as a transient user unit (dsv41-m0-chain). It waits for window 1 to end, and only continues when window 1 ended cleanly (rc=0, lanes restored).
# Before window 2 it snapshots the files a second window would overwrite (SUMMARY.md, state.json, DONE, final/, launch_B0_tb/), rebuilds the tooling
# (make_m0_tooling.py picks up the v2 probe), then starts window 2 with M0_ONLY=preflight,quiesce,launch-M0,refusal.
#   m0_chain2.sh [--dry]      --dry: wait for window 1 and print what it WOULD do, change nothing
set -u
S="$HOME/.hermes/scripts/dsv41"
V=${M0_V:-/mnt/vault/dsv41-1214-m0/window}          # M0_V / M0_SVC override the paths for a test
SVC=${M0_SVC:-dsv41-m0-window.service}
say() { echo "$(date '+%F %T') [chain2] $*"; }
DRY=0; [ "${1:-}" = "--dry" ] && DRY=1
say "waiting for window 1 ($SVC) to end"
while systemctl --user is-active --quiet "$SVC"; do sleep 15; done
sleep 5
if [ ! -f "$V/DONE" ]; then say "window 1 left no DONE marker: not chaining"; exit 1; fi
say "window 1 DONE marker: $(cat "$V/DONE")"
if ! grep -q 'rc=0 restore_rc=0' "$V/DONE"; then say "window 1 did not end cleanly (rc/restore_rc not both 0): not chaining a second pause; look at $V/window.log"; exit 1; fi
if [ -f "$V/RESTORE_FAILED" ] || [ -f "$V/RIG_ABORT" ]; then say "restore failure or rig abort marker present: not chaining"; exit 1; fi
if [ "$DRY" = 1 ]; then say "DRY: would snapshot, rebuild the tooling and start window 2 (M0_ONLY=preflight,quiesce,launch-M0,refusal, 45 min)"; exit 0; fi
cp -a "$V/SUMMARY.md" "$V/SUMMARY_window1.md" 2>/dev/null
cp -a "$V/state.json" "$V/state_window1.json" 2>/dev/null
cp -a "$V/DONE" "$V/DONE_window1"
rm -rf "$V/final_window1" "$V/launch_B0_tb_window1"
[ -d "$V/final" ] && cp -a "$V/final" "$V/final_window1"
[ -d "$V/launch_B0_tb" ] && cp -a "$V/launch_B0_tb" "$V/launch_B0_tb_window1"
rm -f "$V/DONE"
say "window 1 files snapshotted (*_window1); rebuilding the tooling"
python3 "$S/make_m0_tooling.py" --force || { say "tooling rebuild failed: not starting window 2"; exit 1; }
M0_ONLY=preflight,quiesce,launch-M0,refusal bash "$S/m0_schedule.sh" now 45
say "window 2 started"
