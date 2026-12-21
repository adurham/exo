#!/bin/bash
# Sandbox self-test of the window's safety net on Studio 2. Touches NOTHING of the live lane: temp directories, a port nothing listens on, no lane start,
# no crontab change. Proves, with the real scripts: (1) the restore is a no-op without window state, (2) it puts a swapped model directory back and clears
# the markers and the hold, (3) it is idempotent, (4) it refuses to start a lane when the original directory is not back, (5) the guard stays quiet while
# healthy and fires on a stale heartbeat, on the hard stop, and on two consecutive rig signals, and never fires when the window is not armed.
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
SRC="$HOME/llm/offload-view"
T=$(mktemp -d /tmp/plesandbox.XXXXXX)
fail=0
ok() { echo "  ok   $*"; }
bad() { echo "  FAIL $*"; fail=1; }
export PLE_ROOT="$T/root" PLE_STATE="$T/state" PLE_ORIG="$T/models/orig" PLE_PORT=59999 PLE_NO_START=1 PLE_PROC_PAT='[p]lewin_selftest_never_matches'
mkdir -p "$PLE_ROOT" "$PLE_STATE" "$T/models"
cp "$SRC/ple_restore.sh" "$SRC/ple_guard.sh" "$PLE_ROOT/"
mkreal() { mkdir -p "$PLE_ORIG.REAL" && touch "$PLE_ORIG.REAL/model-00001-of-00013.safetensors" "$PLE_ORIG.REAL/config.json"; }

echo "1. restore without any window state is a no-op"
bash "$PLE_ROOT/ple_restore.sh" t1 ; grep -q "nothing to restore" "$PLE_ROOT/window.log" && ok "no-op logged" || bad "expected 'nothing to restore'"

echo "2. restore of a swapped state"
mkreal; mkdir -p "$T/view"; ln -s "$T/view" "$PLE_ORIG"
touch "$PLE_ROOT/WINDOW_ACTIVE" "$PLE_ROOT/WINDOW_HEARTBEAT" "$PLE_STATE/hold-local-llm"
bash "$PLE_ROOT/ple_restore.sh" t2
[ -d "$PLE_ORIG" ] && [ ! -L "$PLE_ORIG" ] && [ -f "$PLE_ORIG/model-00001-of-00013.safetensors" ] && ok "original directory is back (not a link)" || bad "original not back"
[ ! -e "$PLE_ORIG.REAL" ] && ok ".REAL is gone" || bad ".REAL still there"
[ ! -e "$PLE_ROOT/WINDOW_ACTIVE" ] && [ ! -e "$PLE_STATE/hold-local-llm" ] && [ ! -e "$PLE_ROOT/WINDOW_HEARTBEAT" ] && ok "markers and hold removed" || bad "markers or hold left"
[ -d "$T/view" ] && ok "the view itself is untouched" || bad "view gone"

echo "2b. the lane start from a cron context goes through ssh localhost; a failing self-ssh falls back to a direct start and leaves a marker"
export PLE_NO_START=0 PLE_START_LOG="$T/start.log"
swap_again() { rm -rf "$PLE_ORIG" "$PLE_ORIG.REAL"; mkreal; ln -s "$T/view" "$PLE_ORIG"; touch "$PLE_ROOT/WINDOW_ACTIVE"; rm -f "$T/started"; }
wait_started() { for _ in $(seq 1 15); do [ -f "$T/started" ] && return 0; sleep 1; done; return 1; }
swap_again
PLE_START_CMD="touch $T/started" env -u SSH_CONNECTION bash "$PLE_ROOT/ple_restore.sh" t2b-cron
wait_started && grep -q "started through ssh localhost\|start issued through ssh localhost" "$PLE_ROOT/window.log" && [ ! -f "$PLE_ROOT/SLOW_QOS_LANE" ] && ok "from a cron context the start went through ssh localhost, no marker" || bad "cron-context start did not use the self-ssh (see window.log)"
swap_again
PLE_START_CMD="touch $T/started" PLE_SELFSSH_KEY=/nonexistent/key env -u SSH_CONNECTION bash "$PLE_ROOT/ple_restore.sh" t2b-nokey
wait_started && [ -f "$PLE_ROOT/SLOW_QOS_LANE" ] && grep -q "WARNING: the self-ssh start did not work" "$PLE_ROOT/window.log" && ok "no key: direct start, warning and SLOW_QOS_LANE marker" || bad "fallback path wrong"
swap_again
PLE_START_CMD="touch $T/started" SSH_CONNECTION="1.2.3.4 5 6.7.8.9 22" bash "$PLE_ROOT/ple_restore.sh" t2b-ssh
wait_started && [ ! -f "$PLE_ROOT/SLOW_QOS_LANE" ] && grep -q "start issued from this ssh session" "$PLE_ROOT/window.log" && ok "from an ssh session: direct start, marker cleared" || bad "ssh-session path wrong"
[ -d "$PLE_ORIG" ] && [ ! -L "$PLE_ORIG" ] && [ ! -e "$PLE_ORIG.REAL" ] && ok "and the original directory is back each time" || bad "original not back"
export PLE_NO_START=1; unset PLE_START_LOG

echo "3. idempotent: a second run changes nothing"
bash "$PLE_ROOT/ple_restore.sh" t3; grep -c "nothing to restore" "$PLE_ROOT/window.log" | grep -q 2 && ok "second run is a no-op" || bad "second run did something"

echo "4. refuses to start when the original directory is not back"
rm -rf "$PLE_ORIG" "$PLE_ORIG.REAL"; ln -s "$T/view" "$PLE_ORIG"; touch "$PLE_ROOT/WINDOW_ACTIVE"
bash "$PLE_ROOT/ple_restore.sh" t4; rc=$?
[ "$rc" = 2 ] && grep -q "FATAL: the original model directory is not back" "$PLE_ROOT/window.log" && ok "exit 2 and FATAL logged, no lane start attempted" || bad "rc=$rc"
rm -f "$PLE_ORIG" "$PLE_ROOT/WINDOW_ACTIVE"; mkdir -p "$PLE_ORIG"

echo "5. the guard"
export PLE_DRYRUN=1 PLE_RIGCHECK="$T/rig.sh"
printf '#!/bin/bash\nexit %s\n' 0 > "$T/rig.sh"; chmod +x "$T/rig.sh"
g() { bash "$PLE_ROOT/ple_guard.sh"; tail -n 1 "$PLE_ROOT/window.log" 2>/dev/null; }
rm -f "$PLE_ROOT/window.log" "$PLE_ROOT/guard_fired"
bash "$PLE_ROOT/ple_guard.sh"; [ ! -s "$PLE_ROOT/window.log" ] && [ ! -e "$PLE_ROOT/guard_fired" ] && ok "unarmed: silent" || bad "fired while unarmed"
touch "$PLE_ROOT/WINDOW_ACTIVE" "$PLE_ROOT/WINDOW_HEARTBEAT"
bash "$PLE_ROOT/ple_guard.sh"; [ ! -e "$PLE_ROOT/guard_fired" ] && ok "armed but no hold: silent" || bad "fired without a hold"
touch "$PLE_STATE/hold-local-llm"
bash "$PLE_ROOT/ple_guard.sh"; [ ! -e "$PLE_ROOT/guard_fired" ] && ok "armed, held, heartbeat fresh, rig clear: silent" || bad "fired while healthy"
touch -t 202001010000 "$PLE_ROOT/WINDOW_HEARTBEAT"
bash "$PLE_ROOT/ple_guard.sh"; grep -q "no heartbeat from the controller" "$PLE_ROOT/guard_fired" 2>/dev/null && ok "stale heartbeat fires" || bad "stale heartbeat did not fire"
rm -f "$PLE_ROOT/guard_fired"; touch "$PLE_ROOT/WINDOW_HEARTBEAT"
PLE_MAX_AGE=0 bash "$PLE_ROOT/ple_guard.sh"; sleep 1; PLE_MAX_AGE=0 bash "$PLE_ROOT/ple_guard.sh"; grep -q "hard stop" "$PLE_ROOT/guard_fired" 2>/dev/null && ok "hard stop fires" || bad "hard stop did not fire"
rm -f "$PLE_ROOT/guard_fired" "$PLE_ROOT/rigcount"; printf '#!/bin/bash\necho "console session open for adam"\nexit 1\n' > "$T/rig.sh"
bash "$PLE_ROOT/ple_guard.sh"; [ ! -e "$PLE_ROOT/guard_fired" ] && ok "one rig signal: waits" || bad "fired on the first rig signal"
bash "$PLE_ROOT/ple_guard.sh"; grep -q "game rig is present" "$PLE_ROOT/guard_fired" 2>/dev/null && ok "second consecutive rig signal fires" || bad "rig did not fire"

rm -rf "$T"
echo; [ "$fail" = 0 ] && echo "SELFTEST PASS" || echo "SELFTEST FAIL"
exit $fail
