#!/usr/bin/env bash
# Run more streaming configurations INSIDE an existing pause (the running streaming window holds it and restores at its end, e.g. while it waits in wait_fix).
#   stream_adopt.sh CONFIGS PROBES HARD_STOP_HHMM [UNIT_SUFFIX] [SALT]
#   e.g. stream_adopt.sh "S270=270" "agent1k,agent8k,prose1,prose2" 14:00 a
# CONFIGS: TAG=SLOTS[@REFTAG][:ENV=VAL...] comma separated (SLOTS 0 = resident). Runs as a transient user unit; follow it with:  tail -f /mnt/vault/dsv41-1214-m0/window/stream/adopt_<suffix>.stdout
set -eu
V=/mnt/vault/dsv41-1214-m0/window/stream
CONFIGS=${1:?configs}; PROBES=${2:?probes}; STOP=${3:?hh:mm}; SUF=${4:-a}; SALT=${5:-stream}
systemctl --user reset-failed "dsv41-stream-adopt-$SUF" 2>/dev/null || true
systemd-run --user --unit="dsv41-stream-adopt-$SUF" --description="streaming configurations inside an existing pause" --collect \
  -p StandardOutput=append:"$V/adopt_$SUF.stdout" -p StandardError=append:"$V/adopt_$SUF.stdout" -p WorkingDirectory="$HOME" \
  /usr/bin/python3 "$HOME/.hermes/scripts/dsv41/m0/stream_window.py" --adopt --hard-stop "$STOP" --configs "$CONFIGS" --probes "$PROBES" --salt "$SALT" >/dev/null
echo "started dsv41-stream-adopt-$SUF: $CONFIGS | $PROBES | until $STOP"
