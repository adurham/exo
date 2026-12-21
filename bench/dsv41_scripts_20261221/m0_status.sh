#!/usr/bin/env bash
# One-screen status of the M0 staging run (read-only).
STATE=$HOME/.hermes/state/m0_stage
echo "== $(date '+%T') flags: $(ls $STATE 2>/dev/null | grep -E '_done$|_deleted$|_ready$|gate_failed|all_verified' | tr '\n' ' ')"
echo "== unit: $(systemctl --user is-active dsv41-m0-stage.service)"
echo "== stage.log (last 6)"; tail -6 $STATE/stage.log | cut -c1-200
for f in v t w1 v2 final; do [ -s $STATE/$f.log ] && { echo "== $f.log"; tail -3 $STATE/$f.log | cut -c1-170; }; done
for h in macstudio-m4-1 macstudio-m4-2; do
  echo "== $h"; ssh -o BatchMode=yes -o ConnectTimeout=10 $h 'df -g / | tail -1 | awk "{print \"   free \" \$4 \" GiB\"}"; for d in exl3-1214 engram-1214; do p=/Users/adam.durham/.exo/staging/$d; [ -d $p ] && echo "   $d: $(ls $p | grep -c -E "^model-.*safetensors$") final shards, $(ls $p | grep -c "\.part$") partial; $(du -sk $p 2>/dev/null | awk "{printf \"%.0f GiB on disk\", \$1/1048576}")"; done; tail -1 /Users/adam.durham/.exo/staging/exl3-1214/pull.log 2>/dev/null | cut -c1-120' 2>/dev/null
done
iostat -x 2 2 2>/dev/null | grep -E "^sda" | tail -1 | awk '{printf "== vault disk: read %.0f MB/s, write %.0f MB/s, util %s%%\n", $3/1024, $9/1024, $NF}'
a=$(cat /sys/class/net/enp3s0/statistics/rx_bytes); b=$(cat /sys/class/net/enp3s0/statistics/tx_bytes); sleep 3; c=$(cat /sys/class/net/enp3s0/statistics/rx_bytes); d=$(cat /sys/class/net/enp3s0/statistics/tx_bytes)
echo "== workstation NIC: rx $(( (c-a)/3/1000000 )) MB/s, tx $(( (d-b)/3/1000000 )) MB/s"
