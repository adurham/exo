#!/bin/bash
# Restart Studio 2's stock lane FROM AN INTERACTIVE ssh SESSION (QoS "default"), through its own launcher, without any window state.
# A lane started from cron (the watchdog, @reboot, my dead-man's restore) inherits QoS "utility": single-thread CPU work runs 2.8x slower and the lane decodes
# about 45% slower (measured 2026-12-17, plewin_ctxbench.py). Run this over ssh, never from cron.
#   plewin_restart_live.sh            refuses unless the lane is idle (>= 60 s since the last request, no established connection)
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
D="$HOME/llm/offload-view"
HOLD="$HOME/.exo/hold-local-llm"
LOGF="$D/window.log"
say() { echo "$(date '+%F %T') [restart-live] $*" | tee -a "$LOGF"; }
idle() { bash "$HOME/exo-r1-traces/bin/idle_age.sh" 2>/dev/null || echo 99999; }
conns() { netstat -an -p tcp 2>/dev/null | grep -c '\.52600 .*ESTABLISHED'; }
[ -n "${SSH_CONNECTION:-}" ] || { say "REFUSED: not running inside an ssh session (a cron/launchd child would inherit the slow QoS)"; exit 2; }
[ -f "$HOLD" ] && { say "REFUSED: hold file present"; exit 2; }
[ -f "$D/WINDOW_ACTIVE" ] && { say "REFUSED: a window is armed"; exit 2; }
# stay clear of the watchdog's */5 tick: begin in minute 1-3 of a 5-minute block, not in the last seconds before a tick
for _ in $(seq 1 400); do m=$(( 10#$(date +%M) % 5 )); [ "$m" -ge 1 ] && [ "$m" -le 3 ] && break; sleep 1; done
[ "$(idle)" -ge 60 ] && [ "$(conns)" -eq 0 ] || { say "REFUSED: the lane is busy (idle age $(idle)s, connections $(conns))"; exit 3; }
pids=$(pgrep -f '[m]lx_vlm.server.*52600')
say "stopping the lane (pids $(echo $pids | tr '\n' ' ')), idle age $(idle)s"
touch "$HOLD"
[ -z "$pids" ] || kill -TERM $pids
for _ in $(seq 1 40); do pgrep -f '[m]lx_vlm.server.*52600' >/dev/null 2>&1 || break; sleep 1; done
pids=$(pgrep -f '[m]lx_vlm.server.*52600'); [ -z "$pids" ] || { say "SIGKILL $pids"; kill -KILL $pids; sleep 2; }
rm -f "$HOLD"
say "starting through the stock launcher from this ssh session (SSH_CONNECTION set)"
( nohup bash "$HOME/bin/studio-llm.sh" >> "$HOME/Library/Logs/studio-llm.cron.log" 2>&1 < /dev/null & )
t0=$(date +%s)
for _ in $(seq 1 120); do
  case "$(curl -s -m 4 http://127.0.0.1:52600/health 2>/dev/null)" in *'"model_ready":true'*) rm -f "$D/SLOW_QOS_LANE"; say "ready after $(( $(date +%s) - t0 )) s; $(for p in $(pgrep -f '[m]lx_vlm.server.*52600'); do echo "pid $p footprint $(vmmap -summary "$p" 2>/dev/null | awk '/^Physical footprint:/{print $3}')"; done)"; exit 0;; esac
  sleep 2
done
say "FAIL: not ready after $(( $(date +%s) - t0 )) s - see ~/Library/Logs/studio-llm.log"
exit 4
