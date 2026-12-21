#!/usr/bin/env bash
# Stack-sample the exo RUNNER (the multiprocessing spawn child) on one Studio while a request decodes. Coarse interval on purpose: `sample` suspends the process for
# each sample and the peer's collective gives up after 20 s (never run vmmap against a live runner; sample at >= 10 ms is the tolerated instrument).
#   sample_runner.sh STUDIO(1|2) SECONDS INTERVAL_MS OUTFILE_ON_WORKSTATION
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
source "$HERE/../m0/r1_env.sh"
N=${1:?studio}; SECS=${2:-15}; IV=${3:-10}; OUT=${4:-/tmp/runner_sample.txt}
pid=$(on "$N" 'for p in $(pgrep -f "spawn_main"); do c=$(ps -o command= -p $p); case "$c" in *mlx_vlm*|*resource_tracker*) continue;; esac; echo "$(ps -o rss= -p $p) $p"; done | sort -rn | head -1 | awk "{print \$2}"')
[ -n "$pid" ] || { echo "no runner pid on Studio $N" >&2; exit 2; }
echo "Studio $N runner pid $pid: sampling ${SECS}s every ${IV} ms" >&2
on "$N" "sample $pid $SECS $IV -file /tmp/runner_sample_$N.txt > /dev/null 2>&1; cat /tmp/runner_sample_$N.txt" > "$OUT"
wc -c "$OUT" >&2
