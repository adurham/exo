#!/usr/bin/env bash
# Command-buffer-cap A/B. Hypothesis (Fable consult 2026-12-17): the 1.3-1.6x mutual slowdown between a DeepSeek lane and a Qwen4 lane is head-of-line blocking at Metal's
# command-buffer granularity (no cross-process GPU priority; DeepSeek's critical path is ~80 tiny syncs per pass), so capping the AGGRESSOR's buffer size (MLX_MAX_OPS_PER_BUFFER)
# should hand the GPU to the victim between buffers. Test: on Studio 2 a SECOND Qwen4 server (port 52610, same model/flags, prompt cache 2 GiB, cap exported) runs beside the
# production lane (:52600, default buffers) and a DeepSeek layer subset (6 of the KV/index source layers: 2,8,14,20,24,28) is decoding on both Studios; alternating windows pit DeepSeek against each
# Qwen4 lane. Nothing is paused; the production lane only sees the load the lab sends it. Studio 1's Qwen4 lane is not used.
#   cap_ab.sh [MAX_OPS=10] [PHASE_SECS=45] [MAX_MB]
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
R1="$HERE/../m0"
export R1_BRANCH="${DSV_BRANCH:-stream/engine-20261217}"
export R1_BESIDE=1
source "$R1/r1_env.sh"
CAP=${1:-10}; P=${2:-45}; CAPMB=${3:-}
LIST="2,8,14,20,24,28"
RUN="$R1_VAULT/lab/cap${CAP}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
note() { echo "$(date '+%F %T') [cap] $*" | tee -a "$RUN/lab.log" >&2; mkdir -p "$R1_VAULT" && echo "$(date '+%F %T') [cap] $*" >> "$R1_VAULT/window.log"; }
scp_to() { if [ "$1" = 1 ]; then scp -q -o BatchMode=yes -o HostKeyAlias=macstudio-m4-1 -o IdentitiesOnly=yes -i "$HOME/.ssh/id_mac_fleet" "$2" "adam.durham@$S1_IP:$3"; else scp -q -o BatchMode=yes "$2" "macstudio-m4-2:$3"; fi; }
avail_gib() { on "$1" "vm_stat | awk '/page size of/{ps=\$8} /^Pages free/{f=\$3} /^Pages inactive/{i=\$3} /^Pages speculative/{s=\$3} END{printf \"%.0f\", (f+i+s)*ps/1073741824}'"; }
test_up() { s2 'curl -s -m 5 -o /dev/null -w "%{http_code}" http://127.0.0.1:52610/v1/models' 2>/dev/null; }

RIGPID=""
cleanup() {
  [ -n "$RIGPID" ] && kill "$RIGPID" 2>/dev/null
  note "cleanup: stopping the DeepSeek subset and the test lane (production Qwen4 untouched)"
  for n in 1 2; do on "$n" 'bash ~/exo-r1-traces/bin/exo_graceful_shutdown.sh 20 2>&1 | tail -1; rm -f ~/exo-r1-traces/ENABLE ~/exo-r1-traces/HOOK; true' > /dev/null 2>&1; done
  s2 'pids=$(pgrep -f "[m]lx_vlm.server.*52610"); [ -n "$pids" ] && kill $pids; sleep 3; pids=$(pgrep -f "[m]lx_vlm.server.*52610"); [ -n "$pids" ] && kill -9 $pids; rm -rf ~/.exo/studio-llm-captest.lock ~/bin/studio-llm-captest.sh; echo "test lane gone: $(pgrep -f "[m]lx_vlm.server.*52610" | wc -l | tr -d " ") processes"' 2>&1 | tail -1 | while IFS= read -r l; do note "$l"; done
  note "production Qwen4 after the lab: S1=$(q4_up 1) S2=$(q4_up 2)"
}
trap cleanup EXIT

note "CAP A/B start: MLX_MAX_OPS_PER_BUFFER=$CAP${CAPMB:+, MLX_MAX_MB_PER_BUFFER=$CAPMB}, phases ${P}s, DeepSeek subset layers [$LIST]; run dir $RUN"
[ "$(q4_up 1)" = 200 ] && [ "$(q4_up 2)" = 200 ] || { note "ABORT: a Qwen4 lane is not answering"; exit 3; }
if exo_running 1 || exo_running 2; then note "ABORT: a cluster lane is already up"; exit 3; fi
for u in dsv41-stream-window dsv41-m0-window dsv41-stream-beside dsv41-stream-beside2 dsv-mode-idle dsv-lab-sub; do
  systemctl --user is-active --quiet "$u.service" 2>/dev/null && { note "ABORT: $u is running"; exit 3; }
done
rig=$(s2 '~/bin/studio-llm-rig-check.sh 2>&1; echo rc=$?' 2>/dev/null | tr '\n' ' ')
case "$rig" in *"rc=0"*) ;; *) note "ABORT: a game rig or console session is on Studio 2 ($rig)"; exit 3;; esac
m1=$(avail_gib 1); m2=$(avail_gib 2)
note "reclaimable memory: Studio 1 ${m1:-?} GiB, Studio 2 ${m2:-?} GiB"
[ "${m2:-0}" -ge 70 ] && [ "${m1:-0}" -ge 40 ] || { note "ABORT: Studio 2 needs ~70 GiB reclaimable (test lane 39 + subset ~20 + margin), Studio 1 ~40"; exit 3; }
g=$(s1 "cd ~/repos/exo && git fetch -q origin && echo \$(git rev-parse HEAD) \$(git rev-parse origin/$BRANCH)" 2>/dev/null | tr '\n' ' ')
read -r h1 h2 _ <<< "$g"
[ -n "$h1" ] && [ "$h1" = "$h2" ] || { note "ABORT: Studio 1 is not on the pushed $BRANCH ($g)"; exit 3; }
for n in 1 2; do
  on "$n" 'mkdir -p ~/exo-r1-traces/bin'
  scp_to "$n" "$R1/piecrust_edit.npz" exo-r1-traces/abliteration-edit.npz
  for f in "$R1"/remote/* "$HERE/lab_load.py" "$HERE/gpu_sampler.sh" "$HERE/make_captest.py"; do scp_to "$n" "$f" "exo-r1-traces/bin/$(basename "$f")"; done
  on "$n" 'chmod +x ~/exo-r1-traces/bin/*.sh'
done

# ------------------------------------------------------------------ the capped test lane on Studio 2
s2 "/usr/bin/python3 ~/exo-r1-traces/bin/make_captest.py $CAP $CAPMB" 2>&1 | tail -1 | while IFS= read -r l; do note "$l"; done
s2 'nohup bash ~/bin/studio-llm-captest.sh > ~/Library/Logs/studio-llm-captest.start.log 2>&1 < /dev/null &'
for i in $(seq 1 40); do [ "$(test_up)" = 200 ] && break; sleep 5; done
[ "$(test_up)" = 200 ] || { note "ABORT: the test lane did not come up (see ~/Library/Logs/studio-llm-captest.log on Studio 2)"; exit 4; }
note "test lane up on Studio 2:52610: $(s2 'pid=$(pgrep -f "[m]lx_vlm.server.*52610" | head -1); ps eww -p $pid 2>/dev/null | tr " " "\n" | grep -E "^MLX_MAX_(OPS|MB)_PER_BUFFER" | tr "\n" " "; vmmap -summary $pid 2>/dev/null | grep -a "Physical footprint:" | head -1' | tr '\n' ' ')"

# ------------------------------------------------------------------ the DeepSeek subset beside both lanes
bash "$R1/r1_launch.sh" BCAP EXO_RECLAIM_CHECK=0 "EXO_DSV41_LAYERS=$LIST" EXO_STABLE_RANK_ORDER=1
rc=$?
if [ "$rc" != 0 ] && [ "$rc" != 8 ]; then note "ABORT: the subset lane did not come up (rc=$rc)"; exit 4; fi
API_URL=$(cat "$R1_VAULT/api_url" 2>/dev/null)
note "subset lane up at $API_URL; memory now: Studio 1 $(avail_gib 1) GiB, Studio 2 $(avail_gib 2) GiB reclaimable"
rm -f "$R1_VAULT/RIG_ABORT"
bash "$R1/r1_rigwatch_beside.sh" 20 > /dev/null 2>&1 &
RIGPID=$!
# warm both Qwen4 lanes and the subset (short contexts: this only loads kernels and fills prefix caches)
for port in 52600 52610; do s2 "~/llm/current/bin/python ~/exo-r1-traces/bin/lab_load.py --url http://127.0.0.1:$port --once --ctx-words 1200 --prefix-key s2p$port --max-tokens 32" > "$RUN/warm_$port.json" 2>&1; done
python3 "$HERE/lab_load.py" --url "$API_URL" --model "$MODEL" --once --ctx-words 600 --prefix-key ds --max-tokens 32 > "$RUN/warm_ds.json" 2>&1

# ------------------------------------------------------------------ the schedule (workstation epoch seconds); numbering is global
#  0 DS alone | 1 Qwen4 default alone | 2 Qwen4 capped alone | 3 DS+default | 4 DS+capped | 5 DS+default | 6 DS+capped | 7 DS alone
T0=$(( $(date +%s) + 25 ))
declare -a W0 W1
t=$T0
for i in 0 1 2 3 4 5 6 7; do W0[$i]=$t; W1[$i]=$((t + P)); t=$((t + P + 4)); done
cat > "$RUN/schedule.json" <<EOF
{"window_names": ["ds_alone","qdef_alone","qcap_alone","ds+qdef","ds+qcap","ds+qdef","ds+qcap","ds_alone"], "ds_alone": [0, 7], "qdef_alone": [1], "qcap_alone": [2],
 "ds_with_qdef": [3, 5], "ds_with_qcap": [4, 6], "cap": "MLX_MAX_OPS_PER_BUFFER=$CAP${CAPMB:+ MLX_MAX_MB_PER_BUFFER=$CAPMB}", "layers": "$LIST", "windows": [[${W0[0]}, ${W1[0]}], [${W0[1]}, ${W1[1]}], [${W0[2]}, ${W1[2]}], [${W0[3]}, ${W1[3]}], [${W0[4]}, ${W1[4]}], [${W0[5]}, ${W1[5]}], [${W0[6]}, ${W1[6]}], [${W0[7]}, ${W1[7]}]]}
EOF
off2=$(( $(on 2 'date +%s') - $(date +%s) ))
note "Studio 2 clock offset ${off2}s; T0 $T0; last window ends $((W1[7]))"
win() { local out="" i; for i in "$@"; do out="$out${out:+,}${W0[$i]}:${W1[$i]}"; done; echo "$out"; }
ids() { local IFS=,; echo "$*"; }
s2 "nohup ~/llm/current/bin/python ~/exo-r1-traces/bin/lab_load.py --url http://127.0.0.1:52600 --model auto --windows $(win 1 3 5) --ids 1,3,5 --offset $off2 --label qdef --ctx-words 1200 --prefix-key qdef --out ~/exo-r1-traces/lab_qdef.jsonl > ~/exo-r1-traces/lab_qdef.err 2>&1 < /dev/null &"
s2 "nohup ~/llm/current/bin/python ~/exo-r1-traces/bin/lab_load.py --url http://127.0.0.1:52610 --model auto --windows $(win 2 4 6) --ids 2,4,6 --offset $off2 --label qcap --ctx-words 1200 --prefix-key qcap --out ~/exo-r1-traces/lab_qcap.jsonl > ~/exo-r1-traces/lab_qcap.err 2>&1 < /dev/null &"
python3 "$HERE/lab_load.py" --url "$API_URL" --model "$MODEL" --windows "$(win 0 3 4 5 6 7)" --ids 0,3,4,5,6,7 --label ds --ctx-words 600 --prefix-key ds --out "$RUN/ds.jsonl" > "$RUN/ds.err" 2>&1 &
DSPID=$!
wait "$DSPID"
sleep 12
for f in qdef qcap; do s2 "cat ~/exo-r1-traces/lab_$f.jsonl" > "$RUN/$f.jsonl" 2>/dev/null; done
note "collected; summary:"
python3 "$HERE/cap_summarize.py" "$RUN" 2>&1 | tee -a "$RUN/summary.txt" | while IFS= read -r l; do note "  $l"; done
[ -f "$R1_VAULT/RIG_ABORT" ] && note "WARNING: the swap/rig guard fired during the run: later numbers are not valid"
note "CAP A/B done: $RUN"
