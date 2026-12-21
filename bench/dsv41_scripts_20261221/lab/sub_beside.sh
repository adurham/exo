#!/usr/bin/env bash
# Contention lab. A LAYER SUBSET of the DeepSeek-V4.1-Flash-1214 lane (TP=2 over both Studios, EXO_DSV41_LAYERS) runs BESIDE the live Qwen4 lanes (nothing is paused) while scripted
# load measures what each does to the other. Four windows on one schedule:
#   0 A  DeepSeek subset decoding alone      1 B  both Qwen4 lanes decoding alone      2 C  all three at once      3 D  DeepSeek alone again (drift check)
# The subset's answers are garbage by construction (layers are skipped); only its timing means anything: a decode pass of N layers is ~N/40 of the real pass, so slowdown ratios
# transfer to the full lane. A swap guard (r1_rigwatch_beside.sh) stops the cluster lane, never Qwen4, when memory gets tight or a game rig shows up on Studio 2.
#   sub_beside.sh [--layers even20|first20|even16|N] [--phase-secs 60] [--ds-ctx-words 600] [--q4-ctx-words 1200] [--warm] [--tag NAME]
# --warm: one request per client first (the same context), so the long prefill is not inside a measured window. The filler text is ~3.55 tokens per word (28000 words ~ 100K tokens).
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
R1="$HERE/../m0"
export R1_BRANCH="${DSV_BRANCH:-stream/engine-20261217}"
export R1_BESIDE=1
source "$R1/r1_env.sh"

LAYERS=even20; P=60; DSW=600; QW=1200; TAG=sub; WARM=0
while [ $# -gt 0 ]; do
  case "$1" in
    --layers) LAYERS=$2; shift 2;;
    --phase-secs) P=$2; shift 2;;
    --ds-ctx-words) DSW=$2; shift 2;;
    --q4-ctx-words) QW=$2; shift 2;;
    --tag) TAG=$2; shift 2;;
    --warm) WARM=1; shift;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
case "$LAYERS" in
  even20) LIST=$(seq -s, 0 2 38);;
  even16) LIST=$(seq -s, 0 2 30);;
  first20) LIST=$(seq -s, 0 19);;
  *[!0-9]*) LIST=$LAYERS;;
  *) LIST=$(seq -s, 0 $((LAYERS - 1)));;
esac
RUN="$R1_VAULT/lab/${TAG}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
note() { echo "$(date '+%F %T') [lab] $*" | tee -a "$RUN/lab.log" >&2; mkdir -p "$R1_VAULT" && echo "$(date '+%F %T') [lab] $*" >> "$R1_VAULT/window.log"; }

scp_to() { if [ "$1" = 1 ]; then scp -q -o BatchMode=yes -o HostKeyAlias=macstudio-m4-1 -o IdentitiesOnly=yes -i "$HOME/.ssh/id_mac_fleet" "$2" "adam.durham@$S1_IP:$3"; else scp -q -o BatchMode=yes "$2" "macstudio-m4-2:$3"; fi; }
avail_gib() { on "$1" "vm_stat | awk '/page size of/{ps=\$8} /^Pages free/{f=\$3} /^Pages inactive/{i=\$3} /^Pages speculative/{s=\$3} END{printf \"%.0f\", (f+i+s)*ps/1073741824}'"; }

RIGPID=""
stop_cluster() {
  local n
  for n in 1 2; do on "$n" 'bash ~/exo-r1-traces/bin/exo_graceful_shutdown.sh 20 2>&1 | tail -2; rm -f ~/exo-r1-traces/ENABLE ~/exo-r1-traces/HOOK; true' > /dev/null 2>&1; done
}
cleanup() {
  [ -n "$RIGPID" ] && kill "$RIGPID" 2>/dev/null
  note "cleanup: stopping the cluster lane (Qwen4 untouched)"
  stop_cluster
  note "Qwen4 after the lab: S1=$(q4_up 1) S2=$(q4_up 2)"
}
trap cleanup EXIT

# ------------------------------------------------------------------ preflight
note "LAB start: subset layers [$LIST], phases ${P}s each, DeepSeek ctx ${DSW} words, Qwen4 ctx ${QW} words; run dir $RUN"
[ "$(q4_up 1)" = 200 ] && [ "$(q4_up 2)" = 200 ] || { note "ABORT: a Qwen4 lane is not answering"; exit 3; }
if exo_running 1 || exo_running 2; then note "ABORT: a cluster lane is already up"; exit 3; fi
for u in dsv41-stream-window dsv41-m0-window dsv41-stream-beside dsv41-stream-beside2 dsv-mode-idle; do
  systemctl --user is-active --quiet "$u.service" 2>/dev/null && { note "ABORT: $u is running"; exit 3; }
done
rig=$(s2 '~/bin/studio-llm-rig-check.sh 2>&1; echo rc=$?' 2>/dev/null | tr '\n' ' ')
case "$rig" in *"rc=0"*) ;; *) note "ABORT: a game rig or console session is on Studio 2 ($rig)"; exit 3;; esac
m1=$(avail_gib 1); m2=$(avail_gib 2)
note "reclaimable memory: Studio 1 ${m1:-?} GiB, Studio 2 ${m2:-?} GiB"
[ "${m1:-0}" -ge 70 ] && [ "${m2:-0}" -ge 70 ] || { note "ABORT: less than 70 GiB reclaimable on a Studio (the subset needs ~55 plus Qwen4 cache growth)"; exit 3; }
g=$(s1 "cd ~/repos/exo && git fetch -q origin && echo \$(git rev-parse HEAD) \$(git rev-parse origin/$BRANCH)" 2>/dev/null | tr '\n' ' ')
read -r h1 h2 _ <<< "$g"
[ -n "$h1" ] && [ "$h1" = "$h2" ] || { note "ABORT: Studio 1 is not on the pushed $BRANCH ($g)"; exit 3; }

for n in 1 2; do
  on "$n" 'mkdir -p ~/exo-r1-traces/bin'
  scp_to "$n" "$R1/piecrust_edit.npz" exo-r1-traces/abliteration-edit.npz
  for f in "$R1"/remote/* "$HERE/lab_load.py" "$HERE/gpu_sampler.sh"; do scp_to "$n" "$f" "exo-r1-traces/bin/$(basename "$f")"; done
  on "$n" 'chmod +x ~/exo-r1-traces/bin/*.sh'
done

# ------------------------------------------------------------------ launch the subset beside the live lanes
bash "$R1/r1_launch.sh" BSUB EXO_RECLAIM_CHECK=0 "EXO_DSV41_LAYERS=$LIST" EXO_STABLE_RANK_ORDER=1
rc=$?
if [ "$rc" != 0 ] && [ "$rc" != 8 ]; then note "ABORT: the subset lane did not come up (rc=$rc)"; exit 4; fi
API_URL=$(cat "$R1_VAULT/api_url" 2>/dev/null)
note "subset lane up at $API_URL"
bash "$R1/r1_rigwatch_beside.sh" 20 > /dev/null 2>&1 &
RIGPID=$!
rm -f "$R1_VAULT/RIG_ABORT"

if [ "$WARM" = 1 ]; then
  note "warming the contexts: one request per client, concurrently (a long prefill, not measured)"
  python3 "$HERE/lab_load.py" --url "$API_URL" --model "$MODEL" --once --ctx-words "$DSW" --prefix-key ds --max-tokens 8 > "$RUN/warm_ds.json" 2>&1 &
  WP="$!"
  for n in 1 2; do
    on "$n" "~/llm/current/bin/python ~/exo-r1-traces/bin/lab_load.py --url http://127.0.0.1:52600 --once --ctx-words $QW --prefix-key q4s$n --max-tokens 8" > "$RUN/warm_q4s$n.json" 2>&1 &
    WP="$WP $!"
  done
  wait $WP   # NOT a bare wait: the swap/rig watcher is a background child that never exits
  note "warm-up done: ds $(cut -c1-150 "$RUN/warm_ds.json") | q4s1 $(cut -c1-150 "$RUN/warm_q4s1.json") | q4s2 $(cut -c1-150 "$RUN/warm_q4s2.json")"
fi

# ------------------------------------------------------------------ the schedule (workstation epoch seconds)
T0=$(( $(date +%s) + 30 ))
A0=$T0;        A1=$((A0 + P))
B0=$((A1 + 5)); B1=$((B0 + P))
C0=$((B1 + 5)); C1=$((C0 + P))
D0=$((C1 + 5)); D1=$((D0 + P))
cat > "$RUN/schedule.json" <<EOF
{"window_names": ["A_ds_alone", "B_q4_alone", "C_both", "D_ds_alone"], "ds_alone": [0, 3], "q4_alone": 1, "both": 2,
 "windows": [[$A0, $A1], [$B0, $B1], [$C0, $C1], [$D0, $D1]], "layers": "$LIST", "ds_ctx_words": $DSW, "q4_ctx_words": $QW}
EOF
off1=$(( $(on 1 'date +%s') - $(date +%s) )); off2=$(( $(on 2 'date +%s') - $(date +%s) ))
note "clock offsets vs the workstation: Studio 1 ${off1}s, Studio 2 ${off2}s; T0 $T0"
TOTAL=$(( D1 - $(date +%s) + 40 ))
for n in 1 2; do on "$n" "nohup bash ~/exo-r1-traces/bin/gpu_sampler.sh $TOTAL ~/exo-r1-traces/lab_gpu.txt > /dev/null 2>&1 < /dev/null &"; done
for n in 1 2; do
  off=$off1; [ "$n" = 2 ] && off=$off2
  on "$n" "nohup ~/llm/current/bin/python ~/exo-r1-traces/bin/lab_load.py --url http://127.0.0.1:52600 --model auto --windows $B0:$B1,$C0:$C1 --ids 1,2 --offset $off --label q4s$n --ctx-words $QW --prefix-key q4s$n --out ~/exo-r1-traces/lab_q4s$n.jsonl > ~/exo-r1-traces/lab_q4s$n.err 2>&1 < /dev/null &"
done
python3 "$HERE/lab_load.py" --url "$API_URL" --model "$MODEL" --windows "$A0:$A1,$C0:$C1,$D0:$D1" --ids 0,2,3 --label ds --ctx-words "$DSW" --prefix-key ds --out "$RUN/ds.jsonl" > "$RUN/ds.err" 2>&1 &
DSPID=$!
# footprints in the middle of window C
sleep $(( C0 + P / 2 - $(date +%s) ))
for n in 1 2; do
  on "$n" 'q=$(pgrep -f "[m]lx_vlm.server.*52600" | head -1); echo "qwen4 lane: $(vmmap -summary $q 2>/dev/null | grep -a "Physical footprint:" | head -1)"; for p in $(pgrep -f "multiprocessing"); do c=$(ps -o command= -p $p | cut -c1-40); case "$c" in *mlx_vlm*|*resource_tracker*) continue;; esac; f=$(vmmap -summary $p 2>/dev/null | grep -a "Physical footprint:" | head -1); [ -n "$f" ] && echo "exo runner pid $p: $f"; done; echo "swap: $(sysctl -n vm.swapusage | sed "s/  */ /g" | cut -c1-60)"' >> "$RUN/footprints_S$n.txt" 2>&1
done
wait "$DSPID"
sleep $(( D1 + 10 - $(date +%s) > 0 ? D1 + 10 - $(date +%s) : 0 ))
for n in 1 2; do
  on "$n" 'cat ~/exo-r1-traces/lab_q4s'"$n"'.jsonl' > "$RUN/q4s$n.jsonl" 2>/dev/null
  on "$n" 'cat ~/exo-r1-traces/lab_gpu.txt' > "$RUN/gpu_s$n.txt" 2>/dev/null
done
note "collected; summary:"
python3 "$HERE/lab_summarize.py" "$RUN" 2>&1 | tee -a "$RUN/summary.txt" | while IFS= read -r l; do note "  $l"; done
[ -f "$R1_VAULT/RIG_ABORT" ] && note "WARNING: the swap/rig guard fired during the run (RIG_ABORT): the numbers after that point are not valid"
note "LAB done: $RUN"
