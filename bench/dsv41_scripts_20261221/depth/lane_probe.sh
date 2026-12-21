#!/bin/bash
# lane_probe.sh LABEL [VAR=VAL ...]
# Relaunch the 2-Studio depth lane with the standard fast-A/B env (+ the extra VAR=VAL), run the code / agent / prose probes at ~491K
# (park-restored session), and write the server-side round stats + output shas to ~/.hermes/cache/scratch/lane_LABEL.txt (last line DONE).
LABEL="$1"; shift
OUT=$HOME/.hermes/cache/scratch/lane_$LABEL.txt
D=$HOME/.hermes/scripts/dsv41/depth
MODEL=LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
: > "$OUT"
cd "$D" || exit 1
./dev_launch.sh "$LABEL" EXO_DSV41_ROUND_MEM=1 EXO_DSV41_SHUTDOWN_PARK=1 EXO_DSV41_CKPT=1 EXO_DSV41_CKPT_IDLE_S=20 EXO_DSV41_PARK_ALLOW_STALE=1 "$@" > "$OUT.launch" 2>&1
echo "launch rc=$? at $(date +%T); extra env: $*" >> "$OUT"
if [ -n "${SAMPLE_ON_TURN:-}" ]; then   # CPU-sample the runner on both Studios at every delta-prefill turn start (first decode round) + 7 s later (steady)
  for H in "$HOME/.hermes/bin/s1" "ssh -o BatchMode=yes macstudio-m4-2"; do
    $H "rm -rf /tmp/samp_$LABEL; nohup bash ~/exo-r1-traces/bin/sample_on_turn.sh /tmp/samp_$LABEL ${SAMPLE_ON_TURN} >/dev/null 2>&1 </dev/null &"
  done
fi
if [ -n "${VMTRACE:-}" ]; then   # vm_stat counters every VMTRACE seconds on both Studios (perl vmtrace.pl), started AFTER the launch; files land in scratch/stall/vmtrace_<LABEL>_s{1,2}.txt
  for H in "$HOME/.hermes/bin/s1" "ssh -o BatchMode=yes macstudio-m4-2"; do
    $H "rm -f /tmp/vmtrace_$LABEL.txt; nohup perl ~/exo-r1-traces/bin/vmtrace.pl /tmp/vmtrace_$LABEL.txt 600 ${VMTRACE} >/dev/null 2>&1 </dev/null &"
  done
fi
if [ -n "${VM_SAMPLE:-}" ]; then   # macOS VM counters on both Studios while the probes run (they must be started AFTER the lane: a lane relaunch kills them)
  ~/.hermes/bin/s1 "rm -f /tmp/vm_$LABEL.jsonl; nohup ~/repos/exo/.venv/bin/python ~/exo-r1-traces/bin/vm_sampler.py /tmp/vm_$LABEL.jsonl 0.2 >/dev/null 2>&1 </dev/null &"
  ssh -o BatchMode=yes macstudio-m4-2 "rm -f /tmp/vm_$LABEL.jsonl; nohup ~/repos/exo/.venv/bin/python ~/exo-r1-traces/bin/vm_sampler.py /tmp/vm_$LABEL.jsonl 0.2 >/dev/null 2>&1 </dev/null &"
fi
for P in ${PROBES:-code agent prose}; do
  T0=$(date +%T)
  python3 resend.py --api http://192.168.86.77:52415 --model $MODEL --salt dl4 --rungs 400000,450000,500000 --depth-prompt-tokens 393747,449537 --rung 500000 --probe $P --max-tokens 400 \
    | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print('$P sha', d['sha'], '| client:', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if k not in ('sha', 'blocks', 'text') and not isinstance(v, (list, dict, str))})" >> "$OUT" 2>&1
  ~/.hermes/bin/s1 'grep -a ROUNDMEM ~/exo.log' | python3 round_stats.py --since $T0 | grep -v '^start' >> "$OUT"
done
if [ -n "${VM_SAMPLE:-}" ]; then
  ~/.hermes/bin/s1 "pkill -f 'vm_sampler.py /tmp/vm_$LABEL.jsonl'; sleep 1; cat /tmp/vm_$LABEL.jsonl" > $HOME/.hermes/cache/scratch/stall/vm_${LABEL}_s1.jsonl
  ssh -o BatchMode=yes macstudio-m4-2 "pkill -f 'vm_sampler.py /tmp/vm_$LABEL.jsonl'; sleep 1; cat /tmp/vm_$LABEL.jsonl" > $HOME/.hermes/cache/scratch/stall/vm_${LABEL}_s2.jsonl
fi
if [ -n "${VMTRACE:-}" ]; then
  sleep 1
  for pair in "s1:$HOME/.hermes/bin/s1" "s2:ssh -o BatchMode=yes macstudio-m4-2"; do
    n=${pair%%:*}; H=${pair#*:}
    $H "pkill -f 'vmtrace.pl /tmp/vmtrace_$LABEL.txt'; sleep 0.5; cat /tmp/vmtrace_$LABEL.txt" > $HOME/.hermes/cache/scratch/stall/vmtrace_${LABEL}_$n.txt
  done
fi
if [ -n "${SAMPLE_ON_TURN:-}" ]; then
  sleep 9
  for pair in "s1:$HOME/.hermes/bin/s1" "s2:ssh -o BatchMode=yes macstudio-m4-2"; do
    n=${pair%%:*}; H=${pair#*:}
    mkdir -p $HOME/.hermes/cache/scratch/stall/samples_${LABEL}_$n
    for f in $($H "ls /tmp/samp_$LABEL" 2>/dev/null); do $H "cat /tmp/samp_$LABEL/$f" > $HOME/.hermes/cache/scratch/stall/samples_${LABEL}_$n/$f; done
  done
fi
echo DONE >> "$OUT"
