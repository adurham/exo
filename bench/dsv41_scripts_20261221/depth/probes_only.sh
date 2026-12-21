#!/bin/bash
# probes_only.sh LABEL [PROBES...] -- the probe loop of lane_probe.sh against the lane that is ALREADY up (no relaunch): the code / agent / prose probes at ~491K (the park-restored session), the server-side
# round stats of each, appended to ~/.hermes/cache/scratch/lane_LABEL.txt. Used to A/B a runtime switch (the uncensor HOOK flag file) inside one lane session: the round time does not depend on the text.
LABEL="$1"; shift
OUT=$HOME/.hermes/cache/scratch/lane_$LABEL.txt
D=$HOME/.hermes/scripts/dsv41/depth
MODEL=LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
cd "$D" || exit 1
for P in ${@:-code agent prose}; do
  T0=$(date +%T)
  python3 resend.py --api http://192.168.86.77:52415 --model $MODEL --salt dl4 --rungs 400000,450000,500000 --depth-prompt-tokens 393747,449537 --rung 500000 --probe $P --max-tokens 400 \
    | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print('$P sha', d['sha'], '| client:', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if k not in ('sha', 'blocks', 'text') and not isinstance(v, (list, dict, str))})" >> "$OUT" 2>&1
  ~/.hermes/bin/s1 'grep -a ROUNDMEM ~/exo.log' | python3 round_stats.py --since $T0 | grep -v '^start' >> "$OUT" 2>&1
done
echo "probes_only $LABEL DONE $(date +%T)" >> "$OUT"
