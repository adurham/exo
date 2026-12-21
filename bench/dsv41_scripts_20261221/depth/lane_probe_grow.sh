#!/bin/bash
# lane_probe_grow.sh LABEL [VAR=VAL ...]
# Like lane_probe.sh, but every request EXTENDS the previous one (tail_k.txt = the first k*7000 characters of a doc, appended to the last user block), so each request sits a few thousand tokens
# deeper than the last -- what an agent loop does, and the case where an allocator pool kept at identical buffer sizes could not help. Per request: server-side round stats + output sha.
#   PROBE=agent N=6 lane_probe_grow.sh BD50 DSV41_PREFILL_KEEP_POOL_ROWS=8192 EXO_DSV41_IDLE_CLEAR_CACHE=0
LABEL="$1"; shift
OUT=$HOME/.hermes/cache/scratch/lane_$LABEL.txt
D=$HOME/.hermes/scripts/dsv41/depth
MODEL=LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
: > "$OUT"
cd "$D" || exit 1
./dev_launch.sh "$LABEL" EXO_DSV41_ROUND_MEM=1 EXO_DSV41_SHUTDOWN_PARK=1 EXO_DSV41_CKPT=1 EXO_DSV41_CKPT_IDLE_S=20 EXO_DSV41_PARK_ALLOW_STALE=1 "$@" > "$OUT.launch" 2>&1
echo "launch rc=$? at $(date +%T); extra env: $*" >> "$OUT"
for K in $(seq 1 ${N:-6}); do
  T0=$(date +%T)
  python3 resend.py --api http://192.168.86.77:52415 --model $MODEL --salt dl4 --rungs 400000,450000,500000 --depth-prompt-tokens 393747,449537 --rung 500000 --probe ${PROBE:-agent} --max-tokens ${MAXTOK:-200} \
    --tail-file $HOME/.hermes/cache/scratch/tails/tail_$K.txt \
    | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print('tail $K sha', d['sha'])" >> "$OUT" 2>&1
  ~/.hermes/bin/s1 'grep -a ROUNDMEM ~/exo.log' | python3 round_stats.py --since $T0 | grep -v '^start' >> "$OUT"
done
echo DONE >> "$OUT"
