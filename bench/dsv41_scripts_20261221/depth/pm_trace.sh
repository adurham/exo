#!/bin/bash
# pm_trace.sh LABEL PROBE [INTERVAL_MS=20] [SECONDS=50]
# powermetrics gpu_power at INTERVAL_MS on BOTH Studios (sudo -n /usr/bin/powermetrics is passwordless there) around ONE probe request on the RUNNING lane (PROBE must differ from the lane's previous
# probe so the request is a delta prefill: the last probe of a lane_probe run is `prose`, so use code or agent). Writes scratch/stall/pm_LABEL_s{1,2}.txt plus the engine's PREFILLMEM / ROUNDMEM /
# turn reuse lines of rank 1 (pm_LABEL_s1_engine.txt) for time alignment. Parse with pm_report.py.
LABEL=${1:?label}; PROBE=${2:?probe}; IV=${3:-20}; SECS=${4:-50}
D=$HOME/.hermes/scripts/dsv41/depth; OUT=$HOME/.hermes/cache/scratch/stall
MODEL=LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
N=$(( SECS * 1000 / IV ))
for H in "$HOME/.hermes/bin/s1" "ssh -o BatchMode=yes macstudio-m4-2"; do
  $H "rm -f /tmp/pm_$LABEL.txt; nohup sudo -n /usr/bin/powermetrics --samplers gpu_power -i $IV -n $N > /tmp/pm_$LABEL.txt 2>&1 </dev/null &"
done
sleep 2
cd "$D" || exit 1
python3 resend.py --api http://192.168.86.77:52415 --model $MODEL --salt dl4 --rungs 400000,450000,500000 --depth-prompt-tokens 393747,449537 --rung 500000 --probe "$PROBE" --max-tokens 400 \
  | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print('$PROBE sha', d['sha'], 'ttft_s', round(d.get('ttft_s') or 0, 2), 'decode_tps', round(d.get('decode_tps') or 0, 2))"
sleep 4
for pair in "s1:$HOME/.hermes/bin/s1" "s2:ssh -o BatchMode=yes macstudio-m4-2"; do
  n=${pair%%:*}; H=${pair#*:}
  $H "sudo -n pkill -f 'powermetrics --samplers gpu_power' ; sleep 0.5; cat /tmp/pm_$LABEL.txt" > "$OUT/pm_${LABEL}_$n.txt"
done
~/.hermes/bin/s1 'sed -e "s/\x1b\[[0-9;]*m//g" ~/exo.log | grep -a "PREFILLMEM\|ROUNDMEM\|turn reuse" | tail -n 400 | sed -e "s/.*Runner stderr: //"' > "$OUT/pm_${LABEL}_s1_engine.txt"
wc -l "$OUT"/pm_${LABEL}_s1.txt "$OUT"/pm_${LABEL}_s2.txt | head -2
