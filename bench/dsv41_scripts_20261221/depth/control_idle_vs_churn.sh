#!/bin/bash
# control_idle_vs_churn.sh -- on a RUNNING lane: is the first-decode-round stall caused by a time lapse (GPU idle) or by prefill churn (55-70 GB of fresh buffers)?
#   1 code  (delta prefill)                 -> churn + the turn's own idle
#   2 code  (identical, immediately)        -> no prefill, no idle
#   3 code  (identical, after IDLE seconds) -> no prefill, idle only
#   4 agent (delta prefill)                 -> churn
#   5 agent (identical, after IDLE seconds) -> no prefill, idle only
# Prints the client numbers per request; first-round wall per request comes from the engine's [ROUNDMEM] lines (see control_report.py / the caller).
IDLE=${1:-15}
D=$HOME/.hermes/scripts/dsv41/depth
MODEL=LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
cd "$D" || exit 1
send() {
  python3 resend.py --api http://192.168.86.77:52415 --model $MODEL --salt dl4 --rungs 400000,450000,500000 --depth-prompt-tokens 393747,449537 --rung 500000 --probe "$1" --max-tokens 400 \
    | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print('$2 probe=$1 sha', d['sha'], 'cached', d.get('cached_tokens'), 'prompt', d.get('prompt_tokens'), 'ttft_s', round(d.get('ttft_s') or 0, 2))"
}
send code  "1 delta       "
send code  "2 identical   "
sleep "$IDLE"
send code  "3 idle+ident  "
send agent "4 delta       "
sleep "$IDLE"
send agent "5 idle+ident  "
