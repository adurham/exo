#!/bin/bash
# run_all.sh -- the whole ours-vs-hosted benchmark with the sizes of the 2026-12-20 baseline. The DeepSeek lane must be UP (dsv-mode on; `dsv_deadline.py` shows the hours left: the lane part needs ~5.5 h) and must not be used by anything else.
#   hosted1, hosted2   in the background (6 requests in flight, a few minutes each)
#   ours               one request at a time (the lane serializes): ~3 h for round 1 + ~1.3 h for round 2 + ~0.7 h for the uncensor-off subset (measured 2026-12-20)
#   nohook             the same lane with the uncensor projection OFF on a subset (attribution), the flag is restored ON afterwards
#   analyze            results/report_all/report.md
# Everything is resumable: a second call continues where the first stopped. A task missing from SIZES runs ALL its questions: list every task (a forgotten `gpqa=` once cost 90 lane minutes).
#   LABELS: LABEL_SUFFIX=_v2 ./run_all.sh   -> labels hosted1_v2, hosted2_v2, ours_v2, nohook_v2 (a re-baseline next to the old one)
set -u
H=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/.hermes/cache/py313/bin/python}
SFX=${LABEL_SUFFIX:-}
SIZES="gpqa=66,ifeval=300,mmlu_pro=500,math500=200,think=60,think_high=40"
ROUND1="humaneval,gpqa,ifeval,mmlu_pro,math500"
ROUND2="tools,think,think_high,longctx"
cd "$H" || exit 1
export PYTHONUNBUFFERED=1
( for L in hosted1$SFX hosted2$SFX; do $PY run.py --arm hosted --label $L --tasks refusal,prose,$ROUND1,$ROUND2 --n "$SIZES"; done ) &
HPID=$!
$PY run.py --arm ours --label ours$SFX --tasks refusal,prose,$ROUND1,$ROUND2 --n "$SIZES" || echo "ours arm returned non-zero (a NOT AS EXPECTED hook guard makes it 3): read the output above"
$PY run.py --arm ours_nohook --label nohook$SFX --tasks refusal,prose,mmlu_pro,ifeval --n "mmlu_pro=150,ifeval=100"
wait $HPID
$PY analyze.py --ours ours$SFX --hosted hosted1$SFX --hosted2 hosted2$SFX --nohook nohook$SFX --out report_all$SFX
