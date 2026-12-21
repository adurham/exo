#!/bin/bash
# finalize_baseline.sh [CERT_LOG] -- after every arm is in (hosted1, hosted2, ours, nohook, and ours_d2 = the full GPQA made on the final build): merge, analyse, check, render.
#   1  compare_runs: the GPQA items both builds answered must be byte-identical (the justification for merging them into one label)
#   2  merge_labels: ours_final = ours, with gpqa.jsonl from ours_d2 (198 items instead of 74)
#   3  analyze (pooled endpoint, noise floor, attribution) and robustness, 10,000 bootstrap resamples both
#   4  regrade twice (the grader must be deterministic: an unstable grader makes a report disagree with itself)
#   5  render BASELINE_20261220.md from the JSON (never retyped); CERT_LOG, when given, is quoted verbatim as an appendix
set -u -o pipefail
H=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/.hermes/cache/py313/bin/python}
CERT=${1:-}
cd "$H" || exit 1
echo "== 1 byte-identity of the GPQA items both builds answered"
$PY compare_runs.py ours ours_d2 --tasks gpqa 2>&1 | grep -v Warning || { echo "FINALIZE ABORTED: the final build did not reproduce the baseline's GPQA outputs byte for byte; read compare_runs.py ours ours_d2 before merging"; exit 3; }
echo "== 2 merge"
rm -rf results/ours_final
$PY merge_labels.py ours_final ours ours_d2 gpqa || exit 4
echo "== 3 analyse"
$PY analyze.py --ours ours_final --hosted hosted1 --hosted2 hosted2 --nohook nohook --out report_final --boot 10000 > /tmp/finalize_analyze.txt 2>&1 || { tail -n 20 /tmp/finalize_analyze.txt; exit 5; }
$PY robustness.py --ours ours_final --boot 10000 > /tmp/finalize_robust.txt 2>&1 || { tail -n 20 /tmp/finalize_robust.txt; exit 6; }
echo "== 4 the grader is deterministic: regrade the same responses twice and compare the whole report"
cp results/report_final/report.json /tmp/finalize_report_a.json
$PY analyze.py --ours ours_final --hosted hosted1 --hosted2 hosted2 --nohook nohook --out report_final_again --boot 10000 > /dev/null 2>&1
if cmp -s /tmp/finalize_report_a.json results/report_final_again/report.json; then echo "   report.json identical on a second analysis"; else echo "FINALIZE ABORTED: two analyses of the same data differ (a grader or the bootstrap is not deterministic)"; diff <(python3 -m json.tool /tmp/finalize_report_a.json) <(python3 -m json.tool results/report_final_again/report.json) | head -n 20; exit 7; fi
echo "== 5 render"
ARGS=(--ours ours_final --exact-base ours --exact ours_d2 --out BASELINE_20261220.md)
[ -n "$CERT" ] && ARGS+=(--cert "$CERT")
$PY render_baseline.py "${ARGS[@]}" 2>&1 | grep -v Warning || { echo "FINALIZE ABORTED: render_baseline.py failed (the document on disk is stale)"; exit 8; }
sed -n '3,6p' BASELINE_20261220.md | cut -c1-600
echo "FINALIZE DONE $(date +%T)"
