#!/usr/bin/env python3
"""Lane A vs lane B probe results (plewin_probe.py JSON) as a markdown table, with the text-equality check. Needs only the standard library.

  plewin_compare.py A.json B.json
"""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
ta = {t["label"]: t for t in a["tests"]}
tb = {t["label"]: t for t in b["tests"]}


def ratio(x, y):
    return f"{y / x:.2f}x" if x and y else "-"


print(f"| test | prompt tok | A ttft s | B ttft s | A prefill tok/s | B prefill tok/s | B/A | A decode tok/s | B decode tok/s | B/A | A max gap s | B max gap s | same text |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
same_all = True
for label in ta:
    if label not in tb:
        continue
    x, y = ta[label], tb[label]
    if "error" in x or "error" in y:
        print(f"| {label} | error A={x.get('error')} B={y.get('error')} |")
        continue
    same = x.get("text_sha1") == y.get("text_sha1")
    same_all &= same
    print(
        f"| {label} | {x.get('prompt_tokens')} / {y.get('prompt_tokens')} | {x.get('ttft_s')} | {y.get('ttft_s')} | {x.get('prefill_tps')} | {y.get('prefill_tps')} | {ratio(x.get('prefill_tps'), y.get('prefill_tps'))} "
        f"| {x.get('decode_tps')} | {y.get('decode_tps')} | {ratio(x.get('decode_tps'), y.get('decode_tps'))} | {x.get('max_gap_s')} | {y.get('max_gap_s')} | {'yes' if same else 'NO'} |"
    )
print()
print(f"every answer identical between the two lanes: {'YES' if same_all else 'NO'}  (tests only in one run: {sorted(set(ta) ^ set(tb))})")
