#!/usr/bin/env python3
"""scale_compare.py LABEL... -- side-by-side of scale_probe.py results (~/.hermes/cache/scratch/scale_<LABEL>.jsonl): per tail size the mean rows, client TTFT (s), client tok/s (= rows / TTFT) and the max
PREFILLMEM peak (GiB) of each arm, then each arm's mean client tok/s over all its successful requests. Records with an error or without a TTFT are ignored."""
import json
import os
import statistics as st
import sys

S = os.path.expanduser("~/.hermes/cache/scratch")
data = {}
for lab in sys.argv[1:]:
    fp = "%s/scale_%s.jsonl" % (S, lab)
    recs = [json.loads(ln) for ln in open(fp)] if os.path.exists(fp) else []
    data[lab] = [r for r in recs if r.get("ttft") and not r.get("error")]
tails = sorted({r["tail"] for recs in data.values() for r in recs})
print("%-6s " % "tail" + " | ".join("%-27s" % lab for lab in data))
print("%-6s " % "" + " | ".join("%-27s" % "rows  ttft s  tok/s  peak" for _ in data))
for t in tails:
    cells = []
    for lab, recs in data.items():
        g = [r for r in recs if r["tail"] == t]
        if not g:
            cells.append("%-27s" % "-")
            continue
        rows = st.mean(r["rows"] for r in g)
        tt = st.mean(r["ttft"] for r in g)
        peak = max((r.get("peak_gib") or 0.0) for r in g)
        cells.append("%-27s" % ("%5.0f %6.2f %6.0f %6.1f" % (rows, tt, rows / tt, peak)))
    print("%-6d " % t + " | ".join(cells))
print()
for lab, recs in data.items():
    if recs:
        print("%-8s mean client tok/s over %d requests: %.0f" % (lab, len(recs), st.mean(r["rows"] / r["ttft"] for r in recs)))
    else:
        print("%-8s no successful request" % lab)
