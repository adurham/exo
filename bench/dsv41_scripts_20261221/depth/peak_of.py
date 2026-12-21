#!/usr/bin/env python3
"""peak_of.py LABEL -- max [PREFILLMEM] peak (GiB) over the scale probes of one arm (~/.hermes/cache/scratch/scale_<LABEL>.jsonl); prints 0 when the file is missing or no probe succeeded (a skip decision must fail closed: the caller treats 0 as 'unknown')."""
import json
import os
import sys

fp = os.path.expanduser("~/.hermes/cache/scratch/scale_%s.jsonl" % sys.argv[1])
peaks, errs = [], 0
if os.path.exists(fp):
    for ln in open(fp):
        r = json.loads(ln)
        if r.get("error") or r.get("peak_gib") is None:
            errs += 1
        else:
            peaks.append(r["peak_gib"])
print("%.2f" % (max(peaks) if peaks and errs == 0 else 0.0))
