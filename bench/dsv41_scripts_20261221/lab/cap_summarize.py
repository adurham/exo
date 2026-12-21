#!/usr/bin/env python3
"""Summarise the command-buffer-cap A/B: per window and client the median decode tok/s, then the slowdown the DeepSeek subset suffers from each Qwen4 lane, and what the cap costs Qwen4.
  cap_summarize.py RUNDIR   (RUNDIR/schedule.json + ds.jsonl, qdef.jsonl, qcap.jsonl)
"""
import json
import statistics as st
import sys
from pathlib import Path


def load(p):
    return [json.loads(x) for x in open(p) if x.strip()] if Path(p).exists() else []


def med(rows, ws):
    v = [x["tps"] for x in rows if x.get("window") in ws and x.get("tps") and not x.get("error")]
    return (len(v), st.median(v)) if v else (0, None)


def main():
    d = Path(sys.argv[1])
    s = json.load(open(d / "schedule.json"))
    names = s["window_names"]
    ds, qdef, qcap = load(d / "ds.jsonl"), load(d / "qdef.jsonl"), load(d / "qcap.jsonl")
    print(f"cap = {s['cap']}; windows: " + ", ".join(f"{i}={n}" for i, n in enumerate(names)))
    for label, rows in (("ds", ds), ("qdef", qdef), ("qcap", qcap)):
        cells = []
        for w in range(len(names)):
            n, m = med(rows, [w])
            if n:
                cells.append(f"{w}: {m:.1f} (n={n})")
        print(f"{label:5} " + "   ".join(cells))
    n0, ds_alone = med(ds, s["ds_alone"])
    n1, ds_def = med(ds, s["ds_with_qdef"])
    n2, ds_cap = med(ds, s["ds_with_qcap"])
    print()
    if ds_alone:
        print(f"DeepSeek subset alone {ds_alone:.1f} tok/s")
        if ds_def:
            print(f"  beside the DEFAULT Qwen4 lane decoding: {ds_def:.1f} tok/s -> {ds_alone / ds_def:.2f}x slower")
        if ds_cap:
            print(f"  beside the CAPPED ({s['cap']}) Qwen4 lane decoding: {ds_cap:.1f} tok/s -> {ds_alone / ds_cap:.2f}x slower")
    _, qd_alone = med(qdef, s["qdef_alone"])
    _, qd_with = med(qdef, s["ds_with_qdef"])
    _, qc_alone = med(qcap, s["qcap_alone"])
    _, qc_with = med(qcap, s["ds_with_qcap"])
    if qd_alone:
        print(f"Qwen4 default lane: alone {qd_alone:.1f} tok/s" + (f", with DeepSeek decoding {qd_with:.1f} ({qd_alone / qd_with:.2f}x slower)" if qd_with else ""))
    if qc_alone:
        print(f"Qwen4 capped lane:  alone {qc_alone:.1f} tok/s" + (f", with DeepSeek decoding {qc_with:.1f} ({qc_alone / qc_with:.2f}x slower)" if qc_with else ""))
    if qd_alone and qc_alone:
        print(f"cost of the cap on Qwen4 alone: {qd_alone:.1f} -> {qc_alone:.1f} tok/s ({qc_alone / qd_alone:.2f}x)")


if __name__ == "__main__":
    main()
