#!/usr/bin/env python3
"""Summarise a contention-lab run: per client and window, requests, median/mean decode tok/s, and the slowdown factors between the alone and the shared windows.
  lab_summarize.py RUNDIR            (reads RUNDIR/schedule.json and RUNDIR/*.jsonl)
"""
import json
import statistics as st
import sys
from pathlib import Path


def load(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def cell(rows, w):
    r = [x["tps"] for x in rows if x.get("window") == w and x.get("tps") and not x.get("error")]
    return (len(r), st.median(r), st.mean(r)) if r else (0, None, None)


def main():
    d = Path(sys.argv[1])
    sched = json.load(open(d / "schedule.json"))
    names = sched["window_names"]  # list indexed by window number, e.g. A_ds_alone, B_q4_alone, C_both, D_ds_alone
    clients = {p.stem: load(p) for p in sorted(d.glob("*.jsonl"))}
    print(f"{'client':10} " + " ".join(f"{n:>26}" for n in names))
    table = {}
    for name, rows in clients.items():
        cells = []
        for w in range(len(names)):
            n, med, mean = cell(rows, w)
            table[(name, w)] = med
            cells.append(f"n={n:<3} med {med:6.1f} mean {mean:6.1f}" if med else f"{'-':>26}")
        print(f"{name:10} " + " ".join(f"{c:>26}" for c in cells))
    print()
    ds_alone = [table.get(("ds", w)) for w in sched["ds_alone"]]
    ds_alone = [x for x in ds_alone if x]
    ds_both = table.get(("ds", sched["both"]))
    if ds_alone and ds_both:
        base = st.mean(ds_alone)
        print(f"DeepSeek subset: alone {base:.1f} tok/s (windows {sched['ds_alone']}), beside live Qwen4 load {ds_both:.1f} tok/s -> slowdown {base / ds_both:.2f}x")
    for q in [c for c in clients if c.startswith("q4")]:
        alone, both = table.get((q, sched["q4_alone"])), table.get((q, sched["both"]))
        if alone and both:
            print(f"{q}: alone {alone:.1f} tok/s, with DeepSeek decoding {both:.1f} tok/s -> slowdown {alone / both:.2f}x")
    # GPU busy % per window (ioreg 'Device Utilization %', 1 Hz, Studio clocks are within ~1 s of the workstation's)
    for s in (1, 2):
        f = d / f"gpu_s{s}.txt"
        if not f.exists():
            continue
        rows = []
        for ln in open(f):
            p = ln.split()
            if len(p) >= 2 and p[0].isdigit() and p[1].isdigit():
                rows.append((int(p[0]), int(p[1])))
        cells = []
        for (a, b), name in zip(sched["windows"], names):
            v = [u for t, u in rows if a + 2 <= t < b - 1]
            cells.append(f"{name}: {st.mean(v):.0f}%" if v else f"{name}: -")
        print(f"Studio {s} GPU busy (device utilization): " + ", ".join(cells))


if __name__ == "__main__":
    main()
