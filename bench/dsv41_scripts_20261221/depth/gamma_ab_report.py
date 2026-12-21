#!/usr/bin/env python3
"""Per-gamma A/B report from the [ROUNDMEM] lines of a launch (EXO_DSV41_GAMMA_AB=2,3:16 and friends).

usage: gamma_ab_report.py LINES_FILE [--labels code,agent,prose,...] [--skip 3]

LINES_FILE = the ROUNDMEM lines (e.g. `s1 'grep -a ROUNDMEM ~/exo.log'`). Segments are cut where `off` drops (a new request); segments that never get past 100K
tokens (warm-up pings) are ignored; the first --skip rounds of every segment (the first-decode-round stall) are left out of the per-gamma statistics and reported separately.
Per (probe, gamma): rounds, round p50 / mean ms, committed tokens per round, accepted histogram, and tok/s = committed per round / p50 round time.
"""
import re
import statistics as st
import sys

PAT = re.compile(r"ROUNDMEM\] n=(\d+) ms=([\d.]+) off=(\d+) cap=(\d+) active=([\d.]+) cache=([\d.]+) peak=([\d.]+) committed=(\d+) accepted=(\d+) g=(\d+)")


def load(path):
    rows = []
    for ln in open(path, errors="replace"):
        m = PAT.search(ln)
        if m:
            rows.append(dict(n=int(m[1]), ms=float(m[2]), off=int(m[3]), active=float(m[5]), cache=float(m[6]), peak=float(m[7]), com=int(m[8]), acc=int(m[9]), g=int(m[10])))
    return rows


def segments(rows):
    segs, cur = [], []
    for i, r in enumerate(rows):
        if cur and (r["off"] < cur[-1]["off"] - 5 or r["off"] > cur[-1]["off"] + 8):      # a round advances the position by 1-4 tokens; anything else is a new request
            segs.append(cur)
            cur = []
        cur.append(r)
    if cur:
        segs.append(cur)
    return [s for s in segs if max(r["off"] for r in s) > 100000]


def stats(rs):
    ms = [r["ms"] for r in rs]
    com = st.mean(r["com"] for r in rs)
    p50 = st.median(ms)
    hist = {k: sum(1 for r in rs if r["acc"] == k) for k in range(0, 6)}
    return dict(n=len(rs), p50=p50, mean=st.mean(ms), com=com, tps=com / p50 * 1000, hist={k: v for k, v in hist.items() if v})


def main():
    args = sys.argv[1:]
    path = args[0]
    labels = []
    skip = 3
    if "--labels" in args:
        labels = args[args.index("--labels") + 1].split(",")
    if "--skip" in args:
        skip = int(args[args.index("--skip") + 1])
    segs = segments(load(path))
    print("%d request segments past 100K tokens" % len(segs))
    pooled = {}
    for i, s in enumerate(segs):
        lab = labels[i] if i < len(labels) else "seg%d" % i
        first = s[:skip]
        body = s[skip:]
        steady = st.median(r["ms"] for r in body)
        print("\n%-6s start off=%d  %d rounds  first %d rounds ms=%s  (stall over steady p50 %.1f: %.0f ms)  active %.2f -> %.2f GB, peak %.2f -> %.2f" % (
            lab, s[0]["off"], len(s), skip, [round(r["ms"]) for r in first], steady, sum(max(0.0, r["ms"] - steady) for r in first), s[0]["active"], s[-1]["active"], s[0]["peak"], s[-1]["peak"]))
        for g in sorted({r["g"] for r in body}):
            rs = [r for r in body if r["g"] == g]
            x = stats(rs)
            pooled.setdefault((lab, g), []).extend(rs)
            print("   g=%d  rounds=%3d  p50=%6.1f ms  mean=%6.1f  committed/round=%.3f  -> %5.1f tok/s   accepted hist %s" % (g, x["n"], x["p50"], x["mean"], x["com"], x["tps"], x["hist"]))
    print("\nPOOLED per probe type and gamma (all segments with the same label):")
    for lab in sorted({k[0] for k in pooled}):
        line = []
        for g in sorted({k[1] for k in pooled if k[0] == lab}):
            x = stats(pooled[(lab, g)])
            line.append("g=%d: %3d rounds p50 %.1f ms, %.3f tok/round = %.1f tok/s" % (g, x["n"], x["p50"], x["com"], x["tps"]))
        print("  %-6s %s" % (lab, " | ".join(line)))


if __name__ == "__main__":
    main()
