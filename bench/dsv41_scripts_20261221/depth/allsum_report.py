#!/usr/bin/env python3
"""allsum_report.py S1_LOG S2_LOG   -- per turn, rounds 1-3 and the steady median: both ranks' [ALLSUMWAIT] sum_ms / max_ms / calls / round ms.

Lines: [ALLSUMWAIT] n=<round in turn> rank=<r> calls=<c> sum_ms=<..> max_ms=<..> ms=<round ms> committed=<n>   (EXO_DSV41_ALLSUM_WAIT=1)
Each log is one Studio's runner stderr; the rank in the line says which rank it is. The rank that arrives at a barrier EARLY waits (large sum_ms); the late rank waits ~0.
A turn starts when n drops back to 1. Only turns with >= 20 rounds are shown.
"""
import re
import statistics as st
import sys

PAT = re.compile(r"\[ALLSUMWAIT\] n=(\d+) rank=(\d+) calls=(\d+) sum_ms=([\d.]+) max_ms=([\d.]+) ms=([\d.]+) committed=(\d+)")


def load(path):
    turns = []
    cur = None
    for ln in open(path, errors="replace"):
        m = PAT.search(ln)
        if not m:
            continue
        n, rank, calls, s, mx_, ms, com = int(m[1]), int(m[2]), int(m[3]), float(m[4]), float(m[5]), float(m[6]), int(m[7])
        if n == 1 or cur is None:
            cur = []
            turns.append(cur)
        cur.append(dict(n=n, rank=rank, calls=calls, sum=s, max=mx_, ms=ms))
    return [t for t in turns if len(t) >= 20]


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    print("turns with >=20 rounds: log1=%d (rank %s) log2=%d (rank %s)" % (len(a), a[0][0]["rank"] if a else "?", len(b), b[0][0]["rank"] if b else "?"))
    hdr = "%-9s | %-34s | %-34s" % ("window", "log1 rank %s: calls sum_ms max_ms round_ms" % (a[0][0]["rank"] if a else "?"), "log2 rank %s: calls sum_ms max_ms round_ms" % (b[0][0]["rank"] if b else "?"))
    print(hdr)
    for k, (ta, tb) in enumerate(zip(a, b)):
        for j in (0, 1, 2):
            ra, rb = ta[j], tb[j]
            print("t%d r%-5d | %5d %9.1f %8.1f %9.1f        | %5d %9.1f %8.1f %9.1f" % (k, j + 1, ra["calls"], ra["sum"], ra["max"], ra["ms"], rb["calls"], rb["sum"], rb["max"], rb["ms"]))
        sa, sb = ta[5:], tb[5:]
        print("t%d steady | %5d %9.1f %8.1f %9.1f  (p50) | %5d %9.1f %8.1f %9.1f  (p50)" % (
            k, st.median(r["calls"] for r in sa), st.median(r["sum"] for r in sa), st.median(r["max"] for r in sa), st.median(r["ms"] for r in sa),
            st.median(r["calls"] for r in sb), st.median(r["sum"] for r in sb), st.median(r["max"] for r in sb), st.median(r["ms"] for r in sb)))
        print()


if __name__ == "__main__":
    main()
