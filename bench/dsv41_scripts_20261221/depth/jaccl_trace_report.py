#!/usr/bin/env python3
"""jaccl_trace_report.py TRACE_RANK0 TRACE_RANK1

Two JACCL_TRACE_CALLS=1 JACCL_TRACE_TIMING=1 traces (one per rank, the same collectives in the same order). Line: call_id <tab> op <tab> msg_bytes <tab> transport_us=<x>.
Call classes by message size: prefill (>= 8 MiB), logits (1-8 MiB: the head's all_sum, the LAST collective of every decode round) and small (everything else).
A turn's decode = the calls after a prefill block; its rounds are cut at the logits calls. Per turn: decode rounds 1, 2, 3 and the steady median -- time spent INSIDE the transport per rank
(sum / max / number of calls >= 1 ms), and the cross-rank pairing: skew = sum over calls of |a - b| (the rank with the longer time waited for its peer).
"""
import re
import statistics as st
import sys

PREFILL = 8 << 20
LOGITS = 1 << 20
PAT = re.compile(r"^(\d+)\t(\S+)\t(\d+)\ttransport_us=([\d.]+)")


def load(path):
    out = []
    for ln in open(path, errors="replace"):
        m = PAT.match(ln)
        if m:
            out.append((int(m[1]), m[2], int(m[3]), float(m[4])))
    return out


def turns(calls):
    """[(first_decode_index, end_index)] -- decode segments that follow a prefill block and hold >= 20 rounds."""
    segs = []
    i, n = 0, len(calls)
    while i < n:
        if calls[i][2] >= PREFILL:
            while i < n and calls[i][2] >= PREFILL:
                i += 1
            j = i
            while j < n and calls[j][2] < PREFILL:
                j += 1
            if sum(1 for c in calls[i:j] if LOGITS <= c[2] < PREFILL) >= 20:
                segs.append((i, j))
            i = j
        else:
            i += 1
    return segs


def rounds(calls, lo, hi):
    """Cut [lo, hi) into rounds ending at each logits call."""
    out, start = [], lo
    for k in range(lo, hi):
        if LOGITS <= calls[k][2] < PREFILL:
            out.append((start, k + 1))
            start = k + 1
    return out


def stats(calls, lo, hi):
    d = [c[3] for c in calls[lo:hi]]
    return sum(d) / 1000.0, max(d) / 1000.0, sum(1 for x in d if x >= 1000.0), len(d)


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    assert len(a) == len(b), (len(a), len(b))
    bad = sum(1 for x, y in zip(a, b) if x[:3] != y[:3])
    ta, tb = turns(a), turns(b)
    print("calls per rank: %d; call_id/op/bytes mismatches between ranks: %d; decode segments: %d / %d" % (len(a), bad, len(ta), len(tb)))
    print("%-9s %5s | %-30s | %-30s | %-22s" % ("window", "calls", "rank0: sum_ms  max_ms  n>=1ms", "rank1: sum_ms  max_ms  n>=1ms", "pair: skew_ms"))
    for k, ((i0, j0), (i1, j1)) in enumerate(zip(ta, tb)):
        ra, rb = rounds(a, i0, j0), rounds(b, i1, j1)
        for r in (0, 1, 2):
            (lo, hi), (lo1, hi1) = ra[r], rb[r]
            sa, sb = stats(a, lo, hi), stats(b, lo1, hi1)
            skew = sum(abs(x[3] - y[3]) for x, y in zip(a[lo:hi], b[lo1:hi1])) / 1000.0
            print("t%d r%-5d %5d | %9.1f %7.1f %6d     | %9.1f %7.1f %6d     | %9.1f" % (k, r + 1, sa[3], sa[0], sa[1], sa[2], sb[0], sb[1], sb[2], skew))
        ss = [(stats(a, *ra[r]), stats(b, *rb[r]), sum(abs(x[3] - y[3]) for x, y in zip(a[ra[r][0]:ra[r][1]], b[rb[r][0]:rb[r][1]])) / 1000.0) for r in range(5, min(len(ra), len(rb)) - 1)]
        print("t%d steady %5d | %9.1f %7.1f %6d (p50) | %9.1f %7.1f %6d (p50) | %9.1f" % (
            k, st.median(s[0][3] for s in ss), st.median(s[0][0] for s in ss), st.median(s[0][1] for s in ss), st.median(s[0][2] for s in ss),
            st.median(s[1][0] for s in ss), st.median(s[1][1] for s in ss), st.median(s[1][2] for s in ss), st.median(s[2] for s in ss)))
        print()


if __name__ == "__main__":
    main()
