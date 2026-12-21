#!/usr/bin/env python3
"""jaccl_prefill_report.py TRACE_RANK0 TRACE_RANK1 [--min-bytes 8388608] -- the PREFILL collectives of two JACCL_TRACE_CALLS=1 JACCL_TRACE_TIMING=1 traces.

Line format: call_id <tab> op <tab> msg_bytes <tab> transport_us=<x>. The two ranks issue the same collectives in the same order, so calls are paired by position. A call's transport time is
what happens INSIDE jaccl's C++ call: the rank that arrives LATE sees the pure wire time, the rank that arrives EARLY additionally waits for its peer, so per call
  floor = min(a, b)   (wire + protocol, no waiting)      skew = |a - b|   (arrival difference, as seen by the early rank)
Consecutive big calls (>= --min-bytes; gaps of up to 12 small calls allowed: the indexer's gathers) form one forward.
"""
import re
import statistics as st
import sys

PAT = re.compile(r"^(\d+)\t(\S+)\t(\d+)\ttransport_us=([\d.]+)")


def load(path):
    out = []
    for ln in open(path, errors="replace"):
        m = PAT.match(ln)
        if m:
            out.append((int(m[1]), m[2], int(m[3]), float(m[4])))
    return out


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    min_bytes = 8 << 20
    if "--min-bytes" in sys.argv:
        min_bytes = int(sys.argv[sys.argv.index("--min-bytes") + 1])
    n = min(len(a), len(b))
    print("calls: rank0 %d  rank1 %d (paired %d)" % (len(a), len(b), n))
    blocks, cur, gap = [], [], 0
    for i in range(n):
        if a[i][2] >= min_bytes:
            cur.append(i)
            gap = 0
        elif cur:
            gap += 1
            if gap > 12:
                blocks.append(cur)
                cur, gap = [], 0
    if cur:
        blocks.append(cur)
    blocks = [bl for bl in blocks if len(bl) >= 30]
    print("%d prefill blocks (>= 30 big calls)" % len(blocks))
    for k, bl in enumerate(blocks):
        fl = [min(a[i][3], b[i][3]) for i in bl]
        sk = [abs(a[i][3] - b[i][3]) for i in bl]
        mx_ = [max(a[i][3], b[i][3]) for i in bl]
        sizes = sorted({a[i][2] for i in bl})
        if "--brief" in sys.argv:
            print("  block %d: %d calls %s B | floor med %.0f us sum %.0f ms | skew med %.0f us sum %.0f ms | late-rank sum %.0f ms" % (
                k, len(bl), ",".join(str(x) for x in sizes[:2]), st.median(fl), sum(fl) / 1000, st.median(sk), sum(sk) / 1000, sum(mx_) / 1000))
            continue
        print("\nblock %d: %d big calls, bytes %s" % (k, len(bl), ",".join(str(s) for s in sizes[:4])))
        print("  floor (min of ranks) us: median %.0f mean %.0f p90 %.0f sum %.1f ms" % (st.median(fl), st.mean(fl), sorted(fl)[int(0.9 * len(fl))], sum(fl) / 1000))
        print("  skew |a-b| us:           median %.0f mean %.0f p90 %.0f sum %.1f ms" % (st.median(sk), st.mean(sk), sorted(sk)[int(0.9 * len(sk))], sum(sk) / 1000))
        print("  late-rank/early-rank max us: median %.0f mean %.0f sum %.1f ms   (= what the slower-to-arrive peer costs the early rank)" % (st.median(mx_), st.mean(mx_), sum(mx_) / 1000))
        print("  rank0 sum %.1f ms  rank1 sum %.1f ms" % (sum(a[i][3] for i in bl) / 1000, sum(b[i][3] for i in bl) / 1000))
        # attention (even) vs moe (odd) position inside the block
        ev = [mx_[j] for j in range(0, len(mx_), 2)]
        od = [mx_[j] for j in range(1, len(mx_), 2)]
        print("  even calls (attention?) median max-us %.0f | odd calls (moe?) %.0f" % (st.median(ev), st.median(od) if od else 0))
        print("  first 12 calls (a,b us): " + " ".join("%.0f/%.0f" % (a[i][3], b[i][3]) for i in bl[:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
