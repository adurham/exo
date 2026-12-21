#!/usr/bin/env python3
"""jaccl_skew_by_layer.py TRACE_RANK0 TRACE_RANK1 [--min-bytes 8388608] -- where in the forward do the two ranks arrive at the prefill all_sums at different times?

Both traces (JACCL_TRACE_CALLS=1 JACCL_TRACE_TIMING=1) list the same collectives in the same order. A call's skew = |transport_a - transport_b| (the early rank additionally waits for its peer), its floor = min(a, b)
(wire + protocol). The big calls (>= --min-bytes: the 18 MB prefill all_sums, 2 per layer: attention out, MoE out) form forwards; within a forward the j-th big call is layer j // 2, half 'attn' (even j) / 'moe' (odd j).
Prints per layer-half the median / mean / max skew over all forwards, which rank is the early one most often, and the totals; plus the five worst positions. A bounded set of layers carrying most of the skew points to rank-asymmetric work
(indexer exchange, engram read, query-split tail) that can be rebalanced; a flat skew is arrival jitter.
"""
import argparse
import re
import statistics as st
import sys

PAT = re.compile(r"^(\d+)\t(\S+)\t(\d+)\ttransport_us=([\d.]+)")


def load(path):
    rows = []
    for ln in open(path, errors="replace"):
        m = PAT.match(ln)
        if m:
            rows.append((int(m.group(1)), m.group(2), int(m.group(3)), float(m.group(4))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--min-bytes", type=int, default=8 << 20)
    ap.add_argument("--per-forward", type=int, default=80, help="big all_sums per forward (2 per layer x 40 layers)")
    ap.add_argument("--skip-forwards", type=int, default=0, help="drop the first N forwards of the modal size (the first one after a lane launch carries warm-up skew)")
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    n = min(len(A), len(B))
    pairs = [(A[i], B[i]) for i in range(n) if A[i][2] >= args.min_bytes and B[i][2] >= args.min_bytes and A[i][2] == B[i][2]]
    print("paired calls %d (big: %d)" % (n, len(pairs)))
    if pairs:                                   # one forward = rows x 5120 x 2 B for every one of its all_sums: keep the most common size, so forwards of other row counts (a restore chunk) do not misalign the positions
        sizes = {}
        for pa, _pb in pairs:
            sizes[pa[2]] = sizes.get(pa[2], 0) + 1
        modal = max(sizes, key=sizes.get)
        pairs = [pp for pp in pairs if pp[0][2] == modal]
        print("modal big size %d B: %d calls" % (modal, len(pairs)))
    per = args.per_forward
    pairs = pairs[args.skip_forwards * per:]
    nf = len(pairs) // per
    if nf == 0:
        print("fewer than one full forward of %d big calls" % per)
        return 1
    print("%d full forwards of %d big all_sums" % (nf, per))
    by_pos = [[] for _ in range(per)]
    early_a = [0] * per
    for f in range(nf):
        for j in range(per):
            (ca, oa, ba, ta), (cb, ob, bb, tb) = pairs[f * per + j]
            by_pos[j].append((abs(ta - tb), min(ta, tb), ta - tb))
            if ta > tb:
                early_a[j] += 1
    tot_skew = tot_floor = 0.0
    rows = []
    for j in range(per):
        sk = [x[0] for x in by_pos[j]]
        fl = [x[1] for x in by_pos[j]]
        tot_skew += st.mean(sk)
        tot_floor += st.mean(fl)
        rows.append((st.mean(sk), j, st.median(sk), max(sk), st.median(fl), early_a[j] / nf))
    print("per-forward totals over %d forwards: floor %.1f ms | skew %.1f ms" % (nf, tot_floor / 1e3, tot_skew / 1e3))
    print("layer half   skew med / mean / max (us) | floor med (us) | share of calls where rank0 is the early one (waits)")
    for mean, j, med, mx_, fl, ea in rows:
        print("L%02d %-4s  %7.0f %7.0f %7.0f | %6.0f | %3.0f%%" % (j // 2, "attn" if j % 2 == 0 else "moe", med, mean, mx_, fl, 100 * ea))
    worst = sorted(rows, reverse=True)[:5]
    print("worst 5 by mean skew: " + ", ".join("L%02d %s %.1f ms" % (j // 2, "attn" if j % 2 == 0 else "moe", mean / 1e3) for mean, j, *_ in worst))
    attn = sum(r[0] for r in rows if r[1] % 2 == 0) / 1e3
    moe = sum(r[0] for r in rows if r[1] % 2 == 1) / 1e3
    print("skew by half: attn %.1f ms, moe %.1f ms per forward" % (attn, moe))
    return 0


if __name__ == "__main__":
    sys.exit(main())
