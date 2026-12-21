#!/usr/bin/env python3
"""jaccl_verify_report.py LABEL [LABEL ...] -- read ~/.hermes/cache/scratch/jb_<LABEL>/rank{0,1}.out of jaccl_bench_run.sh runs made with BENCH_VERIFY=1 and print one verdict.

PASS needs: both ranks finished (VERIFY_DONE), every call of every arm matched the locally computed sum bitwise (bad=0), and for each (size, donate) the sha over all results is identical on both ranks and across
all arms (the first label is the reference: run it with MLX_JACCL_V2_OPT=0, the stock behaviour).
"""
import os
import re
import sys

ROOT = os.path.expanduser("~/.hermes/cache/scratch")
PAT = re.compile(r"^VERIFY rank=(\d) n=(\d+) donate=(\d) reps=(\d+) bad=(\d+) first_bad=(-?\d+) sha=(\w+)")


def load(label):
    out = {}
    done = {}
    for rk in (0, 1):
        path = "%s/jb_%s/rank%d.out" % (ROOT, label, rk)
        try:
            lines = open(path, errors="replace").read().splitlines()
        except OSError:
            continue
        for ln in lines:
            m = PAT.match(ln)
            if m:
                out[(rk, int(m.group(2)), int(m.group(3)))] = (int(m.group(4)), int(m.group(5)), m.group(7))
            if ln.startswith("VERIFY_DONE"):
                done[rk] = ln
    return out, done


def main():
    labels = sys.argv[1:]
    ref = None
    ok = True
    for label in labels:
        res, done = load(label)
        problems = []
        if len(done) != 2:
            problems.append("a rank did not finish (VERIFY_DONE seen on ranks %s)" % sorted(done))
        for (rk, n, dn), (reps, bad, sha) in sorted(res.items()):
            if bad:
                problems.append("rank%d n=%d donate=%d: %d of %d calls differ from the expected sum" % (rk, n, dn, bad, reps))
        keys = sorted({(n, dn) for (_rk, n, dn) in res})
        for n, dn in keys:
            a, b = res.get((0, n, dn)), res.get((1, n, dn))
            if a and b and a[2] != b[2]:
                problems.append("n=%d donate=%d: rank0 and rank1 results differ (sha %s vs %s)" % (n, dn, a[2], b[2]))
            if ref is not None and a and (0, n, dn) in ref and ref[(0, n, dn)][2] != a[2]:
                problems.append("n=%d donate=%d: results differ from the reference arm %s (sha %s vs %s)" % (n, dn, labels[0], a[2], ref[(0, n, dn)][2]))
        if ref is None:
            ref = res
        total = sum(v[0] for v in res.values())
        print("%-8s %s | %d (rank,size,donate) cells, %d calls checked%s" % (label, "OK  " if not problems else "FAIL", len(res), total, "" if not problems else " | " + "; ".join(problems[:4])))
        ok = ok and not problems
    print("VERIFY_REPORT %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
