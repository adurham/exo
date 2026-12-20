#!/usr/bin/env python3
"""calib.py --label L [--sizes mmlu_pro=500,math500=200] [--lane-tok-s 27] -- per-task sanity of a (small) run + a lane-time projection.

For every task file of the label: requests, accuracy under the CURRENT grader (a task at 0 % or 100 % on a real model is a grader / prompt bug until proven otherwise), mean / p90 / max completion tokens,
truncated and errored requests, and -- with --sizes -- the lane minutes the full-size run would take at the serialized lane throughput (completion tokens / lane-tok-s + ~1.5 s overhead per request).
"""
from __future__ import annotations

import argparse
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from analyze import Grader, load_label  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--sizes", default="")
    ap.add_argument("--lane-tok-s", type=float, default=27.0)
    a = ap.parse_args()
    sizes = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.sizes.split(",") if "=" in kv}
    A = load_label(a.label)
    G = Grader()
    by: dict = {}
    for (task, rid), v in A.items():
        by.setdefault(task, []).append(v)
    print("%-10s %4s %6s | %7s %7s %7s | %5s %5s | %s" % ("task", "reqs", "acc%", "tok avg", "p90", "max", "trunc", "err", "projected lane time for --sizes"))
    total_min = 0.0
    for task in sorted(by):
        vs = by[task]
        ok = items = 0
        for v in vs:
            g = G.grade(task, v["req"], v["resp"])
            ok += sum(g.values())
            items += len(g)
        toks = [v["resp"].usage.get("completion_tokens") or 0 for v in vs]
        toks_s = sorted(toks)
        trunc = sum(1 for v in vs if v["resp"].truncated)
        err = sum(1 for v in vs if v["resp"].error)
        proj = ""
        if task in sizes:
            n_req = sizes[task]
            mins = n_req * (st.mean(toks) / a.lane_tok_s + 1.5) / 60
            total_min += mins
            proj = "%d requests -> %.0f min (%.1f h)" % (n_req, mins, mins / 60)
        print("%-10s %4d %6.1f | %7.0f %7d %7d | %5d %5d | %s" % (task, len(vs), 100 * ok / max(items, 1), st.mean(toks), toks_s[int(0.9 * (len(toks_s) - 1))], toks_s[-1], trunc, err, proj))
    if sizes:
        print("\nprojected lane time, all listed tasks: %.0f min = %.1f h" % (total_min, total_min / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())
