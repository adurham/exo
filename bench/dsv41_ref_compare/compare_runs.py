#!/usr/bin/env python3
"""compare_runs.py LABEL_A LABEL_B [--tasks a,b] -- are two runs of the SAME requests byte-identical? (content, reasoning, tool calls, finish reason, per request id)

The check for a change that claims to be bit-exact (a kernel rewrite, a flag flip): re-run a slice of an existing baseline on the new build under a new label and compare it with the baseline label.
Exit 0 when every common request is identical, 3 otherwise (the differing ids are printed). Requests whose prompts differ (req_sha) are reported, not compared.
``compare(A, B, only)`` is the same check as a function (render_baseline.py quotes it).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from analyze import load_label  # noqa: E402


def compare(A: dict, B: dict, only=()) -> tuple:
    """(per_task {task: [compared, identical, prompts_differ]}, differing request keys) over the requests both labels hold."""
    only = set(only or ())
    per: dict = {}
    diff = []
    for k in sorted(k for k in A if k in B and (not only or k[0] in only)):
        a, b = A[k], B[k]
        c = per.setdefault(k[0], [0, 0, 0])
        if a["sha"] != b["sha"]:
            c[2] += 1
            continue
        same = (a["resp"].content == b["resp"].content and a["resp"].reasoning == b["resp"].reasoning and a["resp"].tool_calls == b["resp"].tool_calls and a["resp"].finish_reason == b["resp"].finish_reason)
        c[0] += 1
        if same:
            c[1] += 1
        else:
            diff.append(k)
    return per, diff


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tasks", default="")
    x = ap.parse_args()
    per, diff = compare(load_label(x.a), load_label(x.b), {t for t in x.tasks.split(",") if t})
    tot = sum(v[0] for v in per.values())
    ok = sum(v[1] for v in per.values())
    for t, (n, s, skipped) in sorted(per.items()):
        print("%-10s compared %4d identical %4d%s" % (t, n, s, ("  (prompts differ, not compared: %d)" % skipped) if skipped else ""))
    print("TOTAL      compared %4d identical %4d  differ %d %s" % (tot, ok, len(diff), diff[:8]))
    return 0 if tot and not diff else 3


if __name__ == "__main__":
    sys.exit(main())
