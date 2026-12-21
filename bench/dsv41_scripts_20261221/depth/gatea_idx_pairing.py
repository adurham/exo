#!/usr/bin/env python3
"""gatea_idx_pairing.py MARKS_FILE... -- Gate-A re-analysis that pairs by event_idx instead of FIFO order (a POST-HOC check, labelled as such; the pre-registered FIFO grade is parse_worker_marks.py's).

A `plan_step_observed event_idx=K` mark means the planner has seen EVERY state change with idx <= K (it reads the whole state, not one event). So the right partner of `state_applied event_idx=N` is the FIRST
observation with K >= N. The pre-registered FIFO queue instead pairs the n-th state_applied with the n-th observation; after ONE coalesced wake (two state_applied marks before one observation) it runs one behind
until a quiet gap, and the leftover pairs with the next idle 100 ms timeout -- a 100 ms 'delta' for a state change that an event-driven wake had already observed.

Prints per file: state changes, the wake kind that first observed each, the delta distribution, and every state change whose first observer was NOT an event wake or took > --slow-ms.
"""
import argparse
import re
import statistics as st

ANSI = re.compile(r"\x1b\[[0-9;]*m")
SA = re.compile(r"^\[ (?P<wall>[\d-]+ [\d:.]+) .*PHASE_MARK state_applied event_idx=(?P<idx>-?\d+) t=(?P<t>[\d.]+)")
OB = re.compile(r"^\[ (?P<wall>[\d-]+ [\d:.]+) .*PHASE_MARK plan_step_observed event_idx=(?P<idx>-?\d+) t=(?P<t>[\d.]+) wake_kind=(?P<kind>\w+)(?: task=(?P<task>\S+))?")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--slow-ms", type=float, default=5.0)
    a = ap.parse_args()
    for fp in a.files:
        pend = []                      # (idx, t, wall)
        rec = []                       # (delta_ms, kind, task, idx_sa, wall_sa, wall_ob, idx_ob)
        coalesced_wakes = 0
        obs = 0
        for ln in open(fp, errors="replace"):
            ln = ANSI.sub("", ln.rstrip("\n"))
            m = SA.match(ln)
            if m:
                pend.append((int(m.group("idx")), float(m.group("t")), m.group("wall")))
                continue
            m = OB.match(ln)
            if not m:
                continue
            obs += 1
            k, t = int(m.group("idx")), float(m.group("t"))
            took = [p for p in pend if p[0] <= k]
            if len(took) > 1:
                coalesced_wakes += 1
            for idx, t0, wall0 in took:
                rec.append(((t - t0) * 1000.0, m.group("kind"), m.group("task"), idx, wall0, m.group("wall"), k))
            pend = [p for p in pend if p[0] > k]
        kinds = {}
        for r in rec:
            kinds[r[1]] = kinds.get(r[1], 0) + 1
        ds = [r[0] for r in rec]
        print("== %s: %d state changes observed by %d plan steps (%d coalesced wakes), %d never observed by the end" % (fp, len(rec), obs, coalesced_wakes, len(pend)))
        print("   first observer's wake kind: %s" % ", ".join("%s %d" % (k, v) for k, v in sorted(kinds.items())))
        if ds:
            print("   delta ms: median %.3f  p95 %.3f  p99 %.3f  p99.9 %.3f  max %.3f" % (st.median(ds), pct(ds, 0.95), pct(ds, 0.99), pct(ds, 0.999), max(ds)))
        odd = [r for r in rec if r[1] != "event" or r[0] > a.slow_ms]
        print("   not an event wake, or slower than %.1f ms: %d" % (a.slow_ms, len(odd)))
        for d, kind, task, idx, w0, w1, k in odd[:25]:
            print("     idx %d applied %s -> first observed %s (observation idx %d): %s task=%s, %.3f ms" % (idx, w0, w1, k, kind, task, d))


if __name__ == "__main__":
    main()
