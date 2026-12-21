#!/usr/bin/env python3
"""gate_report.py -- the confidence gate as it ran on the lane (both Studios' ~/exo.log, [ROUNDMEM] lines since the last launch).

Per round (paired by the round counter n across the two ranks): the verified width g, accepted, committed, round ms, gate ms (the extra host sync + the cross-rank agreement), gpu_ms. Reports
  * RANK AGREEMENT: rounds where S1 and S2 logged a different g or accepted (must be 0: a mismatch is a wedged collective)
  * the width histogram, the mean round ms and tokens per round by width, the gate cost (mean / p50 / p95 ms)
  * the throughput: committed tokens / summed round ms, over all rounds (S1)
Read-only. Requires an exo build with EXO_DSV41_ROUND_MEM=1 (lane_probe.sh sets it).
"""
import os
import re
import statistics as st
import subprocess
import sys

ROUND = re.compile(r"\[ROUNDMEM\] n=(\d+) ms=([\d.]+) .*?committed=(\d+) accepted=(\d+) g=(\d+)(?: gate=([\d.]+))?(?: gev=([\d.]+))?(?: gag=([\d.]+))?")
CMD = "sed -e 's/\\x1b\\[[0-9;]*m//g' ~/exo.log | grep -a '\\[ROUNDMEM\\]' | cut -c1-400"


def fetch(n):
    argv = [os.path.expanduser("~/.hermes/bin/s1"), CMD] if n == 1 else ["ssh", "-o", "BatchMode=yes", "macstudio-m4-2", CMD]
    out = subprocess.run(argv, capture_output=True, text=True, timeout=180).stdout
    rows = {}
    for ln in out.splitlines():
        m = ROUND.search(ln)
        if m:
            rows[int(m.group(1))] = dict(ms=float(m.group(2)), committed=int(m.group(3)), accepted=int(m.group(4)), g=int(m.group(5)), gate=float(m.group(6)) if m.group(6) else None,
                                         gev=float(m.group(7)) if m.group(7) else None, gag=float(m.group(8)) if m.group(8) else None)
    return rows


def main():
    a, b = fetch(1), fetch(2)
    print("rounds logged: S1 %d, S2 %d" % (len(a), len(b)))
    common = sorted(set(a) & set(b))
    bad_g = [n for n in common if a[n]["g"] != b[n]["g"]]
    bad_acc = [n for n in common if a[n]["accepted"] != b[n]["accepted"]]
    print("RANK AGREEMENT over %d paired rounds: g differs in %d, accepted differs in %d %s" % (len(common), len(bad_g), len(bad_acc), "(OK)" if not bad_g and not bad_acc else "<-- BUG: ranks diverged, first n=%s" % (bad_g[:3] or bad_acc[:3])))
    rs = [a[n] for n in sorted(a) if a[n]["g"] >= 1]
    if not rs:
        return
    gated = [r for r in rs if r["gate"] is not None]
    print("gated rounds: %d of %d" % (len(gated), len(rs)))
    if not gated:
        print("*** THE GATE NEVER ENGAGED (0 gated rounds): this arm measured NOTHING about the gate. Check the veto conditions in rounds._one_round against the lane's real env (the loop-escape ban is ON in production) ***")
    for g in sorted({r["g"] for r in rs}):
        sub = [r for r in rs if r["g"] == g]
        print("  g=%d  n=%-5d (%.0f%%)  round %.1f ms  committed/round %.2f  accepted/round %.2f" % (g, len(sub), 100.0 * len(sub) / len(rs), st.mean(r["ms"] for r in sub), st.mean(r["committed"] for r in sub), st.mean(r["accepted"] for r in sub)))
    if gated:
        gs = sorted(r["gate"] for r in gated)
        print("gate cost: mean %.2f ms, p50 %.2f, p95 %.2f, max %.2f (draft eval + host read + agreement)" % (st.mean(gs), gs[len(gs) // 2], gs[int(len(gs) * 0.95)], gs[-1]))
        parts = [r for r in gated if r.get("gag") is not None]
        if parts:
            ag = sorted(r["gag"] for r in parts)
            print("  of which the cross-rank AGREEMENT: mean %.2f ms, p50 %.2f, p95 %.2f, max %.2f | draft eval + host read: mean %.2f ms" % (
                st.mean(ag), ag[len(ag) // 2], ag[int(len(ag) * 0.95)], ag[-1], st.mean(r["gev"] for r in parts)))
    tok = sum(r["committed"] for r in rs)
    ms = sum(r["ms"] for r in rs)
    print("throughput over all logged rounds (S1): %.2f tok/s (%d tokens in %.1f s, mean round %.1f ms, %.2f tok/round)" % (1000.0 * tok / ms, tok, ms / 1000.0, ms / len(rs), tok / len(rs)))


if __name__ == "__main__":
    sys.exit(main())
