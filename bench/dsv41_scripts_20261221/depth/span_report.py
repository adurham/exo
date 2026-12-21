#!/usr/bin/env python3
"""span_report.py [--rank 1|2] [--which prefill|decode] [--last N] [--min-total-ms X]

Print the span tables the engine dumps with EXO_PROFILER=spans (+ EXO_PROFILER_SYNC_SPANS=1 EXO_PROFILER_PREFILL_DUMP=1 EXO_PROFILER_DECODE_EVERY=N): each block is the sub-span breakdown (n, avg us, total ms, % of
the window) of one prefill ("[PROFILER prefill]") or one decode window ("[PROFILER decode] rounds=.. window_ms=..") from the live lane's ~/exo.log. With --last N it averages the last N blocks of the kind.
With sync spans every span ends in mx.synchronize(), so a span's time is its own GPU + launch time: the table ranks the components, it does not add up to the unsynced wall.
"""
import argparse
import os
import re
import subprocess
from collections import defaultdict

S = {1: [os.path.expanduser("~/.hermes/bin/s1")], 2: ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "macstudio-m4-2"]}
CMD = r"sed -e 's/\x1b\[[0-9;]*m//g' ~/exo.log | grep -a 'PROFILER\|Runner stderr:  ' | sed -e 's/^\[ [0-9-]* \([0-9:.]*\) |[^]]*\] /\1 /' | sed -e 's/Runner stderr: //'"
ROW = re.compile(r"^\s*([A-Za-z_][\w\.]*)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s*$")


def blocks(text):
    cur = None
    for ln in text.splitlines():
        ts_split = ln.split(" ", 1)
        body = ts_split[1] if len(ts_split) == 2 else ln
        if "[PROFILER prefill]" in body:
            cur = {"kind": "prefill", "head": body.strip(), "rows": {}}
            yield_prev = None
            blocks.pending = cur
            continue
        m = re.search(r"\[PROFILER decode\] rounds=(\d+) window_ms=([\d.]+) avg_round_ms=([\d.]+)", body)
        if m:
            cur = {"kind": "decode", "head": body.strip(), "rounds": max(1, round(float(m[2]) / max(float(m[3]), 1e-9))), "window_ms": float(m[2]), "avg_round_ms": float(m[3]), "rows": {}}   # rounds= in the log is cumulative; the window holds window_ms / avg_round_ms of them
            blocks.pending = cur
            continue
        r = ROW.match(body)
        if r and getattr(blocks, "pending", None) is not None:
            blocks.pending["rows"][r[1]] = (int(r[2]), float(r[3]), float(r[6]), float(r[7]))
            continue
        if getattr(blocks, "pending", None) is not None and blocks.pending["rows"] and "span " not in body and "span breakdown" not in body:
            yield blocks.pending
            blocks.pending = None
    if getattr(blocks, "pending", None) is not None and blocks.pending["rows"]:
        yield blocks.pending
        blocks.pending = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--which", default="decode", choices=["prefill", "decode"])
    ap.add_argument("--last", type=int, default=4)
    ap.add_argument("--min-total-ms", type=float, default=0.0)
    ap.add_argument("--text", default="")
    a = ap.parse_args()
    text = open(a.text, errors="replace").read() if a.text else subprocess.run(S[a.rank] + [CMD], capture_output=True, text=True, timeout=180).stdout
    bs = [b for b in blocks(text) if b["kind"] == a.which and b["rows"]]
    if a.which == "prefill":
        bs = [b for b in bs if b["rows"].get("ffn", (0, 0, 0, 0))[3] > 2000]       # drop the warm-up / tiny prefills
    bs = bs[-a.last:]
    if not bs:
        print("no %s span blocks" % a.which)
        return 1
    agg = defaultdict(lambda: [0, 0.0, 0.0])
    for b in bs:
        for k, (n, avg_us, total_ms, pct) in b["rows"].items():
            agg[k][0] += n
            agg[k][1] += avg_us * n
            agg[k][2] += total_ms
    nb = len(bs)
    if a.which == "decode":
        print("%d decode windows: rounds/window %.0f, window %.0f ms, avg round %.1f ms (synced spans)" % (nb, sum(b["rounds"] for b in bs) / nb, sum(b["window_ms"] for b in bs) / nb, sum(b["avg_round_ms"] for b in bs) / nb))
        per = sum(b["rounds"] for b in bs)
        unit = "per round"
        div = per
    else:
        print("%d prefill windows" % nb)
        unit = "per prefill"
        div = nb
    print("  %-28s %9s %11s %12s %12s" % ("span", "calls/" + unit.split()[1][:3], "avg us", "ms " + unit, "share"))
    tot = max(v[2] for v in agg.values())
    for k, (n, nus, tms) in sorted(agg.items(), key=lambda kv: -kv[1][2]):
        if tms / nb < a.min_total_ms:
            continue
        print("  %-28s %9.1f %11.1f %12.2f %11.1f%%" % (k, n / div, nus / max(n, 1), tms / div, 100 * tms / tot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
