#!/usr/bin/env python3
"""soak_digest.py [RUN_DIR] -- digest of a (possibly still running or killed) soak's events.jsonl: cycles, probes by class (sha agreement with the first observation, ttft p50/p95, decode round p50 / tok/s), long decodes, chains,
scale probes, cancels, stops, runner/pid events. Default RUN_DIR = the newest soak/overnight_* run."""
import glob
import json
import os
import statistics as st
import sys
import time

S = os.path.expanduser("~/.hermes/cache/scratch/soak")
run = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(S + "/overnight_*"), key=os.path.getmtime)[-1]
ev = [json.loads(ln) for ln in open(run + "/events.jsonl") if ln.strip()]
print("run", run, "| events", len(ev), "| span %.1f h" % ((ev[-1]["t"] - ev[0]["t"]) / 3600), "| from", time.strftime("%H:%M:%S", time.localtime(ev[0]["t"])), "to", time.strftime("%H:%M:%S", time.localtime(ev[-1]["t"])))
kinds = {}
for e in ev:
    kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
print("kinds:", kinds)


def p(x, q):
    x = sorted(x)
    return x[min(len(x) - 1, int(len(x) * q))] if x else float("nan")


for probe in ("agent", "code", "prose"):
    x = [e for e in ev if e["kind"] == "probe" and e.get("probe") == probe]
    if not x:
        continue
    first = x[0]["sha"]
    tt = [e["ttft"] for e in x if e.get("ttft")]
    tp = [e["tps"] for e in x if e.get("tps")]
    rm = [e["round_ms"] for e in x if e.get("round_ms")]
    print("probe %-5s n=%-3d sha==first %d/%d | ttft p50 %.2f p95 %.2f max %.2f s | decode %.1f tok/s median (min %.1f) | round p50 %.1f ms" % (probe, len(x), sum(e["sha"] == first for e in x), len(x), st.median(tt), p(tt, 0.95), max(tt), st.median(tp), min(tp), st.median(rm)))
lg = [e for e in ev if e["kind"] == "long"]
if lg:
    print("long decodes: n=%d, %.1f tok/s median (min %.1f)" % (len(lg), st.median(e["tps"] for e in lg), min(e["tps"] for e in lg)))
sc = [e for e in ev if e["kind"] == "scale"]
if sc:
    print("scale probes:", ", ".join("%s rows %s ttft %s" % (e.get("n", "?"), e.get("rows", e.get("delta", "?")), e.get("ttft", "?")) for e in sc[:6]), "...")
st_ = [e for e in ev if e["kind"] in ("stop", "retry")]
print("stops/retries:", len(st_), [(e["kind"], e.get("what", e.get("stop")), str(e.get("detail", e.get("err", "")))[:80]) for e in st_[:5]])
try:
    print(open(run + "/harness.log").read().strip().splitlines()[-1][:200])
except OSError:
    pass
