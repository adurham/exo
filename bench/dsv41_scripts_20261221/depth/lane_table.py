#!/usr/bin/env python3
"""lane_table.py [GLOB] -- one row per probe of every lane_probe.sh result (scratch/lane_*.txt): label, probe, output sha, ttft, tokens per round, round p50 ms, steady tok/s (= tok/round / round p50), client decode_tps.

Steady tok/s is the number to compare: the client decode_tps of the agent probe is not comparable (tool-call deltas are not content chunks). The launch env of each arm is printed once so an arm can be tied to its knobs.
"""
import ast
import glob
import os
import re
import sys

S = os.path.expanduser("~/.hermes/cache/scratch")
pat = sys.argv[1] if len(sys.argv) > 1 else "lane_*.txt"
files = sorted(glob.glob(os.path.join(S, pat)), key=os.path.getmtime)
rows = []
for fp in files:
    if fp.endswith(".launch"):
        continue
    label = os.path.basename(fp)[len("lane_"):-len(".txt")]
    env = ""
    for ln in open(fp, errors="replace"):
        if ln.startswith("launch rc="):
            env = re.sub(r"EXO_DSV41_RESIDENCY_PIN=1 EXO_DSV41_RESIDENCY_FREEZE=shim EXO_DSV41_RESIDENCY_FREEZE_CLEAR=1 EXO_RESIDENCY_COUNTER=\S+ MLX_GPU_TIME=1 EXO_DSV41_PREFILL_MEM=1", "BASE", ln.split("extra env:", 1)[-1]).strip()
        m = re.match(r"^(agent|code|prose) sha (\w+) \| client: (\{.*\})", ln.strip())
        if not m:
            continue
        try:
            d = ast.literal_eval(m.group(3))
        except Exception:
            continue
        tpr, rms = d.get("tok_per_round"), d.get("round_ms_p50")
        rows.append((label, env, m.group(1), m.group(2), d.get("ttft_s"), tpr, rms, (tpr / rms * 1000) if tpr and rms else None, d.get("decode_tps")))
last = None
for label, env, probe, sha, ttft, tpr, rms, steady, dtps in rows:
    if label != last:
        print("== %s   %s" % (label, env[:150]))
        last = label
    print("   %-5s %s  ttft %-5s  tok/round %-5s  round p50 %-6s  steady %-5s  client %s" % (probe, sha, ttft, tpr, rms, ("%.1f" % steady) if steady else "-", dtps))
