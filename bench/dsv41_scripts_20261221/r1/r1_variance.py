#!/usr/bin/env python3
"""How much does the decode miss rate vary between conversations? (global LRU, cache cold at the start of each conversation and carried
across its requests, as a real lane would.)  r1_variance.py <trace_rank0.bin> <requests.jsonl> [--fracs 0.4,0.5,0.6]
Also prints the bootstrap spread over conversations."""
import argparse
import importlib.util
import os
import random
import statistics
import sys

BIN = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r1_sim", os.path.join(BIN, "r1_sim.py"))
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("requests")
ap.add_argument("--fracs", default="0.4,0.5,0.6")
ap.add_argument("--bootstrap", type=int, default=200)
a = ap.parse_args()
fracs = [float(x) for x in a.fracs.split(",")]
reqs = sim.load_requests(a.trace, a.requests, "trace_rank0.bin", 40, None)
by_chain = {}
for r in reqs:
    by_chain.setdefault(r["chain"], []).append(r)
print(f"{len(reqs)} requests in {len(by_chain)} conversations; decode tokens per conversation: "
      + ", ".join(f"{c}:{sum(x['completion_tokens'] for x in v)}" for c, v in sorted(by_chain.items())))
res = {}
for f in fracs:
    per = {}
    for c, v in by_chain.items():
        st, _ = sim.simulate(v, 40, f, "global", None)
        per[c] = (st["dec_misses"] / max(st["dec_lookups"], 1), st["dec_lookups"])
    res[f] = per
    ms = [m for m, _ in per.values()]
    pooled_m = sum(m * n for m, n in per.values()) / sum(n for _, n in per.values())
    print(f"f={f:.2f}: per-conversation miss min {min(ms):.3f} median {statistics.median(ms):.3f} max {max(ms):.3f} | pooled {pooled_m:.3f}")
    print("        " + "  ".join(f"{c}={m:.3f}" for c, (m, _) in sorted(per.items())))
    rng = random.Random(7)
    boots = []
    keys = list(per)
    for _ in range(a.bootstrap):
        pick = [rng.choice(keys) for _ in keys]
        num = sum(per[k][0] * per[k][1] for k in pick)
        den = sum(per[k][1] for k in pick)
        boots.append(num / den)
    boots.sort()
    print(f"        bootstrap over conversations: 5%..95% = {boots[int(0.05 * len(boots))]:.3f} .. {boots[int(0.95 * len(boots))]:.3f}")
