#!/usr/bin/env python3
"""Print the baseM0 requests (and any other label) as a compact table with the R1 old-lane reference beside it.
usage: m0_base_table.py [LABEL=baseM0] [VAULT=/mnt/vault/dsv41-1214-m0/window]"""
import json
import statistics
import sys

label = sys.argv[1] if len(sys.argv) > 1 else "baseM0"
vault = sys.argv[2] if len(sys.argv) > 2 else "/mnt/vault/dsv41-1214-m0/window"
rows = [json.loads(ln) for ln in open(f"{vault}/{label}/requests.jsonl")]
print("%-9s %2s %9s %8s %10s %9s %5s %s" % ("chain", "k", "prompt", "TTFT s", "prefill/s", "decode/s", "out", "finish"))
for r in rows:
    f = lambda v, n=0: ("%.*f" % (n, v)) if v else "-"
    print("%-9s %2s %9s %8s %10s %9s %5s %s%s" % (r["chain"], r["k"], r.get("prompt_tokens") or r.get("est_prompt_tokens"), f(r.get("ttft_s"), 1), f(r.get("prefill_tps")),
                                               f(r.get("decode_tps"), 1), r.get("completion_tokens"), r.get("finish"), (" ERR " + str(r["error"])[:50]) if r.get("error") else ""))
ok = [r for r in rows if not r.get("error")]
med = lambda v: round(statistics.median(v), 1) if v else None
cold = [r.get("prefill_tps") for r in ok if r.get("cold") and r.get("prefill_tps")]
short = [r.get("decode_tps") for r in ok if r.get("kind") in ("c1k", "c8k", "c32k") and r.get("decode_tps")]
long_ = [r.get("decode_tps") for r in ok if r.get("kind") == "c100k" and r.get("decode_tps")]
warm_long = [r for r in ok if r.get("kind") == "c100k" and not r.get("cold")]
print()
print("1214 on today's engine: cold prefill median %s tok/s | decode median 1-32K %s tok/s (n=%d), 100K %s tok/s (n=%d)" % (med(cold), med(short), len(short), med(long_), len(long_)))
if warm_long:
    w = warm_long[0]
    print("100K warm follow-up: TTFT %.1f s for ~%s new tokens, decode %s tok/s" % (w.get("ttft_s") or 0, w.get("new_tokens_est"), w.get("decode_tps")))
print("R1 reference, old 1017 lane (same engine, Thunderbolt channel): cold prefill 241-266, decode 29-39 at 1.6-35K, 27-30 at 100K")
