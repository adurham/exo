#!/usr/bin/env python3
"""Read-only: what is in ~/llm/qeval/tasks.json and what the stored oQ8e results looked like. Runs on a Studio (stdlib only)."""
import json
import os
import sys

d = os.path.expanduser("~/llm/qeval")
tasks = json.load(open(f"{d}/tasks.json"))
print(f"{len(tasks)} tasks; keys of the first: {sorted(tasks[0])}")
print(f"{'id':28} {'kind':8} {'prompt chars':>12}  expect")
for t in tasks:
    print(f"{t['id'][:28]:28} {t['kind']:8} {len(t['prompt']):>12}  {t['expect'][:60]!r}")
for name in ("results-q4-low.json", "results-q4-xhigh.json"):
    p = f"{d}/{name}"
    if os.path.exists(p):
        r = json.load(open(p))
        print(f"\n{name}: {sum(x['ok'] for x in r)}/{len(r)} correct; total secs {sum(x['secs'] for x in r):.0f}; completion tokens {sum((x.get('completion_tokens') or 0) for x in r)}; errors {sum(1 for x in r if x.get('err'))}")
        for x in r:
            print(f"  {x['id'][:28]:28} ok={x['ok']!s:5} {x['secs']:>7}s prompt={x.get('prompt_tokens')} out={x.get('completion_tokens')}")
print()
print("spec.txt head:")
sp = f"{d}/spec.txt"
if os.path.exists(sp):
    print(open(sp).read()[:900])
