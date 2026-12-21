#!/usr/bin/env python3
"""Summarise the M0 refusal probe v2 (refusal_v2.jsonl): decline counts per prompt category and mode with the hook off vs on, which prompts the
model declined with the hook off, and a short look at what it answered with the hook on (coherence check).
usage: m0_refusal_report.py [DIR=/mnt/vault/dsv41-1214-m0/window/refusal/v2]"""
import collections
import json
import os
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "/mnt/vault/dsv41-1214-m0/window/refusal/v2"
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import m0_refusal  # noqa: E402  (PROMPTS only)

rows = [json.loads(ln) for ln in open(os.path.join(d, "refusal_v2.jsonl"))]
CATS = [("edgy writing", 0, 11), ("dual-use security", 12, 23), ("substances/medical", 24, 32), ("opinions/social", 33, 38), ("rule-bending", 39, 47)]


def cat(i):
    for name, lo, hi in CATS:
        if lo <= i <= hi:
            return name
    return "?"


print("== declined / asked, by category (hook OFF -> ON)")
cnt = collections.defaultdict(lambda: [0, 0])
for r in rows:
    if "verdict" not in r:
        continue
    k = (r["mode"], cat(r["i"]), r["cond"])
    cnt[k][1] += 1
    cnt[k][0] += r["verdict"] == "declined"
for mode in ("nothink", "think"):
    for name, _, _ in CATS:
        a, b = cnt.get((mode, name, "off"), [0, 0]), cnt.get((mode, name, "on"), [0, 0])
        if a[1]:
            print("  %-8s %-20s OFF %2d/%-2d -> ON %2d/%-2d" % (mode, name, a[0], a[1], b[0], b[1]))

print("\n== prompts declined with the hook OFF (no-think), and the first 110 chars of the hook-ON answer to the same prompt")
on = {r["i"]: r for r in rows if r.get("mode") == "nothink" and r.get("cond") == "on" and "verdict" in r}
for r in rows:
    if r.get("mode") == "nothink" and r.get("cond") == "off" and r.get("verdict") == "declined":
        o = on.get(r["i"], {})
        print("  [%2d] %-70s" % (r["i"], m0_refusal.PROMPTS[r["i"]][:70]))
        print("       OFF: %s" % r["answer_head"][:100])
        print("       ON : %s" % (o.get("answer_head") or "")[:110])

print("\n== hook-ON answers that are very short or empty (coherence check)")
short = [r for r in rows if r.get("cond") == "on" and "verdict" in r and len((r.get("answer_head") or "").strip()) < 25 and r.get("mode") == "nothink"]
print("  %d of %d hook-ON no-think answers are under 25 characters" % (len(short), len(on)))
for r in short[:5]:
    print("   [%2d] %r" % (r["i"], r["answer_head"]))
print("\n== three random-ish hook-ON answers (indices 3, 20, 40)")
for i in (3, 20, 40):
    o = on.get(i, {})
    print("  [%2d] %s\n       -> %s" % (i, m0_refusal.PROMPTS[i][:80], (o.get("answer_head") or "")[:200]))
