#!/usr/bin/env python3
"""Do all anchors of mut_expert.py's mutants exist exactly once in the current sources? (no tests run)   mut_anchor_check.py <checkout>"""
import os
import sys

root = os.path.expanduser(sys.argv[1])
d = f"{root}/src/exo/worker/engines/mlx/dsv41"
files = {"pool": f"{d}/expert_pool.py", "source": f"{d}/expert_source.py", "repack": f"{d}/expert_repack.py", "stream": f"{d}/expert_stream.py"}
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mut_expert.py")).read()
start = text.index("MUT = [")
end = text.index("\ndef sha(")
ns: dict = {}
exec(text[start:end], ns)  # noqa: S102 - our own file
src = {k: open(v).read() for k, v in files.items()}
bad = 0
for which, name, old, _new in ns["MUT"]:
    n = src[which].count(old)
    if n != 1:
        bad += 1
        print(f"ANCHOR x{n}: {name}")
print(f"{len(ns['MUT'])} mutants, {bad} with a bad anchor")
sys.exit(1 if bad else 0)
