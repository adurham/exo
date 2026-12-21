#!/usr/bin/env python3
"""Runs ON a Studio (system python3, stdlib): derive a TEST copy of the Qwen4 lane launcher from ~/bin/studio-llm.sh for the command-buffer-cap A/B.
Differences from the production lane, and only these: port 52610, its own log and lock, no stamp.json (the verify stamp belongs to the production lane), no refusal to start
beside the multi-node lane (the whole point), a small prompt cache (2 GiB), and MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER exported when given.
  make_captest.py [MAX_OPS [MAX_MB]]  ->  ~/bin/studio-llm-captest.sh
"""
import os
import re
import sys

src = os.path.expanduser("~/bin/studio-llm.sh")
dst = os.path.expanduser("~/bin/studio-llm-captest.sh")
ops = sys.argv[1] if len(sys.argv) > 1 else ""
mb = sys.argv[2] if len(sys.argv) > 2 else ""
t = open(src).read()


def sub1(pat, rep, text, flags=re.M):
    new, n = re.subn(pat, rep, text, count=1, flags=flags)
    assert n == 1, f"pattern did not match exactly once: {pat!r}"
    return new


t = sub1(r"^PORT=52600$", "PORT=52610", t)
t = sub1(r'^LOG=.*$', 'LOG="/Users/adam.durham/Library/Logs/studio-llm-captest.log"', t)
t = sub1(r'^LOCK=.*$', 'LOCK="$STATE/studio-llm-captest.lock"', t)
t = sub1(r"^# the multi-node lane owns the GPU iff.*?^fi\n", "", t, flags=re.M | re.S)
t = sub1(r'^mkdir -p "/Users/adam.durham/llm/run"\n.*?^STAMP\n', "", t, flags=re.M | re.S)
t = sub1(r"^export APC_MEMORY_MAX_GB=16$", "export APC_MEMORY_MAX_GB=2", t)
extra = ""
if ops:
    extra += f"export MLX_MAX_OPS_PER_BUFFER={int(ops)}\n"
if mb:
    extra += f"export MLX_MAX_MB_PER_BUFFER={int(mb)}\n"
t = sub1(r"^export PLE_READ_THREADS=32$", "export PLE_READ_THREADS=32\n" + extra.rstrip("\n"), t)
open(dst, "w").write(t)
os.chmod(dst, 0o755)
print(f"wrote {dst}: port 52610, ops cap {ops or 'default'}, mb cap {mb or 'default'}")
