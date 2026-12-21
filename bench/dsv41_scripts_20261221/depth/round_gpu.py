#!/usr/bin/env python3
"""round_gpu.py [N_LINES] -- how much of a decode round is the GPU actually busy? (Studio 1's [ROUNDMEM] lines of the lane that is up; needs MLX_GPU_TIME=1 + EXO_DSV41_ROUND_MEM=1, which lane_probe.sh sets.)

Per round: ms (wall), gpu_ms (GPU-busy time of that round), idle = ms - gpu_ms (host / launch latency / collective waits / syncs). Reported overall and per verify width g, for rounds of decode turns only
(consecutive rounds less than 3 s apart, at least 5). A round whose GPU is busy 100 % of the time can only be sped up by doing less GPU work; a round with a big idle share is launch- / sync- / collective-bound,
which is what the launch diet (fewer, fused dispatches) attacks.
"""
import os
import re
import statistics as st
import subprocess
import sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
LOG = sys.argv[2] if len(sys.argv) > 2 else "~/exo.log"          # e.g. ~/exo-logs/LHH_exo.log (the archived arm-H log)
ROW = re.compile(r"^\[ (\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)\.(\d+) .*?\[ROUNDMEM\] n=(\d+) ms=([\d.]+) .*?committed=(\d+) accepted=(\d+) g=(\d+).*?gpu_ms=([\d.]+)")


def main() -> int:
    cmd = "sed -e 's/\\x1b\\[[0-9;]*m//g' %s | grep -a '\\[ROUNDMEM\\]' | tail -n %d | cut -c1-420" % (LOG, N)
    out = subprocess.run([os.path.expanduser("~/.hermes/bin/s1"), cmd], capture_output=True, text=True, timeout=240).stdout
    rows = []
    for ln in out.splitlines():
        m = ROW.search(ln)
        if m:
            import time
            t = time.mktime(time.strptime("%s %s" % (m.group(1), m.group(2)), "%Y-%m-%d %H:%M:%S")) + float("0." + m.group(3))
            rows.append((t, float(m.group(5)), int(m.group(6)), int(m.group(7)), int(m.group(8)), float(m.group(9))))
    if not rows:
        print("no [ROUNDMEM] lines with gpu_ms= (MLX_GPU_TIME=1 missing?)")
        return 1
    turn, turns = [], []
    for r in rows:
        if turn and r[0] - turn[-1][0] > 3.0:
            turns.append(turn)
            turn = []
        turn.append(r)
    turns.append(turn)
    keep = [r for t in turns if len(t) >= 5 for r in t[1:]]          # drop the first round of a turn (it carries the prefill hand-off)
    print("rounds %d (%d decode turns)" % (len(keep), sum(1 for t in turns if len(t) >= 5)))

    def line(tag, rs):
        if not rs:
            return
        ms = [r[1] for r in rs]
        gp = [r[5] for r in rs]
        idle = [a - b for a, b in zip(ms, gp)]
        print("  %-8s n=%-5d round %.1f ms (p50 %.1f) | GPU busy %.1f ms = %.0f %% | idle %.1f ms (p50 %.1f, p95 %.1f) | committed/round %.2f" % (
            tag, len(rs), st.mean(ms), st.median(ms), st.mean(gp), 100.0 * st.mean(gp) / st.mean(ms), st.mean(idle), st.median(idle), sorted(idle)[int(len(idle) * 0.95)], st.mean(r[2] for r in rs)))

    line("all", keep)
    for g in sorted({r[4] for r in keep}):
        line("g=%d" % g, [r for r in keep if r[4] == g])
    return 0


if __name__ == "__main__":
    sys.exit(main())
