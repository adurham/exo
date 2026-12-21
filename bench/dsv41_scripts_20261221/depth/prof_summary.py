#!/usr/bin/env python3
"""Summarize the decode-scoped span profiler dumps of one exo log (EXO_PROFILER=spans, optionally EXO_PROFILER_SYNC_SPANS=1).

  ~/.hermes/bin/s1 'grep -a -E "PROFILER|^ +(attn|moe|round|ffn)[a-z_.]* " ~/exo.log' | prof_summary.py [--since HH:MM:SS]

Each window dump is preceded by `[PROFILER decode] rounds=R window_ms=W avg_round_ms=A ... gpu_ms=G gpu_share=S%` and followed by the span table of that window (n, avg_us, min, max,
total_ms, %). The table's `total_ms` is summed over the window's `rounds_in_window` rounds, so per-round ms = total_ms / rounds_in_window (`EXO_PROFILER_DECODE_EVERY`, default 32).
Prints, over all complete windows after --since: per-round ms of every span, its share of the window wall time, and the gpu_share of the windows.
"""
import argparse
import re
import sys
from collections import defaultdict

ROW = re.compile(r"(?:^|\s)((?:attn|moe|round|ffn|embed|head|layer|draft)[A-Za-z0-9_.]*)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s*$")
WIN = re.compile(r"\[PROFILER decode\] rounds=(\d+) window_ms=([\d.]+) avg_round_ms=([\d.]+).*?(?:gpu_ms=([\d.]+) gpu_share=(\d+)%)?\s*$")
TS = re.compile(r"(\d{2}:\d{2}:\d{2})\.\d{3}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="00:00:00")
    ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--file", default="-")
    a = ap.parse_args()
    src = sys.stdin if a.file == "-" else open(a.file, errors="replace")
    wins = []                    # [(ts, window_ms, gpu_share, {span: total_ms})]
    cur = None
    for ln in src:
        m = TS.search(ln)
        ts = m.group(1) if m else None
        w = WIN.search(ln)
        if w:
            cur = {"ts": ts or "", "window_ms": float(w.group(2)), "gpu_share": float(w.group(5)) if w.group(5) else None, "spans": {}}
            wins.append(cur)
            continue
        r = ROW.search(ln.rstrip())
        if r and cur is not None:
            cur["spans"][r.group(1)] = cur["spans"].get(r.group(1), 0.0) + float(r.group(6))
    wins = [w for w in wins if w["ts"] >= a.since and w["spans"]]
    if not wins:
        print("no complete profiler windows found")
        return 1
    # drop the first window after a request start (it carries warmup); keep the rest
    use = wins[1:] if len(wins) > 2 else wins
    n_w = len(use)
    wall = sum(w["window_ms"] for w in use) / (n_w * a.every)
    print(f"windows used: {n_w} of {len(wins)}; mean round wall {wall:.1f} ms (sync spans inflate it); gpu_share " +
          ", ".join(str(w["gpu_share"]) for w in use))
    tot = defaultdict(float)
    for w in use:
        for k, v in w["spans"].items():
            tot[k] += v
    rows = sorted(tot.items(), key=lambda kv: -kv[1])
    top = [(k, v / (n_w * a.every)) for k, v in rows]
    top_level_sum = sum(v for k, v in top if k.count(".") == 0)
    print(f"{'span':32s} {'ms/round':>9s} {'% of wall':>10s}")
    for k, v in top:
        print(f"{k:32s} {v:9.2f} {100 * v / wall:9.1f}%")
    print(f"(sum of dotless spans {top_level_sum:.1f} ms; dotted spans are children of them or of round.*)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
