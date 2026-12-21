#!/usr/bin/env python3
"""Per-turn decode statistics from the engine's own [ROUNDMEM] lines (EXO_DSV41_ROUND_MEM=1), read from a Studio-1 exo.log (stdin or file).

  ssh studio1 'grep -a ROUNDMEM ~/exo.log' | round_stats.py [--since HH:MM:SS] [--min-rounds 5]

A turn = consecutive rounds less than 3 s apart. Per turn: depth (cache offset at its first/last round), rounds, mean round ms (p50/p90), committed tokens per round
(= tokens per speculation pass), decode tok/s = committed tokens / round time (excludes everything between rounds), and the allocator view (active / cache / peak GiB).
"""
import re
import statistics as st
import sys
import time

LINE = re.compile(r"\[ (\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d\.\d+) .*\[ROUNDMEM\] n=(\d+) ms=([\d.]+) off=(\d+) cap=(\d+) active=([\d.]+) cache=([\d.]+) peak=([\d.]+) committed=(\d+) accepted=(\d+)")


def ts(d, t):
    return time.mktime(time.strptime(f"{d} {t[:8]}", "%Y-%m-%d %H:%M:%S")) + float("0." + t.split(".")[1])


def main():
    args = sys.argv[1:]
    since = args[args.index("--since") + 1] if "--since" in args else ""
    minr = int(args[args.index("--min-rounds") + 1]) if "--min-rounds" in args else 5
    rows = []
    for ln in sys.stdin:
        m = LINE.search(ln)
        if not m:
            continue
        d, t = m.group(1), m.group(2)
        if since and t < since:
            continue
        rows.append((ts(d, t), t[:8], float(m.group(4)), int(m.group(5)), int(m.group(6)), float(m.group(7)), float(m.group(8)), float(m.group(9)), int(m.group(10)), int(m.group(11))))
    turns, cur = [], []
    for r in rows:
        if cur and r[0] - cur[-1][0] > 3.0:
            turns.append(cur)
            cur = []
        cur.append(r)
    if cur:
        turns.append(cur)
    print(f"{'start':8} {'depth':>8} {'rounds':>6} {'ms mean':>8} {'p50':>6} {'p90':>6} {'tok/rnd':>7} {'acc/rnd':>7} {'tok/s':>6}   {'active':>6} {'cache':>6} {'peak':>6} (GiB, max)")
    for tr in turns:
        if len(tr) < minr:
            continue
        ms = sorted(r[2] for r in tr)
        tok = sum(r[8] for r in tr)
        tps = 1000.0 * tok / sum(ms)
        print(f"{tr[0][1]:8} {tr[0][3]:>8} {len(tr):>6} {st.mean(ms):>8.1f} {ms[len(ms) // 2]:>6.1f} {ms[int(len(ms) * 0.9)]:>6.1f} {tok / len(tr):>7.2f} {st.mean(r[9] for r in tr):>7.2f} {tps:>6.1f}   "
              f"{max(r[5] for r in tr):>6.2f} {max(r[6] for r in tr):>6.2f} {max(r[7] for r in tr):>6.2f}")


if __name__ == "__main__":
    main()
