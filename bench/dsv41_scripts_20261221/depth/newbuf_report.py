#!/usr/bin/env python3
"""newbuf_report.py LOGFILE [--min-mb 20]

LOGFILE = MLX_LOG_NEW_BUFFER_PATH from one Studio: one ``<bytes>`` line per fresh Metal buffer (cache miss) plus the engine's markers ``P`` (prefill returned) and ``R <n> <ms>`` (decode round
finished). A segment is what was allocated fresh between two markers: the one ending in ``P`` is the prefill (and whatever idle work preceded it), the first one ending in ``R`` after a ``P`` is the
first decode round of that turn, then round 2, 3 ... Prints per turn: prefill, rounds 1-3 (count, MB, biggest buffers), and the sum / worst of rounds 4+.
"""
import sys


def fmt(sizes):
    top = sorted(sizes, reverse=True)[:7]
    return "fresh=%5d total=%8.1f MB biggest=%s MB" % (len(sizes), sum(sizes) / 1e6, [round(x / 1e6) for x in top])


def main():
    path = sys.argv[1]
    min_mb = float(sys.argv[sys.argv.index("--min-mb") + 1]) if "--min-mb" in sys.argv else 20.0
    turns = []                      # [{'prefill': sizes, 'rounds': [(ms, sizes), ...]}]
    cur = []
    t = {"prefill": [], "rounds": []}
    turns.append(t)
    since_p = None
    for ln in open(path, errors="replace"):
        ln = ln.strip()
        if not ln:
            continue
        if ln == "P":
            t["prefill"] = cur
            cur = []
            t = {"prefill": [], "rounds": []}
            turns.append(t)
            since_p = 0
        elif ln.startswith("R "):
            parts = ln.split()
            t["rounds"].append((float(parts[2]) if len(parts) > 2 else 0.0, cur))
            cur = []
        else:
            try:
                cur.append(int(ln))
            except ValueError:
                pass
    for i, tt in enumerate(turns):
        if not tt["rounds"]:
            continue
        big = sum(sum(s) for _, s in tt["rounds"][:3]) / 1e6
        steady = [sum(s) / 1e6 for _, s in tt["rounds"][3:]]
        if big < min_mb and (not steady or max(steady) < min_mb):
            continue
        print("\nturn %d (%d rounds)" % (i - 1, len(tt["rounds"])))
        print("  prefill/idle before   %s" % fmt(tt["prefill"]))
        for k, (ms, s) in enumerate(tt["rounds"][:3], 1):
            print("  round %d (%6.1f ms)    %s" % (k, ms, fmt(s)))
        if steady:
            print("  rounds 4+             total fresh %.1f MB over %d rounds, worst round %.1f MB, rounds with >5 MB: %d" % (sum(steady), len(steady), max(steady), sum(1 for x in steady if x > 5)))


if __name__ == "__main__":
    main()
