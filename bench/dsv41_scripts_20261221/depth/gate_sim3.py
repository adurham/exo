#!/usr/bin/env python3
"""gate_sim3.py LABEL... [--sync MS] [--row MS] -- the two gate RULES on the recorded rounds (consult 5: the per-position threshold is mis-shaped).

Rules (g = how many leading drafted rows are verified; a round with accepted a at g = 3 commits min(a, g) + 1 tokens in  ms(g) = round_ms - ROW_MS * (3 - g) + SYNC_MS):
  position  verify the leading rows whose OWN confidence >= tau                       (what exo b3c06088d implements: EXO_DSV41_CONF_GATE=<tau>)
  product   verify row k while the CUMULATIVE acceptance prod_{i<=k} conf_i >= theta   (the expected-value rule: a row adds P(first k drafts all accepted) tokens for one row's cost, so it pays
            when that probability exceeds ROW_MS * tokens_per_round / round_ms ~= 12.3 * 2.4..3.1 / 85 = 0.35..0.45)
  each with a floor min_g in {1, 2} (min_g = 2 is the 'product contract' of a 2- or 3-token draft; 1 is outside it) and every round paying the gate's host sync.
First-order only (round boundaries move once g changes; a real A/B confirms) -- but the SAME model for both rules, so the ranking between them is the useful output.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_sim import rounds  # noqa: E402


def width(conf, rule, t, min_g):
    g, p = 0, 1.0
    for c in conf:
        p *= c if rule == "product" else 1.0
        ok = (p >= t) if rule == "product" else (c >= t)
        if not ok:
            break
        g += 1
    return max(min_g, g)


def tput(rs, rule, t, min_g, row_ms, sync_ms):
    tok = ms = 0.0
    for _p, m, a, c in rs:
        g = width(c, rule, t, min_g) if t is not None else 3
        tok += min(a, g) + 1
        ms += m - row_ms * (3 - g) + (sync_ms if t is not None else 0.0)
    return 1000.0 * tok / ms if ms else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--sync", type=float, default=1.5)
    ap.add_argument("--row", type=float, default=12.3)
    a = ap.parse_args()
    rs = rounds(a.labels)
    if not rs:
        print("no rounds with confidence in", a.labels)
        return
    print("rounds %d | row %.1f ms | gate sync %.1f ms per round" % (len(rs), a.row, a.sync))
    taus = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    thetas = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)
    for scope in ("agent", "code", "prose", "ALL"):
        sub = [r for r in rs if scope == "ALL" or r[0] == scope]
        if not sub:
            continue
        base = tput(sub, "position", None, 2, a.row, a.sync)
        print("\n%-5s n=%-5d today (always g=3, no gate): %.2f tok/s" % (scope, len(sub), base))
        for min_g in (2, 1):
            for rule, ts in (("position", taus), ("product", thetas)):
                res = [(t, tput(sub, rule, t, min_g, a.row, a.sync)) for t in ts]
                best = max(res, key=lambda x: x[1])
                print("  min_g=%d %-8s %s | best %.2f -> %.2f (%+.1f%%)" % (
                    min_g, rule, " ".join("%.2f:%.1f" % (t, v) for t, v in res), best[0], best[1], 100.0 * (best[1] / base - 1)))


if __name__ == "__main__":
    main()
