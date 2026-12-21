#!/usr/bin/env python3
"""gate_sim_ming.py LABEL... -- gate_sim.py's first-order simulation, split by the SMALLEST verify width the gate may pick (the product contract says the draft is 2 or 3 tokens per round, so min_g=2 is
the default design; min_g=1 is what the unconstrained simulation used). g = max(min_g, number of LEADING positions with confidence >= tau), capped at 3; ROW_MS 12.3 per verified row.
Also prints, for the best tau of each scope, the share of rounds verified at each width and the rounds-weighted mean tokens per round, so the cost of the sync a data-dependent width needs
(SYNC_MS, default 1.5 ms per round, both ranks agree through the coord group) can be taken off."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_sim as gs  # noqa: E402

SYNC_MS = float(os.environ.get("SYNC_MS", "1.5"))


def gate(conf, tau, min_g):
    g = 0
    for c in conf:
        if c >= tau:
            g += 1
        else:
            break
    return max(min_g, g) if tau > 0 else 3


def thr(rs, tau, min_g, sync):
    tok = ms = 0.0
    for _p, m, a, c in rs:
        g = gate(c, tau, min_g)
        tok += min(a, g) + 1
        ms += m - gs.ROW_MS * (3 - g) + (sync if tau > 0 else 0.0)
    return 1000.0 * tok / ms if ms else 0.0


def main():
    rs = gs.rounds(sys.argv[1:])
    if not rs:
        print("no rounds with confidence")
        return
    taus = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    print("rounds %d | ROW_MS %.1f | SYNC_MS %.1f per gated round (set SYNC_MS=0 for the free-sync upper bound)" % (len(rs), gs.ROW_MS, SYNC_MS))
    for scope in ("agent", "code", "prose", "ALL"):
        sub = [r for r in rs if scope == "ALL" or r[0] == scope]
        if not sub:
            continue
        base = thr(sub, 0.0, 3, 0.0)
        print("\n%-5s n=%-5d today (always 3): %.2f tok/s, mean tok/round %.2f" % (scope, len(sub), base, sum(min(r[2], 3) + 1 for r in sub) / len(sub)))
        for min_g in (2, 1):
            cells = []
            for t in taus:
                v = thr(sub, t, min_g, SYNC_MS)
                cells.append("t%.1f %.2f (%+.1f%%)" % (t, v, 100.0 * (v / base - 1)))
            best = max(taus, key=lambda t: thr(sub, t, min_g, SYNC_MS))
            share = {w: sum(1 for r in sub if gate(r[3], best, min_g) == w) / len(sub) for w in (1, 2, 3)}
            print("  min_g=%d  %s | best tau %.1f, widths 1/2/3 = %.0f/%.0f/%.0f %%" % (min_g, " | ".join(cells), best, 100 * share[1], 100 * share[2], 100 * share[3]))


if __name__ == "__main__":
    main()
