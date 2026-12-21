#!/usr/bin/env python3
"""gate_sim.py LABEL [LABEL ...] -- would verifying only the draft rows the DSpark head is confident about make decode faster?  (consult 4, lever 3)

Input: decode_panel.py records (~/.hermes/cache/scratch/panel_<LABEL>.jsonl) made with the exo build that logs ``conf=`` in [ROUNDMEM]: per round the verify time (srv_ms), how many draft tokens were accepted
(srv_acc, 0..3) and the head's per-position confidence (srv_conf, 3 values: its own trained acceptance predictor).

1. CALIBRATION: for position p, among the rounds that REACHED it (the p-1 earlier drafts were accepted), the observed acceptance rate by confidence bin. A usable gate needs a steep curve.
2. SIMULATION: policy tau = verify g rows, g = the number of LEADING positions whose confidence >= tau (g in 1..3; tau = 0 is the engine today: always 3). For a round with accepted a at g = 3 the policy would
   have committed min(a, g) + 1 tokens in ms(g) = round_ms - ROW_MS * (3 - g). ROW_MS = 12.3 ms per verified row (measured: round p50 83.6 ms at g=2 vs 95.9 at g=3, BD47). Throughput = sum(tokens) / sum(ms).
   FIRST-ORDER ESTIMATE ONLY: the committed text is the same (greedy), but round boundaries move, so later drafts are not the same drafts; a real A/B (_GammaAB style) confirms. g = 0 is not simulated (a 1-row forward
   is cheaper than the linear model says: fewer distinct experts), and the draft itself is paid every round.
"""
import json
import os
import sys

S = os.path.expanduser("~/.hermes/cache/scratch")
ROW_MS = 12.3


def rounds(labels):
    """[(probe, ms, accepted, [c1, c2, c3])] over every request that carries per-round confidence."""
    out = []
    for lab in labels:
        fp = "%s/panel_%s.jsonl" % (S, lab)
        if not os.path.exists(fp):
            continue
        for ln in open(fp):
            r = json.loads(ln)
            if r.get("error") or not r.get("srv_conf") or len(r["srv_conf"]) != len(r.get("srv_ms", [])):
                continue
            for ms, a, c in zip(r["srv_ms"], r["srv_acc"], r["srv_conf"]):
                if len(c) >= 3:
                    out.append((r["probe"], ms, a, c[:3]))
    return out


def gate_rows(conf, tau):
    g = 0
    for c in conf:
        if c >= tau:
            g += 1
        else:
            break
    return max(1, g) if tau > 0 else 3


def throughput(rs, tau):
    tok = ms = 0.0
    for _p, m, a, c in rs:
        g = gate_rows(c, tau)
        tok += min(a, g) + 1
        ms += m - ROW_MS * (3 - g)
    return 1000.0 * tok / ms if ms else 0.0


def main():
    rs = rounds(sys.argv[1:])
    if not rs:
        print("no round with per-round confidence in", sys.argv[1:], "(panel records need srv_conf: the exo build with the conf= logging)")
        return
    print("rounds with confidence: %d (%s)" % (len(rs), ", ".join("%s %d" % (p, sum(1 for r in rs if r[0] == p)) for p in ("agent", "code", "prose"))))
    print("\nCALIBRATION  position: confidence bin -> observed acceptance among the rounds that reached it (n)")
    for p in range(3):
        cells = []
        for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .85), (.85, 1.01)):
            sel = [r for r in rs if r[2] >= p and lo <= r[3][p] < hi]
            if sel:
                cells.append("[%.2f,%.2f) %.2f (%d)" % (lo, min(hi, 1.0), sum(1 for r in sel if r[2] >= p + 1) / len(sel), len(sel)))
        print("  p%d: %s" % (p + 1, " | ".join(cells)))
    print("\nSIMULATION  tok/s at tau (g = leading positions with confidence >= tau; tau 0 = today's always-3)")
    taus = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    for scope in ("agent", "code", "prose", "ALL"):
        sub = [r for r in rs if scope == "ALL" or r[0] == scope]
        if not sub:
            continue
        base = throughput(sub, 0.0)
        cells = ["%.1f" % base] + ["%.1f (%+.1f%%)" % (throughput(sub, t), 100.0 * (throughput(sub, t) / base - 1)) for t in taus[1:]]
        best = max(taus, key=lambda t: throughput(sub, t))
        print("  %-5s n=%-5d tau0 %s | %s | best tau %.1f" % (scope, len(sub), cells[0], " | ".join("t%.1f %s" % (t, c) for t, c in zip(taus[1:], cells[1:])), best))
    print("\nrow cost model: %.1f ms per verified row; first-order estimate (see the docstring)" % ROW_MS)


if __name__ == "__main__":
    main()
