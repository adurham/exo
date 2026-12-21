#!/usr/bin/env python3
"""gate_sim_hist.py LABEL... [--row MS] [--sync MS] -- verify-width policies on the recorded rounds of ungated panels (g = 3 always), first order.

Each panel record keeps, per decode round of its server-side turn: srv_ms (round ms), srv_acc (accepted drafts at g=3), srv_conf ([c1,c2,c3], the draft head's own acceptance estimate per position).
A width g verifies the anchor + g draft rows: tokens(round) = min(acc, g) + 1, time(round) = ms - ROW * (3 - g) [+ SYNC for any policy that must read the draft on the host first].
Policies:
  g3 / g2          today / always two rows
  sync-pos TAU     the leading rows with conf >= TAU, floor MIN_G, pays SYNC per round (what EXO_DSV41_CONF_GATE does: the draft is evaluated and read on the host before the verify graph is built)
  sync-prod TH     the cumulative product of the confidences >= TH, pays SYNC
  hist K           NO sync, NO cross-rank collective: g = 3 when the previous round (at ITS width) accepted >= K drafts, else 2 (floor MIN_G) -- the width is a pure function of history both ranks already agree on
  hist-run N       g = 3 when the last N rounds ALL accepted every row they verified, else 2
  ema A            g = 3 when an exponential average of the per-round accepted/verified fraction >= A
Round boundaries move once g changes (a different position -> different future acceptance): the ranking between policies is the useful output; a real A/B (arm GH) confirms.
"""
import argparse
import glob
import json
import os
import statistics as st

S = os.path.expanduser("~/.hermes/cache/scratch")


def load(labels):
    reqs = []
    for lab in labels:
        for ln in open("%s/panel_%s.jsonl" % (S, lab)):
            r = json.loads(ln)
            if r.get("error") and not (str(r["error"]).startswith("empty response") and r.get("srv_rounds")):
                continue
            ms, acc, conf = r.get("srv_ms"), r.get("srv_acc"), r.get("srv_conf")
            if not ms or not acc or not conf or not (len(ms) == len(acc) == len(conf)):
                continue
            reqs.append((r["probe"], list(zip(ms, acc, conf))))
    return reqs


def lead(conf, tau, min_g, rule):
    g, p = 0, 1.0
    for c in conf[:3]:
        p *= c if rule == "prod" else 1.0
        if (p if rule == "prod" else c) >= tau:
            g += 1
        else:
            break
    return max(min_g, g)


def run(rounds, pol, row, sync, min_g):
    tok = ms_tot = 0.0
    prev_acc = prev_g = None
    hist_full = []
    ema = 0.7
    for ms, acc, conf in rounds:
        if pol[0] == "g3":
            g, extra = 3, 0.0
        elif pol[0] == "g2":
            g, extra = 2, 0.0
        elif pol[0] == "sync-pos":
            g, extra = lead(conf, pol[1], min_g, "pos"), sync
        elif pol[0] == "sync-prod":
            g, extra = lead(conf, pol[1], min_g, "prod"), sync
        elif pol[0] == "hist":
            g = 3 if (prev_acc is not None and prev_acc >= pol[1]) else max(min_g, 2)
            extra = 0.0
        elif pol[0] == "hist-run":
            n = pol[1]
            g = 3 if (len(hist_full) >= n and all(hist_full[-n:])) else max(min_g, 2)
            extra = 0.0
        elif pol[0] == "ema":
            g = 3 if ema >= pol[1] else max(min_g, 2)
            extra = 0.0
        elif pol[0] == "hybrid":          # (H, THETA): the history decides WHETHER to pay the sync -- a confident regime (ema >= H) verifies the full draft unread, otherwise the product gate reads the draft
            if ema >= pol[1]:
                g, extra = 3, 0.0
            else:
                g, extra = lead(conf, pol[2], min_g, "prod"), sync
        elif pol[0] == "ema2":            # three levels from history only: (A3, A2, decay): g = 3 above A3, 2 above A2, else 1 (floored by min_g)
            g = 3 if ema >= pol[1] else (2 if ema >= pol[2] else 1)
            g = max(min_g, g)
            extra = 0.0
        else:
            raise SystemExit("policy?")
        a = min(acc, g)
        tok += a + 1
        ms_tot += ms - row * (3 - g) + extra
        prev_acc, prev_g = a, g
        hist_full.append(a >= g)
        decay = pol[3] if pol[0] == "ema2" else 0.8
        ema = decay * ema + (1.0 - decay) * (a / g)
    return tok, ms_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--row", type=float, default=12.3)
    ap.add_argument("--sync", type=float, default=2.5)
    a = ap.parse_args()
    reqs = load(a.labels)
    if not reqs:
        print("no records with srv_acc / srv_conf in", a.labels)
        return
    pols = [("g3",), ("g2",)]
    for t in (0.5, 0.6):
        pols.append(("sync-pos", t))
    for t in (0.35, 0.4, 0.45):
        pols.append(("sync-prod", t))
    for k in (1, 2, 3):
        pols.append(("hist", k))
    for n in (1, 2, 3):
        pols.append(("hist-run", n))
    for e in (0.5, 0.6, 0.7):
        pols.append(("ema", e))
    for h in (0.75, 0.85, 0.92, 0.97):
        for th in (0.4, 0.5):
            pols.append(("hybrid", h, th))
    print("%d requests, %d rounds | row %.1f ms, sync %.1f ms (sync policies only)" % (len(reqs), sum(len(r) for _p, r in reqs), a.row, a.sync))
    for min_g in (2, 1):
        print("\nfloor g >= %d" % min_g)
        print("%-16s %s" % ("policy", "  ".join("%-17s" % c for c in ("agent", "code", "prose", "ALL"))))
        base = {}
        for pol in pols:
            cells = []
            for cls in ("agent", "code", "prose", "ALL"):
                tok = ms = 0.0
                per = []
                for p, rounds in reqs:
                    if cls != "ALL" and p != cls:
                        continue
                    t, m = run(rounds, pol, a.row, a.sync, min_g)
                    tok += t
                    ms += m
                tps = 1000.0 * tok / ms if ms else 0.0
                if pol[0] == "g3":
                    base[cls] = tps
                cells.append("%5.2f (%+5.1f%%)   " % (tps, 100.0 * (tps / base[cls] - 1.0)))
            print("%-16s %s" % (" ".join(str(x) for x in pol), "".join(cells)))


if __name__ == "__main__":
    main()
