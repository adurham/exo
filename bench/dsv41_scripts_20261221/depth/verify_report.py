#!/usr/bin/env python3
"""Report the verify-row routing experiments from an exo log: the cumulative [SHADOW] / [ROUTE] JSON lines, windowed per probe.

  ~/.hermes/bin/s1 'grep -a -E "\\[(SHADOW|ROUTE)\\]" ~/exo.log' | verify_report.py --from 23:50:00 --to 23:53:10 [--label prose] [--base-ms 111.0] [--tpr 2.5]

Counters are cumulative since the runner started, so a window is (last line <= --to) minus (last line <= --from). --base-ms is the measured round of the
full-routing verify at that depth (server-side p50), --tpr the full model's tokens/round for that probe; per-variant predicted speed =
variant tokens/round / (base - saving + client overhead), saving = 40 layers x 0.0385 ms x (24 - kept slots)  [Oct-2026 microbench: 1.077 ms/layer at 24 slots, 0.615 at 12].
"""
import argparse
import json
import re
import sys

LAYERS = 40
MS_PER_SLOT_LAYER = 0.0385
CLIENT_MS = 2.0                    # measured: client-side rate implies ~2 ms more per round than the server's own round
SLOTS = {"k=5": 20, "k=4": 16, "k=3": 12, "k=2": 8}


def slots_of(name: str) -> int:
    m = re.search(r"rows=([\d/]+)", name)
    if m:
        rows = [int(x) for x in m.group(1).split("/")]
        return sum(rows[min(i, len(rows) - 1)] for i in range(4))
    m = re.search(r"k=(\d+)", name)
    return 4 * int(m.group(1)) if m else 24


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse(lines):
    shadow, route = [], []
    for ln in lines:
        ln = ANSI.sub("", ln)
        t = re.search(r"(\d\d:\d\d:\d\d)\.\d+", ln)
        ts = t.group(1) if t else ""
        m = re.search(r"\[SHADOW\] (\{.*\})\s*$", ln)
        if m:
            shadow.append((ts, json.loads(m.group(1))))
            continue
        m = re.search(r"\[ROUTE\] (\{.*\})\s*$", ln)
        if m:
            route.append((ts, json.loads(m.group(1))))
    return shadow, route


def at(series, ts):
    best = None
    for t, d in series:
        if t <= ts:
            best = d
    return best


def window_counts(d1, d0, name):
    v1 = d1["variants"][name]
    v0 = (d0 or {}).get("variants", {}).get(name)
    if "raw" in v1:                                   # exact cumulative counters (runner >= exo 2e0564eee + the digest change)
        a, b = v1["raw"], (v0["raw"] if v0 and "raw" in v0 else {})
        g = lambda k: a.get(k, 0) - b.get(k, 0)       # noqa: E731
        return {"rounds": g("rounds"), "rows": g("rows"), "agree": g("agree"), "flips": g("flips"), "conf": g("conf_flips"), "tie": g("tie_flips"),
                "false_acc": g("false_acc"), "false_rej": g("false_rej"), "tok_full": g("tok_full"), "tok_var": g("tok_var"), "gap": g("gap_sum")}
    r1 = d1["rounds"]
    r0 = (d0 or {}).get("rounds", 0)
    rows1 = v1["rows"]
    rows0 = v0["rows"] if v0 else 0
    def cnt(key):
        return v1[key] - (v0[key] if v0 else 0)
    rounds = r1 - r0
    agree1 = round(v1["agree"] * rows1)
    agree0 = round(v0["agree"] * rows0) if v0 else 0
    tokf = round(v1["tok_per_round_full"] * r1) - (round(v0["tok_per_round_full"] * r0) if v0 else 0)
    tokv = round(v1["tok_per_round_var"] * r1) - (round(v0["tok_per_round_var"] * r0) if v0 else 0)
    gap = v1["mean_gap"] * v1["flips"] - ((v0["mean_gap"] * v0["flips"]) if v0 else 0)
    return {"rounds": rounds, "rows": rows1 - rows0, "agree": agree1 - agree0, "flips": cnt("flips"), "conf": cnt("conf_flips"), "tie": cnt("tie_flips"),
            "false_acc": cnt("false_acc"), "false_rej": cnt("false_rej"), "tok_full": tokf, "tok_var": tokv, "gap": gap}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="t0", default="00:00:00")
    ap.add_argument("--to", dest="t1", default="99:99:99")
    ap.add_argument("--label", default="")
    ap.add_argument("--base-ms", type=float, default=111.0)
    ap.add_argument("--tpr", type=float, default=0.0)
    ap.add_argument("--file", default="-")
    a = ap.parse_args()
    src = sys.stdin if a.file == "-" else open(a.file, errors="replace")
    shadow, route = parse(src)
    print(f"== {a.label or 'window'} {a.t0} .. {a.t1}")
    s1, s0 = at(shadow, a.t1), at(shadow, a.t0)
    if s1 and s1["variants"]:
        rounds = s1["rounds"] - (s0["rounds"] if s0 else 0)
        ctl = s1["control_bad"] - (s0["control_bad"] if s0 else 0)
        crow = s1["control_rows"] - (s0["control_rows"] if s0 else 0)
        print(f"shadow rounds {rounds}; control (full-routing shadow vs the real verify) disagreements {ctl}/{crow} rows  <- must be 0")
        print(f"{'variant':20s} {'slots':>5s} {'agree%':>7s} {'flips':>5s} {'conf':>4s} {'tie':>4s} {'meanGap':>7s} {'tok/rnd full->var':>18s} {'falseAcc':>8s} {'falseRej':>8s} {'pred ms':>8s} {'pred tok/s':>10s}")
        for name in s1["variants"]:
            w = window_counts(s1, s0, name)
            if w["rounds"] <= 0:
                continue
            slots = slots_of(name)
            ms = a.base_ms - LAYERS * MS_PER_SLOT_LAYER * (24 - slots)
            tpr_f = w["tok_full"] / w["rounds"]
            tpr_v = w["tok_var"] / w["rounds"]
            pred = 1000.0 * tpr_v / (ms + CLIENT_MS)
            base = 1000.0 * tpr_f / (a.base_ms + CLIENT_MS)
            print(f"{name:20s} {slots:5d} {100 * w['agree'] / max(w['rows'], 1):7.2f} {w['flips']:5d} {w['conf']:4d} {w['tie']:4d} {w['gap'] / max(w['flips'], 1):7.2f} "
                  f"{tpr_f:8.3f} ->{tpr_v:7.3f} {w['false_acc']:8d} {w['false_rej']:8d} {ms:8.1f} {pred:10.1f}   (full routing {base:.1f})")
    else:
        print("no [SHADOW] lines in the window")
    if s1 and s1.get("t_full_n"):
        n1 = s1["t_full_n"] - (s0["t_full_n"] if s0 else 0)
        if n1 > 0:
            tf = (s1["t_full_sum"] - (s0["t_full_sum"] if s0 else 0)) / n1
            print(f"-- in-situ forward wall (median-free window mean, {n1} rounds): full routing {tf:.2f} ms")
            for name, v in s1["variants"].items():
                if "raw" not in v or "t_sum" not in v["raw"]:
                    continue
                b = (s0 or {}).get("variants", {}).get(name, {}).get("raw", {})
                n = v["raw"]["t_n"] - b.get("t_n", 0)
                if n > 0:
                    t = (v["raw"]["t_sum"] - b.get("t_sum", 0)) / n
                    print(f"   {name:28s} {t:7.2f} ms   delta vs full {t - tf:+7.2f} ms  ({100 * (t - tf) / tf:+5.1f}%)")
    r1, r0 = at(route, a.t1), at(route, a.t0)
    if r1:
        print(f"-- routing of the real verify rows (cumulative to {a.t1}, {r1['rounds']} rounds, {r1['rows']} rows x {r1['k']} slots):")
        print(f"   distinct experts per layer U={r1['U_mean']} of {r1['slots']} (dedup could save {100 * r1['dedup_saving']:.1f}% of the slot decodes); first-2-rows U={r1['U01_mean']}; adjacent-row overlap {100 * r1['adj_overlap']:.1f}%")
        print(f"   weight mass of ranks 5-6 {100 * r1['mass_rank56']:.1f}%, ranks 4-6 {100 * r1['mass_rank456']:.1f}%, rank 6 {100 * r1['mass_rank6']:.1f}%, top-1 share {100 * r1['top1_share']:.1f}%")
        lay = r1["layers"]
        ks = sorted(lay, key=int)
        print("   per layer  U : " + " ".join(f"{lay[k]['u']:.0f}" for k in ks))
        print("   per layer m56%: " + " ".join(f"{100 * lay[k]['m56']:.0f}" for k in ks))
        print("   U histogram: " + " ".join(f"{u}:{c}" for u, c in r1["U_hist"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())