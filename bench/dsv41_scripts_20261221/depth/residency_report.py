#!/usr/bin/env python3
"""residency_report.py live | files CTR_TXT ENG_TXT  -- how many residency-set calls does the lane make, per delta prefill and since the freeze?

Joins /tmp/residency_counter_<runner pid>.log (tools/residency_counter, counts calls into Apple's IOGPUMetalResidencySet, 5 s resolution) with the engine log's [RESFREEZE], [PREFILLMEM] and
[ROUNDMEM] lines. `live` fetches both from each Studio (the newest counter log that has `add=` lines, ~/exo.log); `files` reads two saved texts (the soak archives them per phase).

Output per rank: counters at the freeze (the load), then one line per delta prefill (adds / removes / commits inside the prefill window, padded by the reporter's 5 s), then the total since the
freeze and the calls between the end of one prefill and the start of the next (decode + idle). The pin's premise was "zero after the freeze"; this is the measurement of that.
"""
import datetime
import json
import os
import re
import statistics as st
import subprocess
import sys

TZ = datetime.timezone(datetime.timedelta(hours=-6))
S = {1: [os.path.expanduser("~/.hermes/bin/s1")], 2: ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "macstudio-m4-2"]}
COMPACT = (r"sed -e 's/\x1b\[[0-9;]*m//g' ~/exo.log | grep -a 'PREFILLMEM\|ROUNDMEM\|RESFREEZE' | sed -E "
           r"'s/^\[ ([0-9-]+ [0-9:.]+) .*ROUNDMEM\] n=([0-9]+) ms=([0-9.]+) off=([0-9]+).*/R \1 \2 \3 \4/; "
           r"s/^\[ ([0-9-]+ [0-9:.]+) .*PREFILLMEM\] chunk=([0-9]+) rows=([0-9]+)\/([0-9]+) .* t=([0-9.]+)s gpu=([0-9.]+)s.*/P \1 \2 \3 \4 \5 \6/; "
           r"s/^\[ ([0-9-]+ [0-9:.]+) .*RESFREEZE\].*/F \1/' | grep -a '^[RPF] '")


def ep(s):
    return datetime.datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ).timestamp() + int(s[20:23]) / 1000.0


def hm(t):
    return datetime.datetime.fromtimestamp(t, TZ).strftime("%H:%M:%S")


def ctr_rows(txt):
    rows = []
    for ln in txt.splitlines():
        m = re.match(r"ts=([\d.]+) pid=\d+ cls=\S+ (.*)", ln)
        if m:
            rows.append((float(m[1]), {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m[2])}))
    return rows


def fetch(n):
    r = subprocess.run(S[n] + ["f=$(for g in $(ls -t /tmp/residency_counter_*.log); do grep -q ' add=' $g && echo $g && break; done); cat $f"], capture_output=True, text=True, timeout=60)
    e = subprocess.run(S[n] + [COMPACT], capture_output=True, text=True, timeout=180)
    return r.stdout, e.stdout


def analyze(label, ctr_txt, eng_txt):
    rows = ctr_rows(ctr_txt)
    if not rows:
        print("%s: no counter rows" % label)
        return None
    lines = eng_txt.splitlines()

    def at(t):
        best = rows[0][1]
        for ts, kv in rows:
            if ts <= t:
                best = kv
            else:
                break
        return best

    fz = [ep(l[2:]) for l in lines if l.startswith("F ")]
    pf = []
    for l in lines:
        if l.startswith("P "):
            p = l.split()
            if int(p[4]) == int(p[5]) and int(p[5]) > 1500:
                e = ep(p[1] + " " + p[2])
                pf.append((e - float(p[6]), e, int(p[5]), float(p[6])))
    out = {"label": label, "prefills": []}
    print("=== %s: %d counter rows (%s - %s)" % (label, len(rows), hm(rows[0][0]), hm(rows[-1][0])))
    if fz:
        c = at(fz[0] + 3)
        print("  freeze at %s; calls by then (the load): add %d rm %d commit %d" % (hm(fz[0]), c["add"], c["rm"], c["commit"]))
        out["at_freeze"] = {k: c[k] for k in ("add", "rm", "commit")}
    shim = "frozen" in rows[-1][1]
    for a, b, r, w in pf:
        c0, c1 = at(a - 1), at(b + 5)
        d = {k: c1[k] - c0[k] for k in ("add", "rm", "commit")}
        if shim:
            d.update({k: c1.get(k, 0) - c0.get(k, 0) for k in ("fwd_add", "fwd_rm", "fwd_commit")})
        out["prefills"].append(d)
        extra = ("  | forwarded to Apple: +%d adds +%d removes +%d commits" % (d["fwd_add"], d["fwd_rm"], d["fwd_commit"])) if shim else ""
        print("  prefill %s %5.1f s %5d rows: MLX made +%5d adds +%5d removes +%5d commits%s" % (hm(a), w, r, d["add"], d["rm"], d["commit"], extra))
    last = rows[-1][1]
    if fz:
        c = at(fz[0] + 3)
        print("  since the freeze: MLX made +%d adds +%d removes +%d commits (%d delta prefills in the log)" % (last["add"] - c["add"], last["rm"] - c["rm"], last["commit"] - c["commit"], len(pf)))
    if shim:
        print("  interposer: frozen=%d, forwarded to Apple since the freeze: %d adds %d removes %d commits | swallowed: %d adds %d removes %d commits | buffers really in the set: %d" % (
            last.get("frozen", 0), last.get("fwd_add", 0), last.get("fwd_rm", 0), last.get("fwd_commit", 0), last.get("skip_add", 0), last.get("skip_rm", 0), last.get("skip_commit", 0), last.get("live", 0)))
    if len(pf) >= 2:
        gaps = []
        for (a0, b0, _, _), (a1, b1, _, _) in zip(pf, pf[1:]):
            c0, c1 = at(b0 + 6), at(a1 - 1)
            gaps.append(c1["add"] - c0["add"] + c1["rm"] - c0["rm"])
        print("  add+rm calls between a prefill's end (+6 s) and the next prefill's start (decode + idle): %s" % gaps)
    if out["prefills"]:
        print("  per prefill median: %d adds, %d removes, %d commits" % (st.median(x["add"] for x in out["prefills"]), st.median(x["rm"] for x in out["prefills"]), st.median(x["commit"] for x in out["prefills"])))
    return out


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "live":
        for n in (1, 2):
            c, e = fetch(n)
            analyze("Studio %d" % n, c, e)
    elif len(sys.argv) == 4 and sys.argv[1] == "files":
        analyze("files", open(sys.argv[2]).read(), open(sys.argv[3]).read())
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
