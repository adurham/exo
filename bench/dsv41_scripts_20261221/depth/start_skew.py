#!/usr/bin/env python3
"""start_skew.py [MINUTES=10] -- request-path timeline of the last MINUTES of lane traffic, from both Studios' ~/exo.log (read-only):
per request: API POST -> master 'Executing command' -> master TaskCreated -> S1 'Worker plan' -> S1 runner 'received chat request' -> S2 'received chat request' (the rank-start skew) -> tokenize done -> prefill start,
as deltas in ms from the POST. Rank skew = S2 received - S1 received (the TP ranks lock-step at the first collective, so the LATER rank sets the prefill start).
Clocks: both Studios are NTP-synced (offset estimated here from the shared 'Worker plan' lines is NOT attempted: a constant offset would show as a constant skew -- compare with `chronyc`/`sntp` if it looks wrong).
"""
import re
import statistics as st
import subprocess
import sys
import time

MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
STAMP = re.compile(r"^\[ (\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)\.(\d{3}) \|[^]]*\] (.*)$")
PATS = [("post", r"API request: POST /v1/chat/completions"), ("cmd", r"Executing command: TextGeneration"), ("created", r"Master indexing event: TaskCreated"),
        ("plan", r"Worker plan: TextGeneration"), ("recv", r"received chat request"), ("render", r"chat template rendered"), ("tok", r"\[DSV41\] tokenize:"), ("sess", r"session reuse|session forced cold|session cold"),
        ("pf0", r"prefill controls"), ("first", r"obs first-token")]


def fetch(st_no, since_epoch):
    rx = "|".join(p for _n, p in PATS)
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since_epoch))
    cmd = "sed -e 's/\\x1b\\[[0-9;]*m//g' ~/exo.log | awk -v f='%s' '{ if (match($0, /^\\[ [0-9-]+ [0-9:.]+/)) { s = substr($0, 3, 23); if (s >= f) print } }' | grep -a -E '%s' | cut -c1-260" % (since, rx)
    argv = [__import__("os").path.expanduser("~/.hermes/bin/s1"), cmd] if st_no == 1 else ["ssh", "-o", "BatchMode=yes", "macstudio-m4-2", cmd]
    out = subprocess.run(argv, capture_output=True, text=True, timeout=180).stdout
    rows = []
    for ln in out.splitlines():
        m = STAMP.match(ln)
        if not m or "head='" in m.group(4) and "chat template rendered" not in m.group(4):
            continue
        t = time.mktime(time.strptime(m.group(1) + " " + m.group(2), "%Y-%m-%d %H:%M:%S")) + int(m.group(3)) / 1000.0
        for name, p in PATS:
            if re.search(p, m.group(4)):
                rows.append((t, name))
                break
    return rows


def main():
    since = time.time() - MIN * 60
    r1, r2 = fetch(1, since), fetch(2, since)
    posts = [t for t, n in r1 if n == "post"]
    reqs = []
    for i, t0 in enumerate(posts):
        t1 = posts[i + 1] if i + 1 < len(posts) else t0 + 1e9
        d = {}
        for t, n in r1:
            if t0 <= t < t1 and n not in d:
                d["s1_" + n] = t
        for t, n in r2:
            if t0 <= t < t1 and n not in d and ("s2_" + n) not in d:
                d["s2_" + n] = t
        if "s1_recv" in d and "s2_recv" in d and "s1_pf0" in d:
            reqs.append((t0, d))
    print("%d requests with a full timeline in the last %.0f min" % (len(reqs), MIN))
    cols = [("cmd", "s1_cmd"), ("created", "s1_created"), ("plan1", "s1_plan"), ("plan2", "s2_plan"), ("recv1", "s1_recv"), ("recv2", "s2_recv"), ("tok1", "s1_tok"), ("sess1", "s1_sess"), ("pf0_1", "s1_pf0"), ("pf0_2", "s2_pf0")]
    print("%-9s" % "POST" + "".join("%9s" % c for c, _ in cols) + "%9s%9s" % ("skew", "->pf0"))
    acc = {c: [] for c, _ in cols}
    skew, pre = [], []
    for t0, d in reqs:
        cells = []
        for c, k in cols:
            v = (d[k] - t0) * 1000 if k in d else None
            cells.append(v)
            if v is not None:
                acc[c].append(v)
        sk = (d["s2_recv"] - d["s1_recv"]) * 1000
        pf = (max(d.get("s1_pf0", 0), d.get("s2_pf0", 0)) - t0) * 1000
        skew.append(sk)
        pre.append(pf)
        print("%-9s" % time.strftime("%H:%M:%S", time.localtime(t0)) + "".join("%9s" % ("%.0f" % v if v is not None else "-") for v in cells) + "%9.0f%9.0f" % (sk, pf))
    if reqs:
        print("\nmedian  " + "".join("%9.0f" % st.median(acc[c]) if acc[c] else "%9s" % "-" for c, _ in cols) + "%9.0f%9.0f" % (st.median(skew), st.median(pre)))
        print("rank-start skew (S2 recv - S1 recv): median %.0f ms, p90 %.0f ms, min %.0f, max %.0f" % (st.median(skew), sorted(skew)[int(len(skew) * 0.9)], min(skew), max(skew)))
        print("POST -> prefill start (the pre-prefill host path seen by the client): median %.0f ms, p90 %.0f ms" % (st.median(pre), sorted(pre)[int(len(pre) * 0.9)]))


if __name__ == "__main__":
    main()
