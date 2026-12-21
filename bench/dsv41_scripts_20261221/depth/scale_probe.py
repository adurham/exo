#!/usr/bin/env python3
"""scale_probe.py LABEL -- client TTFT of delta prefills of controlled sizes at ~491K, plus what the engine says about each (prefill wall, chunks, memory peak): the A/B for the prefill chunk size
(EXO_PREFILL_STEP_SIZE) -- a chunk costs ~1 s of fixed forward work (the MoE trellis decode of ALL experts, ~24 ms x 40 layers, plus collectives), so a delta that needs 2-3 chunks pays 1-2 s extra.

Every request is the resident ~491K conversation (the agent form, as the soak's scale probes) + a different tail of N tokens (~4 chars each) cut from the doc corpus right after the conversation's text; the
session rewinds to its last checkpoint boundary (489,472 rows), so the delta is ~1.8K rows + the tail. Writes ~/.hermes/cache/scratch/scale_<LABEL>.jsonl and prints one table.
Per request from the Studio-1 log: chunks (the [PREFILLMEM] lines of the request), prefill wall (last t=), max peak GiB, and the first decode round's ms.
"""
import json
import os
import re
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decode_panel as dp  # noqa: E402

dl = dp.dl
TAILS = [60, 400, 900, 1500, 2300, 3500, 5000, 7000]        # tail tokens; the total delta is ~1.8K rows more
REPS = 2
PM = re.compile(r"\[ (\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)\.\d+ .*\[PREFILLMEM\] chunk=(\d+) rows=(\d+)/(\d+) off=(\d+) step=(\d+) t=([\d.]+)s gpu=([\d.]+)s active=([\d.]+) cache=([\d.]+) peak=([\d.]+)")


def prefill_lines(since):
    out = subprocess.run([os.path.expanduser("~/.hermes/bin/s1"), "tail -n 4000 ~/exo.log | sed -e 's/\\x1b\\[[0-9;]*m//g' | grep -a PREFILLMEM"], capture_output=True, text=True, timeout=120).stdout
    rows = []
    for ln in out.splitlines():
        m = PM.search(ln)
        if m and m.group(2) >= since:
            rows.append(m.groups())
    return rows


def main():
    label = sys.argv[1]
    only = [int(x) for x in sys.argv[sys.argv.index("--tails") + 1].split(",")] if "--tails" in sys.argv else TAILS
    out_fp = os.path.expanduser("~/.hermes/cache/scratch/scale_%s.jsonl" % label)
    open(out_fp, "w").close()                       # one run per file: a stale run's errors would make peak_of.py fail closed
    pool = dl.build_pool([dp.DOCS])
    n_blocks = dp.prefix_blocks(pool)
    corpus = ""
    for b in pool[n_blocks:]:
        corpus += b["text"] + "\n"
        if len(corpus) > 200_000:
            break
    results = []
    for rep in range(REPS):
        for tail in only:
            off = (rep * 97_000 + tail * 7) % max(1, len(corpus) - tail * 4 - 10)
            text = corpus[off: off + tail * 4]
            msgs = dl.messages_for(pool, n_blocks, dp.SALT, False)
            msgs[-1] = {"role": msgs[-1]["role"], "content": msgs[-1]["content"] + "\n\n[scale %d/%d] %s" % (tail, rep, text)}
            since = time.strftime("%H:%M:%S")
            t0 = time.time()
            res = dp.stream(msgs, 8, "none", timeout=400)
            d = dl.digest(res)
            time.sleep(0.4)
            pl = prefill_lines(since)
            rec = {"label": label, "tail": tail, "rep": rep, "ttft": d.get("ttft_s"), "rows": (d.get("prompt_tokens") or 0) - (d.get("cached_tokens") or 0), "error": d.get("error"),
                   "chunks": len(pl), "prefill_s": float(pl[-1][7]) if pl else None, "peak_gib": max((float(x[11]) for x in pl), default=None),
                   "active_gib": max((float(x[9]) for x in pl), default=None), "cache_gib": max((float(x[10]) for x in pl), default=None), "chunk_rows": [int(x[3]) for x in pl]}
            results.append(rec)
            with open(out_fp, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("[scale] tail %-5d rows %-5s chunks %s %s ttft %-6s prefill %-6s peak %-7s %s" % (tail, rec["rows"], rec["chunks"], rec["chunk_rows"], rec["ttft"], rec["prefill_s"], rec["peak_gib"], rec["error"] or ""), flush=True)
            time.sleep(1.0)
    ok = [r for r in results if r["ttft"] and not r["error"]]
    if not ok:
        print("[scale] NO request succeeded (the lane is down or the API address is wrong): exit 2", flush=True)
        sys.exit(2)
    if ok:
        print("\n%-8s %6s %7s %9s %9s %8s %9s" % ("tail", "rows", "chunks", "ttft s", "prefill s", "peakGiB", "tok/s(cl)"))
        for tail in only:
            g = [r for r in ok if r["tail"] == tail]
            if g:
                rows = st.mean(r["rows"] for r in g)
                tt = st.mean(r["ttft"] for r in g)
                print("%-8d %6.0f %7.1f %9.2f %9.2f %8.1f %9.0f" % (tail, rows, st.mean(r["chunks"] for r in g), tt, st.mean(r["prefill_s"] or 0 for r in g), max(r["peak_gib"] or 0 for r in g), rows / tt))
        print("peak over all: %.2f GiB | mean client tok/s over sizes: %.0f" % (max(r["peak_gib"] or 0 for r in ok), st.mean(r["rows"] / r["ttft"] for r in ok)))


if __name__ == "__main__":
    main()
