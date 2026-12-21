#!/usr/bin/env python3
"""panel_report.py LABEL [LABEL ...] -- summarise decode_panel.py runs (~/.hermes/cache/scratch/panel_<LABEL>.jsonl); the first label is the reference for the paired comparison.

steady tok/s of a request = the SERVER-side committed tokens / round time of its decode turn (`srv_tok_s`, tool-call tokens included); a record without server stats falls back to the client estimate
(tokens per round / round p50 -- which omits tool-call tokens). Per class and overall: mean tokens per round, mean round ms, mean / min / max steady tok/s, how many requests reach 30 tok/s, the tool-call rate
(the agent probe's behaviour: does it still call its tool?), plus the mean paired difference against the reference arm (same probe + variant) with how many requests got faster / slower.
"""
import json
import os
import statistics as st
import sys

S = os.path.expanduser("~/.hermes/cache/scratch")


def load(label):
    out = {}
    fp = "%s/panel_%s.jsonl" % (S, label)
    if not os.path.exists(fp):
        return out
    for ln in open(fp):
        r = json.loads(ln)
        err = r.get("error")
        # A request cut by max_tokens INSIDE a tool call ends its SSE stream without a finish chunk or usage (the DSML parser clean-fails an unterminated invoke), so the client digest calls it
        # "empty response" -- but the SERVER-side turn stats of that request are complete and correct (tool-call tokens included): keep it, flagged, whenever they exist.
        if err and not (str(err).startswith("empty response") and r.get("srv_rounds")):
            continue
        r["cut"] = bool(err)
        if r.get("srv_tok_s") and r.get("srv_tok_per_round") and r.get("srv_round_p50"):
            r["tpr"], r["rms"], r["steady"], r["src"] = r["srv_tok_per_round"], r["srv_round_p50"], r["srv_tok_s"], "srv"
        elif r.get("tok_per_round") and r.get("round_ms_p50"):
            r["tpr"], r["rms"], r["steady"], r["src"] = r["tok_per_round"], r["round_ms_p50"], r["tok_per_round"] / r["round_ms_p50"] * 1000.0, "client"
        else:
            continue
        out[(r["probe"], r["variant"])] = r
    return out


def main():
    labels = sys.argv[1:]
    arms = {lab: load(lab) for lab in labels}
    ref = arms[labels[0]]
    print("%-6s %-5s %3s | %9s %8s %7s | %6s %6s %6s | %5s | %s" % ("arm", "class", "n", "tok/round", "round ms", "steady", "min", "max", ">=30", "tools", "paired vs " + labels[0]))
    for lab in labels:
        a = arms[lab]
        for probe in ("agent", "code", "prose", "ALL"):
            rows = [r for (p, _v), r in a.items() if probe == "ALL" or p == probe]
            if not rows:
                continue
            ss = [r["steady"] for r in rows]
            calls = sum(1 for r in rows if r.get("n_tool_calls"))
            line = "%-6s %-5s %3d | %9.2f %8.1f %7.2f | %6.1f %6.1f %3d/%-2d | %2d/%-2d | " % (lab, probe, len(rows), st.mean(r["tpr"] for r in rows), st.mean(r["rms"] for r in rows), st.mean(ss),
                                                                                         min(ss), max(ss), sum(s >= 30 for s in ss), len(ss), calls, len(rows))
            if lab != labels[0]:
                pairs = [(r["steady"], ref[(p, v)]["steady"]) for (p, v), r in a.items() if (probe == "ALL" or p == probe) and (p, v) in ref]
                if pairs:
                    diffs = [x - y for x, y in pairs]
                    line += "%+5.2f tok/s (n=%d, faster %d, slower %d)" % (st.mean(diffs), len(diffs), sum(d > 0.3 for d in diffs), sum(d < -0.3 for d in diffs))
            print(line)
        print()
    print("steady = server-side committed tokens / round time (srv) where recorded; tools = requests with at least one tool call")
    for lab in labels:
        cut = sorted("%s v%d" % k for k, r in arms[lab].items() if r.get("cut"))
        if cut:
            print("%s: %d request(s) ended without a final stream chunk (cut by max_tokens inside a tool call), counted with their server-side stats: %s" % (lab, len(cut), ", ".join(cut)))


if __name__ == "__main__":
    main()
