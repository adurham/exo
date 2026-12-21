#!/usr/bin/env python3
"""ab_same.py loop LABEL_A LABEL_B | panel LABEL_A LABEL_B -- are the outputs of two arms identical?

loop : loop_rate.py result records (bench/dsv41_quality_battery/results/<label>/loop_rate/*.json): same prompt -> same (status, completion_tokens, content_len, tail) means the same text with
       overwhelming probability (a different greedy path differs within a few tokens).
panel: decode_panel.py records (~/.hermes/cache/scratch/panel_<label>.jsonl): same (probe, variant) -> same output sha.
Exit 0 when everything compared is identical, 3 otherwise; prints the differing ids.
"""
import glob
import json
import os
import sys

RES = os.path.expanduser("~/repos/exo-tap/bench/dsv41_quality_battery/results")
SCR = os.path.expanduser("~/.hermes/cache/scratch")


def loop_recs(label):
    out = {}
    for fp in glob.glob("%s/%s/loop_rate/*.json" % (RES, label)):
        if os.path.basename(fp) == "summary.json":
            continue
        r = json.load(open(fp))
        if r.get("status") == "ERROR" or not r.get("completion_tokens"):
            continue                    # a failed / empty record is not an output: two failed arms must never read as 'identical'
        out[r["id"]] = (r["status"], r.get("completion_tokens"), r.get("content_len"), r.get("tail"))
    return out


def panel_recs(label):
    out = {}
    fp = "%s/panel_%s.jsonl" % (SCR, label)
    if os.path.exists(fp):
        for ln in open(fp):
            r = json.loads(ln)
            sha = r.get("sha_full") or r.get("sha")
            if not r.get("error") and sha and not str(sha).startswith("e3b0c442"):      # e3b0c442... = sha256 of the empty string: an empty output is a failure, not a match
                out[(r["probe"], r["variant"])] = sha
    return out


def main():
    kind, a, b = sys.argv[1:4]
    ra, rb = (loop_recs(a), loop_recs(b)) if kind == "loop" else (panel_recs(a), panel_recs(b))
    common = sorted(set(ra) & set(rb), key=str)
    diff = [k for k in common if ra[k] != rb[k]]
    print("%s %s vs %s: %d compared, %d identical, %d differ %s" % (kind, a, b, len(common), len(common) - len(diff), len(diff), diff[:12]))
    sys.exit(0 if common and not diff else 3)


if __name__ == "__main__":
    main()
