#!/usr/bin/env python3
"""accept_test.py run LABEL | report LABEL_A LABEL_B [...] -- does a numerics change (the sparse prefill kernel) systematically change the DRAFT ACCEPTANCE for the SAME output text?

Decode tokens/s = tokens per round / round ms, and tokens per round depends on the text. When two arms generate different texts a tokens-per-round difference says nothing about acceptance. This test removes the text from the
equation: three prompts whose answer is (nearly) forced -- copy a passage verbatim, convert JSON to YAML, copy a code block -- on a FRESH ~40K-token conversation (a salt that shares no prefix with the resident / parked
~491K one, so every row is prefilled by the arm under test), temperature 0, thinking off. If the arms produce the same text, the number of verify rounds they need for it is a pure acceptance measure; a systematic loss of
the draft head's quality (it drafts from the verify forward's hidden state) would show as MORE rounds for the same tokens.

run   : sends the 3 prompts to the lane that is up and writes ~/.hermes/cache/scratch/accept_<LABEL>.jsonl (tokens, output sha, server-side rounds / tokens per round from the Studio-1 [ROUNDMEM] lines).
report: per prompt and arm: tokens, rounds, tokens/round, sha; then, over the prompts whose text is identical in every arm, total rounds and the ratio against the first arm.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decode_panel as dp  # noqa: E402

dl = dp.dl
OUT = os.path.expanduser("~/.hermes/cache/scratch/accept_%s.jsonl")
SALT = "aq1"
DEPTH = 40000


def prompts(pool, n):
    passage = ""
    for b in pool[n:]:                       # whole blocks after the 40K cut until ~3.4K characters (~850 tokens of forced output)
        passage += b["text"] + "\n"
        if len(passage) >= 3400:
            break
    passage = passage[:3400]
    items = [{"id": i, "name": "item-%d" % i, "tags": ["a%d" % (i % 5), "b%d" % (i % 3)], "price": round(1.5 * i + 0.25, 2), "active": i % 2 == 0} for i in range(24)]
    code = "".join(open(os.path.join(HERE, "decode_panel.py")).readlines()[:30])
    return [("copy_text", 1100, "Repeat the following passage exactly, character for character. Output only the passage: no commentary, no code fences.\n\n<<<\n%s\n>>>" % passage),
            ("json_yaml", 900, "Convert this JSON to YAML. Output only the YAML: no commentary, no code fences.\n\n%s" % json.dumps(items, indent=1)),
            ("copy_code", 1000, "Output exactly the following Python code, unchanged. Output only the code: no commentary, no code fences.\n\n%s" % code)]


def run(label):
    pool = dl.build_pool([dp.DOCS])
    n = dl.rung_cut(pool, DEPTH, 1.0)
    out = OUT % label
    done = {r["prompt"] for r in map(json.loads, open(out)) if not r.get("error") and r.get("completion_tokens")} if os.path.exists(out) else set()   # only a SUCCESSFUL record counts as done: a failed attempt must be re-run, not reported
    for pid, max_tokens, text in prompts(pool, n):
        if pid in done:
            continue
        msgs = dl.messages_for(pool, n, SALT, False)
        if msgs[-1]["role"] == "user":
            msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + "\n\n" + text}
        else:
            msgs.append({"role": "user", "content": text})
        since = time.strftime("%H:%M:%S")
        res = dp.stream(msgs, max_tokens, "none")
        d = dl.digest(res)
        rec = {"label": label, "prompt": pid, "sha": d.get("sha"), "completion_tokens": d.get("completion_tokens"), "prompt_tokens": d.get("prompt_tokens"), "cached_tokens": d.get("cached_tokens"),
               "ttft_s": d.get("ttft_s"), "finish": d.get("finish"), "error": d.get("error"), "text_head": res["text"][:80]}
        rec.update(dp.server_round_stats(since))
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("[accept] %-9s tokens %-5s rounds %-5s tok/round %-5s sha %s finish %s %s" % (pid, rec["completion_tokens"], rec.get("srv_rounds"), rec.get("srv_tok_per_round"), rec["sha"], rec["finish"], rec["error"] or ""), flush=True)


def report(labels):
    recs = {}
    for lab in labels:
        fp = OUT % lab
        recs[lab] = {r["prompt"]: r for r in map(json.loads, open(fp))} if os.path.exists(fp) else {}
    def _ok(lab, p):        # a failed / empty record is not an output: two failed arms (sha e3b0c442... = sha256 of nothing) must never read as 'same text'
        r = recs[lab].get(p)
        return bool(r) and not r.get("error") and bool(r.get("completion_tokens"))

    pids = [p for p in ("copy_text", "json_yaml", "copy_code") if all(_ok(lab, p) for lab in labels)]
    for p in ("copy_text", "json_yaml", "copy_code"):
        if p not in pids:
            print("%-10s not comparable: %s" % (p, ", ".join("%s=%s" % (lab, "ok" if _ok(lab, p) else ("failed" if p in recs[lab] else "missing")) for lab in labels)))
    print("%-10s " % "prompt" + " | ".join("%-34s" % lab for lab in labels) + " | same text")
    tot = {lab: 0 for lab in labels}
    toks = {lab: 0 for lab in labels}
    for pid in pids:
        cells = []
        for lab in labels:
            r = recs[lab][pid]
            cells.append("%5s tok %4s rnd %5s t/r  %s" % (r["completion_tokens"], r.get("srv_rounds"), r.get("srv_tok_per_round"), (r["sha"] or "")[:8]))
        same = len({recs[lab][pid]["sha"] for lab in labels}) == 1
        print("%-10s " % pid + " | ".join("%-34s" % c for c in cells) + " | %s" % ("yes" if same else "NO (not like for like)"))
        if same:
            for lab in labels:
                tot[lab] += recs[lab][pid].get("srv_rounds") or 0
                toks[lab] += recs[lab][pid].get("completion_tokens") or 0
    ref = labels[0]
    print()
    for lab in labels:
        if tot[lab] and tot[ref]:
            print("%-6s identical-text prompts: %d tokens in %d rounds (%.2f tok/round)%s" % (lab, toks[lab], tot[lab], toks[lab] / tot[lab], "" if lab == ref else "  rounds vs %s: %+.1f %%" % (ref, 100.0 * (tot[lab] / tot[ref] - 1))))
        else:
            print("%-6s no prompt with identical text in every arm" % lab)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        report(sys.argv[2:])
