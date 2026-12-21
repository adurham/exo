#!/usr/bin/env python3
"""Build the prose conversations for the hidden-state tap window, in the same schema as the R1 agent-traffic corpus (r1_replay.py reads it unchanged):
six long-form generation prompts across domains (essay, explanation, story, comparison, email, argument) and one long-document chain (~28K tokens of the
public exo project docs, then a summary request and an essay request), so the tap sees prose decoding both shallow and at depth.
The agent corpus (real traffic: code, tool calls, logs) is the production mix; this adds the text type it lacks. Deterministic: same files, same order.

  make_tap_corpus.py [--docs DIR=~/repos/exo/docs] [--out FILE=/mnt/vault/dsv41-1214-m0/window/tap_corpus.jsonl] [--doc-chars 105000]"""
import argparse
import json
import os
import sys

PROMPTS = [
    "Write a detailed essay (about 600 words) on how the printing press changed European society.",
    "Explain, for a curious teenager, how vaccines train the immune system. Be thorough and use analogies.",
    "Write a short story (about 600 words) about a lighthouse keeper who discovers a message in a bottle.",
    "Compare the advantages and disadvantages of solar, wind and nuclear power for a mid-sized country, in flowing prose rather than bullet points.",
    "Draft a warm, professional email to a team announcing that a long project has shipped, thanking the different kinds of contributors, and outlining next steps.",
    "Discuss whether free will is compatible with determinism, presenting the strongest arguments on both sides and then your own view.",
]


def est_tokens(s: str) -> int:
    return int(len(s) / 3.6) + 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=os.path.expanduser("~/repos/exo/docs"))
    ap.add_argument("--out", default="/mnt/vault/dsv41-1214-m0/window/tap_corpus.jsonl")
    ap.add_argument("--doc-chars", type=int, default=105000)
    a = ap.parse_args()
    chains = []
    for i, p in enumerate(PROMPTS, 1):
        chains.append({"chain_id": f"prose-{i:02d}", "kind": "prose", "nonce": f"tapprose{i:02d}", "model": "n/a", "session": "synthetic", "source": "make_tap_corpus.py",
                       "window_start_block": 0, "blocks": [{"role": "user", "text": p}], "cuts": [1], "cum_tokens": [est_tokens(p)]})
    files = []
    for root, _dirs, names in os.walk(a.docs):
        for n in names:
            fp = os.path.join(root, n)
            if n.lower().endswith(".md") and os.path.getsize(fp) > 2000:
                files.append(fp)
    files.sort()
    parts, total = [], 0
    for fp in files:
        try:
            txt = open(fp, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        txt = txt.strip()
        if not txt:
            continue
        parts.append(f"## Document: {os.path.relpath(fp, a.docs)}\n\n{txt}")
        total += len(txt)
        if total >= a.doc_chars:
            break
    doc = "\n\n---\n\n".join(parts)[: a.doc_chars]
    if len(doc) < 0.8 * a.doc_chars:
        print(f"only {len(doc)} chars of docs found under {a.docs}", file=sys.stderr)
        return 1
    q1 = "Below is a collection of documentation. Read it carefully, then summarize its main ideas in about 500 words of continuous prose.\n\n" + doc
    canned = "Understood. The collection describes a system for running large language models across several machines; I have summarized its main ideas above."
    q2 = "Now write an essay of about 500 words, in flowing prose, on the design trade-offs the authors of this documentation had to make and why."
    blocks = [{"role": "user", "text": q1}, {"role": "assistant", "text": canned}, {"role": "user", "text": q2}]
    cum1 = est_tokens(q1)
    chains.append({"chain_id": "prose-long-01", "kind": "prose", "nonce": "tapproselong01", "model": "n/a", "session": "synthetic", "source": f"{a.docs} (first {len(doc)} chars of markdown)",
                   "window_start_block": 0, "blocks": blocks, "cuts": [1, 3], "cum_tokens": [cum1, cum1 + est_tokens(canned) + est_tokens(q2)]})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for c in chains:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(chains)} chains to {a.out}; long document {len(doc)} chars (~{cum1} tokens) from {len(parts)} files; short prompts {len(PROMPTS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
