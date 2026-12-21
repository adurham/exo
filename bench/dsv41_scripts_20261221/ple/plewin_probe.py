#!/usr/bin/env python3
"""A/B probe for the Qwen4 lane: decode, prefill, concurrency and the decode-vs-late-prefill case. stdlib only; runs on the Studio next to the server.

  plewin_probe.py PORT LABEL OUT.json [--suite quick|full] [--corpus corpus.jsonl]

Same request shape and metrics as the owner's own probes in ~/llm/qeval (prefill_sweep.py, the q4-*-result logs): streaming, include_usage, temperature 0,
reasoning off, TTFT = first content delta, decode tok/s from the usage token count between the first and the last delta, max_gap_s = the longest pause
between two deltas. Prompts are deterministic (fixed seeds, fixed corpus slices) so lane A and lane B receive byte-identical text and their answers can be
compared; each prompt is sent ONCE per lane process (the prefix cache of a fresh process starts empty). Writes the JSON after every test.
"""
import hashlib
import http.client
import json
import os
import random
import sys
import threading
import time

PORT = int(sys.argv[1])
LABEL = sys.argv[2]
OUT = sys.argv[3]
SUITE = "full"
CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus.jsonl")
args = sys.argv[4:]
while args:
    k = args.pop(0)
    if k == "--suite":
        SUITE = args.pop(0)
    elif k == "--corpus":
        CORPUS = args.pop(0)

WORDS = "alpha bravo cedar delta ember fjord grove haven ivory jaguar kelp lumen mango nectar onyx prism quartz raven sable tundra".split()
RESULTS = {"label": LABEL, "port": PORT, "suite": SUITE, "started": time.strftime("%F %T"), "tests": []}


def model_id():
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
    c.request("GET", "/v1/models")
    return json.loads(c.getresponse().read())["data"][0]["id"]


MODEL = model_id()


def random_doc(seed, n_tokens):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) + str(r.randint(0, 999)) for _ in range(int(n_tokens / 4.3)))  # 'wordNNN' is ~4.3 tokens with this tokenizer


_corpus_text = None


def corpus_slice(start, n_chars):
    global _corpus_text
    if _corpus_text is None:
        parts = []
        for line in open(CORPUS):
            d = json.loads(line)
            for b in d["blocks"]:
                parts.append((b.get("role") or "") + ": " + (b.get("text") or ""))
        _corpus_text = "\n\n".join(parts)
    return _corpus_text[start : start + n_chars]


def stream(content, max_tokens, label):
    body = {"model": MODEL, "stream": True, "max_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": "off", "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": content}]}
    t0 = time.time()
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", "X-MLX-Class": "background"})
    r = c.getresponse()
    if r.status != 200:
        return {"label": label, "error": f"HTTP {r.status}: {r.read()[:200]!r}"}
    first = last = usage = None
    stamps, text = [], []
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        d = line[5:].strip()
        if d == b"[DONE]":
            break
        j = json.loads(d)
        if j.get("usage"):
            usage = j["usage"]
        piece = ((j.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
        if piece:
            now = time.time()
            first = first or now
            last = now
            stamps.append(now)
            text.append(piece)
    t_end = time.time()
    ptok = (usage or {}).get("prompt_tokens", 0)
    ctok = (usage or {}).get("completion_tokens", len(text))
    ttft = (first or t_end) - t0
    span = (last - first) if first and last and last > first else 0
    full = "".join(text)
    return {
        "label": label,
        "t0": t0,
        "t_first": first,
        "t_last": last,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 3),
        "prefill_tps": round(ptok / ttft, 1) if ptok and ttft > 0 else None,
        "decode_tps": round((ctok - 1) / span, 1) if span and ctok > 1 else None,
        "max_gap_s": round(max((b - a for a, b in zip(stamps, stamps[1:])), default=0), 3),
        "wall_s": round(t_end - t0, 2),
        "text_sha1": hashlib.sha1(full.encode()).hexdigest()[:12],
        "text_head": full[:140],
    }


def record(res):
    clean = {k: v for k, v in res.items() if k not in ("t0", "t_first", "t_last")}
    RESULTS["tests"].append(clean)
    json.dump(RESULTS, open(OUT, "w"), indent=1)
    keys = ("prompt_tokens", "completion_tokens", "ttft_s", "prefill_tps", "decode_tps", "max_gap_s", "text_sha1", "error")
    print(f"{LABEL:6} {clean['label']:22} " + " ".join(f"{k}={clean[k]}" for k in keys if clean.get(k) is not None), flush=True)
    return res


PROMPTS = {
    "prose": "Write a detailed 220-word explanation of how a heat pump moves heat from outside air into a house, mentioning the refrigerant cycle.",
    "code": "Write a Python function that merges overlapping intervals, with a docstring and three pytest tests. Output only code.",
    "json": "Output a JSON array of 12 objects with the fields id, name, email and a nested address object (street, city, zip). Output only the JSON.",
}


def main():
    # suites: decode = short prompts only (never cached: under the prefix cache's 1024-token minimum, so safe to repeat on a live lane);
    #         quick = + 16K random and 8K real prefill + the mixed case; full = + 32K and 100K real prefill. A prefill prompt is sent ONCE per lane process.
    # warm-up (never compared): a 1.5K-token prefill, then two short decodes, so one-time costs (kernel compilation, first touch of the expert and drafter
    # weights) are paid before anything is measured, on either lane
    record(stream("[warm-up] " + random_doc(1, 1500) + "\n\nReply with the word OK.", 8, "warmup-prefill"))
    record(stream("Count from one to forty in words, separated by commas.", 120, "warmup-decode-1"))
    record(stream("Write a short Python function that reverses a string, with a docstring.", 120, "warmup-decode-2"))
    for name, p in PROMPTS.items():
        record(stream(p, 256, f"decode-{name}"))
    if SUITE in ("quick", "full", "long"):
        record(stream("[doc a] " + random_doc(2, 16000) + "\n\nReply with the word OK.", 4, "prefill-random-16k"))
        record(stream("[doc b] " + corpus_slice(60_000, 27_000) + "\n\nReply with the word OK.", 4, "prefill-real-8k"))
    if SUITE in ("full", "long"):
        record(stream("[doc c] " + corpus_slice(180_000, 107_000) + "\n\nReply with the word OK.", 4, "prefill-real-32k"))
    # two streams at once (the lane has 3 slots; his logs quote per-stream numbers)
    out = {}

    def one(key, content, mt):
        out[key] = stream(content, mt, f"conc2-{key}")

    ths = [threading.Thread(target=one, args=("prose", PROMPTS["prose"] + " (second stream)", 200)), threading.Thread(target=one, args=("code", PROMPTS["code"] + " (second stream)", 200))]
    [t.start() for t in ths]
    [t.join() for t in ths]
    for k in ("prose", "code"):
        record(out[k])
    # his decode-vs-late-prefill case: s0 decodes 400 tokens, s1 sends a 17K-token prefill 4 s later
    out = {}

    def late(key, content, mt, delay):
        time.sleep(delay)
        out[key] = stream(content, mt, f"mixed-{key}")

    if SUITE in ("quick", "full", "long"):
        ths = [threading.Thread(target=late, args=("s0-decode", PROMPTS["prose"] + " Continue with a second, longer section on defrost cycles.", 400, 0)), threading.Thread(target=late, args=("s1-prefill", "[doc d] " + random_doc(3, 17000) + "\n\nReply with the word OK.", 32, 4))]
        [t.start() for t in ths]
        [t.join() for t in ths]
        for k in ("s0-decode", "s1-prefill"):
            record(out[k])
    if SUITE in ("full", "long"):
        record(stream("[doc e] " + corpus_slice(1_120_000, 333_000) + "\n\nReply with the word OK.", 4, "prefill-real-100k"))
    RESULTS["finished"] = time.strftime("%F %T")
    json.dump(RESULTS, open(OUT, "w"), indent=1)
    print(f"{LABEL} suite done", flush=True)


if __name__ == "__main__":
    main()
