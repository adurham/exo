#!/usr/bin/env python3
"""Keep one Qwen4 stream decoding on a Studio, record each request's decode speed. Stops when the stop file exists.

  r2_qwen_load.py <api_base e.g. http://192.168.86.77:52600> <out.jsonl> <stop_file> [max_seconds]

One request at a time (a single user's worth of load), long open-ended generations, fresh prompt text each time so the prompt cache does not
shortcut it. Each line: start/end epoch, chunks, decode_tok_s (chunks after the first / time between first and last chunk), ttft_s, error.
"""
import json
import os
import sys
import time
import urllib.request

api, out, stop = sys.argv[1], sys.argv[2], sys.argv[3]
max_s = float(sys.argv[4]) if len(sys.argv) > 4 else 3600.0
model = json.load(urllib.request.urlopen(api + "/v1/models", timeout=20))["data"][0]["id"]
t_end = time.time() + max_s
n = 0
while not os.path.exists(stop) and time.time() < t_end:
    n += 1
    prompt = (f"Request {n} at {time.time():.0f}. Write a long, detailed technical essay about how mixture-of-experts language models are "
              f"served on consumer hardware: memory, bandwidth, caching, scheduling. Use numbered sections and keep going.")
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1500, "temperature": 0.7,
                       "stream": True}).encode()
    req = urllib.request.Request(api + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    chunks = 0
    err = None
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                if os.path.exists(stop):
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                try:
                    d = json.loads(line[5:])
                except ValueError:
                    continue
                delta = (d.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.time()
                    if first is None:
                        first = now
                    last = now
                    chunks += 1
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:200]
    rec = {"n": n, "start": round(t0, 1), "end": round(time.time(), 1), "chunks": chunks, "ttft_s": round(first - t0, 2) if first else None,
           "decode_tok_s": round((chunks - 1) / (last - first), 1) if first and last and last > first and chunks > 1 else None, "error": err}
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    if err:
        time.sleep(5)
