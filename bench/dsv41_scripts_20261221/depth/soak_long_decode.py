#!/usr/bin/env python3
"""soak_long_decode.py [--minutes 17] [--max-tokens 8000] -- sustained decode at ~491K on the resident session (same prefix as resend.py's prose probe, only the tail differs: a delta prefill each).

Used to soak a risky runtime setting (e.g. frozen Metal residency sets, whose upstream failure mode was a silent IOGPU SIGABRT ~12 min into sustained decode). Streams each request, prints a
progress line every 60 s, and stops when the time budget is spent or a request errors. Exit code 0 = budget completed without an error, 2 = a request failed.
"""
import argparse
import http.client
import json
import sys
import time
import urllib.parse

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import depth_ladder as dl  # noqa: E402

LONG = ("\n\nKeep going: do not summarise and do not conclude. Write the account as a very long, continuous essay of at least 12,000 words, section after section, in plain prose, "
        "with new concrete detail in every paragraph.")


def stream(api, model, messages, max_tokens, deadline_s, tag):
    u = urllib.parse.urlparse(api)
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    if r.status != 200:
        return {"error": "HTTP %d: %r" % (r.status, r.read()[:300])}
    chunks, last_print, t_first, usage, finish = 0, t0, None, None, None
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            ev = json.loads(data)
        except ValueError:
            continue
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if (d.get("content") or "") or (d.get("reasoning_content") or ""):
                chunks += 1
                t_first = t_first or time.perf_counter()
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
        now = time.perf_counter()
        if now - last_print >= 60:
            last_print = now
            print("  [%s] %5.0fs chunks=%d  %.1f chunks/s since first token" % (tag, now - t0, chunks, chunks / max(now - (t_first or now), 1e-9)), flush=True)
        if now > deadline_s:
            break
    return {"error": None, "chunks": chunks, "usage": usage, "finish": finish, "wall_s": time.perf_counter() - t0, "decode_s": (time.perf_counter() - t_first) if t_first else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://192.168.86.77:52415")
    ap.add_argument("--model", default="LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw")
    ap.add_argument("--salt", default="dl4")
    ap.add_argument("--docs", default="/home/adam.durham/repos/exo-tap/docs/PERFORMANCE_HISTORY.md")
    ap.add_argument("--minutes", type=float, default=17.0)
    ap.add_argument("--max-tokens", type=int, default=8000)
    a = ap.parse_args()
    pool = dl.build_pool([d for d in a.docs.split(",") if d])
    rungs, seen = [400000, 450000, 500000], [393747, 449537]
    scale, n = 1.0, None
    for k, D in enumerate(rungs):
        n = dl.rung_cut(pool, D, scale)
        if D == 500000:
            break
        scale = seen[k] / (sum(b["est"] for b in pool[:n]) * scale)
    t_start = time.perf_counter()
    budget = a.minutes * 60.0
    total_tok, total_dec, i = 0, 0.0, 0
    while time.perf_counter() - t_start < budget:
        i += 1
        msgs = dl.messages_for(pool, n, a.salt, True)
        msgs[-1] = {"role": msgs[-1]["role"], "content": msgs[-1]["content"] + " [soak %d]" % i + LONG}
        res = stream(a.api, a.model, msgs, a.max_tokens, t_start + budget + 600, "req%d" % i)
        if res.get("error"):
            print("REQUEST %d FAILED: %s" % (i, res["error"]), flush=True)
            return 2
        tok = (res["usage"] or {}).get("completion_tokens", res["chunks"])
        total_tok += tok
        total_dec += res["decode_s"]
        print("REQUEST %d done: finish=%s completion_tokens=%s wall=%.0fs decode=%.0fs (%.1f tok/s)  | soak so far %.1f min, %d tokens" % (
            i, res["finish"], tok, res["wall_s"], res["decode_s"], tok / max(res["decode_s"], 1e-9), (time.perf_counter() - t_start) / 60.0, total_tok), flush=True)
    print("SOAK COMPLETE: %.1f min, %d requests, %d tokens, %.1f tok/s overall decode" % ((time.perf_counter() - t_start) / 60.0, i, total_tok, total_tok / max(total_dec, 1e-9)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
