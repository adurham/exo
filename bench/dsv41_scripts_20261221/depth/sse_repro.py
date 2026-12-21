#!/usr/bin/env python3
"""sse_repro.py [PROBE VARIANT [MAX_TOKENS]] -- re-send one decode-panel request (default agent v2, max_tokens 400) and print how its SSE stream ENDS.

Why: panel requests of the `agent` class that hit max_tokens inside a tool call come back from `depth_ladder.chat` as "empty response (no usage / no content)": no `finish_reason`, no `usage`. The server side finished
normally (`[DSV41] obs turn-end ... reason=length`). This prints every non-content SSE event (finish_reason / usage / error / [DONE]) plus the last content events with their wall-clock offsets, and the raw
stream is saved to ~/.hermes/cache/scratch/sse_<probe>_<variant>.txt, so the question 'what does a real client see when a turn is cut inside a tool call' has an answer from the wire, not from the parser's source.
Run it ONLY while no arm is running (a request during a panel steals the panel's server-side round stats: `server_round_stats` takes the last turn since the request started).
"""
import http.client
import json
import os
import sys
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decode_panel as dp  # noqa: E402  (pool, tails, request body: read-only use)
import depth_ladder as dl  # noqa: E402


def main() -> int:
    probe = sys.argv[1] if len(sys.argv) > 1 else "agent"
    variant = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    tail = dp.TAILS[probe][variant]
    textual = probe in ("prose", "code")
    pool = dl.build_pool([dp.DOCS])
    n_blocks = dp.prefix_blocks(pool)
    msgs = dl.messages_for(pool, n_blocks, dp.SALT, {"prose": True, "code": dl.CODE}.get(probe, False))
    if tail:
        msgs[-1] = {"role": msgs[-1]["role"], "content": msgs[-1]["content"] + tail}
    body = {"model": dp.MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    if textual:
        body["reasoning_effort"] = "none"
    u = urllib.parse.urlparse(dp.API)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    print("HTTP %s, headers: %s" % (r.status, dict(r.getheaders())))
    raw_path = os.path.expanduser("~/.hermes/cache/scratch/sse_%s_%d.txt" % (probe, variant))
    events = []                      # (t, raw line)
    with open(raw_path, "w") as f:
        for raw in r:
            t = time.perf_counter() - t0
            line = raw.decode("utf-8", "replace").rstrip("\n")
            f.write("%.3f %s\n" % (t, line))
            if line.strip():
                events.append((t, line))
    print("stream closed by the server at %.2f s; %d non-empty lines; raw -> %s" % (time.perf_counter() - t0, len(events), raw_path))
    content = []
    for t, line in events:
        s = line.strip()
        if not s.startswith("data:"):
            print("  %7.2f s  NON-DATA LINE: %s" % (t, s[:200]))
            continue
        data = s[5:].strip()
        if data == "[DONE]":
            print("  %7.2f s  data: [DONE]" % t)
            continue
        try:
            ev = json.loads(data)
        except ValueError:
            print("  %7.2f s  UNPARSEABLE: %s" % (t, data[:200]))
            continue
        interesting = ev.get("usage") or ev.get("error") or any(ch.get("finish_reason") for ch in ev.get("choices") or [])
        if interesting or not ev.get("choices"):
            print("  %7.2f s  %s" % (t, json.dumps(ev)[:400]))
        else:
            content.append((t, ev))
    print("content events: %d; the last 4:" % len(content))
    for t, ev in content[-4:]:
        print("  %7.2f s  %s" % (t, json.dumps(ev)[:300]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
