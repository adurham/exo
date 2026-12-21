#!/usr/bin/env python3
"""Load generator for the contention lab (stdlib only; runs on the workstation against the DeepSeek lane, and ON a Studio against its own Qwen4 lane).

  lab_load.py --url BASE --model auto|ID --windows A:B[,C:D...] --out FILE [--label X] [--ctx-words N] [--max-tokens 256] [--offset S] [--prefix-key K]

Windows are epoch seconds in the WORKSTATION's clock; --offset is (this machine's clock - the workstation's clock) so a Studio converts them.
Inside a window the client sends streaming chat completions back to back (outside it sleeps): a fixed context of N words (the server's prefix cache turns repeats into
decode-dominated requests, like a warm agent turn) plus a short varying instruction asking for a long answer. One JSON line per request:
  t_start (workstation clock), window index, ttft_s, tokens (usage when sent, else content chunks), decode_s (first to last content chunk), tps = (tokens-1)/decode_s,
  finish, error. A request that started inside a window is allowed to finish after it (it is tagged with the window it started in).
"""
import argparse
import json
import sys
import time
import urllib.request

WORDS = ("amber basalt cobalt dune ember fjord glacier harbor island juniper kelp lagoon meadow nebula orchard prairie quartz reef summit tundra umber valley willow "
         "xenon yarrow zephyr").split()
TOPICS = ["the history of lighthouses", "how a heat pump works", "a day in a mountain village", "the rules of an invented board game", "the life cycle of a river",
          "how bridges carry load", "an expedition across a desert", "the economics of a small bakery"]


def context(n_words: int, key: str) -> str:
    out = [f"[session {key}]"]
    i = 0
    while len(out) < n_words:
        out.append(WORDS[(i * 7 + i // 3) % len(WORDS)] + str(i % 97))
        i += 1
    return " ".join(out)


def model_id(url: str) -> str:
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=20) as r:
        return json.load(r)["data"][0]["id"]


def one_request(url: str, model: str, ctx: str, topic: str, max_tokens: int, t_ref) -> dict:
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": f"{ctx}\n\nIgnore the list above. Write a long, detailed essay about {topic}."}]}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    chunks = 0
    tokens = None
    prompt_tokens = None
    finish = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    d = json.loads(payload)
                except ValueError:
                    continue
                u = d.get("usage")
                if u and u.get("completion_tokens"):
                    tokens = u["completion_tokens"]
                    prompt_tokens = u.get("prompt_tokens")
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        now = time.time()
                        first = first or now
                        last = now
                        chunks += 1
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    except Exception as e:  # noqa: BLE001 - recorded, the loop goes on
        err = repr(e)[:160]
    n = tokens if tokens is not None else chunks
    dec = (last - first) if (first and last and last > first) else None
    return {"t_start": t_ref(t0), "ttft_s": round(first - t0, 3) if first else None, "tokens": n, "chunks": chunks,
            "prompt_tokens": prompt_tokens, "decode_s": round(dec, 3) if dec else None, "tps": round((n - 1) / dec, 2) if (dec and n and n > 1) else None, "finish": finish, "error": err}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--windows", default="0:0")
    ap.add_argument("--ids", default="", help="window numbers to record for the windows above (default 0,1,2...), so several clients share one numbering")
    ap.add_argument("--out", default="/dev/null")
    ap.add_argument("--label", default="")
    ap.add_argument("--ctx-words", type=int, default=1200)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--prefix-key", default="lab")
    ap.add_argument("--once", action="store_true", help="send ONE request now (warm-up: fills the prefix cache with the context), print its record, exit; windows are ignored")
    a = ap.parse_args()
    if a.once:
        model = model_id(a.url) if a.model == "auto" else a.model
        rec = one_request(a.url, model, context(a.ctx_words, a.prefix_key), TOPICS[0], a.max_tokens, lambda t: round(t - a.offset, 3))
        print(json.dumps(rec), flush=True)
        return 0 if not rec["error"] else 1
    wins = [tuple(float(x) for x in w.split(":")) for w in a.windows.split(",")]
    ids = [int(x) for x in a.ids.split(",")] if a.ids else list(range(len(wins)))
    assert len(ids) == len(wins), "--ids must name one number per window"
    model = model_id(a.url) if a.model == "auto" else a.model
    t_ref = lambda t: round(t - a.offset, 3)  # noqa: E731 - local clock -> workstation clock
    ctx = context(a.ctx_words, a.prefix_key)
    out = open(a.out, "w")
    n = 0
    while True:
        now = t_ref(time.time())
        idx = next((i for i, (s, e) in enumerate(wins) if s <= now < e), None)
        if idx is None:
            if now >= max(e for _, e in wins):
                break
            time.sleep(0.2)
            continue
        rec = one_request(a.url, model, ctx, TOPICS[n % len(TOPICS)], a.max_tokens, t_ref)
        rec.update({"window": ids[idx], "label": a.label, "n": n})
        out.write(json.dumps(rec) + "\n")
        out.flush()
        n += 1
    out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
