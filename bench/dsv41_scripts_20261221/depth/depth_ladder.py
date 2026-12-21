#!/usr/bin/env python3
"""Decode speed of the DeepSeek-V4.1 cluster lane by context depth, on real agent transcripts (stdlib only).

  depth_ladder.py --api http://192.168.86.77:52415 --model MODEL --out DIR --depths 32000,100000,200000,350000,500000
                  [--probes agent,prose] [--max-tokens 300] [--prose-tokens 400] [--salt S] [--label L] [--docs a.md,b.md] [--timeout 5400]

The context is one long multi-session agent transcript: the R1 corpus chains (real Hermes transcripts, ~474K tokens: user turns carry tool results) one after the other, then
optional --docs files cut into tool-result blocks, so every rung's messages are a PREFIX of the next rung's and the engine only prefills the difference. A rung ends on a user
turn, so the `agent` probe is "the model's next action" on a long transcript; the `prose` probe appends a plain-prose instruction to that last user turn (free text, the
low-acceptance case). The system message carries a nonce (--salt) so a new salt is a cold start. Per request it records: prompt tokens (server usage), cached tokens when the
server says, TTFT, prefill tok/s (prompt delta / TTFT is only meaningful on a cold rung), decode tok/s (usage tokens after the first chunk, over first->last chunk), chunk count
(one SSE chunk is one speculation round), tokens per chunk, and the inter-chunk gap distribution (the round time), plus a sha of the full text for exactness checks.
One JSON line per request in DIR/ladder.jsonl; a summary table on stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import statistics as st
import sys
import time
import urllib.parse

CORPUS = "/mnt/vault/dsv41-1214-4bit/r1/corpus/corpus.jsonl"
ORDER = ["c100k-01", "c100k-02", "c32k-01", "c32k-02", "c32k-03", "c8k-01", "c8k-02", "c8k-03", "c8k-04", "c8k-05", "c8k-06", "c8k-07", "c8k-08"]
SYSTEM = ("You are an engineering agent working through a long task with tools. The transcript so far is below as chat turns: "
          "tool results arrive as user turns. Continue the work.")
PROSE = ("\n\n---\nChange of task: stop using tools. In plain flowing prose (no code, no lists, no tool calls), write a detailed account of what this work has been "
         "about, how it developed, what state it is in now and what should happen next.")
CODE = ("\n\n---\nChange of task: stop using tools. Write the complete Python 3 module (one code block, no commentary) for a small command-line tool that reads a depth-ladder log like the "
         "ones in this transcript (lines of the form `rung N probe depth D ... round p50/p90 A/B ms`), parses every rung and probe, and prints a markdown table of depth, probe, tokens per "
         "round and tokens per second, with argparse, type hints and docstrings.")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def build_pool(docs: list[str]) -> list[dict]:
    """[{role, text, est}] in order; consecutive user blocks (chain seams) are merged; every entry's `est` is a token estimate from its chain's own chars/token."""
    chains = {}
    for ln in open(CORPUS):
        c = json.loads(ln)
        chains[c["chain_id"]] = c
    pool: list[dict] = []

    def add(role: str, text: str, est: float) -> None:
        if pool and pool[-1]["role"] == role:
            pool[-1]["text"] += "\n\n" + text
            pool[-1]["est"] += est
        else:
            pool.append({"role": role, "text": text, "est": est})

    for cid in ORDER:
        c = chains[cid]
        chars = sum(len(b["text"]) for b in c["blocks"])
        tpc = c["cum_tokens"][-1] / max(1, chars)
        first = True
        for b in c["blocks"]:
            text = b["text"]
            if first and b["role"] == "user":
                text = f"[new session {cid}]\n" + text
            first = False
            add(b["role"], text, len(b["text"]) * tpc)
    for path in docs:
        raw = open(path, errors="replace").read()
        step = 6000
        for i in range(0, len(raw), step):
            part = raw[i:i + step]
            add("user", f"[tool result: read_file {os.path.basename(path)} part {i // step + 1}]\n{part}", len(part) / 3.3)
            add("assistant", "Read. Continuing.", 6)
    return pool


def rung_cut(pool: list[dict], depth: int, scale: float) -> int:
    """Number of leading blocks whose estimated tokens (scaled by the measured server/estimate ratio) are <= depth and which end on a user block."""
    acc = 0.0
    best = 0
    for i, b in enumerate(pool):
        acc += b["est"] * scale
        if acc > depth:
            break
        if b["role"] == "user":
            best = i + 1
    return best


def messages_for(pool: list[dict], n: int, salt: str, prose: bool) -> list[dict]:
    msgs = [{"role": "system", "content": f"[run {salt}] {SYSTEM}"}]
    for i, b in enumerate(pool[:n]):
        text = b["text"]
        if prose and i == n - 1:
            text += prose if isinstance(prose, str) else PROSE
        msgs.append({"role": b["role"], "content": text})
    return msgs


def chat(api: str, model: str, messages: list[dict], max_tokens: int, effort: str | None, timeout: float) -> dict:
    u = urllib.parse.urlparse(api)
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    if effort:
        body["reasoning_effort"] = effort
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    res: dict = {"error": None, "ttft_s": None, "decode_s": None, "chunks": 0, "usage": None, "finish": None, "ts": [], "text": ""}
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            res["error"] = f"HTTP {r.status}: {r.read()[:300]!r}"
            return res
        t_first = t_last = None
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
                res["usage"] = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") or (d.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    res["chunks"] += 1
                    res["ts"].append(now - t0)
                    res["text"] += piece
                if ch.get("finish_reason"):
                    res["finish"] = ch["finish_reason"]
        if t_first is not None:
            res["ttft_s"] = t_first - t0
            res["decode_s"] = (t_last - t_first) if t_last else 0.0
        res["wall_s"] = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001 - recorded, the ladder goes on
        res["error"] = repr(e)
        res["wall_s"] = time.perf_counter() - t0
    finally:
        conn.close()
    return res


def digest(res: dict) -> dict:
    u = res.get("usage") or {}
    ptok, ctok = u.get("prompt_tokens"), u.get("completion_tokens")
    det = u.get("prompt_tokens_details") or {}
    cached = det.get("cached_tokens") if isinstance(det, dict) else None
    ts = res["ts"]
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    err = res["error"] or (None if (ctok and res["chunks"]) else "empty response (no usage / no content): the lane probably crashed")
    out = {"prompt_tokens": ptok, "cached_tokens": cached, "completion_tokens": ctok, "ttft_s": round(res["ttft_s"], 2) if res["ttft_s"] else None,
           "wall_s": round(res.get("wall_s", 0), 1), "chunks": res["chunks"], "finish": res["finish"], "error": err,
           "sha": hashlib.sha256(res["text"].encode()).hexdigest()[:16], "text_head": res["text"][:100]}
    if ctok and res["chunks"] > 1 and res["decode_s"]:
        per = ctok / res["chunks"]
        out["tok_per_chunk"] = round(per, 2)
        out["decode_tps"] = round((ctok - per) / res["decode_s"], 2)
        # the server emits the tokens of one speculation round back to back (sub-ms apart): a new round starts after a gap of > 8 ms
        starts = [ts[0]] + [b for a, b in zip(ts, ts[1:]) if b - a > 0.008]
        sizes = [0] * len(starts)
        k = 0
        for t in ts:
            while k + 1 < len(starts) and t >= starts[k + 1] - 1e-9:
                k += 1
            sizes[k] += 1
        rg = [b - a for a, b in zip(starts, starts[1:])]
        if len(rg) >= 3:
            sr = sorted(rg)
            out["rounds"] = len(starts)
            out["tok_per_round"] = round(st.mean(sizes), 2)
            out["round_ms_p50"] = round(1000 * sr[len(sr) // 2], 1)
            out["round_ms_p90"] = round(1000 * sr[int(len(sr) * 0.9)], 1)
            out["round_ms_mean"] = round(1000 * st.mean(rg), 1)
        h = len(ts) // 2
        if h > 4:
            out["decode_tps_2nd_half"] = round((len(ts) - 1 - h) * per / (ts[-1] - ts[h]), 2)
    out["ts_ms"] = [int(1000 * t) for t in ts[:3000]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depths", required=True)
    ap.add_argument("--probes", default="agent,prose")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--prose-tokens", type=int, default=400)
    ap.add_argument("--salt", default="ladder1")
    ap.add_argument("--label", default="")
    ap.add_argument("--docs", default="")
    ap.add_argument("--timeout", type=float, default=5400)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    docs = [d for d in a.docs.split(",") if d]
    pool = build_pool(docs)
    total_est = sum(b["est"] for b in pool)
    log(f"pool: {len(pool)} blocks, ~{total_est / 1000:.0f}K tokens (estimate)")
    depths = [int(x) for x in a.depths.split(",")]
    probes = [p for p in a.probes.split(",") if p]
    out = open(os.path.join(a.out, "ladder.jsonl"), "a")
    scale = 1.0
    rows = []
    for D in depths:
        n = rung_cut(pool, D, scale)
        if n == 0:
            log(f"rung {D}: nothing fits")
            continue
        for rep in range(a.repeat):
            for pr in probes:
                prose = pr == "prose"
                msgs = messages_for(pool, n, a.salt, prose)
                t0 = time.time()
                res = chat(a.api, a.model, msgs, a.prose_tokens if prose else a.max_tokens, "none" if prose else None, a.timeout)
                d = digest(res)
                if d["prompt_tokens"] and rep == 0 and pr == probes[0]:
                    est = sum(b["est"] for b in pool[:n]) * scale
                    if est > 0:
                        scale = d["prompt_tokens"] / est   # the next rung is cut with the server's own count
                rec = {"label": a.label, "rung": D, "blocks": n, "probe": pr, "rep": rep, "t": round(t0), **d}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                rows.append(rec)
                log(f"rung {D:>7} {pr:5} depth {d['prompt_tokens']} cached {d['cached_tokens']} ttft {d['ttft_s']}s  decode {d.get('decode_tps')} tok/s "
                    f"(2nd half {d.get('decode_tps_2nd_half')}) {d.get('tok_per_round')} tok/round, round p50/p90 {d.get('round_ms_p50')}/{d.get('round_ms_p90')} ms  ctok {d['completion_tokens']} {d['finish']} {d['error'] or ''}")
                if d["error"] and not str(d["error"]).startswith("empty response"):
                    return 2   # a transport/HTTP failure ends the run; an answer without a usage chunk (a long tool-call turn) does not
    print("\nrung(request) | probe | depth | ttft s | decode tok/s | tok/round | round ms p50/p90 | sha")
    for r in rows:
        print(f"{r['rung']:>7} | {r['probe']:5} | {r['prompt_tokens']} | {r['ttft_s']} | {r.get('decode_tps')} | {r.get('tok_per_round')} | {r.get('round_ms_p50')}/{r.get('round_ms_p90')} | {r['sha']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())