"""client.py -- ONE OpenAI-compatible streaming chat client for both arms; the reasoning channel and tool calls are normalised into common.Response.

Thinking is switched with ``reasoning_effort`` on BOTH endpoints (measured 2026-12-20, think_probe.py): "none" = off (reasoning empty, the chain of thought lives in ``content``), "low" / "high" = on.
Top-level ``enable_thinking`` works on our lane only, ``chat_template_kwargs`` and ``think`` are ignored by both, so they are NOT used.
Streaming is used for both arms: a long non-streaming generation behind the hosted proxy can be cut by an idle timeout, and our lane sends keep-alive comments while it prefills (a 350K prompt takes ~15 minutes).
"""
from __future__ import annotations

import json
import os
import random
import time

import requests

from common import Request, Response

ENDPOINTS = {
    "ours": {"url": "http://192.168.86.77:52415/v1/chat/completions", "model": "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw", "key": None,
             "concurrency": 2, "read_timeout": 2700, "retries": 2},
    "hosted": {"url": "https://ollama.com/v1/chat/completions", "model": "deepseek-v4.1-flash:1214", "key": "OLLAMA_TEAM_API_KEY",
               "concurrency": 6, "read_timeout": 1800, "retries": 6},
}
ARM_ENDPOINT = {"ours": "ours", "ours_nohook": "ours", "hosted": "hosted", "hosted1": "hosted", "hosted2": "hosted"}
EFFORT = {"off": "none", "low": "low", "high": "high"}

_KEYS: dict = {}


def read_key(name: str) -> str:
    """The API key from the environment or ~/.hermes/.env (never printed, never written to results)."""
    if name in _KEYS:
        return _KEYS[name]
    v = os.environ.get(name, "")
    if not v:
        for ln in open(os.path.expanduser("~/.hermes/.env")):
            if ln.startswith(name + "="):
                v = ln.split("=", 1)[1].strip().strip("\"'")
    if not v:
        raise RuntimeError("no key %s in the environment or ~/.hermes/.env" % name)
    _KEYS[name] = v
    return v


def build_body(ep: dict, req: Request) -> dict:
    g = req.gen
    body = {"model": ep["model"], "messages": req.messages, "max_tokens": int(g["max_tokens"]), "temperature": float(g.get("temperature", 0.0)),
            "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": EFFORT[g.get("thinking", "off")]}
    if req.tools:
        body["tools"] = req.tools
        body["tool_choice"] = "auto"
    if g.get("stop"):
        body["stop"] = g["stop"]
    return body


def _norm_tool_calls(slots: dict) -> list:
    out = []
    for i in sorted(slots):
        s = slots[i]
        raw = s["arguments"].strip()
        try:
            args = json.loads(raw) if raw else {}
            if not isinstance(args, dict):
                args = {"_raw": raw}
        except ValueError:
            args = {"_raw": raw}
        out.append({"name": s["name"], "arguments": args})
    return out


def _once(ep: dict, headers: dict, body: dict) -> tuple[Response, float | None]:
    """One HTTP attempt. Returns (Response, retry_after_seconds_or_None). Transport exceptions propagate to the caller."""
    t0 = time.time()
    r = requests.post(ep["url"], headers=headers, json=body, stream=True, timeout=(20, ep["read_timeout"]))
    if r.status_code != 200:
        ra = r.headers.get("Retry-After")
        text = r.text[:300].replace("\n", " ")
        return Response(error="HTTP %d: %s" % (r.status_code, text)), (float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
    content, reasoning, finish, usage, err = [], [], "", {}, None
    slots: dict = {}
    ttft = None
    for raw in r.iter_lines(decode_unicode=False):
        if not raw:
            continue
        line = raw.decode("utf-8", "replace")
        if line.startswith(":") or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            ch = json.loads(data)
        except ValueError:
            continue
        if ch.get("error"):
            err = "stream error: " + json.dumps(ch["error"])[:300]
            continue
        if ch.get("usage"):
            usage = ch["usage"]
        for c in ch.get("choices") or []:
            d = c.get("delta") or {}
            piece_c, piece_r = d.get("content") or "", d.get("reasoning") or d.get("reasoning_content") or ""
            if (piece_c or piece_r) and ttft is None:
                ttft = time.time() - t0
            content.append(piece_c)
            reasoning.append(piece_r)
            for tc in d.get("tool_calls") or []:
                slot = slots.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                f = tc.get("function") or {}
                if f.get("name") and not slot["name"]:
                    slot["name"] = f["name"]
                if f.get("arguments"):
                    slot["arguments"] += f["arguments"] if isinstance(f["arguments"], str) else json.dumps(f["arguments"])
            if c.get("finish_reason"):
                finish = c["finish_reason"]
    u = {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
         "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "ttft_s": round(ttft, 3) if ttft is not None else None}
    resp = Response(content="".join(content), reasoning="".join(reasoning), tool_calls=_norm_tool_calls(slots), finish_reason=finish, usage=u, error=err)
    if not finish and not err:
        resp.error = "stream ended without a finish_reason"
    return resp, None


def _retryable(error: str) -> bool:
    return error.startswith("HTTP 429") or error.startswith("HTTP 5") or error.startswith("HTTP 408") or "without a finish_reason" in error


def chat(arm: str, req: Request) -> Response:
    ep = ENDPOINTS[ARM_ENDPOINT[arm]]
    headers = {"Content-Type": "application/json"}
    if ep["key"]:
        headers["Authorization"] = "Bearer " + read_key(ep["key"])
    body = build_body(ep, req)
    t_start = time.time()
    attempt = 0
    while True:
        attempt += 1
        wait = None
        try:
            resp, wait = _once(ep, headers, body)
            if not (resp.error and _retryable(resp.error)) or attempt > ep["retries"]:
                resp.elapsed_s = round(time.time() - t_start, 2)
                resp.usage["attempts"] = attempt
                return resp
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            if attempt > ep["retries"]:
                return Response(error="transport: %r" % (e,), elapsed_s=round(time.time() - t_start, 2), usage={"attempts": attempt})
        time.sleep(wait if wait else min(60.0, 2.0 ** attempt + random.random()))
