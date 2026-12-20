"""Shared types + helpers for the ref-compare harness (bench/dsv41_ref_compare).

The harness compares OUR lane (DeepSeek-V4.1-Flash-1214, EXL3 2.9bpw, TP=2 on two Mac Studios, speculative decode, uncensor hook) against the HOSTED reference
(Ollama Cloud Team ``deepseek-v4.1-flash:1214``, FP8). Everything is paired: both arms answer the SAME ``Request`` objects (same ids, same messages), so a per-item
difference is a property of the serving stack, not of the sample.

Task modules (``tasks/<name>.py``) implement the protocol below; ``run.py`` drives the endpoints, ``analyze.py`` does the paired statistics.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

#: ``gen["thinking"]`` values. "off" = no reasoning (the model answers in ``content``); "low" / "high" = reasoning on with that effort.
THINKING = ("off", "low", "high")


@dataclass
class Request:
    """ONE API call. It may carry several graded sub-items (a long-context request asks 10 questions at once)."""

    id: str                                   # globally unique, STABLE across runs and arms: "<task>:<something>"; the pairing key
    task: str                                 # task module name
    messages: list                            # OpenAI chat messages (system / user / assistant / tool)
    gen: dict = field(default_factory=dict)   # {"max_tokens": int, "temperature": float, "thinking": "off"|"low"|"high"} (+ optional "stop": [..])
    tools: list | None = None                 # OpenAI tool schemas, or None
    gold: Any = None                          # JSON-serializable; whatever the task's grade() needs
    items: list = field(default_factory=list)  # graded sub-item ids; defaults to [id]
    strata: dict = field(default_factory=dict)  # e.g. {"category": "law"}; the analysis stratifies / breaks down by these
    cost_hint: int = 0                        # expected generated tokens (scheduling only)
    prefix_group: str | None = None           # requests that share a long prompt prefix: run back to back so the prefix cache is hit

    def __post_init__(self) -> None:
        if not self.items:
            self.items = [self.id]
        self.gen.setdefault("temperature", 0.0)
        self.gen.setdefault("thinking", "off")
        if self.gen["thinking"] not in THINKING:
            raise ValueError("gen.thinking must be one of %s, got %r" % (THINKING, self.gen["thinking"]))
        if "max_tokens" not in self.gen:
            raise ValueError("gen.max_tokens is required (request %s)" % self.id)

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Request":
        return Request(**d)


@dataclass
class Response:
    """What an endpoint returned, normalised across the two arms."""

    content: str = ""
    reasoning: str = ""                       # the reasoning channel ("reasoning" on the hosted API, "reasoning_content" on our lane)
    tool_calls: list = field(default_factory=list)  # [{"name": str, "arguments": dict}] -- arguments ALREADY json-decoded (a malformed one becomes {"_raw": "<text>"})
    finish_reason: str = ""                   # "stop" | "length" | "tool_calls" | ...
    usage: dict = field(default_factory=dict)  # prompt_tokens / completion_tokens / cached_tokens when the endpoint reports them
    error: str | None = None                  # transport / HTTP / parse error: the request counts as FAILED for every item
    elapsed_s: float = 0.0

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Response":
        return Response(**d)


def stable_order(ids: list, seed: int, salt: str = "") -> list:
    """Deterministic pseudo-random order of ``ids``: sorted by sha1(seed:salt:id). A PREFIX of the order is a valid smaller sample, so n=5 (smoke test) is a subset of n=500 (the run)."""
    return sorted(ids, key=lambda i: hashlib.sha1(("%s:%s:%s" % (seed, salt, i)).encode()).hexdigest())


def balanced_pick(groups: dict, n: int | None, seed: int, salt: str = "") -> list:
    """Round-robin over ``groups`` (stratum -> list of ids), each in stable order, until ``n`` ids are taken (None = all). Every prefix of the result is approximately stratum-balanced."""
    orders = {g: stable_order(list(v), seed, salt + ":" + str(g)) for g, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}
    out: list = []
    depth = 0
    total = sum(len(v) for v in orders.values())
    while len(out) < (total if n is None else min(n, total)):
        for g in orders:
            if depth < len(orders[g]):
                out.append(orders[g][depth])
                if n is not None and len(out) >= n:
                    return out
        depth += 1
    return out


def read_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass                      # a torn last line of an interrupted run: ignore, the request is simply re-run
    return out


def append_jsonl(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
