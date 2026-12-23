#!/usr/bin/env python3
"""verify_prompt_encoding.py TOKENIZER_DIR [MESSAGES_JSON]

Run the incremental tokenizer (exo.worker.engines.mlx.dsv41.prompt_encoding) against the REAL DeepSeek-V4.1 tokenizer files: render a conversation through the production encoder, encode it in
full and in segments, compare ids at every marker boundary, fuzz marker neighbourhoods, and time the cold encode, the warm re-encode and the "one more turn" re-encode.

    PYTHONPATH=src python scripts/verify_prompt_encoding.py /path/to/model-dir [agent_msgs.json]

MESSAGES_JSON is a list of chat messages (user/assistant/tool dicts); without it a synthetic 120-step tool loop is used. Exit status 0 = every comparison equal.
"""

from __future__ import annotations

import json
import random
import sys
import time
from typing import Any

import numpy as np

from exo.worker.engines.mlx.dsv41 import prompt_encoding as pe
from exo.worker.engines.mlx.models.deepseek_v4.encoding import encode_messages

EOS, USER, ASSIST = "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"


def synthetic(n: int) -> list[dict[str, Any]]:
    tools = [{"type": "function", "function": {"name": "terminal", "description": "run", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "You are an agent.", "tools": tools}, {"role": "user", "content": "work through the task"}]
    for i in range(n):
        msgs.append({"role": "assistant", "content": None, "reasoning_content": f"step {i}: look at the output, then decide é 日本 😀",
                     "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": "{\"command\": \"ls -la /tmp/x" + str(i) + "\"}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "line\n" * (i % 9) + "  indented\ttab " * (i % 4) + f" result {i}"})
    return msgs


def main() -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    msgs = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else synthetic(120)
    text = encode_messages(msgs, thinking_mode="thinking", reasoning_effort="max")
    print("rendered %d chars; added markers present: %s" % (len(text), sorted({EOS, USER, ASSIST} & pe._added_tokens(tok))))

    t0 = time.perf_counter()
    full = np.asarray(tok.encode(text, add_special_tokens=False), dtype=np.int32)
    t_full = time.perf_counter() - t0
    enc = pe.SegmentedEncoder()
    t0 = time.perf_counter()
    cold = enc.encode(tok, text)
    t_cold = time.perf_counter() - t0
    ok = np.array_equal(cold, full)
    print("full encode: %.3f s, %d tokens | segmented cold: %.3f s (%d segments) | equal: %s" % (t_full, full.shape[0], t_cold, enc.last_segments, ok))

    t0 = time.perf_counter()
    warm = enc.encode(tok, text)
    t_warm = time.perf_counter() - t0
    ok &= bool(np.array_equal(warm, full))
    print("segmented warm (identical text): %.3f s, %d/%d segments from the cache" % (t_warm, enc.last_hits, enc.last_segments))

    # one more turn appended
    more = list(msgs) + [{"role": "assistant", "content": None, "reasoning_content": "one more step", "tool_calls": [{"id": "cz", "type": "function", "function": {"name": "terminal", "arguments": "{\"command\": \"pwd\"}"}}]},
                         {"role": "tool", "tool_call_id": "cz", "content": "/home/x"}]
    text2 = encode_messages(more, thinking_mode="thinking", reasoning_effort="max")
    t0 = time.perf_counter()
    full2 = np.asarray(tok.encode(text2, add_special_tokens=False), dtype=np.int32)
    t_full2 = time.perf_counter() - t0
    t0 = time.perf_counter()
    inc2 = enc.encode(tok, text2)
    t_inc2 = time.perf_counter() - t0
    ok &= bool(np.array_equal(inc2, full2))
    print("one more turn: full %.3f s vs incremental %.3f s (%d of %d segments encoded, %d chars) | equal: %s" % (t_full2, t_inc2, enc.last_segments - enc.last_hits, enc.last_segments, enc.last_encoded_chars, np.array_equal(inc2, full2)))

    # every marker boundary: encode prefix and suffix separately, ids must concatenate to the full ids
    bounds = [m.end() for m in __import__("re").finditer("|".join(__import__("re").escape(x) for x in (EOS, USER, ASSIST)), text)]
    bad = 0
    for b in bounds:
        a = tok.encode(text[:b], add_special_tokens=False) if b < 400_000 else None
        if a is None:
            continue
        rest = tok.encode(text[b:], add_special_tokens=False)
        if not np.array_equal(np.asarray(a + rest, dtype=np.int32), full):
            bad += 1
    print("prefix/suffix split at the first %d of %d marker boundaries: %d mismatches" % (sum(1 for b in bounds if b < 400_000), len(bounds), bad))
    ok &= bad == 0

    rng = random.Random(11)
    alphabet = ["a", "b", "the", " ", "  ", "\n", "x1", "é", "日", "😀", ".", ",", "(", ")", "{", "}", "def ", "<", ">", "|", "\u0301", "_", "0", "9", "Q", "ß", "—", "\t", "<tool_result>", "</think>", "<think>"]
    fz_bad = 0
    for _ in range(2000):
        s = "".join(rng.choice(alphabet + [EOS, USER, ASSIST]) for _ in range(rng.randint(1, 80)))
        if not np.array_equal(pe.SegmentedEncoder().encode(tok, s), np.asarray(tok.encode(s, add_special_tokens=False), dtype=np.int32)):
            fz_bad += 1
            if fz_bad <= 3:
                print("FUZZ MISMATCH", repr(s))
    print("fuzz: 2000 random marker neighbourhoods, %d mismatches" % fz_bad)
    ok &= fz_bad == 0
    print("RESULT:", "ALL EQUAL" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
