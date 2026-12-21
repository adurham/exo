#!/usr/bin/env python3
"""Build the R1 replay corpus from real Hermes agent sessions (read-only).

Each line of the output is one CHAIN: a conversation prefix of ~base tokens
(cold request) plus follow-ups that append the session's next blocks (warm
requests that share the prefix, the way an agent loop does). Request k of a
chain is blocks[:cuts[k]] rendered as alternating user/assistant chat messages,
ending on a user block, so request k+1 extends request k byte for byte and the
lane's prefix cache can serve it.

Only sessions that DeepSeek-V4.1-Flash actually served are used (their traffic
is what the local lane would see). Obvious secrets and long opaque blobs are
scrubbed. The corpus stays on the vault; nothing here leaves the machine.

Run with a Python that has `tokenizers` (the r1 tokvenv).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sqlite3
import sys

from tokenizers import Tokenizer

SECRET = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|xox[abprs]-[A-Za-z0-9\-]{10,}"
    r"|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"
    r"|(?i:bearer)\s+[A-Za-z0-9._\-]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)"
)
BLOB = re.compile(r"[A-Za-z0-9+/=_\-]{56,}")
MAX_TOOL_CHARS = 24000
MAX_ARGS_CHARS = 2500
SYSTEM = (
    "You are an engineering agent working through a long task with tools. The transcript so far "
    "is below as chat turns: tool results arrive as user turns. Continue the work."
)


def scrub(s: str) -> str:
    s = SECRET.sub("[REDACTED]", s)
    return BLOB.sub("[BLOB]", s)


def render_calls(raw: str | None) -> str:
    if not raw:
        return ""
    try:
        calls = json.loads(raw)
    except Exception:
        return ""
    if not isinstance(calls, list):
        return ""
    out = []
    for c in calls:
        fn = c.get("function", c) if isinstance(c, dict) else {}
        name = fn.get("name", "tool")
        args = fn.get("arguments", "")
        if not isinstance(args, str):
            args = json.dumps(args)
        out.append(f'<tool_call name="{name}">{args[:MAX_ARGS_CHARS]}</tool_call>')
    return "\n".join(out)


def session_blocks(conn: sqlite3.Connection, sid: str, tok: Tokenizer) -> list[dict]:
    blocks: list[dict] = []
    for role, content, tool_name, tool_calls in conn.execute(
        "select role, content, tool_name, tool_calls from messages where session_id=? order by id", (sid,)
    ):
        content = content or ""
        if role == "user":
            r, text = "user", content
        elif role == "assistant":
            calls = render_calls(tool_calls)
            text = (content + ("\n" if content and calls else "") + calls).strip()
            r = "assistant"
        elif role == "tool":
            r, text = "user", f"[tool result: {tool_name or 'tool'}]\n{content[:MAX_TOOL_CHARS]}"
        else:
            continue
        text = scrub(text).strip()
        if not text:
            continue
        if blocks and blocks[-1]["role"] == r:
            blocks[-1]["text"] += "\n\n" + text
        else:
            blocks.append({"role": r, "text": text})
    while blocks and blocks[0]["role"] != "user":
        blocks.pop(0)
    for b in blocks:
        b["tokens"] = len(tok.encode(b["text"]).ids) + 8  # + chat-template overhead
    return blocks


def make_chain(blocks: list[dict], base: int, follow: int, n_follow: int, rng: random.Random) -> dict | None:
    users = [i for i, b in enumerate(blocks) if b["role"] == "user"]
    if not users:
        return None
    # random window start at a user block, leaving room for the base
    starts = [i for i in users if sum(b["tokens"] for b in blocks[i:]) >= base]
    if not starts:
        return None
    s = rng.choice(starts)
    win = blocks[s:]
    cuts: list[int] = []
    cum = 0
    target = base
    for j, b in enumerate(win):
        cum += b["tokens"]
        if b["role"] == "user" and cum >= target:
            cuts.append(j + 1)
            if len(cuts) > n_follow:
                break
            target = cum + follow
    if not cuts:
        return None
    win = win[: cuts[-1]]
    return {
        "blocks": [{"role": b["role"], "text": b["text"], "tokens": b["tokens"]} for b in win],
        "cuts": cuts,
        "cum_tokens": [sum(b["tokens"] for b in win[:c]) for c in cuts],
        "window_start_block": s,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.expanduser("~/.hermes/state" + ".db"))
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--kinds",
        default="c1k:3:900:0:0,c8k:8:8000:2:2000,c32k:3:32000:1:3000,c100k:2:100000:2:4000",
        help="name:count:base_tokens:n_followups:followup_tokens, comma separated",
    )
    ap.add_argument("--seed", type=int, default=1215)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    tok = Tokenizer.from_file(a.tokenizer)
    conn = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    sess = conn.execute(
        """select s.id, s.source, s.model, sum(length(coalesce(m.content,''))) chars
           from sessions s join messages m on m.session_id = s.id
           where lower(coalesce(s.model,'')) like '%v4.1-flash%'
           group by s.id having chars > 20000"""
    ).fetchall()
    print(f"candidate sessions served by DSv4.1 Flash: {len(sess)}", file=sys.stderr)
    out = []
    used: set[str] = set()
    for spec in a.kinds.split(","):
        name, count, base, nf, fol = spec.split(":")
        count, base, nf, fol = int(count), int(base), int(nf), int(fol)
        need_chars = int(base * 2.2)
        pool = [s for s in sess if s[3] >= need_chars and s[0] not in used]
        rng.shuffle(pool)
        made = 0
        for sid, source, model, chars in pool:
            if made >= count:
                break
            chain = make_chain(session_blocks(conn, sid, tok), base, fol, nf, rng)
            if not chain or len(chain["cuts"]) < nf + 1:
                continue
            used.add(sid)
            out.append(
                {
                    "chain_id": f"{name}-{made + 1:02d}",
                    "kind": name,
                    "session": sid,
                    "source": source,
                    "model": model,
                    "nonce": f"{rng.getrandbits(48):012x}",
                    **chain,
                }
            )
            made += 1
            print(f"  {name}-{made:02d}: {sid[:12]} ({source}) requests cum tokens {chain['cum_tokens']}", file=sys.stderr)
        if made < count:
            print(f"  WARNING {name}: only {made}/{count} chains available", file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    summ = {k: sum(1 for c in out if c["kind"] == k) for k in sorted({c["kind"] for c in out})}
    print(json.dumps({"chains": len(out), "by_kind": summ, "requests": sum(len(c["cuts"]) for c in out),
                      "prefill_tokens_if_cold_then_warm": sum(c["cum_tokens"][0] + sum(
                          c["cum_tokens"][i] - c["cum_tokens"][i - 1] for i in range(1, len(c["cum_tokens"]))) for c in out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
