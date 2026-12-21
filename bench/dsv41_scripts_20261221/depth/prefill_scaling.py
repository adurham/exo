#!/usr/bin/env python3
"""prefill_scaling.py reply|rows -- two cheap checks of where an agent turn's prefill time goes, on the RESIDENT ~491K session (same prefix as resend.py's agent probe).

  reply   Is the model's own previous reply re-prefilled when a client sends it back? Request 1 = the agent prefix, ~300 tokens generated; request 2 = the same messages + that reply as an
          assistant message + a short user message. If the decode KV is reused, cached_tokens(2) ~= prompt(1) + completion(1); if the reply is re-rendered / re-tokenised differently, cached_tokens(2)
          stops at the first token that differs and the reply (~300 rows, ~6.5 ms each at this depth) is prefilled again.
  rows    TTFT as a function of the delta's row count at fixed depth: tails of 0 / 256 / 512 / 1024 / 2048 / 4096 rows (each starts with a unique marker so no tail shares a prefix with the
          previous request), max_tokens 2. A least-squares line gives the fixed per-turn cost (intercept) and the per-row cost (slope).
"""
import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import depth_ladder as dl  # noqa: E402

API = "http://192.168.86.77:52415"
MODEL = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
DOCS = "/home/adam.durham/repos/exo-tap/docs/PERFORMANCE_HISTORY.md"


def base_messages(salt="dl4", prose=False):
    pool = dl.build_pool([DOCS])
    rungs, seen, scale, n = [400000, 450000, 500000], [393747, 449537], 1.0, None
    for k, D in enumerate(rungs):
        n = dl.rung_cut(pool, D, scale)
        if D == 500000:
            break
        scale = seen[k] / (sum(b["est"] for b in pool[:n]) * scale)
    return dl.messages_for(pool, n, salt, prose)


def run(msgs, max_tokens, label):
    res = dl.chat(API, MODEL, msgs, max_tokens, "none", 7200)
    d = dl.digest(res)
    rows = (d["prompt_tokens"] or 0) - (d["cached_tokens"] or 0)
    print("%-26s prompt %7s cached %7s -> prefilled %6d rows | completion %4s | ttft %6.2f s (%s tok/s) | wall %6.1f s | err %s" % (
        label, d["prompt_tokens"], d["cached_tokens"], rows, d["completion_tokens"], d["ttft_s"] or -1, ("%.0f" % (rows / d["ttft_s"])) if (d["ttft_s"] and rows > 64) else "-", d["wall_s"], d["error"]), flush=True)
    return res, d, rows


def reply_test():
    msgs = base_messages(prose=True)   # the prose probe makes the model write a long reply, so ~300 tokens of its own output come back in request 2
    r1, d1, rows1 = run(msgs, 300, "1 prose prefix (300 tok)")
    reply = r1["text"]
    follow = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": "Thanks. Please continue with one more short paragraph."}]
    r2, d2, rows2 = run(follow, 16, "2 + own reply + new user")
    p1, c1, p2, k2 = d1["prompt_tokens"], d1["completion_tokens"], d2["prompt_tokens"], d2["cached_tokens"]
    print("\nrequest 1: prompt %d + completion %d = %d tokens of KV the engine held after it" % (p1, c1, p1 + c1))
    print("request 2: prompt %d, cached %d  -> %d rows prefilled (the new user message alone is ~15 rows)" % (p2, k2, p2 - k2))
    print("verdict:", "reply KV REUSED (cached covers prompt+completion within 8 rows)" if k2 >= p1 + c1 - 8 else
          "reply is RE-PREFILLED: cached stops %d tokens short of prompt+completion (%d of %d reply tokens recomputed)" % (p1 + c1 - k2, p1 + c1 - k2, c1))
    return 0


def rows_test(sizes=None):
    msgs = base_messages()
    corpus = open(DOCS).read()
    out = []
    # the first request re-anchors the session on the agent prefix; its row count is not part of the fit
    run(msgs, 2, "0 anchor (identical)")
    plan = [(chr(97 + i), int(v)) for i, v in enumerate(sizes.split(","))] if sizes else [("a", 0), ("b", 256), ("c", 512), ("d", 1024), ("e", 2048), ("f", 4096), ("g", 1024), ("h", 256), ("i", 0)]
    for tag, n_rows in plan:
        tail = ""
        if n_rows:
            text = (corpus * 4)[len(out) * 997: len(out) * 997 + n_rows * 4]
            tail = "\n\n[scale %s %d] " % (tag, len(out)) + text
        m = list(msgs)
        m[-1] = {"role": m[-1]["role"], "content": m[-1]["content"] + tail}
        res, d, rows = run(m, 2, "tail ~%d rows (%s)" % (n_rows, tag))
        out.append((rows, d["ttft_s"]))
    xs = [r for r, t in out if t]
    ys = [t for r, t in out if t]
    n = len(xs)
    mx_, my_ = sum(xs) / n, sum(ys) / n
    b = sum((x - mx_) * (y - my_) for x, y in zip(xs, ys)) / sum((x - mx_) ** 2 for x in xs)
    a = my_ - b * mx_
    print("\nTTFT ~= %.2f s + %.2f ms/row * rows   (n=%d; rows are server-reported prompt - cached)" % (a, b * 1000, n))
    print(json.dumps(out))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["reply", "rows"])
    ap.add_argument("--sizes", default=None, help="rows only: comma list of tail row counts (default 0,256,512,1024,2048,4096,1024,256,0)")
    a = ap.parse_args()
    return reply_test() if a.which == "reply" else rows_test(a.sizes)


if __name__ == "__main__":
    sys.exit(main())
