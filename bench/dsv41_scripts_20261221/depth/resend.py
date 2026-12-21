#!/usr/bin/env python3
"""Re-send a ladder rung's prompt exactly (same pool, same salt, same block count) against the lane, with a chosen extra tail, and print the client-side result.

  resend.py --api URL --model M --salt dl2 --depth-prompt-tokens 30272,100952,192801 --rung 350000 [--probe agent|prose] [--max-tokens 300] [--extra-user-tokens N]

The block count of each rung depends on the server's own prompt-token counts of the earlier rungs (the ladder calibrates its chars/token scale from them), so pass those
(--depth-prompt-tokens, the `agent` rows of ladder.jsonl) to rebuild the identical prefix. Used to re-run a decode probe on the RESIDENT deep session (an identical resend feeds
0 rows) without paying the prefill again.
"""
import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import depth_ladder as dl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--salt", required=True)
    ap.add_argument("--docs", default="/home/adam.durham/repos/exo-tap/docs/PERFORMANCE_HISTORY.md")
    ap.add_argument("--rungs", default="32000,100000,200000,350000,500000", help="the ladder's rung list")
    ap.add_argument("--depth-prompt-tokens", required=True, help="server prompt_tokens of the earlier rungs' first probes, in rung order")
    ap.add_argument("--rung", type=int, required=True)
    ap.add_argument("--probe", default="agent")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--tail", default="", help="text appended to the last user block (a delta turn)")
    ap.add_argument("--tail-file", default="", help="file whose contents are appended to the last user block")
    ap.add_argument("--save", default="", help="write the full response text to this file")
    a = ap.parse_args()
    pool = dl.build_pool([d for d in a.docs.split(",") if d])
    rungs = [int(x) for x in a.rungs.split(",")]
    seen = [int(x) for x in a.depth_prompt_tokens.split(",") if x]
    scale = 1.0
    n = None
    for k, D in enumerate(rungs):
        n = dl.rung_cut(pool, D, scale)
        if D == a.rung:
            break
        est = sum(b["est"] for b in pool[:n]) * scale
        scale = seen[k] / est
    tail = {"prose": True, "code": dl.CODE}.get(a.probe, False)
    msgs = dl.messages_for(pool, n, a.salt, tail)
    if a.tail_file:
        a.tail = open(a.tail_file).read()
    if a.tail:
        msgs[-1] = {"role": msgs[-1]["role"], "content": msgs[-1]["content"] + a.tail}
    textual = a.probe in ("prose", "code")
    res = dl.chat(a.api, a.model, msgs, 400 if textual else a.max_tokens, "none" if textual else None, 7200)
    if a.save:
        open(a.save, "w").write(res["text"])
    d = dl.digest(res)
    d.pop("ts_ms", None)
    print(json.dumps({"blocks": n, **d}))


if __name__ == "__main__":
    main()
