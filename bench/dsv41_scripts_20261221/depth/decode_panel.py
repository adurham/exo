#!/usr/bin/env python3
"""decode_panel.py LABEL [--only agent|code|prose] -- decode speed over many DIFFERENT outputs at ~491K, against the lane that is up.

Why: one 200-400-token output per probe class cannot rank two numerics configs. Decode tokens/s = tokens per round / round ms, and tokens per round is a property of the OUTPUT TEXT (how often the draft head's
guess matches), which moves whenever the numerics move. The mean over 8 variants per class is the fair number. Each variant is the probe's normal prompt (the resident ~491K conversation, built exactly as resend.py
builds it) plus a different short instruction appended to the final user block; variant 0 is the plain probe. ~1.8K rows of delta prefill per request (~6 s) + ~400 tokens of decode (~15-20 s).

What it records per request (v2, 2026-12-19; read-only use of depth_ladder.py -- the soak spawns resend.py, which imports it, so that file must not change while a soak runs):
  * the client digest (sha of the content/reasoning text, ttft, client-side round estimate -- which OMITS tool-call tokens: tool-call deltas are not content chunks);
  * the TOOL CALLS the client digest ignores: count, names, a hash of names + arguments (`sha_full` = text + tool calls). The agent probe's behaviour (does it call its tool?) is the quality signal;
  * the SERVER-side decode turn from the Studio-1 [ROUNDMEM] lines (round_stats.py): rounds, round p50, committed tokens per round, decode tok/s -- tool-call tokens included. These are the numbers to compare.
Writes ~/.hermes/cache/scratch/panel_<LABEL>.jsonl (one JSON line per request, resumable); `panel_report.py LABEL [LABEL ...]` summarises and compares.
"""
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import depth_ladder as dl  # noqa: E402  (pool, messages, digest: read-only use)

API = "http://192.168.86.77:52415"
MODEL = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
DOCS = "/home/adam.durham/repos/exo-tap/docs/PERFORMANCE_HISTORY.md"
RUNGS, SEEN, RUNG, SALT = [400000, 450000, 500000], [393747, 449537], 500000, "dl4"      # the lane_probe.sh / resend.py rung of the ~491K conversation
TAILS = {
    "agent": ["", "\n\n(Take the smallest safe next step.)", "\n\n(Check the logs before changing anything.)", "\n\n(Do not repeat earlier steps.)", "\n\n(Verify the last result first.)",
              "\n\n(Be brief.)", "\n\n(Use a different tool than last time.)", "\n\n(Keep going.)"],
    "code": ["", " Also read from stdin when no file is given.", " Also add a --csv flag that prints CSV instead of markdown.", " Also add a --min-depth filter.", " Use only the standard library and no regular expressions.",
             " Add a short self-test under `if __name__ == '__main__':`.", " Sort the table by tokens per second, descending.", " Skip malformed lines and print how many were skipped at the end."],
    "prose": ["", " Keep it to the first three rungs only.", " Write it for someone new to the project.", " Mention the biggest surprise.", " Write it as a short diary entry.",
              " End with one open question.", " Use plain words and no numbers.", " Write it as a letter to a colleague."],
}
KEEP = ("sha", "prompt_tokens", "cached_tokens", "completion_tokens", "ttft_s", "wall_s", "decode_tps", "rounds", "tok_per_round", "round_ms_p50", "round_ms_p90", "round_ms_mean", "finish", "error")


def prefix_blocks(pool):
    """Block count of the ~491K conversation: the same rung / calibration walk as resend.py."""
    scale, n = 1.0, None
    for k, D in enumerate(RUNGS):
        n = dl.rung_cut(pool, D, scale)
        if D == RUNG:
            break
        est = sum(b["est"] for b in pool[:n]) * scale
        scale = SEEN[k] / est
    return n


def stream(msgs, max_tokens, effort, timeout=7200):
    """dl.chat (same request body) plus the tool-call deltas it ignores. ``timeout`` is per socket read (a 491K delta prefill is silent for its whole duration, ~6-25 s)."""
    u = urllib.parse.urlparse(API)
    body = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    if effort:
        body["reasoning_effort"] = effort
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    res = {"error": None, "ttft_s": None, "decode_s": None, "chunks": 0, "usage": None, "finish": None, "ts": [], "text": "", "tools": {}}
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            res["error"] = "HTTP %s: %r" % (r.status, r.read()[:300])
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
                for tc in d.get("tool_calls") or []:
                    t = res["tools"].setdefault(tc.get("index", 0), {"name": "", "args": ""})
                    fn = tc.get("function") or {}
                    t["name"] += fn.get("name") or ""
                    t["args"] += fn.get("arguments") or ""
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
    except Exception as e:  # noqa: BLE001 - recorded, the panel goes on
        res["error"] = repr(e)
        res["wall_s"] = time.perf_counter() - t0
    finally:
        conn.close()
    return res


ROUND = re.compile(r"\[ (\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)\.(\d+) .*\[ROUNDMEM\] n=\d+ ms=([\d.]+) .*?committed=(\d+) accepted=(\d+) g=(\d+)(?: conf=([\d.,]+))?")


def server_round_stats(since):
    """The last decode turn since `since` (HH:MM:SS, this box's clock) from Studio 1's [ROUNDMEM] lines (a turn = consecutive rounds less than 3 s apart, at least 5 of them, as round_stats.py defines it).
    Summary: rounds, round p50 ms, committed tokens per round, decode tok/s (= committed tokens / round time). Detail, per round: ms, accepted, and the draft head's per-position confidence when the line has
    ``conf=`` (the exo build with the confidence logging): srv_ms / srv_acc / srv_conf, kept in the record so the gating analysis (gate_sim.py) does not depend on the log still being there."""
    try:
        g = subprocess.run([os.path.expanduser("~/.hermes/bin/s1"), "tail -n 30000 ~/exo.log | grep -a ROUNDMEM"], capture_output=True, text=True, timeout=180)
        turn = []
        for ln in g.stdout.splitlines():
            m = ROUND.search(ln)
            if not m or m.group(2) < since:
                continue
            t = time.mktime(time.strptime("%s %s" % (m.group(1), m.group(2)), "%Y-%m-%d %H:%M:%S")) + float("0." + m.group(3))
            row = (t, float(m.group(4)), int(m.group(5)), int(m.group(6)), [float(x) for x in m.group(8).split(",")] if m.group(8) else [])
            if turn and t - turn[-1][0] > 3.0:
                turn = []
            turn.append(row)
        if len(turn) < 5:
            return {}
        ms = sorted(r[1] for r in turn)
        committed = sum(r[2] for r in turn)
        out = {"srv_rounds": len(turn), "srv_round_p50": ms[len(ms) // 2], "srv_tok_per_round": round(committed / len(turn), 2), "srv_tok_s": round(1000.0 * committed / sum(ms), 1),
               "srv_ms": [round(r[1], 1) for r in turn], "srv_acc": [r[3] for r in turn]}
        if all(r[4] for r in turn):
            out["srv_conf"] = [r[4] for r in turn]
        return out
    except Exception:  # noqa: BLE001
        return {}


def main():
    label = sys.argv[1]
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else ""
    out = os.path.expanduser("~/.hermes/cache/scratch/panel_%s.jsonl" % label)
    done = set()
    if os.path.exists(out):
        for ln in open(out):
            r = json.loads(ln)
            if not r.get("error") and r.get("ttft_s") is not None:      # only a SUCCESSFUL record counts as done: a failed attempt must be re-run, not reported
                done.add((r["probe"], r["variant"]))
    pool = dl.build_pool([DOCS])
    n_blocks = prefix_blocks(pool)
    t_start = time.time()
    n = 0
    for probe, tails in TAILS.items():
        if only and probe != only:
            continue
        for i, tail in enumerate(tails):
            if (probe, i) in done:
                continue
            textual = probe in ("prose", "code")
            msgs = dl.messages_for(pool, n_blocks, SALT, {"prose": True, "code": dl.CODE}.get(probe, False))
            if tail:
                msgs[-1] = {"role": msgs[-1]["role"], "content": msgs[-1]["content"] + tail}
            since = time.strftime("%H:%M:%S")
            res = stream(msgs, 400, "none" if textual else None)
            d = dl.digest(res)
            tools = [res["tools"][k] for k in sorted(res["tools"])]
            rec = {"label": label, "probe": probe, "variant": i, "tail": tail, "t": round(time.time())}
            rec.update({k: d.get(k) for k in KEEP})
            rec["n_tool_calls"] = len(tools)
            rec["tool_names"] = [t["name"] for t in tools]
            rec["tool_args_chars"] = sum(len(t["args"]) for t in tools)
            rec["sha_full"] = hashlib.sha256((res["text"] + "\x00" + "\x00".join(t["name"] + "(" + t["args"] + ")" for t in tools)).encode()).hexdigest()[:16]
            rec.update(server_round_stats(since))
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            n += 1
            print("[panel] %-5s v%d srv tok/round %-5s p50 %-6s tok/s %-5s | tool calls %d | ttft %-5s %s" % (probe, i, rec.get("srv_tok_per_round"), rec.get("srv_round_p50"), rec.get("srv_tok_s"),
                                                                                                       len(tools), rec.get("ttft_s"), rec.get("error") or ""), flush=True)
    print("[panel] %s: %d requests in %.0f s -> %s" % (label, n, time.time() - t_start, out))


if __name__ == "__main__":
    main()
