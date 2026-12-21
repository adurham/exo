#!/usr/bin/env python3
"""Two small decode experiments on the live cluster lane, both on a WARM prompt (prefix-cache hit, so the
timing is decode only).

  hookcost  decode ms/token with the refusal-edit hook off, then on (62 extra projections per token).
  flip      decode ms/token on an idle pair, then with a GPU load generator on Studio 1 only
            (stands in for a Qwen4 prefill burst). Above 2.3x idle (75 ms vs 33 ms) the tensor-parallel
            lock-step is too fragile and a pipeline split should be built instead.

Both write JSON next to the label. Needs the corpus and the ssh prefixes the other r1 scripts use.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r1_replay", os.path.join(HERE, "r1_replay.py"))
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


def run_ssh(prefix: str, cmd: str, timeout: float = 30) -> str:
    return subprocess.run(prefix.split() + [cmd], capture_output=True, text=True, timeout=timeout).stdout.strip()


def base_messages(corpus: str, chain_id: str, salt: str = "") -> list[dict]:
    for ln in open(corpus):
        c = json.loads(ln)
        if c["chain_id"] == chain_id:
            return rp.build_messages(c, 0, salt)
    raise SystemExit(f"chain {chain_id} not in corpus")


def warm_and_decode(api, model, corpus, chain, salt, reps, max_tokens, effort, flagset=None):
    """Cold-prefill the chain's base prompt under the CURRENT flags (so its KV was produced the way it will be decoded
    from), then time `reps` decodes on it (prefix-cache hits: no prefill in the timing)."""
    msgs = base_messages(corpus, chain, salt)
    if flagset:
        flagset()
    w = rp.chat_stream(api, model, msgs, 16, effort, 2400)
    if w["error"]:
        return {"error": w["error"]}, None
    return None, {"warm_ttft_s": round(w["ttft_s"] or 0, 1), "reps": [decode_rep(api, model, msgs, max_tokens, effort) for _ in range(reps)]}


def decode_rep(api, model, msgs, max_tokens, effort):
    r = rp.chat_stream(api, model, msgs, max_tokens, effort, 900)
    u = r.get("usage") or {}
    n = u.get("completion_tokens") or r["chunks"]
    if r["error"] or not r["decode_s"] or n < 8:
        return {"error": r["error"] or "too few tokens", "tokens": n}
    return {"tokens": n, "ttft_s": round(r["ttft_s"], 3), "decode_s": round(r["decode_s"], 3),
            "tok_s": round((n - 1) / r["decode_s"], 2), "ms_per_tok": round(1000 * r["decode_s"] / (n - 1), 2)}


def med(rows, key):
    v = [x[key] for x in rows if key in x]
    return round(statistics.median(v), 2) if v else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("hookcost", "flip"))
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--chain", default="c8k-01")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--ssh1", required=True)
    ap.add_argument("--ssh2", required=True)
    ap.add_argument("--flagdir", default="~/exo-r1-traces")
    ap.add_argument("--burn-seconds", type=int, default=240)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hosts = [a.ssh1.split(), a.ssh2.split()]
    res: dict = {"what": a.what, "chain": a.chain, "max_tokens": a.max_tokens}

    if a.what == "hookcost":
        # two rounds of OFF then ON; every condition cold-prefills its own salted prompt under its own flag, so the hook-on
        # decode never sits on KV that was computed with the hook off. Interleaving cancels slow drift.
        off_reps, on_reps, detail = [], [], []
        for rnd in (1, 2):
            for cond in ("off", "on"):
                setf = (lambda c=cond: (rp.set_flag(hosts, a.flagdir, "HOOK", c == "on"), time.sleep(1.0)))
                err, got = warm_and_decode(a.api, a.model, a.corpus, a.chain, f"hk-{cond}{rnd}", a.reps, a.max_tokens, a.effort, setf)
                if err:
                    res["error"] = err
                    break
                detail.append({"round": rnd, "hook": cond, **got})
                (off_reps if cond == "off" else on_reps).extend(got["reps"])
            if "error" in res:
                break
        rp.set_flag(hosts, a.flagdir, "HOOK", False)
        res.update({"detail": detail, "off_ms_per_tok": med(off_reps, "ms_per_tok"), "on_ms_per_tok": med(on_reps, "ms_per_tok"),
                    "off_tok_s": med(off_reps, "tok_s"), "on_tok_s": med(on_reps, "tok_s")})
        if res["off_ms_per_tok"] and res["on_ms_per_tok"]:
            res["hook_cost_ms_per_tok"] = round(res["on_ms_per_tok"] - res["off_ms_per_tok"], 2)
            res["note"] = ("outputs differ with the hook on, so speculative acceptance can differ; the DSpark-off pass gives the clean "
                           "per-token cost of the 62 projections")
    else:
        # idle control, burner on Studio 1 only, idle control again: the second control shows whether the pair merely drifted
        err, got = warm_and_decode(a.api, a.model, a.corpus, a.chain, "flip", a.reps, a.max_tokens, a.effort)
        if err:
            res["error"] = err
        else:
            msgs = base_messages(a.corpus, a.chain, "flip")
            idle1 = got["reps"]
            cmd = (f"nohup ~/repos/exo/.venv/bin/python ~/exo-r1-traces/bin/burner.py --seconds {a.burn_seconds} "
                   f"> ~/exo-r1-traces/burner.log 2>&1 < /dev/null &")
            run_ssh(a.ssh1, cmd)
            time.sleep(6)
            burn = []
            try:
                for _ in range(a.reps):
                    burn.append(decode_rep(a.api, a.model, msgs, a.max_tokens, a.effort))
            finally:
                res["burner_log"] = run_ssh(a.ssh1, 'pkill -TERM -f "[b]urner.py"; sleep 2; tail -1 ~/exo-r1-traces/burner.log')
            time.sleep(3)
            idle2 = [decode_rep(a.api, a.model, msgs, a.max_tokens, a.effort) for _ in range(a.reps)]
            res.update({"idle_before": idle1, "burner_on_studio1": burn, "idle_after": idle2,
                        "idle_ms_per_tok": med(idle1 + idle2, "ms_per_tok"), "burn_ms_per_tok": med(burn, "ms_per_tok"),
                        "idle_before_ms": med(idle1, "ms_per_tok"), "idle_after_ms": med(idle2, "ms_per_tok")})
            if res["idle_ms_per_tok"] and res["burn_ms_per_tok"]:
                res["slowdown_x"] = round(res["burn_ms_per_tok"] / res["idle_ms_per_tok"], 2)
                res["verdict"] = "BUILD PIPELINE INSTEAD (>2.3x)" if res["slowdown_x"] > 2.3 else "tensor parallel holds (<=2.3x)"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    keys = ("off_ms_per_tok", "on_ms_per_tok", "hook_cost_ms_per_tok") if a.what == "hookcost" else ("idle_ms_per_tok", "burn_ms_per_tok", "slowdown_x", "verdict")
    print(json.dumps({k: res.get(k) for k in keys}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
