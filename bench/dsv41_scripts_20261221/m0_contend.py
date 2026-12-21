#!/usr/bin/env python3
"""Contention test for the two-Studio tensor-parallel lane: how much does decode slow down when a Qwen4-like load runs on one or both Studios?

R1's flip test used a saturating burner on Studio 1 (continuous 4096^3 GEMMs, two in flight, never idle) and read 3.05x, which tripped the pre-registered
2.3x rule. That is the worst case, not Qwen4. This test keeps it as a control and adds realistic loads (remote/contender.py):
  light   a Qwen4 decode stream: dependent bandwidth-bound matvecs, ~3.4 GB per 18.9 ms step, GPU busy ~44% of the time (178 GB/s)   [lower bound]
  heavy   the same chain with no idle gap: GPU busy 100%, ~445 GB/s, memory bandwidth saturated                                      [upper bound]
  burst   Qwen4 prefill chunks: 2048x4096x4096 GEMMs (~14 TFLOP/s) for 5 s, idle 5 s, repeating
Real Qwen4 decode lies between light and heavy. Every condition decodes the SAME warm prompt at temperature 0 with the refusal-edit hook ON (the production
configuration), so the generated tokens, and with them DSpark's acceptance, are identical and any change in ms/token is contention. Idle controls bracket the
loaded ones to expose drift. Needs the lane up (cluster API) and ~/exo-r1-traces/bin/contender.py on both Studios.

  m0_contend.py --api URL --model ID --corpus FILE --ssh1 'ssh ...' --ssh2 'ssh ...' --out FILE.json [--reps 3] [--max-tokens 200] [--chain c8k-01]
  m0_contend.py --dry-run     (print the plan, touch nothing)
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    for d in (HERE, os.path.join(HERE, "r1")):
        p = os.path.join(d, name + ".py")
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location(name, p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
    raise SystemExit(f"{name}.py not found next to m0_contend.py")


PY = os.environ.get("M0_CONTEND_PY", "~/repos/exo/.venv/bin/python")           # (the two overrides exist for the mock-lane test only)
BIN = os.environ.get("M0_CONTEND_BIN", "~/exo-r1-traces/bin/contender.py")
PROFILES = {
    "burner": "--profile burner",
    "light": "--profile decode",
    "heavy": "--profile decode --passes 10 --period-ms 0",
    "burst": "--profile prefill --on-s 5 --off-s 5",
}
# (name, profile or None, hosts "1" / "2" / "12")
PLAN = [
    ("idle-1", None, ""),
    ("burner S1 (R1 worst case, control)", "burner", "1"),
    ("idle-2", None, ""),
    ("light S1", "light", "1"), ("light S2", "light", "2"), ("light S1+S2", "light", "12"),
    ("idle-3", None, ""),
    ("heavy S1", "heavy", "1"), ("heavy S1+S2", "heavy", "12"),
    ("idle-4", None, ""),
    ("burst S1", "burst", "1"), ("burst S1+S2", "burst", "12"),
    ("idle-5", None, ""),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--api")
    ap.add_argument("--model")
    ap.add_argument("--corpus")
    ap.add_argument("--chain", default="c8k-01")
    ap.add_argument("--ssh1")
    ap.add_argument("--ssh2")
    ap.add_argument("--flagdir", default="~/exo-r1-traces")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--settle-s", type=float, default=6.0, help="wait after starting a contender before measuring")
    ap.add_argument("--cool-s", type=float, default=3.0, help="wait after stopping a contender before the next condition")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.dry_run:
        for name, prof, hosts in PLAN:
            print(f"{name:40s} {('contender ' + PROFILES[prof] + ' on S' + hosts.replace('12', '1+S2')) if prof else 'no load'}")
        print(f"{len(PLAN)} conditions x {a.reps} reps of {a.max_tokens} tokens; warm prompt chain {a.chain}; hook ON; temperature 0")
        return 0
    rm = _load("r1_micro")
    rp = rm.rp
    ssh = {"1": a.ssh1, "2": a.ssh2}
    hosts_cmd = [a.ssh1.split(), a.ssh2.split()]
    msgs = rm.base_messages(a.corpus, a.chain, "contend")
    res = {"what": "contend", "chain": a.chain, "reps": a.reps, "max_tokens": a.max_tokens, "hook": "on", "conditions": []}

    def stop_all():
        out = {}
        for n in ("1", "2"):
            out[n] = rm.run_ssh(ssh[n], 'pkill -TERM -f "[c]ontender.py"; sleep 2; tail -1 ~/exo-r1-traces/contender.log 2>/dev/null', timeout=40)
        return out

    try:
        stop_all()
        rp.set_flag(hosts_cmd, a.flagdir, "HOOK", True)
        time.sleep(1.0)
        w = rp.chat_stream(a.api, a.model, msgs, 16, None, 2400)          # cold prefill of the base prompt under the production flags
        if w.get("error"):
            res["error"] = f"warm-up failed: {w['error']}"
            raise RuntimeError(res["error"])
        res["warm_ttft_s"] = round(w.get("ttft_s") or 0, 1)
        for name, prof, hosts in PLAN:
            cond = {"name": name, "profile": prof, "hosts": hosts}
            if prof:
                for n in ("1", "2"):    # empty both logs first: a Studio without a contender in this condition would otherwise report the previous condition's last line
                    rm.run_ssh(ssh[n], ": > ~/exo-r1-traces/contender.log", timeout=30)
                for n in hosts.replace("12", "1 2").split():
                    rm.run_ssh(ssh[n], f"nohup {PY} {BIN} {PROFILES[prof]} --seconds 900 > ~/exo-r1-traces/contender.log 2>&1 < /dev/null &", timeout=40)
                time.sleep(a.settle_s)
                alive = {n: rm.run_ssh(ssh[n], 'pgrep -f "[c]ontender.py" | wc -l', timeout=30).strip() for n in hosts.replace("12", "1 2").split()}
                cond["contender_alive"] = alive
                if any(v in ("", "0") for v in alive.values()):
                    cond["error"] = f"contender not running: {alive}"
            if "error" not in cond:
                reps = [rm.decode_rep(a.api, a.model, msgs, a.max_tokens, None) for _ in range(a.reps)]
                cond["reps"] = reps
                good = [r for r in reps if "ms_per_tok" in r]
                if good:
                    cond["ms_per_tok"] = round(statistics.median(r["ms_per_tok"] for r in good), 2)
                    cond["tok_s"] = round(statistics.median(r["tok_s"] for r in good), 2)
                    cond["worst_ms_per_tok"] = max(r["ms_per_tok"] for r in good)
                    cond["tokens"] = sorted({r["tokens"] for r in good})
            if prof:
                cond["contender_log"] = stop_all()
                time.sleep(a.cool_s)
            res["conditions"].append(cond)
            print(f"{name:40s} {cond.get('ms_per_tok')} ms/token  {cond.get('tok_s')} tok/s  tokens={cond.get('tokens')}  {cond.get('error', '')}", flush=True)
    except Exception as e:  # noqa: BLE001
        res.setdefault("error", repr(e))
    finally:
        stop_all()
        rp.set_flag(hosts_cmd, a.flagdir, "HOOK", False)

    idle = [c["ms_per_tok"] for c in res["conditions"] if c["profile"] is None and c.get("ms_per_tok")]
    if idle:
        res["idle_ms_per_tok"] = round(statistics.median(idle), 2)
        res["idle_spread_pct"] = round(100 * (max(idle) - min(idle)) / statistics.median(idle), 1)
        for c in res["conditions"]:
            if c.get("ms_per_tok"):
                c["x_vs_idle"] = round(c["ms_per_tok"] / res["idle_ms_per_tok"], 2)
    toks = {t for c in res["conditions"] for t in c.get("tokens", [])}
    res["deterministic_output"] = len(toks) == 1
    worst = {}
    for c in res["conditions"]:
        if c.get("profile") and c.get("x_vs_idle"):
            worst[c["profile"]] = max(worst.get(c["profile"], 0), c["x_vs_idle"])
    res["worst_x_by_profile"] = worst
    res["verdict"] = {p: ("beyond the pre-registered 2.3x line" if x > 2.3 else "within 2.3x") for p, x in worst.items()}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"idle_ms_per_tok": res.get("idle_ms_per_tok"), "idle_spread_pct": res.get("idle_spread_pct"), "deterministic_output": res["deterministic_output"],
                      "worst_x_by_profile": worst, "error": res.get("error")}))
    return 0 if not res.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
