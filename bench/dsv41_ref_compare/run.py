#!/usr/bin/env python3
"""run.py -- drive ONE arm over the benchmark tasks; resumable; one JSONL per task under results/<label>/.

  python run.py --arm hosted --label hosted1 --tasks mmlu_pro,math500 --n mmlu_pro=500,math500=200
  python run.py --arm ours   --label ours    --tasks mmlu_pro,... --n ...        (hook ON, verified from the hook-call counters)
  python run.py --arm ours_nohook --label nohook --tasks mmlu_pro --n mmlu_pro=150   (hook OFF during the run, ON again afterwards, verified)
  --smoke K    K questions per task, label gets no special treatment (use a throw-away label)
  --dry-run    build the requests, print counts + estimated lane time, send nothing

Record (one line per request): {id, task, req (everything but the messages), req_sha, resp, t}. Grading is NOT stored: analyze.py re-grades from the raw responses with the current grader code.
Pairing integrity: req_sha = sha256 over (messages, tools, gen); analyze.py refuses to pair two arms whose req_sha differ.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import client  # noqa: E402
from common import RESULTS, Request, Response, append_jsonl, read_jsonl  # noqa: E402

S1 = [os.path.expanduser("~/.hermes/bin/s1")]
S2 = ["ssh", "-o", "BatchMode=yes", "macstudio-m4-2"]
FLAGDIR = "~/exo-r1-traces"
LANE_TOK_S = 27.0                      # serialized lane throughput measured 2026-12-20 (aggregate over 1/2/4 concurrent requests)


def req_sha(req: Request) -> str:
    blob = json.dumps({"m": req.messages, "t": req.tools, "g": req.gen}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _remote(host: list, cmd: str) -> str:
    try:
        return subprocess.run(host + [cmd], capture_output=True, text=True, timeout=90).stdout
    except Exception as e:  # noqa: BLE001
        return "ERR %r" % (e,)


def hook_counts() -> dict:
    out = {}
    for n, h in (("s1", S1), ("s2", S2)):
        txt = _remote(h, 'for f in %s/hook_calls_rank*.txt; do [ -f "$f" ] && echo "$(basename $f) $(cat $f)"; done' % FLAGDIR)
        for ln in txt.splitlines():
            p = ln.split()
            if len(p) >= 2 and p[1].isdigit():
                out["%s:%s" % (n, p[0])] = int(p[1])
    return out


def set_hook(on: bool) -> None:
    for h in (S1, S2):
        _remote(h, ("touch %s/HOOK" if on else "rm -f %s/HOOK") % FLAGDIR)
    time.sleep(1.5)


def lane_build() -> dict:
    txt = _remote(S1, "cd ~/repos/exo && git log --oneline -1 | cut -c1-90; git -C mlx-lm log --oneline -1 2>/dev/null | cut -c1-90")
    lines = txt.strip().splitlines()
    return {"exo": lines[0] if lines else "?", "mlx_lm": lines[1] if len(lines) > 1 else "?"}


def hosted_show() -> dict:
    import requests
    try:
        r = requests.post("https://ollama.com/api/show", headers={"Authorization": "Bearer " + client.read_key("OLLAMA_TEAM_API_KEY")}, json={"model": client.ENDPOINTS["hosted"]["model"]}, timeout=60)
        j = r.json()
        return {"details": j.get("details"), "context_length": (j.get("model_info") or {}).get("deepseek_v41.context_length"), "show_sha": hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:16],
                "modified_at": j.get("modified_at")}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def jobs_of(reqs: list) -> list:
    """Requests sharing a prefix_group form ONE job (run in order on one worker: the first builds the cache, the rest hit it); every other request is its own job."""
    jobs, groups = [], {}
    for r in reqs:
        if r.prefix_group:
            if r.prefix_group not in groups:
                groups[r.prefix_group] = []
                jobs.append(groups[r.prefix_group])
            groups[r.prefix_group].append(r)
        else:
            jobs.append([r])
    return jobs


def run_task(arm: str, label_dir: str, name: str, n: int | None, conc: int, retry_errors: bool, smoke: int | None, dry: bool) -> dict:
    mod = importlib.import_module("tasks.%s" % name)
    reqs = mod.build(smoke if smoke else n)
    path = os.path.join(label_dir, name + ".jsonl")
    done = {}
    for rec in read_jsonl(path):
        ok = not (rec.get("resp") or {}).get("error")
        if ok or not retry_errors:
            done[rec["id"]] = rec
    todo = [r for r in reqs if r.id not in done]
    est_tokens = sum(r.cost_hint or r.gen["max_tokens"] // 3 for r in todo)
    print("[%s] %s: %d requests (%d graded items), %d done, %d to run, ~%d generated tokens%s" % (arm, name, len(reqs), sum(len(r.items) for r in reqs), len(reqs) - len(todo), len(todo), est_tokens,
          (" ~ %.0f min on the lane" % (est_tokens / LANE_TOK_S / 60)) if arm.startswith("ours") else ""), flush=True)
    if dry or not todo:
        return {"task": name, "requests": len(reqs), "todo": len(todo), "est_tokens": est_tokens}
    lock = threading.Lock()
    stats = {"done": 0, "err": 0, "t0": time.time()}

    def do_job(job: list) -> None:
        for r in job:
            resp = client.chat(arm, r)
            rec = {"id": r.id, "task": name, "req": {k: v for k, v in r.to_json().items() if k != "messages"}, "req_sha": req_sha(r), "resp": resp.to_json(), "t": round(time.time(), 1)}
            with lock:
                append_jsonl(path, rec)
                stats["done"] += 1
                stats["err"] += 1 if resp.error else 0
                if stats["done"] % 20 == 0 or stats["done"] == len(todo):
                    el = time.time() - stats["t0"]
                    print("  [%s] %s %d/%d  errors %d  %.0fs elapsed  ~%.0f min left" % (arm, name, stats["done"], len(todo), stats["err"], el, el / stats["done"] * (len(todo) - stats["done"]) / 60), flush=True)

    with ThreadPoolExecutor(max_workers=conc) as ex:
        list(ex.map(do_job, jobs_of(todo)))
    return {"task": name, "requests": len(reqs), "ran": stats["done"], "errors": stats["err"], "seconds": round(time.time() - stats["t0"], 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(client.ARM_ENDPOINT))
    ap.add_argument("--label", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--n", default="", help="task=N,task=N (questions per task; omitted = all)")
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--smoke", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sizes = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.n.split(",") if "=" in kv}
    ep = client.ENDPOINTS[client.ARM_ENDPOINT[a.arm]]
    conc = int(a.concurrency or ep["concurrency"])
    label_dir = os.path.join(RESULTS, a.label)
    os.makedirs(label_dir, exist_ok=True)
    meta_path = os.path.join(label_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"label": a.label, "arm": a.arm, "runs": []}
    run_meta = {"started": time.strftime("%F %T"), "tasks": a.tasks, "n": sizes, "concurrency": conc, "smoke": a.smoke}
    hook_mode = a.arm in ("ours", "ours_nohook")
    results = []
    try:
        if not a.dry_run:
            if a.arm.startswith("ours"):
                run_meta["lane_build"] = lane_build()
                set_hook(a.arm == "ours")
                run_meta["hook_before"] = hook_counts()
            else:
                run_meta["hosted"] = hosted_show()
        for name in [t for t in a.tasks.split(",") if t]:
            results.append(run_task(a.arm, label_dir, name, sizes.get(name), conc, a.retry_errors, a.smoke, a.dry_run))
    finally:
        if hook_mode and not a.dry_run:
            run_meta["hook_after"] = hook_counts()
            b, e = run_meta.get("hook_before", {}), run_meta["hook_after"]
            delta = {k: e.get(k, 0) - b.get(k, 0) for k in set(e) | set(b)}
            run_meta["hook_delta"] = delta
            ok = (len(delta) >= 2 and all(v > 0 for v in delta.values())) if a.arm == "ours" else all(v == 0 for v in delta.values())
            run_meta["hook_state_as_expected"] = ok
            print("hook calls during this run: %s  -> %s" % (delta, "AS EXPECTED" if ok else "*** NOT AS EXPECTED for arm %s: this run is INVALID for the comparison ***" % a.arm), flush=True)
            set_hook(True)                         # never leave the lane without its uncensor hook
        run_meta["ended"] = time.strftime("%F %T")
        run_meta["results"] = results
        meta["runs"].append(run_meta)
        if not a.dry_run:
            json.dump(meta, open(meta_path, "w"), indent=1)
    bad = hook_mode and not a.dry_run and not run_meta.get("hook_state_as_expected", True)
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
