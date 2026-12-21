#!/usr/bin/env python3
"""Streaming window: pause the Qwen4 lanes, run DeepSeek-V4.1-Flash-1214 on both Studios first all-resident (the reference) and then with the routed experts STREAMED
from NVMe through per-layer pools of N slots (EXO_DSV41_STREAM_SLOTS), compare the answers byte for byte at temperature 0, measure speed and pool statistics, restore.

Built on m0_window.py (preflight pieces, quiesce, launch, rig watcher, restore: all used unchanged, so the same backstops apply: a dead-man timer on the workstation,
a cron guard on each Studio, the rig watcher). EVERY exit path ends in r1_restore.sh. When a configuration fails to launch or to answer, the window does NOT move on at once:
it keeps the lanes paused and waits (bounded) for you to fix the code and drop a marker file:   touch <VAULT>/stream/RETRY   (same configuration again)
or   touch <VAULT>/stream/SKIP   (next one). After the wait it skips.

  stream_window.py --hard-stop HH:MM [--slots 226,188] [--no-ref] [--probes id,id] [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time

BIN = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("m0_window", f"{BIN}/m0_window.py")
mw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mw)

BRANCH = "stream/engine-20261217"
OUT = f"{mw.VAULT}/stream"
SALT = "stream"  # the same prompts in every configuration
STATS_DIR = "/Users/adam.durham/exo-r1-traces"
PROBE_IDS = ["agent1k", "agent8k", "prose1", "prose2", "agent8k_warm", "agent32k"]
CONFIG_EST_MIN = 16  # launch + smoke + probes of one configuration, for the "does it still fit" check
FIX_WAIT_MIN = 35  # how long a failed configuration may hold the lanes while the code is fixed
RESULTS: dict = {}  # tag -> summary


def log(msg: str) -> None:
    mw.log(f"[stream] {msg}")


# ------------------------------------------------------------------------------------------------ preflight
def preflight() -> bool:
    t0 = time.time()
    ok = True
    for f in (f"{mw.VAULT}/RIG_ABORT", f"{mw.VAULT}/DONE", f"{mw.VAULT}/RESTORE_FAILED", f"{OUT}/RETRY", f"{OUT}/SKIP"):
        if os.path.exists(f):
            os.remove(f)
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f"{mw.VAULT}/state.json") and not os.path.exists(f"{mw.VAULT}/state_before_stream.json"):
        os.replace(f"{mw.VAULT}/state.json", f"{mw.VAULT}/state_before_stream.json")
    for n in (1, 2):
        v = mw.on(n, "echo \"macOS $(sw_vers -productVersion), wired limit $(sysctl -n iogpu.wired_limit_mb) MB, up $(uptime | sed 's/.*up //;s/,  [0-9]* user.*//')\"")
        log(f"Studio {n}: {v}")
        fr = mw.on(n, "df -g / | awk 'NR==2{print $4}'")
        free = int(fr) if fr.strip().isdigit() else 0
        log(f"Studio {n}: {free} GiB free on /")
        if free < 12:
            log(f"Studio {n}: only {free} GiB free on /")
            ok = False
        mod = mw.on(n, "ls ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/model.safetensors.index.json ~/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-engram/model-00047-of-00048.safetensors 2>&1 | wc -l")
        if mod.strip() != "2":
            log(f"Studio {n}: model files missing ({mod!r})")
            ok = False
        rd = mw.on(n, "for d in rdma_en1 rdma_en2 rdma_en3 rdma_en4 rdma_en5; do ibv_devinfo -d $d 2>/dev/null | grep -c PORT_ACTIVE; done | paste -sd+ - | bc")
        log(f"Studio {n}: active RDMA ports = {rd}")
        if rd.strip() in ("", "0"):
            log(f"Studio {n}: no active RDMA port")
            ok = False
        mw.on(n, "mkdir -p ~/exo-r1-traces/bin && rm -f ~/exo-r1-traces/guard_fired ~/exo-r1-traces/stream_stats_rank*.json")
        mw.scp_to(n, mw.EDIT_NPZ, "exo-r1-traces/abliteration-edit.npz")
        for fn in sorted(os.listdir(f"{BIN}/remote")):
            mw.scp_to(n, f"{BIN}/remote/{fn}", f"exo-r1-traces/bin/{fn}")
        mw.on(n, "chmod +x ~/exo-r1-traces/bin/*.sh")
    rig = mw.on(2, "~/bin/studio-llm-rig-check.sh 2>&1; echo rc=$?")
    log(f"rig check Studio 2: {rig.replace(chr(10), ' ')}")
    if "rc=0" not in rig:
        log("a game rig (or a console session) is present on Studio 2: not pausing the lanes")
        ok = False
    g = mw.on(
        1,
        f"cd ~/repos/exo && git fetch -q origin && echo $(git rev-parse HEAD) $(git rev-parse origin/{BRANCH}) && /bin/bash -n start_cluster.sh && echo syntax-ok "
        "&& grep -q EXO_DSV41_STREAM_SLOTS start_cluster.sh && echo allowlist-ok && grep -q EXO_DSV41_STREAM_REPACK_DIR start_cluster.sh && grep -q EXO_STABLE_RANK_ORDER start_cluster.sh && echo repack-env-ok && grep -q EXPERTS_FACTORY mlx-lm/mlx_lm/models/deepseek_v41/exl3_build.py && echo hook-ok "
        "&& test -f resources/inference_model_cards/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw.toml && echo card-ok",
    )
    log(f"git/launcher: {g.replace(chr(10), ' | ')}")
    parts = g.split()
    if len(parts) < 3 or parts[0] != parts[1] or not all(k in g for k in ("syntax-ok", "allowlist-ok", "repack-env-ok", "hook-ok", "card-ok")):
        log(f"Studio 1 HEAD is not the pushed {BRANCH}, or the allowlist / mlx-lm hook / model card is missing")
        ok = False
    t = mw.on(
        1,
        "cd ~/repos/exo && .venv/bin/python -m pytest -m 'slow or not slow' src/exo/worker/engines/mlx/dsv41/tests/test_expert_stream.py src/exo/worker/engines/mlx/dsv41/tests/test_expert_source.py "
        "src/exo/worker/engines/mlx/dsv41/tests/test_expert_pool.py src/exo/worker/engines/mlx/dsv41/tests/test_r1_instrument.py -q -p no:cacheprovider -W ignore 2>&1 | tail -1",
        timeout=240,
    )
    log(f"streaming + instrumentation tests on Studio 1: {t}")
    if "passed" not in t or "failed" in t:
        ok = False
    for f in (mw.CORPUS, mw.TAP_CORPUS, f"{BIN}/r1_replay.py", f"{BIN}/stream_probe.py", f"{BIN}/stream_compare.py", f"{BIN}/exo_graceful_shutdown.sh"):
        if not os.path.exists(f):
            log(f"missing {f}")
            ok = False
    q = [
        mw.sh(f"curl -s -m 6 -o /dev/null -w '%{{http_code}}' http://{mw.S1_IP}:52600/v1/models", quiet=True).stdout,
        mw.on(2, "curl -s -m 6 -o /dev/null -w '%{http_code}' http://127.0.0.1:52600/v1/models"),
    ]
    log(f"Qwen4 answering before the pause: S1={q[0]} S2={q[1]}")
    return mw.done("preflight", ok, t0)


# ------------------------------------------------------------------------------------------------ one configuration
def stats_snapshot() -> dict:
    out: dict = {}
    for n in (1, 2):
        raw = mw.on(n, "f=$(ls -t ~/exo-r1-traces/stream_stats_rank*.json 2>/dev/null | head -1); [ -n \"$f\" ] && cat \"$f\"")
        try:
            out[n] = json.loads(raw) if raw else None
        except ValueError:
            out[n] = None
    return out


def stats_delta(before: dict, after: dict) -> dict:
    keys = ("calls", "hits", "misses", "first_touch", "evictions", "read_s", "write_s", "sync_s", "bytes_read", "prefill_calls", "prefill_experts", "prefill_copied", "prefill_read", "prefill_read_s", "prefill_write_s")
    res: dict = {}
    for n in (1, 2):
        b, a = before.get(n), after.get(n)
        if not a:
            continue
        d = {k: (a.get(k, 0) - (b.get(k, 0) if b else 0)) for k in keys}
        d["miss_rate"] = d["misses"] / max(1, d["hits"] + d["misses"])
        res[n] = d
    return res


def check_hook() -> bool:
    for n in (1, 2):
        mw.on(n, f"rm -f {mw.TD}/hook_calls_rank*.txt")
    mw.flag(True, "HOOK")
    time.sleep(1.0)
    p = mw.ping()
    time.sleep(0.5)
    mw.flag(False, "HOOK")
    counts: dict = {}
    for n in (1, 2):
        for ln in mw.on(n, f"cd {mw.TD} && for f in hook_calls_rank*.txt; do [ -f \"$f\" ] && echo \"$f $(cat $f)\"; done").splitlines():
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                counts[parts[0]] = int(parts[1])
    ok = p.returncode == 0 and len(counts) == 2 and all(v >= 1 for v in counts.values())
    log(f"hook check: ping rc={p.returncode}, applied calls {counts} -> {'ok' if ok else 'NOT PROVEN'}")
    return ok


def collect_logs(out: str, tag: str) -> None:
    for n in (1, 2):
        txt = mw.on(n, "grep -a -E 'STREAMING|stream pools|DSV41|Traceback|Error|error|Killed|OOM|memory' ~/exo.log | tail -80 | cut -c1-300", timeout=60)
        with open(f"{out}/exo_s{n}_excerpt.log", "w") as f:
            f.write(txt + "\n")
        tail = mw.on(n, "tail -120 ~/exo.log | cut -c1-300", timeout=60)
        with open(f"{out}/exo_s{n}_tail.log", "w") as f:
            f.write(tail + "\n")


def memory_note() -> dict:
    res = {}
    for n in (1, 2):
        res[n] = mw.on(n, "echo \"$(sysctl -n vm.swapusage | sed 's/  */ /g') | free+inactive GiB $(vm_stat | awk '/page size of/{ps=$8} /^Pages free/{f=$3} /^Pages inactive/{i=$3} END{printf \"%.0f\", (f+i)*ps/1073741824}')\"")
    return res


def ballast_start(gib: float) -> bool:
    """Hold ``gib`` GiB of wired GPU memory on both Studios (a Qwen4 lane's footprint) while the configuration runs."""
    ok = True
    for n in (1, 2):
        mw.scp_to(n, f"{BIN}/remote/ballast.py", "exo-r1-traces/bin/ballast.py")
        mw.on(n, "pkill -f '[b]allast.py' 2>/dev/null; true")
        mw.on(n, f"cd ~ && (nohup ~/repos/exo/.venv/bin/python ~/exo-r1-traces/bin/ballast.py {gib} > ~/exo-r1-traces/ballast.out 2>&1 < /dev/null &)")
    for n in (1, 2):
        for _ in range(60):
            out = mw.on(n, "cat ~/exo-r1-traces/ballast.out 2>/dev/null | tail -1")
            if out.startswith("BALLAST"):
                log(f"Studio {n}: {out}")
                break
            time.sleep(2)
        else:
            log(f"Studio {n}: the ballast did not come up")
            ok = False
    return ok


def ballast_stop() -> None:
    for n in (1, 2):
        mw.on(n, "pkill -f '[b]allast.py' 2>/dev/null; rm -f ~/exo-r1-traces/ballast.out; true")


def run_config(tag: str, slots: int | None, attempt: int, probes: list[str], extra_env: tuple[str, ...] = (), ref: str = "R0") -> bool:
    label = tag if attempt == 1 else f"{tag}_try{attempt}"
    out = f"{OUT}/{label}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    mw.abort_check()
    for n in (1, 2):
        mw.on(n, f"rm -f {STATS_DIR}/stream_stats_rank*.json")
    ballast = next((float(e.split("=", 1)[1]) for e in extra_env if e.startswith("BALLAST=")), 0.0)
    extra_env = tuple(e for e in extra_env if not e.startswith("BALLAST="))
    env = [f"EXO_DSV41_STREAM_STATS_DIR={STATS_DIR}", *extra_env]
    if os.environ.get("R1_BESIDE") == "1" and not any(e.startswith("EXO_RECLAIM_CHECK=") for e in env):
        env.append("EXO_RECLAIM_CHECK=0")  # the Qwen4 lanes stay resident: the launcher's "wired+compressor <= 25 GB after the kill" wait could only stall it for 3 minutes
    if slots:
        env.append(f"EXO_DSV41_STREAM_SLOTS={slots}")
    log(f"=== configuration {label}: {'resident' if not slots else f'streamed experts, {slots} slots per layer'}{' ' + ' '.join(extra_env) if extra_env else ''} ({mw.minutes_left():.0f} min to the hard stop) ===")
    ballast_stop()
    if ballast and not ballast_start(ballast):
        RESULTS[label] = {"status": "ballast-failed"}
        ballast_stop()
        return False
    rc = mw.p_launch("B" + label, *env, launch_timeout="900")
    collect_logs(out, label)
    if rc not in (0, 8):
        log(f"{label}: launch failed (rc={rc}); logs in {out}")
        RESULTS[label] = {"status": "launch-failed", "rc": rc}
        return False
    pr = mw.ping()
    if pr.returncode != 0:
        log(f"{label}: the lane does not answer a generation")
        collect_logs(out, label)
        RESULTS[label] = {"status": "ping-failed"}
        return False
    hook_ok = check_hook()
    if any(e.startswith("EXO_DSV41_STREAM_REPACK_DIR=") for e in env):
        for n in (1, 2):
            line = mw.on(n, "grep -a 'expert repack' ~/exo.log | tail -1 | cut -c1-280; grep -a -o 'rank [01]/2' ~/exo.log | tail -1")
            log(f"{label}: Studio {n} repack: {line.strip().replace(chr(10), ' | ') or 'NO REPACK LINE IN THE LOG'}")
    if slots:
        time.sleep(6)
        snap1 = stats_snapshot()
        log(f"{label}: pools after the smoke: " + ", ".join(f"S{n}: {s and (s.get('layers'), s.get('slots_per_layer'), s.get('calls'))}" for n, s in snap1.items()))
        if not all(snap1.get(n) for n in (1, 2)):
            log(f"{label}: WARNING no pool statistics file on at least one Studio (is streaming really on?)")
    mw.flag(True, "HOOK")
    per_probe: dict = {}
    failed = False
    try:
        for pid in probes:
            mw.abort_check()
            before = stats_snapshot() if slots else {}
            stop_at = (mw.HARD_STOP + dt.timedelta(minutes=14)).timestamp()
            cmd = ["python3", f"{BIN}/stream_probe.py", "--api", mw.API, "--model", mw.MODEL, "--out", out, "--label", label, "--salt", SALT, "--only", pid, "--timeout", "1500", "--stop-at", str(stop_at)]
            with open(f"{out}/probe.log", "a") as lf:
                prc = subprocess.run(cmd, stderr=lf, stdout=subprocess.DEVNULL, timeout=3600).returncode
            if slots:
                time.sleep(6)
                per_probe[pid] = stats_delta(before, stats_snapshot())
            if prc != 0:
                log(f"{label}: probe {pid} failed (rc={prc})")
                failed = True
                break
    finally:
        mw.flag(False, "HOOK")
    with open(f"{out}/pool_stats.json", "w") as f:
        json.dump(per_probe, f, indent=1)
    final = stats_snapshot() if slots else {}
    for n, st in final.items():
        rp = (st or {}).get("repack")
        if rp:
            log(f"{label}: Studio {n} repack served {rp.get('reads')} reads / {rp.get('bytes_read', 0) / 2**30:.1f} GiB from {rp.get('layers')} layers (refused: {rp.get('refused') or 'none'}; problem: {rp.get('problem') or 'none'})")
    with open(f"{out}/pool_stats_final.json", "w") as f:
        json.dump(final, f)
    mem = memory_note()
    ballast_stop()
    collect_logs(out, label)
    cmp_rc = None
    if slots and os.path.exists(f"{OUT}/{ref}/results.jsonl"):
        p = subprocess.run(["python3", f"{BIN}/stream_compare.py", f"{OUT}/{ref}", out, "--json", f"{out}/compare.json"], capture_output=True, text=True)
        cmp_rc = p.returncode
        with open(f"{out}/compare.txt", "w") as f:
            f.write(p.stdout)
        for ln in p.stdout.splitlines()[-14:]:
            log(f"   {ln[:230]}")
    mismatch = cmp_rc == 1  # the streamed answers differ from the resident ones: that is a defect, not a result
    status = "failed-probe" if failed else (f"MISMATCH-vs-{ref}" if mismatch else "ok")
    RESULTS[label] = {"status": status, "minutes": round((time.time() - t0) / 60, 1), "hook_ok": hook_ok, "compare_rc": cmp_rc, "memory": mem}
    mw.STATE.setdefault("stream", {})[label] = RESULTS[label]
    mw.save_state()
    log(f"{label}: {status} in {RESULTS[label]['minutes']} min; compare rc={cmp_rc}; memory {mem}")
    return not failed and not mismatch


def wait_fix(label: str) -> str:
    """Hold the paused lanes while the code is fixed; returns 'retry' or 'skip'."""
    deadline = min(time.time() + FIX_WAIT_MIN * 60, (mw.HARD_STOP - dt.timedelta(minutes=8)).timestamp())
    log(f"{label} FAILED: keeping the lanes paused up to {FIX_WAIT_MIN} min. Fix, push, fast-forward Studio 1, then  touch {OUT}/RETRY  (or touch {OUT}/SKIP)")
    while time.time() < deadline:
        for name in ("RETRY", "SKIP"):
            f = f"{OUT}/{name}"
            if os.path.exists(f):
                os.remove(f)
                return name.lower()
        time.sleep(10)
        mw.abort_check()
    log(f"{label}: no marker within the wait: skipping")
    return "skip"


# ------------------------------------------------------------------------------------------------ report
def write_report(name: str = "STREAM_RESULT.md") -> None:
    lines = ["# Streaming window result", "", f"window finished {time.strftime('%F %T')}; branch {BRANCH}", ""]
    for label, r in RESULTS.items():
        lines.append(f"## {label}: {r.get('status')}")
        d = f"{OUT}/{label}"
        if os.path.exists(f"{d}/compare.txt"):
            lines += ["```", open(f"{d}/compare.txt").read().rstrip(), "```"]
        elif os.path.exists(f"{d}/results.jsonl"):
            lines.append("```")
            for ln in open(f"{d}/results.jsonl"):
                x = json.loads(ln)
                lines.append(f"{x['id']:14} prompt {x.get('prompt_tokens')} ttft {x.get('ttft_s') and round(x['ttft_s'], 1)} s prefill {x.get('prefill_tps') and round(x['prefill_tps'])} tok/s decode {x.get('decode_tps') and round(x['decode_tps'], 1)} (late {x.get('decode_tps_late') and round(x['decode_tps_late'], 1)}) out {x.get('completion_tokens')}")
            lines.append("```")
        ps = f"{d}/pool_stats.json"
        if os.path.exists(ps):
            data = json.load(open(ps))
            if data:
                lines += ["", "pool statistics per probe (Studio 1 | Studio 2): decode miss rate, GiB read, read/write/sync seconds, prefill fills copied/read", "```"]
                for pid, per in data.items():
                    cells = []
                    for n in ("1", "2"):
                        s = per.get(n)
                        cells.append("-" if not s else f"miss {s['miss_rate']:.3f} {s['bytes_read'] / 2**30:.1f}GiB r{s['read_s']:.1f} w{s['write_s']:.1f} s{s['sync_s']:.1f} fills {s['prefill_copied']}/{s['prefill_read']}")
                    lines.append(f"{pid:14} " + " | ".join(cells))
                lines.append("```")
        lines.append(f"memory after: {r.get('memory')}")
        lines.append("")
    with open(f"{OUT}/{name}", "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"report: {OUT}/{name}")


def finish_beside() -> None:
    """--beside: the lanes were never paused; stop the cluster lane (and any ballast) and check the Qwen4 lanes still answer."""
    ballast_stop()
    for n in (1, 2):
        out = mw.on(n, "bash ~/exo-r1-traces/bin/exo_graceful_shutdown.sh 20 2>&1 | tail -2; rm -f ~/exo-r1-traces/ENABLE ~/exo-r1-traces/HOOK; true", timeout=120)
        log(f"Studio {n}: cluster lane stopped: {out.replace(chr(10), ' | ')[:200]}")
    time.sleep(3)
    q = [mw.sh(f"curl -s -m 6 -o /dev/null -w '%{{http_code}}' http://{mw.S1_IP}:52600/v1/models", quiet=True).stdout, mw.on(2, "curl -s -m 6 -o /dev/null -w '%{http_code}' http://127.0.0.1:52600/v1/models")]
    log(f"Qwen4 after the run: S1={q[0]} S2={q[1]}")
    mw.STATE["qwen4_after"] = q


# ------------------------------------------------------------------------------------------------ main
def parse_configs(spec: str) -> list[tuple[str, int | None, tuple[str, ...], str, tuple[str, ...]]]:
    """``TAG=SLOTS[@REF][:ENV=VAL[:ENV=VAL...]][#probe+probe]`` entries separated by commas; SLOTS 0 is the resident lane, REF the configuration the answers are compared with (default R0), the probes after # replace the default list for that configuration."""
    out = []
    for item in filter(None, (x.strip() for x in spec.split(","))):
        item, _, plist = item.partition("#")
        head, *envs = item.split(":")
        tag, _, rest = head.partition("=")
        slots_s, _, ref = rest.partition("@")
        slots = int(slots_s) or None
        out.append((tag, slots, tuple(envs), ref or "R0", tuple(x for x in plist.split("+") if x)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard-stop", required=True, help="local HH:MM after which no new configuration starts (the restore always runs, except with --adopt)")
    ap.add_argument("--slots", default="226,188", help="comma list of slots per layer for the streamed configurations, in order")
    ap.add_argument("--configs", default="", help="explicit configuration list, e.g. 'R0=0,S270=270@R0:EXO_PREFILL_STEP_SIZE=8192' (replaces --slots / the reference)")
    ap.add_argument("--no-ref", action="store_true", help="skip the resident reference (an earlier run's R0 results are reused)")
    ap.add_argument("--probes", default=",".join(PROBE_IDS))
    ap.add_argument("--salt", default="stream", help="prompt nonce: the same salt = the same prompts (and a parked KV may be reused); a new one forces cold prefills but the answers no longer match the reference")
    ap.add_argument("--beside", action="store_true", help="the Qwen4 lanes stay UP: no quiesce, no restore; the cluster lane is started next to them and stopped at the end")
    ap.add_argument("--adopt", action="store_true", help="the lanes are ALREADY paused by another window (it holds the restore): no preflight, no quiesce, no restore")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    global SALT
    SALT = a.salt
    os.environ["R1_BRANCH"] = BRANCH
    if a.beside:
        os.environ["R1_BESIDE"] = "1"
    mw.ONLY, mw.SKIP = set(), set()
    h, m = map(int, a.hard_stop.split(":"))
    now = dt.datetime.now()
    mw.HARD_STOP = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if mw.HARD_STOP <= now:
        mw.HARD_STOP += dt.timedelta(days=1)
    probes = [p for p in a.probes.split(",") if p]
    if a.configs:
        configs = parse_configs(a.configs)
    else:
        configs = [("R0", None, (), "R0", ())] * (not a.no_ref) + [(f"S{n}", int(n), (), "R0", ()) for n in a.slots.split(",") if n]
    log(f"streaming window start{' (ADOPTING an existing pause)' if a.adopt else ''}; hard stop {mw.HARD_STOP:%F %H:%M}; configurations {[c[0] for c in configs]}; probes {probes}")
    if a.dry_run:
        log("dry run: nothing executed")
        return 0

    def bail(sig, _frm):
        log(f"signal {sig}: {'exiting (the window that holds the pause restores)' if a.adopt else 'restoring and exiting'}")
        if not a.adopt:
            mw.restore(f"signal {sig}")
        sys.exit(130)

    signal.signal(signal.SIGTERM, bail)
    signal.signal(signal.SIGINT, bail)
    rc = 0
    try:
        if a.adopt:
            held = [mw.on(n, "ls ~/.exo | grep -c hold-local-llm") for n in (1, 2)]
            guards = [mw.on(n, "crontab -l | grep -c R1-LOCAL-GUARD") for n in (1, 2)]
            log(f"ADOPT: holds S1={held[0]} S2={held[1]}, guard cron lines S1={guards[0]} S2={guards[1]}")
            if held != ["1", "1"] or guards != ["1", "1"]:
                log("ADOPT refused: the pause is not in place on both Studios")
                return 2
            os.makedirs(OUT, exist_ok=True)
        else:
            if not preflight():
                log("preflight failed: nothing was paused or changed")
                return 2
            if a.beside:
                log("BESIDE: the Qwen4 lanes stay up; nothing is paused (a rig watcher stops only the cluster lane)")
                mw.RIGWATCH = subprocess.Popen(["bash", f"{BIN}/r1_rigwatch_beside.sh"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                mw.TOUCHED = True
                if not mw.p_quiesce():
                    raise RuntimeError("quiesce failed")
                mw.RIGWATCH = subprocess.Popen(["bash", f"{BIN}/r1_rigwatch.sh"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for tag, slots, extra_env, ref, only in configs:
            if mw.minutes_left() < CONFIG_EST_MIN and RESULTS:
                log(f"{tag}: skipped, {mw.minutes_left():.0f} min left before the hard stop and it needs ~{CONFIG_EST_MIN}")
                continue
            attempt = 0
            while True:
                attempt += 1
                ok = run_config(tag, slots, attempt, list(only) or probes, extra_env, ref)
                if ok:
                    break
                if attempt >= 4 or mw.minutes_left() < 25:
                    log(f"{tag}: not retrying (attempt {attempt}, {mw.minutes_left():.0f} min left)")
                    break
                if wait_fix(tag if attempt == 1 else f"{tag}_try{attempt}") != "retry":
                    break
    except mw.Abort as e:
        log(f"ABORT: {e}")
        mw.STATE["abort"] = str(e)
        rc = 3
    except Exception as e:  # noqa: BLE001
        log(f"EXCEPTION: {e!r}")
        mw.STATE["exception"] = repr(e)
        rc = 1
    finally:
        if a.beside:
            finish_beside()
        elif not a.adopt:
            mw.restore("end of streaming window")
        mw.STATE["finished"] = time.strftime("%F %T")
        mw.save_state()
        try:
            write_report("STREAM_RESULT.md" if not a.adopt else f"STREAM_RESULT_adopt_{time.strftime('%H%M')}.md")
        except Exception as e:  # noqa: BLE001
            log(f"report failed: {e!r}")
        if mw.TOUCHED and not a.adopt:
            with open(f"{mw.VAULT}/DONE", "w") as f:
                f.write(f"{time.strftime('%F %T')} stream rc={rc} restore_rc={mw.STATE.get('restore_rc')}\n")
        log(f"streaming window finished{' (adopted pause left to its owner)' if a.adopt else f'; restore rc={mw.STATE.get(chr(114) + chr(101) + chr(115) + chr(116) + chr(111) + chr(114) + chr(101) + chr(95) + chr(114) + chr(99))}'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
