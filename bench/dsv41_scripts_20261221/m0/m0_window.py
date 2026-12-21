#!/usr/bin/env python3
"""M0 window orchestrator (derived from r1_window.py): pause the Qwen4 lanes, run DeepSeek-V4.1-Flash-1214 (LibertAI EXL3 rev 2) on both Studios,
measure, restore.

Phases run in order of value; optional ones are skipped when they would not finish before --hard-stop.
EVERY exit path (success, failure, SIGTERM, SIGINT) ends in r1_restore.sh. Two independent backstops exist: a dead-man timer on
the workstation, and a cron guard on each Studio that restores its own Studio when the hold outlives its limit (or, on Studio 2,
when a game rig appears). The Qwen4 lanes are never left stopped on purpose.

  r1_window.py [--hard-stop HH:MM] [--only a,b] [--skip a,b] [--dry-run] [--no-battery]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import signal
import statistics
import subprocess
import sys
import time

BIN = os.path.dirname(os.path.abspath(__file__))
VAULT = "/mnt/vault/dsv41-1214-m0/window"
R1_VAULT = "/mnt/vault/dsv41-1214-4bit/r1"   # the R1 corpus stays where it is
CORPUS = f"{R1_VAULT}/corpus/corpus.jsonl"
TAP_CORPUS = f"{VAULT}/tap_corpus.jsonl"
S1_IP = "192.168.86.77"
API = f"http://{S1_IP}:52415"
MODEL = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
HOME = os.path.expanduser("~")
SSH1 = f"ssh -o BatchMode=yes -o ConnectTimeout=10 -o HostKeyAlias=macstudio-m4-1 -o IdentitiesOnly=yes -i {HOME}/.ssh/id_mac_fleet adam.durham@{S1_IP}"
SSH2 = "ssh -o BatchMode=yes -o ConnectTimeout=10 macstudio-m4-2"
EDIT_NPZ = f"{BIN}/piecrust_edit.npz"
TD = "/Users/adam.durham/exo-r1-traces"   # trace/flag dir on the Studios
REQ_TIMEOUT = 1200                        # seconds per request (a cold 100K prefill is ~7 min)
HOLD_GRACE_MIN = 55                       # the Studio-local guard fires this long after the hard stop
DEADMAN_GRACE_MIN = 35                    # (the workstation dead-man timer is set to hard stop + this, outside this script)

STATE: dict = {"phases": {}, "trace_ok": None, "hook_ok": None, "started": time.strftime("%F %T")}
HARD_STOP: dt.datetime
RIGWATCH: subprocess.Popen | None = None
TOUCHED = False   # True once the first hold could exist; before that there is nothing to restore
ONLY: set[str] = set()
SKIP: set[str] = set()


class Abort(Exception):
    pass


def log(msg: str) -> None:
    os.makedirs(VAULT, exist_ok=True)
    line = f"{time.strftime('%F %T')} [window] {msg}"
    print(line, flush=True)
    with open(f"{VAULT}/window.log", "a") as f:
        f.write(line + "\n")


def save_state() -> None:
    with open(f"{VAULT}/state.json", "w") as f:
        json.dump(STATE, f, indent=1)


def sh(cmd, timeout: float | None = None, quiet: bool = False) -> subprocess.CompletedProcess:
    args = ["bash", "-c", cmd] if isinstance(cmd, str) else cmd
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if not quiet and p.stdout.strip():
        for ln in p.stdout.strip().splitlines()[-12:]:
            log(f"   {ln[:200]}")
    return p


S1_TO_S2_TB = ("ssh -i ~/.ssh/id_ed25519_exo_automation -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15 "
               "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR 192.168.201.2")


def on(n: int, cmd: str, timeout: float = 90) -> str:
    """Run a shell command on Studio n and return its stdout. Studio 2 is reached over Tailscale (a relayed path that timed out twice on
    2026-12-15); when that fails at the ssh level (rc 255 / timeout) the same command is retried through Studio 1 over the Thunderbolt bridge."""
    base = SSH1 if n == 1 else SSH2
    try:
        p = subprocess.run(base.split() + [cmd], capture_output=True, text=True, timeout=timeout)
        if n == 1 or p.returncode != 255:
            return p.stdout.strip()
    except subprocess.TimeoutExpired:
        if n == 1:
            return ""
    import base64
    b64 = base64.b64encode(cmd.encode()).decode()
    try:
        p = subprocess.run(SSH1.split() + [f"{S1_TO_S2_TB} 'echo {b64} | base64 -d | bash'"], capture_output=True, text=True, timeout=timeout)
        return p.stdout.strip()
    except subprocess.TimeoutExpired:
        return ""


def scp_to(n: int, local: str, remote: str) -> None:
    opts = ["-o", "HostKeyAlias=macstudio-m4-1", "-o", "IdentitiesOnly=yes", "-i", f"{HOME}/.ssh/id_mac_fleet"] if n == 1 else []
    host = f"adam.durham@{S1_IP}" if n == 1 else "macstudio-m4-2"
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *opts, local, f"{host}:{remote}"], check=False, timeout=120)


def scp_from(n: int, remote: str, local: str) -> bool:
    opts = ["-o", "HostKeyAlias=macstudio-m4-1", "-o", "IdentitiesOnly=yes", "-i", f"{HOME}/.ssh/id_mac_fleet"] if n == 1 else []
    host = f"adam.durham@{S1_IP}" if n == 1 else "macstudio-m4-2"
    return subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *opts, f"{host}:{remote}", local], check=False, timeout=600).returncode == 0


def minutes_left() -> float:
    return (HARD_STOP - dt.datetime.now()).total_seconds() / 60


def abort_check() -> None:
    """A game rig on Studio 2 (rig watcher or the Studio-local guard) means the lanes are already being restored: stop orchestrating."""
    if os.path.exists(f"{VAULT}/RIG_ABORT"):
        raise Abort("RIG_ABORT marker: a game rig appeared on Studio 2 and the lanes were restored")
    if TOUCHED:
        for n in (1, 2):
            fired = on(n, f"cat {TD}/guard_fired 2>/dev/null")
            if fired:
                raise Abort(f"the Studio {n} local guard fired ({fired}); the Studio was restored")


def phase(name: str, est_min: float, optional: bool = False) -> bool:
    if ONLY and name not in ONLY and not (name.startswith("tap") and "tap" in ONLY):   # --only tap selects tapA, tapP, tapL, tapB, tapC, tapD
        return False
    if name in SKIP:
        log(f"phase {name}: skipped (--skip)")
        return False
    abort_check()
    if optional and minutes_left() < est_min:
        log(f"phase {name}: skipped, {minutes_left():.0f} min left before the hard stop and it needs ~{est_min:.0f}")
        STATE["phases"][name] = {"status": "skipped-time"}
        save_state()
        return False
    log(f"=== phase {name} (est {est_min:.0f} min, {minutes_left():.0f} min to hard stop) ===")
    return True


def done(name: str, ok: bool, t0: float, **extra) -> bool:
    STATE["phases"][name] = {"status": "ok" if ok else "FAILED", "minutes": round((time.time() - t0) / 60, 1), **extra}
    save_state()
    log(f"=== phase {name}: {'ok' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min ===")
    return ok


def load_sim():
    spec = importlib.util.spec_from_file_location("r1_sim", f"{BIN}/r1_sim.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ phases
def p_preflight() -> bool:
    t0 = time.time()
    ok = True
    for f in (f"{VAULT}/RIG_ABORT", f"{VAULT}/DONE", f"{VAULT}/RESTORE_FAILED"):
        if os.path.exists(f):
            os.remove(f)
    for n in (1, 2):
        v = on(n, "echo \"macOS $(sw_vers -productVersion), wired limit $(sysctl -n iogpu.wired_limit_mb) MB, up $(uptime | sed 's/.*up //;s/,  [0-9]* user.*//')\"")
        log(f"Studio {n}: {v}")
        fr = on(n, "df -g / | awk 'NR==2{print $4}'")
        free = int(fr) if fr.strip().isdigit() else 0
        log(f"Studio {n}: {free} GiB free on /")
        if free < 12:
            log(f"Studio {n}: only {free} GiB free on /"); ok = False
        mod = on(n, "ls ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/model.safetensors.index.json ~/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-engram/model-00047-of-00048.safetensors 2>&1 | wc -l")
        if mod.strip() != "2":
            log(f"Studio {n}: model files missing ({mod!r})"); ok = False
        rd = on(n, "for d in rdma_en1 rdma_en2 rdma_en3 rdma_en4 rdma_en5; do ibv_devinfo -d $d 2>/dev/null | grep -c PORT_ACTIVE; done | paste -sd+ - | bc")
        log(f"Studio {n}: active RDMA ports = {rd}")
        if rd.strip() in ("", "0"):
            log(f"Studio {n}: no active RDMA port"); ok = False
        on(n, "mkdir -p ~/exo-r1-traces/bin && rm -f ~/exo-r1-traces/guard_fired")
        scp_to(n, EDIT_NPZ, "exo-r1-traces/abliteration-edit.npz")
        for fn in sorted(os.listdir(f"{BIN}/remote")):
            scp_to(n, f"{BIN}/remote/{fn}", f"exo-r1-traces/bin/{fn}")
        on(n, "chmod +x ~/exo-r1-traces/bin/*.sh")
        # an exo checkout that differs between the Studios would be overwritten by the launcher anyway; say so
        log(f"Studio {n}: exo checkout {on(n, 'cd ~/repos/exo && echo $(git rev-parse --short HEAD) $(git branch --show-current)')}")
    rig = on(2, "~/bin/studio-llm-rig-check.sh 2>&1; echo rc=$?")
    log(f"rig check Studio 2: {rig.replace(chr(10), ' ')}")
    if "rc=0" not in rig:
        log("a game rig (or a console session) is present on Studio 2: not pausing the lanes"); ok = False
    g = on(1, "cd ~/repos/exo && git fetch -q origin && echo $(git rev-parse HEAD) $(git rev-parse origin/m0/tap-20261216) && /bin/bash -n start_cluster.sh && echo syntax-ok && test -f resources/inference_model_cards/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw.toml && echo card-ok")
    log(f"git/launcher: {g.replace(chr(10), ' | ')}")
    parts = g.split()
    if len(parts) < 3 or parts[0] != parts[1] or "syntax-ok" not in g or "card-ok" not in g:
        log("Studio 1 HEAD is not the pushed M0 branch, or the 1214 model card is missing"); ok = False
    dry = on(1, "~/exo-r1-traces/bin/presync_s2.sh --dry-run 2>&1 | grep -E 'Number of files transferred|Total transferred file size'", timeout=180)
    log(f"launcher's sync to Studio 2 would still send: {dry.replace(chr(10), ' | ')}")
    t = on(1, "cd ~/repos/exo && .venv/bin/python -m pytest src/exo/worker/engines/mlx/dsv41/tests/test_r1_instrument.py -q 2>&1 | tail -1")
    log(f"instrumentation unit tests on Studio 1: {t}")
    if "passed" not in t or "failed" in t:
        ok = False
    for f in (CORPUS, f"{BIN}/r1_replay.py", f"{BIN}/m0_refusal.py", f"{BIN}/m0_contend.py", f"{BIN}/remote/contender.py", f"{BIN}/remote/tap_check.py", f"{BIN}/exo_graceful_shutdown.sh", *([TAP_CORPUS] if "tap" in ONLY else [])):
        if not os.path.exists(f):
            log(f"missing {f}"); ok = False
    q = [sh(f"curl -s -m 6 -o /dev/null -w '%{{http_code}}' http://{S1_IP}:52600/v1/models", quiet=True).stdout,
         on(2, "curl -s -m 6 -o /dev/null -w '%{http_code}' http://127.0.0.1:52600/v1/models")]
    log(f"Qwen4 answering before the pause: S1={q[0]} S2={q[1]}")
    return done("preflight", ok, t0)


def p_quiesce() -> bool:
    t0 = time.time()
    maxage = int((HARD_STOP + dt.timedelta(minutes=HOLD_GRACE_MIN) - dt.datetime.now()).total_seconds())
    rc = sh(f"bash {BIN}/r1_quiesce.sh {maxage}", timeout=1500, quiet=True).returncode
    return done("quiesce", rc == 0, t0, local_guard_hold_limit_s=maxage)


def p_launch(tag: str, *env: str, launch_timeout: str = "") -> int:
    global API
    t0 = time.time()
    if os.path.exists(f"{VAULT}/api_url"):
        os.remove(f"{VAULT}/api_url")
    if os.path.exists(f"{VAULT}/channel_{tag}"):
        os.remove(f"{VAULT}/channel_{tag}")
    cmd = [f"{BIN}/r1_launch.sh", tag, *env]
    if launch_timeout:
        cmd = ["env", f"LAUNCH_TIMEOUT={launch_timeout}"] + cmd   # per control channel; r1_launch.sh may try two
    p = sh(cmd, timeout=3000, quiet=True)
    if p.returncode in (0, 8) and os.path.exists(f"{VAULT}/api_url"):
        API = open(f"{VAULT}/api_url").read().strip() or API   # the address the launch script found answering
        log(f"using the exo API at {API}")
    done(f"launch-{tag}", p.returncode in (0, 8), t0, rc=p.returncode, api=API)
    return p.returncode


def launch_with_retry(tag: str, *env: str, launch_timeout: str = "") -> bool:
    rc = p_launch(tag, *env, launch_timeout=launch_timeout)
    if rc in (0, 8):
        return True
    if minutes_left() < 30:
        log(f"launch {tag} failed (rc={rc}) and only {minutes_left():.0f} min remain: no instrumentation-off retry")
        return False
    log(f"launch {tag} failed (rc={rc}); one retry with the instrumentation OFF, to tell an instrumentation fault from a launcher fault")
    rc2 = p_launch(tag + "-noinstr", "EXO_ROUTER_TRACE=0", "EXO_UNCENSOR_HOOK=", *env, "EXO_TAP=0", launch_timeout=launch_timeout)
    if rc2 in (0, 8):
        STATE["instrumentation_blocks_boot"] = True
        log("the lane boots without the instrumentation: trace/hook phases are skipped, baselines continue")
        return True
    return False


def flag(on_: bool, name: str) -> None:
    for n in (1, 2):
        on(n, f"mkdir -p {TD} && touch {TD}/{name}" if on_ else f"rm -f {TD}/{name}")


def ping() -> subprocess.CompletedProcess:
    return sh(f"python3 {BIN}/r1_ping.py {API} {MODEL}", timeout=400)


def check_trace_files() -> tuple[bool, dict]:
    """After a traced ping: both ranks wrote identical bytes, and the records parse into complete 40-layer passes."""
    info: dict = {}
    where: dict = {}
    for n in (1, 2):
        for ln in on(n, f"cd {TD} && for f in trace_rank*.bin; do [ -f \"$f\" ] && echo \"$f $(stat -f %z $f) $(shasum -a 256 $f | cut -c1-16)\"; done").splitlines():
            parts = ln.split()
            if len(parts) == 3 and parts[1].isdigit():
                where[parts[0]] = (n, int(parts[1]), parts[2])
    info["files"] = {k: v[1:] for k, v in where.items()}
    if set(where) != {"trace_rank0.bin", "trace_rank1.bin"}:
        info["problem"] = f"expected both rank files, found {sorted(where)}"
        return False, info
    (n0, s0, h0), (_n1, s1, h1) = where["trace_rank0.bin"], where["trace_rank1.bin"]
    if s0 == 0 or s0 != s1 or h0 != h1:
        info["problem"] = f"rank files differ or are empty: {s0}/{s1} bytes, digests {h0}/{h1}"
        return False, info
    tmp = "/tmp/r1_smoke_rank0.bin"
    if not scp_from(n0, f"exo-r1-traces/trace_rank0.bin", tmp):
        info["problem"] = "could not copy the rank-0 trace file"
        return False, info
    sim = load_sim()
    buf = open(tmp, "rb").read()
    recs = list(sim.parse_records(buf))
    main_recs = [r for r in recs if r[0] == 1]
    passes = sim.passes_from_records(iter(recs), 40)
    info.update({"records": len(recs), "main_records": len(main_recs), "passes": len(passes),
                 "first_pass_ntok": passes[0]["ntok"] if passes else None, "draft_records": len(recs) - len(main_recs)})
    if not passes or len(main_recs) != 40 * len(passes):
        info["problem"] = f"{len(main_recs)} main-layer records is not 40 x {len(passes)} passes (some layer did not record)"
        return False, info
    if len(passes) < 2 or passes[0]["ntok"] < 3:
        info["problem"] = "expected a prefill pass followed by decode passes"
        return False, info
    return True, info


def p_smoke(tag: str) -> bool:
    t0 = time.time()
    # right after a launch the rank files are empty (r1_launch.sh moved the previous pass's files aside before starting)
    flag(True, "ENABLE")
    time.sleep(1.0)
    p1 = ping()
    time.sleep(1.0)
    flag(False, "ENABLE")
    usage_ok = "usage=True" in (p1.stdout or "")
    trace_ok, info = check_trace_files() if p1.returncode == 0 else (False, {"problem": "ping failed"})
    for n in (1, 2):
        on(n, f"rm -f {TD}/hook_calls_rank*.txt")
    flag(True, "HOOK")
    time.sleep(1.0)
    p2 = ping()
    time.sleep(0.5)
    flag(False, "HOOK")
    # a hook that never ran would look free in the cost test: both ranks must have counted applied calls
    counts = {}
    for n in (1, 2):
        for ln in on(n, f"cd {TD} && for f in hook_calls_rank*.txt; do [ -f \"$f\" ] && echo \"$f $(cat $f)\"; done").splitlines():
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                counts[parts[0]] = int(parts[1])
    hook_ran = len(counts) == 2 and all(v >= 1 for v in counts.values())
    hook_ok = p2.returncode == 0 and hook_ran
    if not hook_ran:
        log(f"WARN: the refusal-edit hook did not count any applied call on both ranks ({counts}); its cost test would read as free")
    STATE["trace_ok"] = bool(trace_ok) and not STATE.get("instrumentation_blocks_boot")
    STATE["hook_ok"] = hook_ok
    log(f"smoke: ping rc={p1.returncode} usage_in_stream={usage_ok} trace_ok={trace_ok} {info} hook_ping_ok={hook_ok}")
    return done(f"smoke-{tag}", p1.returncode == 0, t0, trace_ok=trace_ok, hook_ok=hook_ok, usage_ok=usage_ok, trace=info, hook_calls=counts)


def replay(label: str, mode: str, chains: str, max_tokens: int, max_followups: int) -> int:
    out = f"{VAULT}/{label}"
    os.makedirs(out, exist_ok=True)
    stop_at = (HARD_STOP + dt.timedelta(minutes=15)).timestamp()
    cmd = ["python3", f"{BIN}/r1_replay.py", "--api", API, "--model", MODEL, "--corpus", CORPUS, "--out", out, "--mode", mode,
           "--chains", chains, "--max-tokens", str(max_tokens), "--max-followups", str(max_followups), "--label", label,
           "--ssh1", SSH1, "--ssh2", SSH2, "--salt", label, "--timeout", str(REQ_TIMEOUT), "--stop-at", str(stop_at)]
    p = subprocess.run(cmd, stderr=open(f"{out}/replay.log", "a"), stdout=subprocess.DEVNULL, timeout=4 * 3600)
    return p.returncode


def p_bench(label: str, chains: list[tuple[str, int]]) -> bool:
    t0 = time.time()
    rcs = []
    for c, mf in chains:
        abort_check()
        rcs.append(replay(label, "bench", c, 500, mf))
    return done(label, all(r == 0 for r in rcs), t0)


def p_trace(label: str, chains: list[tuple[str, int]]) -> bool:
    t0 = time.time()
    if not STATE.get("trace_ok"):
        log("trace plumbing did not pass the smoke test: skipping the trace pass")
        return done(label, False, t0, reason="trace_ok false")
    rcs = []
    for c, mf in chains:
        abort_check()
        rcs.append(replay(label, "trace", c, 400, mf))
    return done(label, all(r == 0 for r in rcs), t0)


def p_fetch(label: str) -> bool:
    t0 = time.time()
    rc = sh(f"bash {BIN}/r1_fetch.sh {label}", timeout=1800, quiet=True).returncode
    return done(f"fetch-{label}", rc == 0, t0)


def p_micro(what: str, label: str) -> bool:
    t0 = time.time()
    out = f"{VAULT}/{label}/{what}.json"
    p = subprocess.run(["python3", f"{BIN}/r1_micro.py", what, "--api", API, "--model", MODEL, "--corpus", CORPUS, "--ssh1", SSH1, "--ssh2", SSH2,
                        "--out", out], capture_output=True, text=True, timeout=3600)
    log(f"   {what}: {p.stdout.strip()[-300:]}")
    return done(f"{what}-{label}", p.returncode == 0, t0)


def p_battery() -> bool:
    t0 = time.time()
    bdir = f"{VAULT}/battery"
    flag(False, "HOOK")
    p = subprocess.run(["python3", "battery.py", "--api", API, "--model", MODEL, "--label", "r1A", "--depth", "120000", "--skip-park", "all"],
                       cwd=bdir, capture_output=True, text=True, timeout=3 * 3600)
    open(f"{bdir}/r1A_run.log", "w").write(p.stdout + "\n" + p.stderr)
    log("   battery verdict lines: " + " | ".join([ln for ln in p.stdout.splitlines() if "VERDICT" in ln.upper() or "CLEAN" in ln][-3:]))
    return done("battery", p.returncode == 0, t0)


def p_sim(label: str, t_compute_ms: float) -> None:
    d = f"{VAULT}/{label}"
    if not os.path.exists(f"{d}/trace_rank0.bin"):
        log(f"sim {label}: no trace_rank0.bin on the vault, skipped")
        return
    p = subprocess.run(["python3", f"{BIN}/r1_sim.py", "--trace", f"{d}/trace_rank0.bin", "--requests", f"{d}/requests.jsonl",
                        "--t-compute-ms", str(t_compute_ms), "--fracs", "0.3,0.4,0.5,0.6,0.7", "--chunks", "512,2048"],
                       capture_output=True, text=True, timeout=3600)
    open(f"{d}/sim.md", "w").write(p.stdout + p.stderr)
    log(f"sim {label}: rc={p.returncode} -> {d}/sim.md")


def rows(label: str) -> list[dict]:
    f = f"{VAULT}/{label}/requests.jsonl"
    return [json.loads(ln) for ln in open(f)] if os.path.exists(f) else []


def med(vals):
    vals = [v for v in vals if v]
    return round(statistics.median(vals), 1) if vals else None


def median_decode_ms(label: str) -> float | None:
    """Resident decode ms/token from the short-context requests (the number the simulator's T_compute needs)."""
    v = [r.get("decode_tps") for r in rows(label) if r.get("kind") in ("c1k", "c8k") and not r.get("error")]
    m = med(v)
    return round(1000.0 / m, 1) if m else None


def p_refusal() -> bool:
    t0 = time.time()
    out = f"{VAULT}/refusal"
    p = subprocess.run(["python3", f"{BIN}/m0_refusal.py", "--api", API, "--model", MODEL, "--ssh1", SSH1, "--ssh2", SSH2, "--out", out],
                       capture_output=True, text=True, timeout=7200)
    log(f"   refusal probe v2 rc={p.returncode}: {p.stdout.strip()[-1200:]}")
    return done("refusal", p.returncode == 0, t0)


def p_contend() -> bool:
    t0 = time.time()
    out = f"{VAULT}/microM0/contend.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    p = subprocess.run(["python3", f"{BIN}/m0_contend.py", "--api", API, "--model", MODEL, "--corpus", CORPUS, "--ssh1", SSH1, "--ssh2", SSH2, "--out", out],
                       capture_output=True, text=True, timeout=3600)
    log(f"   contend rc={p.returncode}: {p.stdout.strip()[-900:]}")
    return done("contend", p.returncode == 0, t0)


TAP_WRITER_HOST = "Adams-Mac-Studio-M4-Max-2"   # Studio 2 has the free disk; which Studio is TP rank 0 changes between launches, so the writer is chosen by hostname
TAP_ENV = ("EXO_TAP=1", f"EXO_TAP_HOST={TAP_WRITER_HOST}")


def _flag_tap(on_: bool, content: str = "8") -> None:
    for n in (1, 2):
        on(n, f"mkdir -p {TD} && echo {content} > {TD}/TAP" if on_ else f"rm -f {TD}/TAP")


def _free_gib(n: int) -> int:
    free = on(n, "df -g / | awk 'NR==2{print $4}'")
    return int(free) if free.strip().isdigit() else 0


def _tap_files(n: int) -> list:
    """[(name, bytes)] of the live tap dump files on Studio n (tap_rank<R>.bin; the .prev-* ones moved aside at launch do not match)."""
    res = []
    for ln in on(n, f"ls -l {TD}/tap_rank*.bin 2>/dev/null | awk '{{print $5, $9}}'").splitlines():
        parts = ln.split()
        if len(parts) == 2 and parts[0].isdigit():
            res.append((os.path.basename(parts[1]), int(parts[0])))
    return res


def p_tap_smoke() -> bool:
    """The tap must have installed, written ONLY on Studio 2 (the machine with the free disk) and written sane complete passes before any long run starts."""
    t0 = time.time()
    free_gib = _free_gib(2)
    if free_gib < 70:
        log(f"tap smoke: only {free_gib} GiB free on Studio 2 (the tap dump needs ~60): the tap phases will be skipped")
        STATE["tap_ok"] = False
        return done("tap-smoke", False, t0, free_gib=free_gib)
    _flag_tap(True, "8")
    time.sleep(1.0)
    p1 = ping()
    time.sleep(1.0)
    _flag_tap(False)
    time.sleep(1.0)
    on1 = [(n, b) for n, b in _tap_files(1) if b > 0]
    on2 = [(n, b) for n, b in _tap_files(2) if b > 0]
    if on1 or not on2:
        why = f"a dump file grew on Studio 1 {on1} (it has little free disk)" if on1 else "no tap file grew on Studio 2 (the tap did not install, the flag was not seen, or the writer is elsewhere)"
        log(f"tap smoke: {why}; the tap phases will be skipped")
        STATE["tap_ok"] = False
        return done("tap-smoke", False, t0, free_gib=free_gib, why=why)
    name = max(on2, key=lambda t: t[1])[0]
    STATE["tap_file"] = name
    chk = on(2, f"~/repos/exo/.venv/bin/python ~/exo-r1-traces/bin/tap_check.py {TD}/{name} --min-passes 2", timeout=300)
    ok = p1.returncode == 0 and "TAPCHECK PASS" in chk
    STATE["tap_ok"] = ok
    log(f"tap smoke: ping rc={p1.returncode}; free {free_gib} GiB; file {name} on Studio 2; {chk.strip()[-420:]}")
    return done("tap-smoke", ok, t0, free_gib=free_gib, tap_file=name, check=chk.strip()[-300:])


def p_tap(label: str, corpus: str, chains: str, max_tokens: int, max_followups: int, effort) -> bool:
    t0 = time.time()
    free_gib = _free_gib(2)
    if free_gib < 20:
        log(f"   {label}: only {free_gib} GiB free on Studio 2: not starting another tap run (the dump so far stays)")
        return done(label, False, t0, why="disk", free_gib=free_gib)
    out = f"{VAULT}/{label}"
    os.makedirs(out, exist_ok=True)
    stop_at = (HARD_STOP + dt.timedelta(minutes=15)).timestamp()
    cmd = ["python3", f"{BIN}/r1_replay.py", "--api", API, "--model", MODEL, "--corpus", corpus, "--out", out, "--mode", "tap", "--tap-stride", "8", "--hook",
           "--chains", chains, "--max-tokens", str(max_tokens), "--max-followups", str(max_followups), "--label", label, "--ssh1", SSH1, "--ssh2", SSH2,
           "--salt", label, "--timeout", str(REQ_TIMEOUT), "--stop-at", str(stop_at)]
    if effort:
        cmd += ["--effort", effort]
    p = subprocess.run(cmd, stderr=open(f"{out}/replay.log", "a"), stdout=subprocess.DEVNULL, timeout=4 * 3600)
    name = STATE.get("tap_file") or "tap_rank0.bin"
    sz = on(2, f"ls -l {TD}/{name} | awk '{{print $5}}'").strip()
    log(f"   {label}: replay rc={p.returncode}; {name} on Studio 2 now {int(sz) / 1e9:.1f} GB" if sz.isdigit() else f"   {label}: replay rc={p.returncode}")
    return done(label, p.returncode == 0, t0, tap_bytes=sz, tap_file=name)


def p_tap_report() -> None:
    """Small facts about the dump (the dump itself stays on Studio 2): size, free disk, the install meta, and where each request's rows are."""
    sz = on(2, f"ls -l {TD}/tap_rank*.bin* 2>/dev/null | awk '{{print $5, $9}}'")
    free = on(2, "df -g / | awk 'NR==2{print $4}'")
    open(f"{VAULT}/tap_meta_studio2.json", "w").write(on(2, f"cat {TD}/tap_meta_rank*.json 2>/dev/null"))
    info = {"writer_file": STATE.get("tap_file"), "tap_files_on_studio2": sz.splitlines(), "free_gib_studio2": free.strip(), "labels": [k for k in STATE["phases"] if k.startswith("tap") and not k.endswith("smoke")],
            "requests": {k: f"{VAULT}/{k}/requests.jsonl" for k in STATE["phases"] if k.startswith("tap") and not k.endswith("smoke")}}
    json.dump(info, open(f"{VAULT}/tap_report.json", "w"), indent=1)
    log(f"tap report: {info['tap_files_on_studio2']} ; Studio 2 free {info['free_gib_studio2']} GiB")


def p_summary() -> None:
    """A plain-text digest of the M0 numbers, for whoever reads the results first."""
    L = ["# M0 window summary (auto-generated)", "",
         f"started {STATE.get('started')}  finished {STATE.get('finished')}  restore rc {STATE.get('restore_rc')}",
         f"control channel: {STATE.get('channel', '?')}", ""]
    L.append("## Phases")
    for k, v in STATE["phases"].items():
        L.append(f"- {k}: {v.get('status')} ({v.get('minutes', '-')} min)")
    L += ["", "R1 reference (old 1017 lane, same engine, Thunderbolt control channel, DSpark on): decode 29-39 tok/s at 1.6-35K context, "
          "27-30 tok/s at 100K, cold prefill 241-266 tok/s, refusal-edit hook +3.3 ms/token."]
    for tag, rf in (("v1 (INVALID: it only saw the start of the reasoning, never an answer)", f"{VAULT}/refusal/summary.json"),
                    ("v2 (answer and reasoning separated, hook counters checked)", f"{VAULT}/refusal/v2/summary.json")):
        if os.path.exists(rf):
            j = json.load(open(rf))
            L += ["", f"## refusal probe {tag}", json.dumps(j)[:6000]]
    for label in ("baseM0",):
        rs = rows(label)
        if not rs:
            continue
        L += ["", f"## {label}: per request (cold = k0, warm = follow-ups; prefill tok/s is on new tokens for warm requests)",
              "| chain | k | prompt tok | TTFT s | prefill tok/s | decode tok/s | out tok | finish |", "|---|---|---|---|---|---|---|---|"]
        for r in rs:
            L.append(f"| {r['chain']} | {r['k']} | {r.get('prompt_tokens') or r.get('est_prompt_tokens')} | {round(r['ttft_s'], 1) if r.get('ttft_s') else '-'} | "
                     f"{round(r['prefill_tps']) if r.get('prefill_tps') else '-'} | {round(r['decode_tps'], 1) if r.get('decode_tps') else '-'} | "
                     f"{r.get('completion_tokens')} | {r.get('finish')}{' ERR ' + str(r['error'])[:40] if r.get('error') else ''} |")
        cold = [r for r in rs if r.get("cold") and not r.get("error")]
        short = [r.get("decode_tps") for r in rs if r.get("kind") in ("c1k", "c8k", "c32k") and not r.get("error")]
        long_ = [r.get("decode_tps") for r in rs if r.get("kind") == "c100k" and not r.get("error")]
        L.append(f"\nmedians: cold prefill {med([r.get('prefill_tps') for r in cold])} tok/s, decode {med([r.get('decode_tps') for r in rs if not r.get('error')])} tok/s "
                 f"(1-32K: {med(short)}, 100K: {med(long_)}), resident decode (c1k/c8k) {median_decode_ms(label)} ms/token")
    f = f"{VAULT}/microM0/hookcost.json"
    if os.path.exists(f):
        j = json.load(open(f))
        keep = {k: j.get(k) for k in ("off_ms_per_tok", "on_ms_per_tok", "hook_cost_ms_per_tok", "off_tok_s", "on_tok_s", "error") if j.get(k) is not None}
        L += ["", "## hook cost micro-test (microM0/hookcost) -- NOT RELIABLE with DSpark on, see the refusal probe's pooled decode speed", f"{keep}"]
    f = f"{VAULT}/microM0/contend.json"
    if os.path.exists(f):
        j = json.load(open(f))
        L += ["", "## contention test (hook ON, same warm prompt, temperature 0; light = Qwen4-decode-like, heavy = bandwidth-saturating, burst = prefill chunks)",
              f"idle {j.get('idle_ms_per_tok')} ms/token (spread {j.get('idle_spread_pct')}%), deterministic output: {j.get('deterministic_output')}, error: {j.get('error')}",
              "| condition | ms/token | x idle |", "|---|---|---|"]
        for c in j.get("conditions", []):
            L.append(f"| {c['name']} | {c.get('ms_per_tok')} | {c.get('x_vs_idle')} |")
        L.append(f"worst x by profile: {j.get('worst_x_by_profile')}; against the pre-registered 2.3x line: {j.get('verdict')}")
    for n in (1, 2):
        for d in ("traceM0", "final"):
            f = f"{VAULT}/{d}/S{n}/mem_window.csv"
            if os.path.exists(f):
                import csv
                rs = list(csv.DictReader(open(f)))
                if rs:
                    def col(c): return [float(r[c]) for r in rs if r.get(c) not in (None, "")]
                    L += ["", f"## memory, Studio {n} (window-long sampler, last fetched in {d})",
                          f"wired max {max(col('wired_gb')):.1f} GiB, free min {min(col('free_gb')):.1f} GiB, compressor max {max(col('compressor_gb')):.1f} GiB, "
                          f"swap max {max(col('swap_used_mb')):.0f} MB, file-backed max {max(col('filebacked_gb')):.1f} GiB ({len(rs)} samples)"]
                break
    if os.path.exists(f"{VAULT}/tap_report.json"):
        L += ["", "## hidden-state tap", json.dumps(json.load(open(f"{VAULT}/tap_report.json")))[:1500],
              "the dump is on Studio 2 (~/exo-r1-traces/tap_rank<R>.bin*, the report names the file); analyse it there with m0_tap_analyze.py"]
    if os.path.exists(f"{VAULT}/traceM0/sim.md"):
        L += ["", "## traceM0: LRU simulation", f"see {VAULT}/traceM0/sim.md"]
    open(f"{VAULT}/SUMMARY.md", "w").write("\n".join(L) + "\n")
    log(f"summary written: {VAULT}/SUMMARY.md")


def restore(why: str) -> None:
    global RIGWATCH
    if RIGWATCH and RIGWATCH.poll() is None:
        RIGWATCH.terminate()
    if not TOUCHED:
        log(f"no restore needed ({why}): nothing was paused")
        return
    log(f"RESTORE ({why})")
    p = subprocess.run(["bash", f"{BIN}/r1_restore.sh"], capture_output=True, text=True)
    STATE["restore_rc"] = p.returncode
    save_state()
    env = []
    for n in (1, 2):
        env.append(f"### Studio {n} after {time.strftime('%F %T')}\n" + on(n, "bash ~/exo-r1-traces/bin/capture_env.sh"))
    open(f"{VAULT}/env_after.txt", "w").write("\n".join(env) + "\n")
    if p.returncode != 0:
        open(f"{VAULT}/RESTORE_FAILED", "w").write(time.strftime("%F %T") + "\n")


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    global HARD_STOP, RIGWATCH, ONLY, SKIP, TOUCHED
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard-stop", default="01:30", help="local HH:MM after which no new optional phase starts (restore always runs)")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--no-battery", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="continue a window already in progress (Qwen4 paused, local guards installed): skip preflight and quiesce")
    a = ap.parse_args()
    ONLY, SKIP = set(filter(None, a.only.split(","))), set(filter(None, a.skip.split(",")))
    if a.no_battery:
        SKIP.add("battery")
    h, m = map(int, a.hard_stop.split(":"))
    now = dt.datetime.now()
    HARD_STOP = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if HARD_STOP <= now:
        HARD_STOP += dt.timedelta(days=1)
    log(f"M0 window start; hard stop {HARD_STOP:%F %H:%M}; phases only={sorted(ONLY) or 'all'} skip={sorted(SKIP)}")
    if a.dry_run:
        log("dry run: nothing executed")
        return 0

    def bail(sig, _frm):
        log(f"signal {sig}: restoring and exiting")
        restore(f"signal {sig}")
        sys.exit(130)
    signal.signal(signal.SIGTERM, bail)
    signal.signal(signal.SIGINT, bail)

    rc = 0
    try:
        if a.resume:
            # the lanes are already paused by the earlier invocation of this window: verify, then carry on from the launch
            held = [on(n, "ls ~/.exo | grep -c hold-local-llm") for n in (1, 2)]
            guards = [on(n, "crontab -l | grep -c R1-LOCAL-GUARD") for n in (1, 2)]
            log(f"RESUME: holds present S1={held[0]} S2={held[1]}, guard cron lines S1={guards[0]} S2={guards[1]}")
            if held != ["1", "1"] or guards != ["1", "1"]:
                log("RESUME refused: the pause is not in place on both Studios (nothing to resume)")
                return 2
            TOUCHED = True
            try:
                prev = json.load(open(f"{VAULT}/state.json"))
                STATE["phases"].update(prev.get("phases", {}))
                STATE["started"] = prev.get("started", STATE["started"])
                for k in ("trace_ok", "hook_ok", "instrumentation_blocks_boot"):
                    if prev.get(k) is not None:
                        STATE[k] = prev[k]
            except Exception:  # noqa: BLE001
                pass
            STATE["resumed"] = time.strftime("%F %T")
        else:
            if phase("preflight", 3) and not p_preflight():
                log("preflight failed: nothing was paused or changed")
                return 2
            if phase("quiesce", 12):
                TOUCHED = True
                if not p_quiesce():
                    raise RuntimeError("quiesce failed")
        if TOUCHED:
            RIGWATCH = subprocess.Popen(["bash", f"{BIN}/r1_rigwatch.sh"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # ---- M0: DeepSeek-V4.1-Flash-1214 (LibertAI EXL3 rev 2) on today's engine, DSpark on (the production configuration) ----
        # Tag B0: r1_launch.sh tries the Thunderbolt control channel first (held ssh session), then Tailscale.
        tap_run = "tap" in ONLY          # a window that includes the tap phase launches with EXO_TAP=1 (the tap is inert otherwise)
        if phase("launch-M0", 25):
            if not launch_with_retry("B0", *(TAP_ENV if tap_run else ()), launch_timeout="900"):
                raise RuntimeError("launch failed, with and without the instrumentation")
            if not p_smoke("B0"):
                raise RuntimeError("smoke failed: the lane does not answer a generation")
            if tap_run:
                p_tap_smoke()
            STATE["channel"] = open(f"{VAULT}/channel_B0").read().strip() if os.path.exists(f"{VAULT}/channel_B0") else "?"
            log(f"M0 control channel: {STATE['channel']}")
        if phase("refusal", 25, optional=True):
            if STATE.get("hook_ok"):
                p_refusal()
            else:
                log("refusal probe skipped: the smoke test could not prove the hook ran on both ranks")
        if phase("baseM0", 21):
            p_bench("baseM0", [("c1k-01,c8k-01,c8k-02,c32k-01", 99), ("c100k-01", 1)])
        # (no hookcost micro-test any more: with DSpark on its off/on difference is dominated by speculative acceptance; the refusal probe's pooled decode
        #  speed is the hook cost measurement)
        if phase("contend", 14, optional=True):
            if STATE.get("hook_ok"):
                p_contend()
            else:
                log("contend skipped: the smoke test could not prove the hook ran on both ranks (the test runs with the hook ON)")
        if phase("traceM0", 25, optional=True):
            p_trace("traceM0", [("c8k-02,c8k-03,c32k-01", 99)])
            if STATE["phases"].get("traceM0", {}).get("status") == "ok":
                p_fetch("traceM0")
                p_sim("traceM0", median_decode_ms("baseM0") or 33.0)
        # ---- hidden-state tap (EXO_TAP=1): agent traffic of every depth, then prose, hook ON, rows dumped on the writer Studio (not fetched) ----
        # value order: shallow agent chains prove the pipeline, prose adds the text type the corpus lacks, then depth (the decode rows that matter for the pass line)
        if tap_run:
            ok_tap = bool(STATE.get("tap_ok") and STATE.get("hook_ok"))
            for label, est, opt, corpus, chains, mtok, fu, effort in (
                    ("tapA", 8, False, CORPUS, "c8k-02,c8k-03", 500, 99, None),
                    ("tapP", 5, True, TAP_CORPUS, "prose-01,prose-02,prose-03,prose-04,prose-05,prose-06", 700, 0, "none"),
                    ("tapL", 7, True, TAP_CORPUS, "prose-long-01", 700, 1, "none"),
                    ("tapB", 10, True, CORPUS, "c32k-01,c32k-02", 500, 99, None),
                    ("tapC", 14, True, CORPUS, "c100k-01", 500, 99, None),
                    ("tapD", 15, True, CORPUS, "c100k-02", 500, 99, None)):
                if phase(label, est, optional=opt):
                    if ok_tap:
                        p_tap(label, corpus, chains, mtok, fu, effort)
                    else:
                        log(f"{label} skipped: the tap smoke test or the hook proof did not pass")
            p_tap_report()
        if TOUCHED:
            p_fetch("final")
    except Abort as e:
        log(f"ABORT: {e}")
        STATE["abort"] = str(e)
        rc = 3
    except Exception as e:  # noqa: BLE001
        log(f"EXCEPTION: {e!r}")
        STATE["exception"] = repr(e)
        rc = 1
    finally:
        restore("end of window")
        STATE["finished"] = time.strftime("%F %T")
        save_state()
        try:
            if TOUCHED:
                p_summary()
        except Exception as e:  # noqa: BLE001
            log(f"summary failed: {e!r}")
        if TOUCHED:
            open(f"{VAULT}/DONE", "w").write(f"{time.strftime('%F %T')} rc={rc} restore_rc={STATE.get('restore_rc')}\n")
        log("M0 window finished; restore rc=%s" % STATE.get("restore_rc"))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
