#!/usr/bin/env python3
"""Build ~/.hermes/scripts/dsv41/m0/ (tonight's M0 window tooling) from the R1 window tooling in ~/.hermes/scripts/dsv41/r1/ without touching R1.

The R1 scripts ran a full night safely (hold files, Studio-local dead-man guards, rig watcher, idempotent restore that proves both Qwen4 lanes generate),
so M0 reuses them: a copy with the model, branch and vault pointed at the 1214 build, plus an M0 phase list (launch, smoke, refusal probe, baselines,
hook cost, routing traces) in place of R1's two passes. Every edit is an exact one-occurrence replacement; anything unexpected aborts before writing.
usage: make_m0_tooling.py [--force]"""
import os
import py_compile
import shutil
import stat
import sys

HOME = os.path.expanduser("~")
SRC = f"{HOME}/.hermes/scripts/dsv41/r1"
DST = f"{HOME}/.hermes/scripts/dsv41/m0"
EXTRA = f"{HOME}/.hermes/scripts/dsv41"
NPZ = f"{HOME}/.hermes/cache/scratch/dsv41_plan/piecrust_edit.npz"


def sub(text, old, new, label):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected exactly one occurrence, found {n}")
    return text.replace(old, new)


def between(text, start, end, new, label):
    i, j = text.find(start), text.find(end)
    if i < 0 or j < 0 or j <= i or text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit(f"{label}: markers not found exactly once")
    return text[:i] + new + text[j:]


NEW_MAIN = '''        # ---- M0: DeepSeek-V4.1-Flash-1214 (LibertAI EXL3 rev 2) on today's engine, DSpark on (the production configuration) ----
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
'''

NEW_REFUSAL_AND_SUMMARY = '''def p_refusal() -> bool:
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
        L.append(f"\\nmedians: cold prefill {med([r.get('prefill_tps') for r in cold])} tok/s, decode {med([r.get('decode_tps') for r in rs if not r.get('error')])} tok/s "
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
    open(f"{VAULT}/SUMMARY.md", "w").write("\\n".join(L) + "\\n")
    log(f"summary written: {VAULT}/SUMMARY.md")


'''


def main():
    force = "--force" in sys.argv
    # --force deletes DST and the running orchestrator calls scripts in it by path (r1_restore.sh, r1_fetch.sh, r1_micro.py, ...): never while a window runs
    import subprocess
    if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "dsv41-m0-window.service"]).returncode == 0:
        raise SystemExit("an M0 window is running (dsv41-m0-window.service): refusing to rebuild its tooling")
    if os.path.exists(DST):
        if not force:
            raise SystemExit(f"{DST} exists; pass --force to rebuild it")
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # environment: vault, scripts dir, model, branch
    p = f"{DST}/r1_env.sh"
    t = open(p).read()
    t = sub(t, "R1_VAULT=/mnt/vault/dsv41-1214-4bit/r1", "R1_VAULT=/mnt/vault/dsv41-1214-m0/window", "env vault")
    t = sub(t, 'R1_BIN="$HOME/.hermes/scripts/dsv41/r1"', 'R1_BIN="$HOME/.hermes/scripts/dsv41/m0"', "env bin")
    t = sub(t, 'MODEL="dealignai/DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw"', 'MODEL="LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"', "env model")
    t = sub(t, "BRANCH=r1/instrument-20261215", "BRANCH=m0/tap-20261216", "env branch")
    # ssh to Studio 1 by LAN address with an explicit key: without IdentitiesOnly the ssh agent's other keys are offered first and sshd answers
    # "Too many authentication failures" (found in the rehearsal, 2026-12-16: the agent holds 6 keys). Studio 2 goes through the ~/.ssh/config alias.
    t = sub(t, '-o HostKeyAlias=macstudio-m4-1 -i "$HOME/.ssh/id_mac_fleet" "adam.durham@$S1_IP"',
            '-o HostKeyAlias=macstudio-m4-1 -o IdentitiesOnly=yes -i "$HOME/.ssh/id_mac_fleet" "adam.durham@$S1_IP"', "env s1")
    t = sub(t, '-o HostKeyAlias=macstudio-m4-1 -i $HOME/.ssh/id_mac_fleet adam.durham@$S1_IP"',
            '-o HostKeyAlias=macstudio-m4-1 -o IdentitiesOnly=yes -i $HOME/.ssh/id_mac_fleet adam.durham@$S1_IP"', "env S1_SSH")
    open(p, "w").write(t)

    p = f"{DST}/r1_fetch.sh"
    t = open(p).read()
    old = '-o HostKeyAlias=macstudio-m4-1 -i "$HOME/.ssh/id_mac_fleet"'
    if t.count(old) != 2:
        raise SystemExit(f"fetch scp: expected 2 occurrences, found {t.count(old)}")
    open(p, "w").write(t.replace(old, '-o HostKeyAlias=macstudio-m4-1 -o IdentitiesOnly=yes -i "$HOME/.ssh/id_mac_fleet"'))

    # launcher: tell start_cluster.sh which model to place (its default is the old dealignai build)
    p = f"{DST}/r1_launch.sh"
    t = open(p).read()
    t = sub(t, '"EXO_UNCENSOR_HOOK=$TRACE_DIR/abliteration-edit.npz")', '"EXO_UNCENSOR_HOOK=$TRACE_DIR/abliteration-edit.npz" "DSV4_MODEL_ID=$MODEL")', "launch model")
    # earlier tap dumps move aside with the trace files (kept, never deleted); the TAP flag is cleared like ENABLE and HOOK
    t = sub(t, "for f in trace_rank*.bin; do", "for f in trace_rank*.bin tap_rank*.bin; do", "launch move-aside")
    t = sub(t, "rm -f ENABLE HOOK; true", "rm -f ENABLE HOOK TAP; true", "launch flags")
    open(p, "w").write(t)

    # orchestrator
    t = open(f"{SRC}/r1_window.py").read()
    t = sub(t, "R1 window orchestrator: pause the Qwen4 lanes, run the old DSv4.1 cluster lane, measure, restore.",
            "M0 window orchestrator (derived from r1_window.py): pause the Qwen4 lanes, run DeepSeek-V4.1-Flash-1214 (LibertAI EXL3 rev 2) on both Studios,\nmeasure, restore.", "doc")
    t = sub(t, 'VAULT = "/mnt/vault/dsv41-1214-4bit/r1"',
            'VAULT = "/mnt/vault/dsv41-1214-m0/window"\nR1_VAULT = "/mnt/vault/dsv41-1214-4bit/r1"   # the R1 corpus stays where it is', "vault")
    t = sub(t, 'CORPUS = f"{VAULT}/corpus/corpus.jsonl"', 'CORPUS = f"{R1_VAULT}/corpus/corpus.jsonl"\nTAP_CORPUS = f"{VAULT}/tap_corpus.jsonl"', "corpus")
    t = sub(t, "    if ONLY and name not in ONLY:\n        return False",
            "    if ONLY and name not in ONLY and not (name.startswith(\"tap\") and \"tap\" in ONLY):   # --only tap selects tapA, tapP, tapL, tapB, tapC, tapD\n        return False", "phase filter")
    t = sub(t, 'rc2 = p_launch(tag + "-noinstr", "EXO_ROUTER_TRACE=0", "EXO_UNCENSOR_HOOK=", *env, launch_timeout=launch_timeout)',
            'rc2 = p_launch(tag + "-noinstr", "EXO_ROUTER_TRACE=0", "EXO_UNCENSOR_HOOK=", *env, "EXO_TAP=0", launch_timeout=launch_timeout)', "retry env")
    t = sub(t, '-o HostKeyAlias=macstudio-m4-1 -i {HOME}/.ssh/id_mac_fleet adam.durham@{S1_IP}"',
            '-o HostKeyAlias=macstudio-m4-1 -o IdentitiesOnly=yes -i {HOME}/.ssh/id_mac_fleet adam.durham@{S1_IP}"', "ssh1")
    old_opts = 'opts = ["-o", "HostKeyAlias=macstudio-m4-1", "-i", f"{HOME}/.ssh/id_mac_fleet"] if n == 1 else []'
    if t.count(old_opts) != 2:
        raise SystemExit(f"scp opts: expected 2 occurrences, found {t.count(old_opts)}")
    t = t.replace(old_opts, 'opts = ["-o", "HostKeyAlias=macstudio-m4-1", "-o", "IdentitiesOnly=yes", "-i", f"{HOME}/.ssh/id_mac_fleet"] if n == 1 else []')
    t = sub(t, 'MODEL = "dealignai/DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw"', 'MODEL = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"', "model")
    t = sub(t, 'EDIT_NPZ = f"{HOME}/.hermes/cache/scratch/dsv41_plan/piecrust_edit.npz"', 'EDIT_NPZ = f"{BIN}/piecrust_edit.npz"', "npz")
    t = sub(t, "~/.exo/models/dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw/model.safetensors.index.json",
            "~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/model.safetensors.index.json", "model files")
    t = sub(t, "$(git rev-parse origin/r1/instrument-20261215) && /bin/bash -n start_cluster.sh && echo syntax-ok\")",
            "$(git rev-parse origin/m0/tap-20261216) && /bin/bash -n start_cluster.sh && echo syntax-ok && "
            "test -f resources/inference_model_cards/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw.toml && echo card-ok\")", "git check")
    t = sub(t, 'if len(parts) < 3 or parts[0] != parts[1] or "syntax-ok" not in g:', 'if len(parts) < 3 or parts[0] != parts[1] or "syntax-ok" not in g or "card-ok" not in g:', "git cond")
    t = sub(t, "Studio 1 HEAD is not the pushed instrumentation branch", "Studio 1 HEAD is not the pushed M0 branch, or the 1214 model card is missing", "git msg")
    t = sub(t, 'f"{VAULT}/battery/battery.py"', 'f"{BIN}/m0_refusal.py", f"{BIN}/m0_contend.py", f"{BIN}/remote/contender.py", f"{BIN}/remote/tap_check.py"', "preflight files")
    t = sub(t, 'f"{BIN}/exo_graceful_shutdown.sh"):', 'f"{BIN}/exo_graceful_shutdown.sh", *([TAP_CORPUS] if "tap" in ONLY else [])):', "preflight tap corpus")
    t = sub(t, 'ap.add_argument("--hard-stop", default="02:20"', 'ap.add_argument("--hard-stop", default="01:30"', "hard stop")
    t = sub(t, 'log(f"R1 window start;', 'log(f"M0 window start;', "start log")
    t = sub(t, 'log("R1 window finished; restore rc=%s" % STATE.get("restore_rc"))', 'log("M0 window finished; restore rc=%s" % STATE.get("restore_rc"))', "finish log")
    t = between(t, "        # ---- pass A: DSpark on (the production configuration) ----\n", "        if TOUCHED:\n            p_fetch(\"final\")\n", NEW_MAIN, "main")
    t = between(t, "def p_summary() -> None:\n", "def restore(why: str) -> None:\n", NEW_REFUSAL_AND_SUMMARY, "summary")
    open(f"{DST}/m0_window.py", "w").write(t)

    shutil.copy(f"{EXTRA}/m0_refusal.py", f"{DST}/m0_refusal.py")
    shutil.copy(f"{EXTRA}/m0_contend.py", f"{DST}/m0_contend.py")
    shutil.copy(f"{EXTRA}/contender.py", f"{DST}/remote/contender.py")        # shipped to ~/exo-r1-traces/bin on both Studios by the preflight
    shutil.copy(f"{EXTRA}/tap_check.py", f"{DST}/remote/tap_check.py")
    shutil.copy(NPZ, f"{DST}/piecrust_edit.npz")
    for fn in os.listdir(DST):
        fp = os.path.join(DST, fn)
        if os.path.isfile(fp) and fn.endswith((".sh", ".py")) and fn != "piecrust_edit.npz":
            os.chmod(fp, os.stat(fp).st_mode | stat.S_IXUSR)
    for fn in ("m0_window.py", "m0_refusal.py", "m0_contend.py", "remote/contender.py", "remote/tap_check.py"):
        py_compile.compile(f"{DST}/{fn}", doraise=True)
    for d in (f"{DST}/__pycache__", f"{DST}/remote/__pycache__"):      # the preflight scp's every entry of remote/ to the Studios: keep it files only
        shutil.rmtree(d, ignore_errors=True)
    print(f"built {DST}: {len(os.listdir(DST))} entries; m0_window.py, m0_refusal.py, m0_contend.py and remote/contender.py compile")


if __name__ == "__main__":
    main()
