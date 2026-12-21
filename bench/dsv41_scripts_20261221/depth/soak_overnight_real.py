#!/usr/bin/env python3
"""soak_overnight.py --end-at "YYYY-MM-DD HH:MM" [--a-min 100] [--selftest] -- unattended soak of the DeepSeek-V4.1 lane at ~491K: phase B = the residency pin with the interposer's REAL freeze
(EXO_DSV41_RESIDENCY_PIN=1 + EXO_DSV41_RESIDENCY_FREEZE=shim: the weights stay in one Metal residency set, and after the load nothing is forwarded to Apple's set; fwd_* counters must stay 0) for most of the
night, then phase A = the positive control, UNFROZEN residency sets (does Apple's IOGPUMetalResidencySet abort show up on this workload?) for the last --a-min minutes.

Workload (prefill-dominant, as the hazard is the allocation churn of delta prefills, not decode): per cycle six divergent-tail probes (agent/code/prose x2, each a ~1.8K-row delta prefill + 400
tokens, output sha checked against the known references), an append-only chain (reply sent back as an assistant message: the decode KV must be reused), one row-scaling tail (256..4096 rows), one
mid-prefill client cancel, a 75 s idle gap (idle checkpoint), and every 4th cycle one 8,000-token decode at 491-499K whose output is also sha-checked (temperature 0, constant prompt).
Monitor (every 60 s, both Studios): runner pid set (a change = the runner died/restarted), wired/free/compressor GB, swap used, the residency counters (tools/residency_counter), crash reports.
Stop rules: a request error/stall, a runner pid change, any sha mismatch (first divergent character recorded), swap growth > 1 GB, client decode tok/s 5% under its baseline 3 times in a row, the
dev window leaving deepseek. On a stop the logs + counters + crash reports of both Studios are archived under the run directory first.

Run dir: ~/.hermes/cache/scratch/soak/overnight_<stamp>/  (harness.log, events.jsonl, refs.json, txt/, *_exo.log.gz, *_counters.txt, SUMMARY.md)
Exit: 0 finished (dev window returned to Qwen4); 2 stop in phase B (artifacts archived, dev window returned to Qwen4); 3 launch failed; 4 external stop; 5 harness error.
"""
import argparse
import datetime as dt
import gzip
import http.client
import json
import os
import re
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import depth_ladder as dl  # noqa: E402
import prefill_scaling as ps  # noqa: E402

API = "http://192.168.86.77:52415"
MODEL = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
REF_SHA = {"code": "8b23ecdc0d2a93f0", "agent": "b7cacebaca58ec0d", "prose": "8f492567699cb556"}
LEARN_REFS = [False]       # --learn-refs: the first sha of each probe replaces its REF_SHA entry (see main)
S = {1: [os.path.expanduser("~/.hermes/bin/s1")], 2: ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "macstudio-m4-2"]}
DYLIB = "/Users/adam.durham/exo-r1-traces/bin/residency_counter2.dylib"
STD_ENV = ["EXO_DSV41_ROUND_MEM=1", "EXO_DSV41_SHUTDOWN_PARK=1", "EXO_DSV41_CKPT=1", "EXO_DSV41_CKPT_IDLE_S=20", "EXO_DSV41_PARK_ALLOW_STALE=1", "EXO_DSV41_PREFILL_MEM=1", "MLX_GPU_TIME=1",
           "MLX_RESIDENCY_DEBUG=1", "EXO_RESIDENCY_COUNTER=" + DYLIB]
# B = the pin with the interposer's real freeze (zero calls into Apple's set after the weights are loaded; the invariant is the fwd_* counters); A = the control: unfrozen residency sets (one set)
PHASE_ENV = {"A": ["MLX_RESIDENCY_SETS=1", "MLX_RESIDENCY_SET_MAX_PCT=100"], "B": ["EXO_DSV41_RESIDENCY_PIN=1", "EXO_DSV41_RESIDENCY_FREEZE=shim", "EXO_DSV41_RESIDENCY_FREEZE_CLEAR=1"]}
LONG = ("\n\nKeep going: do not summarise and do not conclude. Write the account as a very long, continuous essay of at least 12,000 words, section after section, in plain prose, "
        "with new concrete detail in every paragraph.")
FOLLOW = {"role": "user", "content": "Thanks. Please continue with one more short paragraph."}
STAT_CMD = r'''for p in $(pgrep -f '[m]ultiprocessing.spawn'); do r=$(ps -o rss= -p $p | tr -d ' '); if [ "${r:-0}" -gt 8000000 ]; then big="$big $p"; else echo "SMALL $(ps -o pid=,ppid=,etime=,rss=,command= -p $p | cut -c1-200)"; fi; done; echo PIDS $big; vm_stat | awk '/Pages free/ {f=$3} /Pages wired down/ {w=$4} /Pages occupied by compressor/ {c=$5} END {gsub(/\./,"",f); gsub(/\./,"",w); gsub(/\./,"",c); printf "VM wired_gb=%.2f free_gb=%.2f comp_gb=%.2f\n", w*16384/1e9, f*16384/1e9, c*16384/1e9}'; echo SWAP $(sysctl -n vm.swapusage | sed -e 's/  */ /g'); for p in $(pgrep -f '[m]ultiprocessing.spawn'); do f=/tmp/residency_counter_$p.log; [ -f $f ] && echo CTR $f $(grep ' add=' $f | tail -n 1); done; echo DF $(df -g / | tail -n 1 | awk '{print $4}'); echo IPS $(ls -t ~/Library/Logs/DiagnosticReports 2>/dev/null | head -3 | tr '\n' ' ')'''


class Stop(Exception):
    def __init__(self, kind, detail=""):
        super().__init__("%s: %s" % (kind, detail))
        self.kind, self.detail = kind, detail


def ssh(n, cmd, timeout=60):
    try:
        p = subprocess.run(S[n] + [cmd], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return 124, ""


def host_stats(n):
    rc, out = ssh(n, STAT_CMD, 45)
    d = {"ok": rc == 0, "pids": set(), "ctr": {}, "ips": []}
    for ln in out.splitlines():
        if ln.startswith("PIDS"):
            d["pids"] = {int(x) for x in ln.split()[1:] if x.isdigit()}
        elif ln.startswith("SMALL "):
            d.setdefault("small", []).append(ln[6:].strip())
        elif ln.startswith("VM "):
            d.update({k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", ln)})
        elif ln.startswith("SWAP"):
            m = re.search(r"used = ([\d.]+)([MG])", ln)
            d["swap_mb"] = float(m[1]) * (1024 if m[2] == "G" else 1) if m else None
        elif ln.startswith("CTR "):
            parts = ln.split(None, 2)
            d["ctr"][parts[1]] = {k: int(v) for k, v in re.findall(r"\b(\w+)=(\d+)", parts[2] if len(parts) > 2 else "")}
        elif ln.startswith("DF "):
            d["df_gb"] = float(ln.split()[1]) if ln.split()[1].replace(".", "").isdigit() else None
        elif ln.startswith("IPS"):
            d["ips"] = ln.split()[1:]
    return d


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else -1


class Soak:
    def __init__(self, a):
        self.a = a
        self.dir = os.path.expanduser("~/.hermes/cache/scratch/soak/overnight_%s" % dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir + "/txt", exist_ok=True)
        self.logf = open(self.dir + "/harness.log", "a", buffering=1)
        self.evf = open(self.dir + "/events.jsonl", "a", buffering=1)
        self.refs = {}
        self.stop_exc = None
        self.mon_run = False
        self.base = {}
        self.extra_ticks = {}
        self.base_ctr = {}
        self.slow = {}
        self.phase = "-"
        self.cycle_no = 0
        self.msgs = {False: ps.base_messages(), True: ps.base_messages(prose=True)}
        self.corpus = open(ps.DOCS).read()

    # ---- plumbing
    def log(self, m):
        line = "%s [%s] %s" % (dt.datetime.now().strftime("%m-%d %H:%M:%S"), self.phase, m)
        self.logf.write(line + "\n")
        print(line, flush=True)

    def ev(self, **kw):
        kw["t"] = round(time.time(), 2)
        kw["phase"] = self.phase
        self.evf.write(json.dumps(kw, default=str) + "\n")

    def check(self):
        if self.stop_exc:
            raise self.stop_exc

    def ref(self, key, sha, text):
        """first observation of a deterministic output becomes the reference for the rest of the run (all phases)."""
        if key not in self.refs:
            self.refs[key] = {"sha": sha, "text": text}
            json.dump({k: v["sha"] for k, v in self.refs.items()}, open(self.dir + "/refs.json", "w"))
            open("%s/txt/ref_%s.txt" % (self.dir, key), "w").write(text)
            return
        if self.refs[key]["sha"] != sha:
            i = first_diff(self.refs[key]["text"], text)
            open("%s/txt/bad_%s_%d.txt" % (self.dir, key, int(time.time())), "w").write(text)
            raise Stop("sha_mismatch", "%s: %s != reference %s, first divergent char %d" % (key, sha, self.refs[key]["sha"], i))

    def sha_of(self, text):
        import hashlib
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    # ---- monitor
    def monitor(self):
        tick = 0
        while self.mon_run:
            tick += 1
            try:
                st_out = subprocess.run([os.path.expanduser("~/.hermes/bin/dsv-mode"), "status"], capture_output=True, text=True, timeout=60).stdout
                if not self.a.selftest and "now: deepseek" not in st_out:
                    raise Stop("external_stop", st_out.strip()[:200])
                for n in (1, 2):
                    h = host_stats(n)
                    self.ev(kind="host", n=n, pids=sorted(h["pids"]), wired=h.get("wired_gb"), free=h.get("free_gb"), comp=h.get("comp_gb"), swap=h.get("swap_mb"), df=h.get("df_gb"), ctr=h["ctr"], ips=h["ips"])
                    if not h["ok"]:
                        continue
                    if h.get("df_gb") is not None and h["df_gb"] < 6:
                        raise Stop("disk_low", "Studio %d has %.0f GiB free on /" % (n, h["df_gb"]))
                    b = self.base.get(n)
                    if h.get("small"):
                        self.ev(kind="small_spawn", n=n, ps=h["small"])
                    if b and not (b["pids"] <= h["pids"]):
                        raise Stop("runner_restart", "Studio %d baseline runner pid(s) %s gone: %s -> %s" % (n, sorted(b["pids"] - h["pids"]), sorted(b["pids"]), sorted(h["pids"])))
                    extra = (h["pids"] - b["pids"]) if b else set()
                    self.extra_ticks[n] = self.extra_ticks.get(n, 0) + 1 if extra else 0
                    if extra:
                        self.ev(kind="extra_runner_pid", n=n, extra=sorted(extra), ticks=self.extra_ticks[n])
                    if self.extra_ticks.get(n, 0) >= 3:
                        raise Stop("extra_runner", "Studio %d has had extra runner-sized process(es) %s for 3 monitor ticks beside %s" % (n, sorted(extra), sorted(b["pids"])))
                    if b and h.get("swap_mb") is not None and b.get("swap_mb") is not None and h["swap_mb"] - b["swap_mb"] > 1024:
                        raise Stop("swap_growth", "Studio %d swap %.0f MB -> %.0f MB" % (n, b["swap_mb"], h["swap_mb"]))
                if tick % 10 == 0:
                    self.round_p50()
            except Stop as e:
                self.stop_exc = e
                return
            except Exception as e:  # noqa: BLE001 - the monitor must never die silently
                self.log("monitor error: %r" % (e,))
            for _ in range(60):
                if not self.mon_run:
                    return
                time.sleep(1)

    def round_p50(self):
        rc, out = ssh(1, "sed -e 's/\\x1b\\[[0-9;]*m//g' ~/exo.log | grep -a 'ROUNDMEM' | tail -n 2500 | sed -e 's/.*ROUNDMEM\\] //' | cut -c1-90", 60)
        ms = [float(m[1]) for m in (re.search(r"ms=([\d.]+) off=(\d+)", x) for x in out.splitlines()) if m and float(m[1]) < 300]
        if len(ms) > 200:
            self.ev(kind="round_p50", p50=round(st.median(ms), 2), n=len(ms))

    def start_monitor(self):
        self.base = {}
        self.mon_run = True
        self.mon = threading.Thread(target=self.monitor, daemon=True)
        self.mon.start()

    def stop_monitor(self):
        self.mon_run = False
        t = getattr(self, "mon", None)
        if t is not None and t.is_alive():
            t.join(timeout=120)

    # ---- lane control and artifacts
    def archive(self, tag):
        for n in (1, 2):
            import base64
            for name, cmd in (("exo_filtered", "sed -e 's/\\x1b\\[[0-9;]*m//g' ~/exo.log | grep -a 'RESFREEZE\\|PREFILLMEM\\|ROUNDMEM\\|tokenize:\\|PRECLEAR\\|park\\.\\|Runner\\|Traceback\\|ERROR\\|WARNING\\|signal\\|bort\\|jaccl\\|warmup' | cut -c1-400 | gzip -c | base64"),
                              ("exo_tail", "tail -c 60000000 ~/exo.log | gzip -c | base64")):
                rc, out = ssh(n, cmd, 600)
                try:
                    open("%s/%s_s%d_%s.gz" % (self.dir, tag, n, name), "wb").write(base64.b64decode(out))
                except Exception as e:  # noqa: BLE001
                    self.log("archive %s s%d failed: %r" % (name, n, e))
            rc, out = ssh(n, "for f in /tmp/residency_counter_*.log; do echo \"## $f\"; cat $f; done; echo '## ips'; ls -lt ~/Library/Logs/DiagnosticReports | head -8; echo '## memory_pressure'; memory_pressure | head -3", 90)
            open("%s/%s_s%d_counters.txt" % (self.dir, tag, n), "w").write(out)

    def collect_failure(self, tag):
        self.log("collecting failure artifacts (%s)" % tag)
        self.archive(tag)
        for n in (1, 2):
            rc, out = ssh(n, "/usr/bin/log show --last 20m --style compact --predicate '(eventMessage CONTAINS[c] \"iogpu\") OR (eventMessage CONTAINS[c] \"jetsam\") OR (eventMessage CONTAINS[c] \"SIGABRT\") OR (eventMessage CONTAINS[c] \"abort\")' 2>&1 | tail -n 150", 240)
            open("%s/%s_s%d_syslog.txt" % (self.dir, tag, n), "w").write(out)
            rc, out = ssh(n, "sed -e 's/\\x1b\\[[0-9;]*m//g' ~/exo.log | grep -a -n 'Runner terminated\\|Runner exited\\|Abort trap\\|exit code -6\\|signal=6' | grep -a -v '^[0-9]*:{' | tail -n 12 | cut -c1-260", 90)
            self.log("Studio %d abort signatures: %s" % (n, out.strip().replace("\n", " | ")[:900] or "none"))

    def launch(self, tag, env):
        self.log("launch %s env: %s" % (tag, " ".join(env)))
        self.stop_monitor()
        ths = [threading.Thread(target=ssh, args=(n, "bash ~/exo-r1-traces/bin/exo_graceful_shutdown.sh 20 2>&1 | tail -2; rm -f ~/exo-r1-traces/HOOK ~/exo-r1-traces/DSV_READY", 180)) for n in (1, 2)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        time.sleep(5)
        after = {n: host_stats(n) for n in (1, 2)}
        self.ev(kind="after_stop", tag=tag, wired={n: after[n].get("wired_gb") for n in after}, free={n: after[n].get("free_gb") for n in after})
        self.log("after stop: wired %s GB, free %s GB" % ({n: after[n].get("wired_gb") for n in after}, {n: after[n].get("free_gb") for n in after}))
        r = subprocess.run(["./dev_launch.sh", tag] + STD_ENV + env, cwd=HERE, capture_output=True, text=True, timeout=1800)
        open("%s/%s_launch.txt" % (self.dir, tag), "w").write(r.stdout + "\n" + r.stderr)
        if r.returncode != 0:
            raise Stop("launch_failed", (r.stdout + r.stderr)[-500:])
        self.stop_exc = None
        self.slow = {}
        self.start_monitor()
        self.base_ctr = {}
        self.log("lane up; baseline pids %s" % {n: sorted(self.base[n]["pids"]) for n in self.base})

    # ---- requests
    def alive(self, wait=30):
        """after a request error: is the lane still the same process set and answering? (a LAN blip must not end the night; a dead runner must)"""
        time.sleep(wait)
        try:
            u = urllib.parse.urlparse(API)
            c = http.client.HTTPConnection(u.hostname, u.port, timeout=20)
            c.request("GET", "/v1/models")
            ok = c.getresponse().status == 200
            c.close()
        except Exception:  # noqa: BLE001
            ok = False
        same = True
        for n in (1, 2):
            if n in self.base:
                h = host_stats(n)
                same = same and h["ok"] and h["pids"] == self.base[n]["pids"]
        self.log("lane check after an error: api %s, runner pids unchanged %s" % ("ok" if ok else "NOT answering", same))
        return ok and same

    def probe(self, p, retry=True):
        out = "%s/txt/last_%s.txt" % (self.dir, p)
        cmd = ["python3", "resend.py", "--api", API, "--model", MODEL, "--salt", "dl4", "--rungs", "400000,450000,500000", "--depth-prompt-tokens", "393747,449537", "--rung", "500000",
               "--probe", p, "--max-tokens", "400", "--save", out]
        try:
            r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=1800)
            d = json.loads(r.stdout)
            err = d.get("error")
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            d = {}
        if err:
            if retry and self.alive():
                self.log("probe %s failed (%s) but the lane is fine: retrying once" % (p, str(err)[:160]))
                self.ev(kind="retry", what="probe_" + p, err=str(err)[:300])
                return self.probe(p, retry=False)
            raise Stop("request_error", "probe %s: %s" % (p, err))
        text = open(out).read()
        self.ev(kind="probe", probe=p, sha=d["sha"], ttft=d.get("ttft_s"), prompt=d.get("prompt_tokens"), cached=d.get("cached_tokens"), ctok=d.get("completion_tokens"), tps=d.get("decode_tps"),
                round_ms=d.get("round_ms_p50"), tpr=d.get("tok_per_round"))
        if "probe_" + p not in self.refs and d["sha"] != REF_SHA[p]:
            if LEARN_REFS[0]:
                self.log("learn-refs: probe %s first sha %s (the hard-coded baseline reference was %s) becomes the reference of this run" % (p, d["sha"], REF_SHA[p]))
                REF_SHA[p] = d["sha"]
            else:
                raise Stop("sha_mismatch", "probe %s: %s != the known reference %s (prompt %s cached %s)" % (p, d["sha"], REF_SHA[p], d.get("prompt_tokens"), d.get("cached_tokens")))
        self.ref("probe_" + p, d["sha"], text)
        self.drift("probe_" + p, d.get("decode_tps"))

    def drift(self, key, tps):
        if not tps:
            return
        h = self.slow.setdefault(key, {"base": [], "bad": 0})
        if len(h["base"]) < 3:
            h["base"].append(tps)
            return
        if tps < 0.95 * st.median(h["base"]):
            h["bad"] += 1
        else:
            h["bad"] = 0
        if h["bad"] >= 5:
            raise Stop("drift", "%s: decode tok/s %.1f vs baseline %.1f, 5 in a row" % (key, tps, st.median(h["base"])))

    def chat(self, msgs, max_tokens, timeout=900, retry=True):
        res = dl.chat(API, MODEL, msgs, max_tokens, "none", timeout)
        d = dl.digest(res)
        if d["error"]:
            if retry and self.alive():
                self.log("chat failed (%s) but the lane is fine: retrying once" % str(d["error"])[:160])
                self.ev(kind="retry", what="chat", err=str(d["error"])[:300])
                return self.chat(msgs, max_tokens, timeout, retry=False)
            raise Stop("request_error", str(d["error"])[:300])
        return res, d

    def chain(self):
        msgs = self.msgs[True]
        r1, d1 = self.chat(msgs, 300)
        r2, d2 = self.chat(msgs + [{"role": "assistant", "content": r1["text"]}, FOLLOW], 16)
        self.ref("chain1", d1["sha"], r1["text"])
        self.ref("chain2", d2["sha"], r2["text"])
        reuse = (d2["cached_tokens"] or 0) >= (d1["prompt_tokens"] or 0) + (d1["completion_tokens"] or 0) - 8
        self.ev(kind="chain", ttft1=d1["ttft_s"], ttft2=d2["ttft_s"], rows2=(d2["prompt_tokens"] or 0) - (d2["cached_tokens"] or 0), reuse=reuse)
        if not reuse:
            self.log("WARNING chain: reply KV NOT reused (cached %s, prompt1 %s + completion1 %s)" % (d2["cached_tokens"], d1["prompt_tokens"], d1["completion_tokens"]))

    def scale_probe(self):
        rows = (256, 512, 1024, 2048, 4096)[self.cycle_no % 5]
        text = (self.corpus * 8)[rows * 13: rows * 13 + rows * 4]
        m = [dict(x) for x in self.msgs[False]]
        m[-1]["content"] += "\n\n[scale %d] %s" % (rows, text)
        res, d = self.chat(m, 16)
        self.ref("scale_%d" % rows, d["sha"], res["text"])
        self.ev(kind="scale", rows_req=rows, rows=(d["prompt_tokens"] or 0) - (d["cached_tokens"] or 0), ttft=d["ttft_s"])

    def cancel_probe(self):
        m = [dict(x) for x in self.msgs[False]]
        m[-1]["content"] += "\n\n[cancel %d] %s" % (self.cycle_no, (self.corpus * 4)[5000:7048])
        u = urllib.parse.urlparse(API)
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps({"model": MODEL, "messages": m, "max_tokens": 64, "temperature": 0.0, "stream": True, "reasoning_effort": "none"}),
                      {"Content-Type": "application/json"})
            time.sleep(4)
        finally:
            c.close()
        self.ev(kind="cancel", n=self.cycle_no)

    def long_decode(self):
        m = [dict(x) for x in self.msgs[True]]
        m[-1]["content"] += LONG
        u = urllib.parse.urlparse(API)
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=300)   # per socket read: a 5 minute silence (first token included: a delta prefill is ~13 s) is a hang
        t0 = time.perf_counter()
        text, chunks, t_first, usage = [], 0, None, None
        try:
            c.request("POST", "/v1/chat/completions", json.dumps({"model": MODEL, "messages": m, "max_tokens": self.a.long_tokens, "temperature": 0.0, "stream": True,
                                                                  "stream_options": {"include_usage": True}, "reasoning_effort": "none"}), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise Stop("request_error", "long decode HTTP %d" % r.status)
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    e = json.loads(data)
                except ValueError:
                    continue
                if e.get("usage"):
                    usage = e["usage"]
                for ch in e.get("choices") or []:
                    p = (ch.get("delta") or {}).get("content") or ""
                    if p:
                        chunks += 1
                        t_first = t_first or time.perf_counter()
                        text.append(p)
                if self.stop_exc:
                    raise self.stop_exc
        except Stop:
            raise
        except Exception as e:  # noqa: BLE001
            raise Stop("request_error", "long decode: %r after %d chunks" % (e, chunks))
        finally:
            c.close()
        body = "".join(text)
        ctok = (usage or {}).get("completion_tokens", chunks)
        if not chunks or ctok < self.a.long_tokens * 0.9:
            raise Stop("request_error", "long decode ended early: %s tokens of %d" % (ctok, self.a.long_tokens))
        dec = time.perf_counter() - (t_first or t0)
        tps = ctok / max(dec, 1e-9)
        self.ev(kind="long", ctok=ctok, wall=round(time.perf_counter() - t0, 1), tps=round(tps, 2), sha=self.sha_of(body))
        self.ref("long_%d" % self.a.long_tokens, self.sha_of(body), body)
        self.drift("long", tps)

    def idle(self, secs):
        for _ in range(int(secs / 5)):
            self.check()
            time.sleep(5)

    # ---- phases
    def cycle(self):
        self.cycle_no += 1
        for p in ("agent", "code", "prose", "agent", "code", "prose"):
            self.check()
            self.probe(p)
            if not self.base_ctr:
                self.mark_counters()
        for step in (self.chain, self.scale_probe, self.cancel_probe):
            self.check()
            step()
        if self.cycle_no % self.a.long_every == 0:
            self.check()
            self.long_decode()
        self.idle(self.a.idle)
        self.log("cycle %d done" % self.cycle_no)

    def mark_counters(self):
        """counters right after the first successful probe = the baseline the rest of the phase is measured against (the freeze happened at load end, before any probe)"""
        for n in (1, 2):
            h = host_stats(n)
            self.base_ctr[n] = h["ctr"]
            self.base[n] = h   # pid set + swap baseline for the monitor: taken once the lane has served a request
        self.ev(kind="counter_base", ctr=self.base_ctr)
        self.log("counter baseline: %s" % json.dumps({n: {os.path.basename(f): {k: v for k, v in c.items() if k in ("add", "rm", "commit")} for f, c in self.base_ctr[n].items()} for n in self.base_ctr})[:400])

    def run_phase(self, name, tag, until, max_min=None):
        self.phase = name
        self.launch(tag, PHASE_ENV[name] + [x for x in self.a.extra_env.split() if "=" in x])
        t_end = until if max_min is None else min(until, dt.datetime.now() + dt.timedelta(minutes=max_min))
        self.ev(kind="phase_start", tag=tag, until=str(t_end))
        err = None
        try:
            while dt.datetime.now() < t_end:
                self.cycle()
        except Stop as e:
            err = e
        except Exception as ex:  # noqa: BLE001 - a bug in the harness must not leave the night half-recorded
            import traceback
            self.log("HARNESS BUG in a cycle: %s" % traceback.format_exc())
            err = Stop("harness_error", repr(ex))
        if err is not None:
            self.log("STOP %s: %s" % (err.kind, err.detail))
            self.ev(kind="stop", stop=err.kind, detail=err.detail)
            self.stop_monitor()
            self.collect_failure(tag)
            return err
        self.stop_monitor()
        self.archive(tag)
        self.final_counters(tag)
        self.log("phase %s finished cleanly (%d cycles)" % (name, self.cycle_no))
        return None

    def final_counters(self, tag):
        res = {}
        for n in (1, 2):
            h = host_stats(n)
            res[n] = {"base": self.base_ctr.get(n), "final": h["ctr"]}
        self.ev(kind="counter_final", tag=tag, ctr=res)

    def summary(self):
        ev = [json.loads(x) for x in open(self.dir + "/events.jsonl")]
        lines = ["# overnight soak %s\n" % os.path.basename(self.dir)]
        for ph in sorted({e["phase"] for e in ev if e["phase"] != "-"}):
            pe = [e for e in ev if e["phase"] == ph]
            pr = [e for e in pe if e["kind"] == "probe"]
            lg = [e for e in pe if e["kind"] == "long"]
            sc = [e for e in pe if e["kind"] == "scale"]
            stops = [e for e in pe if e["kind"] == "stop"]
            t0 = min(e["t"] for e in pe)
            t1 = max(e["t"] for e in pe)
            lines.append("## phase %s: %.1f h, %d probes, %d chains, %d scale probes, %d cancels, %d long decodes" % (ph, (t1 - t0) / 3600, len(pr), sum(e["kind"] == "chain" for e in pe), len(sc),
                                                                                                         sum(e["kind"] == "cancel" for e in pe), len(lg)))
            for p in ("agent", "code", "prose"):
                x = [e for e in pr if e["probe"] == p]
                if x:
                    tt = sorted(e["ttft"] for e in x if e.get("ttft"))
                    lines.append("- probe %s: n=%d sha-ok=%d ttft p50 %.2f p95 %.2f s, decode %.1f tok/s median" % (p, len(x), sum(e["sha"] == REF_SHA[p] for e in x), st.median(tt), tt[int(len(tt) * 0.95)] if tt else 0,
                                                                                                                        st.median([e["tps"] for e in x if e.get("tps")] or [0])))
            if lg:
                lines.append("- long decode: n=%d, %.1f tok/s median" % (len(lg), st.median(e["tps"] for e in lg)))
            if sc:
                pts = [(e["rows"], e["ttft"]) for e in sc if e.get("ttft")]
                lines.append("- row-scaling points (rows, ttft s): %s" % pts[:20])
            cb = [e for e in pe if e["kind"] == "counter_base"]
            cf = [e for e in pe if e["kind"] == "counter_final"]
            if cb and cf:
                for n in ("1", "2"):
                    fin = cf[-1]["ctr"].get(n, {}).get("final", {})
                    bas = cb[-1]["ctr"].get(n, {})
                    if fin:
                        fn = max(fin, key=lambda k: fin[k].get("add", 0))
                        f, b = fin[fn], bas.get(fn, {})
                        lines.append("- Studio %s residency calls since the baseline (%s): %s | totals since process start: add %s rm %s commit %s" % (
                            n, os.path.basename(fn), {k: f.get(k, 0) - b.get(k, 0) for k in ("add", "rm", "commit", "int_add", "int_rm", "skip_add", "skip_rm", "skip_commit", "fwd_add", "fwd_rm", "fwd_commit")}, f.get("add"), f.get("rm"), f.get("commit")))
            for s in stops:
                lines.append("- **STOP %s**: %s" % (s["stop"], s["detail"]))
        open(self.dir + "/SUMMARY.md", "w").write("\n".join(lines) + "\n")
        self.log("summary written: %s/SUMMARY.md" % self.dir)


def hand_back(z, a, why):
    """dsv-mode off (the Studios go back to Qwen4) unless --keep-lane and the lane still answers."""
    if a.keep_lane:
        try:
            u = urllib.parse.urlparse(API)
            c = http.client.HTTPConnection(u.hostname, u.port, timeout=20)
            c.request("GET", "/v1/models")
            up = c.getresponse().status == 200
            c.close()
        except Exception:  # noqa: BLE001
            up = False
        if up:
            z.log("keep-lane: %s -- the DeepSeek lane is answering, left UP (dsv-mode off NOT issued)" % why)
            return
        z.log("keep-lane: %s -- the lane is NOT answering, handing back to Qwen4" % why)
    subprocess.run([os.path.expanduser("~/.hermes/bin/dsv-mode"), "off"], capture_output=True, text=True, timeout=1500)
    z.log("dsv-mode off issued (%s)" % why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-at", default="")
    ap.add_argument("--a-min", type=float, default=100.0, help="phase A (control) budget in minutes, at the END of the run (up to two samples if the first aborts)")
    ap.add_argument("--a-sample-min", type=float, default=150.0)
    ap.add_argument("--long-tokens", type=int, default=8000)
    ap.add_argument("--long-every", type=int, default=4)
    ap.add_argument("--idle", type=float, default=75.0)
    ap.add_argument("--extra-env", default="", help="space-separated KEY=VALUE pairs appended to the lane's launch env in EVERY phase (e.g. 'DSV41_INDEXER_HIER_EXACT_MB=512')")
    ap.add_argument("--keep-lane", action="store_true", help="leave the DeepSeek lane UP when the run ends (finished, or stopped while the API still answers); dsv-mode off only if the lane is dead")
    ap.add_argument("--learn-refs", action="store_true", help="the first observation of each probe becomes its reference (instead of the hard-coded REF_SHA of the pre-bundle baseline): for a lane whose outputs legitimately differ from it")
    ap.add_argument("--selftest", action="store_true", help="no lane launch, no dev-window return: one cycle against the lane that is up")
    ap.add_argument("--launchtest", action="store_true", help="the phase-B start path only: graceful stop + dev_launch.sh with the phase B env, one probe, one monitor tick, archive; lane left up")
    a = ap.parse_args()
    LEARN_REFS[0] = a.learn_refs
    z = Soak(a)
    z.log("run dir %s" % z.dir)
    code = 0
    try:
        if a.launchtest:
            z.phase = "T"
            z.launch("soakT", PHASE_ENV["B"])
            z.probe("agent")
            z.mark_counters()
            for _ in range(15):
                z.check()
                time.sleep(5)
            z.stop_monitor()
            z.archive("soakT")
            z.final_counters("soakT")
            z.summary()
            return 0
        if a.selftest:
            z.phase = "S"
            z.start_monitor()
            z.cycle()
            z.stop_monitor()
            z.summary()
            return 0
        end_at = dt.datetime.strptime(a.end_at, "%Y-%m-%d %H:%M")
        b_until = end_at - dt.timedelta(minutes=a.a_min)
        z.cycle_no = 0
        e = z.run_phase("B", "soakB", b_until)
        if e is not None:
            z.summary()
            hand_back(z, a, "stop in phase B (%s): artifacts archived" % e.kind)
            return {"launch_failed": 3, "external_stop": 4}.get(e.kind, 2)
        samples = 0
        while samples < 2 and dt.datetime.now() < end_at - dt.timedelta(minutes=20):
            samples += 1
            z.cycle_no = 0
            e = z.run_phase("A", "soakA%d" % samples, end_at)
            if e is None:
                z.log("control sample %d: no failure within its budget" % samples)
                break
            z.log("control sample %d ended by %s (%s)" % (samples, e.kind, e.detail[:200]))
            if e.kind in ("sha_mismatch", "external_stop", "launch_failed"):
                break
        z.summary()
        hand_back(z, a, "run finished")
    except Stop as e:
        z.log("STOP outside a phase: %s" % e)
        code = 3 if e.kind == "launch_failed" else 4
        z.summary()
        if not (a.selftest or a.launchtest):
            hand_back(z, a, "stop outside a phase (%s)" % e.kind)
    except Exception as e:  # noqa: BLE001
        import traceback
        z.log("HARNESS ERROR: %s" % traceback.format_exc())
        code = 5
        try:
            z.summary()
        except Exception:  # noqa: BLE001
            pass
    return code


if __name__ == "__main__":
    sys.exit(main())
