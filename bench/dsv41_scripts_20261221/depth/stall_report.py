#!/usr/bin/env python3
"""stall_report.py ROUNDMEM_LINES [--cmdbuf FILE] [--vm FILE] [--labels code,agent,...]

For the first decode round of every request (and, for contrast, the 6th round) print: its wall window, the command-buffer commits inside it (count, summed CPU
gap `dt`, the biggest gaps with what they were waiting on) and the macOS VM counter deltas across it (fresh-page faults, zero-fill, compressions, decompressions,
pageins, swaps).

* ROUNDMEM_LINES: `s1 'grep -a ROUNDMEM ~/exo.log'` (loguru stamps are LOCAL time, same zone as this machine).
* --cmdbuf: the file MLX_CMDBUF_COMMIT_LOG=<path> wrote on the same Studio ([CMDBUF] t=<epoch ms> dt=<us since the previous commit of that stream> ...).
* --vm: vm_sampler.py's JSON lines from the same Studio.
"""
import bisect
import json
import re
import statistics as st
import sys
import time

PAT = re.compile(r"\[ (\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\.(\d{3}) .*ROUNDMEM\] n=(\d+) ms=([\d.]+) off=(\d+) cap=(\d+) active=([\d.]+) cache=([\d.]+) peak=([\d.]+) committed=(\d+) accepted=(\d+) g=(\d+)")
CB = re.compile(r"\[CMDBUF\] t=(\d+) dt=(\d+) seq=(\d+) idx=(\d+) reason=(\S+) enc=(\d+) ops=(\d+) mb=([\d.]+) waits=(\d+) signals=(\d+)")


def rounds(path):
    rs = []
    for ln in open(path, errors="replace"):
        m = PAT.search(ln)
        if not m:
            continue
        y, mo, d, h, mi, s, ms3 = (int(m[i]) for i in range(1, 8))
        t_end = time.mktime((y, mo, d, h, mi, s, 0, 0, -1)) + ms3 / 1000.0
        rs.append(dict(t_end=t_end, ms=float(m[9]), off=int(m[10]), active=float(m[12]), cache=float(m[13]), peak=float(m[14]), acc=int(m[16]), g=int(m[17])))
    return rs


def first_rounds(rs):
    idx = [0]
    for i in range(1, len(rs)):
        if rs[i]["off"] < rs[i - 1]["off"] - 5 or rs[i]["off"] > rs[i - 1]["off"] + 8:
            idx.append(i)
    return [i for i in idx if rs[i]["off"] > 100000]


def load_cmdbuf(path):
    rows = []
    for ln in open(path, errors="replace"):
        m = CB.search(ln)
        if m:
            rows.append(dict(t=int(m[1]) / 1000.0, dt=int(m[2]), idx=int(m[4]), reason=m[5], ops=int(m[7]), mb=float(m[8]), waits=int(m[9]), signals=int(m[10])))
    rows.sort(key=lambda r: r["t"])
    return rows


def load_vm(path):
    rows = [json.loads(ln) for ln in open(path) if ln.strip()]
    rows.sort(key=lambda r: r["t"])
    return rows


def vm_delta(vm, ts, t0, t1):
    i0 = max(0, bisect.bisect_right(ts, t0) - 1)
    i1 = min(len(vm) - 1, bisect.bisect_left(ts, t1))
    a, b = vm[i0], vm[i1]
    keys = ("faults", "zerofill", "cow", "comp", "decomp", "pageins", "pageouts", "swapins", "swapouts", "reactivated", "purged")
    d = {k: b.get(k, 0) - a.get(k, 0) for k in keys}
    d["stored_pages"] = b.get("stored", 0) - a.get("stored", 0)
    d["span_s"] = round(b["t"] - a["t"], 2)
    return d


def describe(label, r, cmd, vm, vmts):
    t1 = r["t_end"]
    t0 = t1 - r["ms"] / 1000.0
    print("  %-22s ms=%7.1f  active=%.2f cache=%.2f peak=%.2f  window %.3f..%.3f" % (label, r["ms"], r["active"], r["cache"], r["peak"], t0, t1))
    if cmd:
        inside = [c for c in cmd if t0 - 0.02 <= c["t"] <= t1 + 0.02]
        if inside:
            gaps = sorted(inside, key=lambda c: -c["dt"])[:6]
            print("       commits=%d  sum dt=%.1f ms  dt p50=%d us  largest dt: %s" % (
                len(inside), sum(c["dt"] for c in inside) / 1000.0, st.median(c["dt"] for c in inside),
                ", ".join("%.1f ms (idx%d %s ops=%d mb=%.0f w%d s%d)" % (c["dt"] / 1000.0, c["idx"], c["reason"], c["ops"], c["mb"], c["waits"], c["signals"]) for c in gaps)))
        else:
            print("       commits: none in window (clock skew or log not enabled)")
    if vm:
        d = vm_delta(vm, vmts, t0, t1)
        print("       vm over %.2fs: %s" % (d.pop("span_s"), " ".join("%s=%d" % kv for kv in d.items() if kv[1])))


def main():
    a = sys.argv[1:]
    rs = rounds(a[0])
    cmd = load_cmdbuf(a[a.index("--cmdbuf") + 1]) if "--cmdbuf" in a else None
    vm = load_vm(a[a.index("--vm") + 1]) if "--vm" in a else None
    vmts = [r["t"] for r in vm] if vm else None
    labels = a[a.index("--labels") + 1].split(",") if "--labels" in a else []
    for k, i in enumerate(first_rounds(rs)):
        lab = labels[k] if k < len(labels) else "req%d" % k
        steady = st.median(r["ms"] for r in rs[i + 5: i + 40]) if len(rs) > i + 6 else 0
        print("\n%s (offset %d, steady p50 %.1f ms)" % (lab, rs[i]["off"], steady))
        describe("first round", rs[i], cmd, vm, vmts)
        if i + 1 < len(rs):
            describe("second round", rs[i + 1], cmd, vm, vmts)
        if i + 5 < len(rs):
            describe("sixth round (steady)", rs[i + 5], cmd, vm, vmts)


if __name__ == "__main__":
    main()
