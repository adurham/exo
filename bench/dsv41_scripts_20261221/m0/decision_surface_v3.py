#!/usr/bin/env python3
"""Decision surface v3: v2's memory arithmetic, but with the MEASURED expert-miss curve from the R1 routing traces (curves.json) instead of the
assumed 0.48*(1-f)^3, the measured resident compute time, and the measured refusal-hook cost.

  decision_surface_v3.py [--curves PATH] [--t-compute-ms 30.4] [--hook-ms 3.3]

Memory model (unchanged from v2): pair usable 220 GiB; non-expert 25 GiB per rank (REST 10 + KV 0.3 + demand 14.7); the two Qwen4 lanes sit
beside it at the stated footprint. f = resident share of the routed experts. Decode: tok/s = 1 / (t_compute + (1-overlap) * t_io), t_io =
lookups_per_token * miss(f) * expert_bytes * share / bandwidth. Prefill (long cold prompt, 100K): compute at the measured cold rate plus the
expert reads of every chunk. EVERYTHING here is a model fed by traces of 13+ real conversations; SSD bandwidth is an assumption (3-5 GB/s
effective per Studio, 8 optimistic), not measured on these machines under this access pattern: R2 measures that.
"""
import argparse
import bisect
import json

GiB = 2**30
PAIR = 220.0
EXPERTS = {  # name: (total routed-expert GiB, MiB per expert)
    "4-bit MXFP4": (268.9, 17.9),
    "3-bit affine": (221.5, 14.8),
    "2.5-bit affine": (185.6, 12.1),
    "EXL3 2.9 bpw": (184.2, 11.9),
}
QWEN = {"Qwen4 diet (oQ8e, n-gram on SSD, 8-bit KV)": 39.0 + 1.3, "Qwen4 oQ6e + diet": 29.0 + 1.3}
NONEXP = 2 * (10.0 + 0.3 + 14.7)
COLD_PREFILL_TPS = 255.0  # measured cold prefill, pass B, 8K-35K prompts


def interp(points, f, key):
    xs = [p["f"] for p in points]
    ys = [key(p) for p in points]
    if f <= xs[0]:
        return ys[0]
    if f >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, f)
    t = (f - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] + t * (ys[i] - ys[i - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default="/mnt/vault/dsv41-1214-4bit/r1/curves.json")
    ap.add_argument("--t-compute-ms", type=float, default=None)
    ap.add_argument("--hook-ms", type=float, default=3.3)
    a = ap.parse_args()
    c = json.load(open(a.curves))
    pts = c["points"]
    tc = (a.t_compute_ms or c["t_compute_ms"]) / 1000.0
    hook = a.hook_ms / 1000.0
    lpt = sum(p["dec_lookups_per_token"] for p in pts) / len(pts)
    print(f"inputs: {c['requests']} traced requests, T_compute {tc * 1000:.1f} ms/token (DSpark on), hook +{a.hook_ms} ms, {lpt:.0f} expert lookups per token (unique per layer per pass / accepted tokens)")
    print("pass line: 20 tok/s = 50 ms/token; kill line 12 tok/s = 83 ms/token\n")
    has_cold = all("pre_cold" in p for p in pts)

    def decode(f, mib, share, bw, ov, t_c):
        m = interp(pts, f, lambda p: p["dec_miss"])
        t_io = lpt * m * mib * 2**20 * share / (bw * 1e9)
        return 1.0 / (t_c + (1 - ov) * t_io)

    def prefill_tps(f, mib, share, bw, chunk):
        if not has_cold:
            return float("nan")
        m = interp(pts, f, lambda p: p["pre_cold"][str(chunk)]["miss"])
        lp = interp(pts, f, lambda p: p["pre_cold"][str(chunk)]["lookups_per_token"])
        t_io = lp * m * mib * 2**20 * share / (bw * 1e9)  # seconds per token
        return 1.0 / (1.0 / COLD_PREFILL_TPS + t_io)

    hdr = (f"{'experts':16s} {'Qwen4 neighbour':44s} {'resident':>8s} {'miss':>6s} | decode tok/s, hook on, col-split 0.67: "
           f"{'3 GB/s':>7s} {'5 GB/s':>7s} {'5+25%ov':>8s} {'8 GB/s':>7s} | prefill tok/s @5 GB/s chunk 2K/4K/8K")
    print(hdr)
    for en, (tot, mib) in EXPERTS.items():
        for qn, qgib in QWEN.items():
            budget = PAIR - 2 * qgib - NONEXP
            f = min(1.0, budget / tot)
            if f < 0.125:
                continue
            m = interp(pts, f, lambda p: p["dec_miss"])
            t_c = tc + hook
            d3, d5, d5o, d8 = (decode(f, mib, 0.67, 3, 0, t_c), decode(f, mib, 0.67, 5, 0, t_c), decode(f, mib, 0.67, 5, 0.25, t_c), decode(f, mib, 0.67, 8, 0, t_c))
            pf = "/".join(f"{prefill_tps(f, mib, 0.67, 5, ch):5.0f}" for ch in (2048, 4096, 8192))
            print(f"{en:16s} {qn:44s} {f * 100:7.0f}% {m * 100:5.1f}% | {d3:30.1f} {d5:7.1f} {d5o:8.1f} {d8:7.1f} | {pf}")
    print("\nresident share needed for 20 tok/s decode (hook on), by SSD bandwidth and expert size:")
    for en, (tot, mib) in EXPERTS.items():
        row = []
        for bw, ov in ((3, 0.0), (5, 0.0), (5, 0.25), (8, 0.0)):
            need = next((p["f"] for p in pts if decode(p["f"], mib, 0.67, bw, ov, tc + hook) >= 20.0), None)
            row.append(f"{bw} GB/s{'+25%ov' if ov else ''}: {'>' + str(pts[-1]['f']) if need is None else str(round(need * 100)) + '%'}")
        print(f"  {en:16s} " + " | ".join(row))
    print("\nmemory view: the resident share each configuration can afford is the `resident` column above; 'needed' is read off the measured miss curve.")


if __name__ == "__main__":
    main()
