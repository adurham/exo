#!/usr/bin/env python3
"""Expert-residency budget per Studio pair, re-based on the MEASURED Qwen4 lane footprint (2026-12-17) and the tap study's warm-agent LRU curve.

  f = (PAIR - 2*q - 2*(REST + KV + d)) / TOT        (decision_surface_v2.py constants: pair usable 220 GiB, EXL3 experts 184.2 GiB)
  q = the Qwen4 lane's physical footprint per Studio in GiB (both Studios hold the same expert share under TP, so the BUSIER lane sets it),
  d = the DSv4.1 per-rank 'demand' reserve (prefill transients; 14.7 GiB is an unmeasured guess in the model).

Measured (vmmap -summary, 2026-12-16 23:5x): Studio 1 lane physical footprint 71.4 GiB (peak 84.7), Studio 2 lane 58.6 GiB (peak 58.9, restarted 2 h earlier, no
traffic since). The oQ8e checkpoint is 57.8 GiB of which the n-gram tables are 21.5 GiB (37%); the mlx_vlm fork can keep a quantized n-gram table on SSD
(ple_storage.prepare_external_ple_model), which the live lane does not use. Model-card figures: oQ6e 45.4 GiB (28.7 with the n-gram table offloaded),
oQ5e 39.0 GiB (24.7 offloaded). Dynamic caches (KV, prefix cache, buffers) on Studio 1 = 71.4 - 57.8 = 13.6 GiB at the time of measurement.
"""

PAIR, REST, KV, TOT = 220.0, 10.0, 0.3, 184.2
CURVE = [(0.39, 12.3), (0.49, 15.6), (0.59, 18.9), (0.70, 22.7)]  # tap study, pooled warm agent traffic, plain LRU, Qwen4 loaded but idle
DEMAND = (14.7, 8.0, 4.0)
NGRAM_OQ8E, DYN_NOW = 21.5, 13.6
ROWS = [
    ("today: oQ8e, n-gram table resident, caches as measured (Studio 1)", 71.4),
    ("today, Studio 2's lane (weights only, no traffic yet)", 58.6),
    ("oQ8e + n-gram table on SSD, caches as measured", 71.4 - NGRAM_OQ8E),
    ("oQ8e + n-gram offload + Qwen4 caches trimmed to 4 GiB (the plan's old 40.3)", 57.8 - NGRAM_OQ8E + 4.0),
    ("oQ6e + n-gram offload + caches 4 GiB", 28.7 + 4.0),
    ("oQ5e + n-gram offload + caches 4 GiB", 24.7 + 4.0),
]


def resident(q, d):
    return max(0.0, min(1.0, (PAIR - 2 * q - 2 * (REST + KV + d)) / TOT))


def toks(f):
    if f < CURVE[0][0]:
        return f"<{CURVE[0][1]:.0f}"
    if f > CURVE[-1][0]:
        return f">={CURVE[-1][1]:.0f}"
    for (f0, t0), (f1, t1) in zip(CURVE, CURVE[1:]):
        if f0 <= f <= f1:
            return f"{t0 + (t1 - t0) * (f - f0) / (f1 - f0):.1f}"
    return "?"


def main():
    print("| Qwen4 lane per Studio | GiB | " + " | ".join(f"demand {d:g} GiB" for d in DEMAND) + " |")
    print("|---|---|" + "---|" * len(DEMAND))
    for name, q in ROWS:
        print(f"| {name} | {q:.1f} | " + " | ".join(f"{resident(q, d):.0%} ({toks(resident(q, d))} tok/s)" for d in DEMAND) + " |")
    print()
    print("12 tok/s (kill line) is ~39% resident, 20 tok/s ~60-62% on agent traffic with plain LRU (segmented LRU: ~60%). One GiB of q or of d = 1.1 points.")
    print("Lane GiB per Studio that a residency target allows, by demand reserve " + " / ".join(f"{d:g}" for d in DEMAND) + ":")
    for f in (0.39, 0.49, 0.59, 0.65):
        print(f"  {f:.0%}: " + " / ".join(f"{(PAIR - f * TOT - 2 * (REST + KV + d)) / 2:.1f}" for d in DEMAND))


main()
