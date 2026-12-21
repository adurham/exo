#!/usr/bin/env python3
"""subprof_report.py TEXT [--min-rows 1000] -- per-PART GPU/wall of a prefill from an EXO_PREFILL_LAYER_PROF=split2 lane (EXO_PREFILL_FENCE_EVERY=1 MLX_GPU_TIME=1).

TEXT = the harvested `[LAYERPROF]` + `PREFILLMEM` lines of the lane log (one block per prefill: a `rows=N fences=...` header, then one line per (layer, part)). Parts inside the attention half:
qkv (hc mix + norm + the q/kv projections, rope, fp8 fake-quant), comp (compressor, kv-source layers), idx (the indexer), sdpa (sparse attention), oproj (output projection + all_sum), attn (the rest: hc_expand);
inside the MoE half: gate (hc mix + norm + router), experts (the segmented GEMM), tail (combine + sharded shared expert + all_sum), ffn (the rest: hc_expand).
Prints, over the prefills with enough rows, mean ms per part for PLAIN layers (no indexer, not the first two / last) and for the INDEXER layers, and the totals over all 40 layers.
"""
import argparse
import re
import statistics as st

INDEXER_LAYERS = {2, 8, 14, 20, 24, 28, 32, 36}
ORDER = ["pre", "engr", "head", "q.a", "q.b", "qkv", "comp", "i.coarse", "i.cand", "i.topb", "i.exact", "i.cons", "idx", "sdpa", "o.a", "oproj", "attn", "gate", "experts", "t.comb", "t.sh", "tail", "ffn"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--min-rows", type=int, default=1000)
    a = ap.parse_args()
    blocks, cur = [], None
    for ln in open(a.text, errors="replace"):
        m = re.search(r"LAYERPROF\] rows=(\d+) fences=\d+ prefill wall=([\d.]+)s gpu=([\d.]+)s", ln)
        if m:
            cur = dict(rows=int(m[1]), wall=float(m[2]), gpu=float(m[3]), parts={})
            blocks.append(cur)
            continue
        m = re.search(r"LAYERPROF\] L(\d+)\.([\w.]+)\s+(.*?)\s+n=\d+ wall=\s*([\d.]+) ms gpu=\s*([\d.]+) ms", ln)
        if m and cur is not None:
            cur["parts"][(int(m[1]), m[2])] = (float(m[4]), float(m[5]))
    bs = [b for b in blocks if b["rows"] >= a.min_rows and b["parts"]]
    if not bs:
        print("no split2 blocks")
        return 1
    print("%d prefills (rows %s): wall %.2f s, gpu %.2f s" % (len(bs), sorted({b["rows"] for b in bs}), st.mean(b["wall"] for b in bs), st.mean(b["gpu"] for b in bs)))
    keys = sorted({k for b in bs for k in b["parts"]})
    mean = {k: (st.mean(b["parts"][k][0] for b in bs if k in b["parts"]), st.mean(b["parts"][k][1] for b in bs if k in b["parts"])) for k in keys}
    layers = sorted({k[0] for k in keys})
    plain = [l for l in layers if l not in INDEXER_LAYERS and 2 <= l <= 38]
    print("\nPLAIN layers (%d: no indexer, L2..L38): mean per layer, ms" % len(plain))
    print("  %-8s %9s %9s %8s" % ("part", "wall", "gpu", "gap"))
    tw = tg = 0.0
    for p in ORDER:
        v = [mean[(l, p)] for l in plain if (l, p) in mean]
        if v:
            w, g = st.mean(x[0] for x in v), st.mean(x[1] for x in v)
            tw += w
            tg += g
            print("  %-8s %9.1f %9.1f %8.1f" % (p, w, g, w - g))
    print("  %-8s %9.1f %9.1f %8.1f   x %d layers = wall %.2f s, gpu %.2f s" % ("TOTAL", tw, tg, tw - tg, len(plain), tw * len(plain) / 1000, tg * len(plain) / 1000))
    idx = [l for l in layers if l in INDEXER_LAYERS]
    print("\nINDEXER layers: ms per layer (wall / gpu)")
    print("  %-5s " % "layer" + " ".join("%-11s" % p for p in ORDER))
    for l in idx:
        print("  L%02d   " % l + " ".join(("%4.0f/%-5.0f  " % mean[(l, p)]) if (l, p) in mean else "%-11s" % "-" for p in ORDER))
    allw = {p: sum(mean[(l, p)][0] for l in layers if (l, p) in mean) for p in ORDER}
    allg = {p: sum(mean[(l, p)][1] for l in layers if (l, p) in mean) for p in ORDER}
    print("\nALL layers, per part: wall s / gpu s")
    for p in ORDER:
        if allw[p]:
            print("  %-8s %6.2f / %6.2f" % (p, allw[p] / 1000, allg[p] / 1000))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
