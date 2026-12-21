#!/usr/bin/env python3
"""layerprof_report.py [--rank 1|2] [--min-rows 1000] [--last N] [--text FILE]

Aggregate the [LAYERPROF] blocks (exo session.py _LayerProf, EXO_PREFILL_LAYER_PROF=1) of the live lane's prefills: one row per fenced layer (a row covers the layers since the previous fence,
so with EXO_PREFILL_FENCE_EVERY=2 it covers two) with mean wall / GPU-busy / gap over the prefills and its share of the prefill, then the split into rows that contain an INDEXER layer
(2, 8, 14, 20, 24, 28, 32, 36) and the rest, plus the time outside the fences (embed / head / tail / the draft feed) and the part of the prefill wall the layers do not explain.
Reads ~/exo.log on the Studio (rank 1 = Studio 1 by default) or a saved text with --text.
"""
import argparse
import os
import re
import statistics as st
import subprocess

INDEXER_LAYERS = {2, 8, 14, 20, 24, 28, 32, 36}
S = {1: [os.path.expanduser("~/.hermes/bin/s1")], 2: ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "macstudio-m4-2"]}
CMD = r"sed -e 's/\x1b\[[0-9;]*m//g' ~/exo.log | grep -a '\[LAYERPROF\]' | sed -e 's/^.*\[LAYERPROF\]/[LAYERPROF]/'"


def blocks(text):
    cur = None
    for ln in text.splitlines():
        ln = ln.strip()
        m = re.match(r"\[LAYERPROF\] rows=(\d+) fences=(\d+) prefill wall=([\d.]+)s gpu=([\d.]+)s \| inside fences wall=([\d.]+)s gpu=([\d.]+)s \| outside .* wall=([\d.]+)s gpu=([\d.]+)s", ln)
        if m:
            if cur:
                yield cur
            cur = dict(rows=int(m[1]), fences=int(m[2]), wall=float(m[3]), gpu=float(m[4]), in_wall=float(m[5]), in_gpu=float(m[6]), out_wall=float(m[7]), out_gpu=float(m[8]), layers={})
            continue
        m = re.match(r"\[LAYERPROF\] L(\d+)(?:\.(attn|ffn))? (.*?)\s+n=(\d+) wall=\s*([\d.]+) ms gpu=\s*([\d.]+) ms gap=\s*(-?[\d.]+) ms", ln)
        if m and cur is not None:
            cur["layers"][(int(m[1]), m[2] or "")] = (m[3].strip(), float(m[5]), float(m[6]), int(m[4]))
    if cur:
        yield cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--min-rows", type=int, default=1000)
    ap.add_argument("--last", type=int, default=12)
    ap.add_argument("--text", default="")
    a = ap.parse_args()
    if a.text:
        text = open(a.text, errors="replace").read()
    else:
        text = subprocess.run(S[a.rank] + [CMD], capture_output=True, text=True, timeout=180).stdout
    bs = [b for b in blocks(text) if b["rows"] >= a.min_rows][-a.last:]
    if not bs:
        print("no [LAYERPROF] blocks with rows >= %d" % a.min_rows)
        return 1
    n = len(bs)
    print("%d prefills (rows %s)" % (n, sorted({b["rows"] for b in bs})))
    wall = st.mean(b["wall"] for b in bs)
    gpu = st.mean(b["gpu"] for b in bs)
    print("prefill wall %.2f s (min %.2f max %.2f), GPU-busy %.2f s (%.0f%%), not GPU %.2f s" % (wall, min(b["wall"] for b in bs), max(b["wall"] for b in bs), gpu, 100 * gpu / wall, wall - gpu))
    print("inside fences: wall %.2f gpu %.2f | outside (embed / head / tail / draft feed): wall %.2f gpu %.2f" % (
        st.mean(b["in_wall"] for b in bs), st.mean(b["in_gpu"] for b in bs), st.mean(b["out_wall"] for b in bs), st.mean(b["out_gpu"] for b in bs)))
    keys = sorted({k for b in bs for k in b["layers"]}, key=lambda k: (k[0], k[1] != "attn"))
    split = any(k[1] for k in keys)
    ids = sorted({k[0] for k in keys})
    step = 1 if split else min((y - x for x, y in zip(ids, ids[1:])), default=1)
    print("\nlayer rows (a row covers the %d layer(s) ending at its id); mean over prefills, ms:" % step)
    print("  %-5s %-22s %9s %9s %9s %7s %6s" % ("row", "kind", "wall", "gpu", "gap", "busy", "share"))
    tot = {"idx": [0.0, 0.0], "rest": [0.0, 0.0]}
    parts = {"attn": [0.0, 0.0], "ffn": [0.0, 0.0], "": [0.0, 0.0]}
    for key in keys:
        i, part = key
        vals = [b["layers"][key] for b in bs if key in b["layers"]]
        kind = vals[0][0]
        w = st.mean(v[1] for v in vals)
        g = st.mean(v[2] for v in vals)
        has_idx = any(l in INDEXER_LAYERS for l in range(i - step + 1, i + 1))
        tot["idx" if has_idx else "rest"][0] += w
        tot["idx" if has_idx else "rest"][1] += g
        parts[part][0] += w
        parts[part][1] += g
        print("  L%02d%s%-5s %-22s %9.1f %9.1f %9.1f %6.0f%% %5.1f%%" % (i, "*" if has_idx else " ", ("." + part) if part else "", kind, w, g, w - g, 100 * g / max(w, 1e-9), 100 * w / (wall * 1000)))
    if split:
        for part, (w, g) in parts.items():
            if part:
                print("  all %-4s halves: wall %6.2f s  gpu %6.2f s  gap %5.2f s = %4.1f%% of the prefill wall" % (part, w / 1000, g / 1000, (w - g) / 1000, 100 * w / (wall * 1000)))
    print("\n  (* = the row contains an indexer layer)")
    for k, name in (("idx", "rows with an indexer layer"), ("rest", "all other rows")):
        w, g = tot[k]
        print("  %-30s wall %7.2f s  gpu %7.2f s  gap %6.2f s  = %4.1f%% of the prefill wall" % (name, w / 1000, g / 1000, (w - g) / 1000, 100 * w / (wall * 1000)))
    unexplained = wall - sum(v[0] for v in tot.values()) / 1000 - st.mean(b["out_wall"] for b in bs)
    print("  not inside any fence and not 'outside': %.2f s" % unexplained)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
