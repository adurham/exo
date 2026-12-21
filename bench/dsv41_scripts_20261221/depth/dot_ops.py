#!/usr/bin/env python3
"""dot_ops.py FILE.dot [--from N] [--count M] [--views] -- the primitives of an mx.export_to_dot graph in the order they were declared (= a topological order of the lazy graph), one line per launching primitive with
its number of input arrays; runs of the same op are collapsed (`AsType x3`). Views (Reshape / ExpandDims / ...) are skipped unless --views. Use it to read what one layer / draft stage actually launches."""
import argparse
import re

PRIM = re.compile(r'^\s*\{\s*(\d+)\s*\[\s*label\s*=\s*"([^"]*)"')
EDGE = re.compile(r'^\s*("?[\w.\-]+"?)\s*->\s*("?[\w.\-]+"?)\s*$')
VIEWS = {"Reshape", "Squeeze", "ExpandDims", "Transpose", "BroadcastAxes", "Broadcast", "AsStrided", "Flatten", "Unflatten", "View", "StopGradient", "Depends", "NoOp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--views", action="store_true")
    a = ap.parse_args()
    nodes = []                     # [label, n_inputs]
    for ln in open(a.file, errors="replace"):
        m = PRIM.match(ln)
        if m:
            lab = m.group(2).split("\\n")[0].split()
            nodes.append([lab[0] if lab else "?", 0, m.group(1)])
            continue
        m = EDGE.match(ln.strip())
        if m and nodes and m.group(1).startswith('"') and not m.group(2).startswith('"') and m.group(2) == nodes[-1][2]:
            nodes[-1][1] += 1
    shown = [n for n in nodes if a.views or n[0] not in VIEWS]
    print("%d nodes, %d shown; listing %d..%d" % (len(nodes), len(shown), a.start, a.start + a.count))
    out, run, prev = [], 0, None
    for lab, nin, _id in shown[a.start:a.start + a.count]:
        key = "%s(%d)" % (lab[:46], nin)
        if key == prev:
            run += 1
        else:
            if prev:
                out.append(prev + ("x%d" % run if run > 1 else ""))
            prev, run = key, 1
    if prev:
        out.append(prev + ("x%d" % run if run > 1 else ""))
    line = ""
    for o in out:
        if len(line) + len(o) + 3 > 200:
            print(line)
            line = ""
        line += o + " | "
    print(line)


if __name__ == "__main__":
    main()
