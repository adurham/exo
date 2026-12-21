#!/usr/bin/env python3
"""dot_census.py FILE.dot [--top N] [--cost-us 2.4] -- kernel-launch census of an MLX lazy graph dumped by EXO_DSV41_DOT_AT=N (mx.export_to_dot): nodes by primitive, the longest dependent chain, and a launch-latency estimate.

Parses generic graphviz: nodes `ID [label="..."]` and edges `A -> B` (A feeds B; if the file orders them the other way round the longest-path numbers are the same). A node whose primitive is a pure VIEW (Reshape, Squeeze,
ExpandDims, Slice of a contiguous range, Transpose, BroadcastAxes, AsStrided, Flatten, Unflatten...) does not launch a kernel on its own (MLX makes it a metadata change), so it is counted separately and does not add to the chain.
Outputs: total nodes, launching nodes, views; per-primitive counts; the longest path in LAUNCHING nodes (the serial dependency depth: each dependent launch costs ~2-5 us of barrier + dispatch latency on the GPU even when
the kernel itself is tiny); the width profile (nodes per level); and the estimated launch-chain time = depth * --cost-us.
"""
import argparse
import collections
import re
import sys

VIEWS = {"Reshape", "Squeeze", "ExpandDims", "Transpose", "BroadcastAxes", "Broadcast", "AsStrided", "Flatten", "Unflatten", "View", "StopGradient", "Depends", "Load", "NoOp"}
NODE = re.compile(r'^\s*"?([\w:.\-]+)"?\s*\[([^\]]*)\]')
EDGE = re.compile(r'^\s*"?([\w:.\-]+)"?\s*->\s*"?([\w:.\-]+)"?')
LABEL = re.compile(r'label\s*=\s*"([^"]*)"')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--cost-us", type=float, default=2.4)
    a = ap.parse_args()
    label, edges = {}, []
    for ln in open(a.file, errors="replace"):
        m = EDGE.match(ln)
        if m:
            edges.append((m.group(1), m.group(2)))
            continue
        m = NODE.match(ln)
        if m:
            lab = LABEL.search(m.group(2))
            label[m.group(1)] = (lab.group(1) if lab else m.group(1)).split("\\n")[0].strip()
    nodes = set(label) | {x for e in edges for x in e}
    for n in nodes:
        label.setdefault(n, n)
    prim = {n: re.sub(r"[^A-Za-z0-9_]", "", label[n].split()[0]) if label[n].split() else "?" for n in nodes}
    cnt = collections.Counter(prim.values())
    views = sum(c for p, c in cnt.items() if p in VIEWS)
    launching = len(nodes) - views
    print("%s: %d nodes, %d edges | launching %d, views/no-op %d" % (a.file, len(nodes), len(edges), launching, views))
    print("\nprimitive census (top %d):" % a.top)
    for p, c in cnt.most_common(a.top):
        print("  %-28s %6d  %5.1f%%%s" % (p, c, 100.0 * c / len(nodes), "  (view)" if p in VIEWS else ""))
    # longest path in launching nodes (Kahn order; edges point producer -> consumer; if most edges point the other way the result is the same longest chain)
    succ = collections.defaultdict(list)
    indeg = collections.Counter()
    for u, v in edges:
        succ[u].append(v)
        indeg[v] += 1
    order, q = [], collections.deque([n for n in nodes if indeg[n] == 0])
    while q:
        u = q.popleft()
        order.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(nodes):
        print("\nWARNING: %d nodes are in a cycle or unreachable (graph file not a DAG as parsed): chain numbers are partial" % (len(nodes) - len(order)))
    depth, parent = {}, {}
    for u in order:
        du = depth.get(u, 0) + (0 if prim[u] in VIEWS else 1)
        depth[u] = du
        for v in succ[u]:
            if du > depth.get(v, 0):
                depth[v] = du
                parent[v] = u
    end = max(depth, key=lambda n: depth[n]) if depth else None
    if end is not None:
        chain, n = [], end
        while n is not None:
            if prim[n] not in VIEWS:
                chain.append(prim[n])
            n = parent.get(n)
        chain.reverse()
        print("\nlongest dependent chain: %d launching nodes -> %.1f ms at %.1f us per dependent launch" % (depth[end], depth[end] * a.cost_us / 1000.0, a.cost_us))
        run = collections.Counter(chain)
        print("  primitives on the chain:", ", ".join("%s %d" % (p, c) for p, c in run.most_common(14)))
        print("  first 40:", " ".join(chain[:40]))
    lv = collections.Counter(depth.values())
    if lv:
        widths = [lv[k] for k in sorted(lv)]
        print("\nlevel profile: %d levels, mean width %.2f, nodes at width 1: %d levels (%.0f%% of levels are strictly serial)" % (len(widths), sum(widths) / len(widths), sum(1 for w in widths if w == 1), 100.0 * sum(1 for w in widths if w == 1) / len(widths)))
    print("\nlaunch-latency estimate if every launching node costs %.1f us: %.1f ms (serial upper bound); chain-only: see above" % (a.cost_us, launching * a.cost_us / 1000.0))


if __name__ == "__main__":
    sys.exit(main())
