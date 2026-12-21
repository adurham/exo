#!/usr/bin/env python3
"""dot_census2.py FILE.dot [--top N] [--cost-us 8.0] -- kernel-launch census of an MLX lazy graph written by mx.export_to_dot (EXO_DSV41_DOT_AT / EXO_DSV41_DOT_LAYER_AT).

FORMAT (as mx.export_to_dot writes it): per primitive INSTANCE, in topological order:
    { 502926432664 [label ="Reshape", shape=rectangle]; }      the primitive (numeric id = its address)
    "K" -> 502926432664                                          one line per INPUT array
    { "L"; }   502926432664 -> "L"                               its OUTPUT array(s)
Arrays are quoted names (`{ rank=source; "A"; }` = an already evaluated leaf: weights, caches, ids) and launch nothing. The SAME primitive id is printed again for every output array of a multi-output op
and for a primitive object shared by several nodes, so a graph keyed on the id alone merges unrelated nodes and invents cycles: here every declaration is an INSTANCE with its own inputs, and instances with the same
(id, inputs) are one launch. A pure VIEW (Reshape, Squeeze, ExpandDims, Transpose, Broadcast*, AsStrided, Flatten, Unflatten, View, StopGradient, Depends, NoOp) is metadata only in MLX: counted apart.
Prints: primitive counts, the launching count, the longest chain of dependent LAUNCHING primitives (the serial depth) with its ops, the level profile, and depth * --cost-us. The per-dependent-launch cost is NOT 1.7 us on this
lane: the uncensor hook's ~310 ops cost 2.3-3.1 ms = ~8-10 us each; calibrate with the HOOK-off A/B of chainH8 arm NB.
"""
import argparse
import collections
import re
import sys

VIEWS = {"Reshape", "Squeeze", "ExpandDims", "Transpose", "BroadcastAxes", "Broadcast", "AsStrided", "Flatten", "Unflatten", "View", "StopGradient", "Depends", "NoOp"}
PRIM = re.compile(r'^\s*\{\s*(\d+)\s*\[\s*label\s*=\s*"([^"]*)"')
EDGE = re.compile(r'^\s*("?[\w.\-]+"?)\s*->\s*("?[\w.\-]+"?)\s*$')


def parse(path):
    """-> (nodes, n_edge_lines, n_decl_lines): nodes = {key: (label, [input arrays], [output arrays])} keyed by (id, inputs)."""
    inst = []                                   # [id, label, inputs, outputs]
    cur = None
    n_edges = 0
    for ln in open(path, errors="replace"):
        m = PRIM.match(ln)
        if m:
            lab = m.group(2).split("\\n")[0].split()
            cur = [m.group(1), lab[0] if lab else "?", [], []]
            inst.append(cur)
            continue
        m = EDGE.match(ln.strip())
        if m and cur is not None:
            n_edges += 1
            u, v = m.group(1), m.group(2)
            if u.startswith('"') and not v.startswith('"') and v == cur[0]:
                cur[2].append(u.strip('"'))
            elif not u.startswith('"') and v.startswith('"') and u == cur[0]:
                cur[3].append(v.strip('"'))
    nodes = {}
    for pid, lab, ins, outs in inst:
        key = (pid, tuple(sorted(ins)))
        if key in nodes:
            nodes[key][2].extend(o for o in outs if o not in nodes[key][2])
        else:
            nodes[key] = (lab, list(ins), list(outs))
    return nodes, n_edges, len(inst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--cost-us", type=float, default=8.0)
    ap.add_argument("--pairs", type=int, default=0, help="print the N most frequent adjacent launching-op pairs (views looked through): the fusable patterns")
    a = ap.parse_args()
    nodes, n_edges, n_decl = parse(a.file)
    producer = {}
    for k, (_lab, _ins, outs) in nodes.items():
        for o in outs:
            producer[o] = k
    cnt = collections.Counter(lab for lab, _i, _o in nodes.values())
    views = sum(c for p, c in cnt.items() if p in VIEWS)
    launching = len(nodes) - views
    print("%s: %d primitive declarations -> %d distinct nodes (%d launching, %d view/no-op), %d edge lines" % (a.file, n_decl, len(nodes), launching, views, n_edges))
    print("\nprimitive census (top %d):" % a.top)
    for p, c in cnt.most_common(a.top):
        print("  %-26s %6d  %5.1f%%%s" % (p, c, 100.0 * c / max(1, len(nodes)), "  (view)" if p in VIEWS else ""))
    succ = collections.defaultdict(set)
    indeg = collections.Counter()
    for k, (_lab, ins, _outs) in nodes.items():
        for arr in ins:
            p = producer.get(arr)
            if p is not None and p != k and k not in succ[p]:
                succ[p].add(k)
                indeg[k] += 1
    order, q = [], collections.deque([k for k in nodes if indeg[k] == 0])
    while q:
        u = q.popleft()
        order.append(u)
        for v in succ.get(u, ()):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(nodes):
        print("\nWARNING: %d nodes are in a cycle / unreachable as parsed: chain numbers are partial" % (len(nodes) - len(order)))
    depth, parent = {}, {}
    for u in order:
        du = depth.get(u, 0) + (1 if nodes[u][0] not in VIEWS else 0)
        depth[u] = du
        for v in succ.get(u, ()):
            if du > depth.get(v, 0):
                depth[v] = du
                parent[v] = u
    if depth:
        end = max(depth, key=lambda n: depth[n])
        chain, n = [], end
        while n is not None:
            if nodes[n][0] not in VIEWS:
                chain.append(nodes[n][0])
            n = parent.get(n)
        chain.reverse()
        print("\nlongest dependent chain: %d launching primitives -> %.2f ms at %.1f us per dependent launch" % (depth[end], depth[end] * a.cost_us / 1000.0, a.cost_us))
        print("  ops on it:", ", ".join("%s %d" % (p, c) for p, c in collections.Counter(chain).most_common(16)))
        lv = collections.Counter(depth[n] for n in nodes if nodes[n][0] not in VIEWS and n in depth)
        if lv:
            widths = [lv[k] for k in sorted(lv)]
            serial = sum(1 for w in widths if w == 1)
            print("level profile: %d levels, mean width %.2f, %d levels (%.0f%%) hold a single launch" % (len(widths), sum(widths) / len(widths), serial, 100.0 * serial / len(widths)))
    print("\nall %d launches serial at %.1f us each: %.1f ms (upper bound; the chain above is the dependent lower bound)" % (launching, a.cost_us, launching * a.cost_us / 1000.0))
    if a.pairs:
        def launch_inputs(k, seen=None):
            """The nearest LAUNCHING producers of node k's inputs, looking through views."""
            out = []
            for arr in nodes[k][1]:
                p = producer.get(arr)
                hops = 0
                while p is not None and nodes[p][0] in VIEWS and hops < 50:
                    nxt = [producer.get(x) for x in nodes[p][1]]
                    p = nxt[0] if nxt else None
                    hops += 1
                if p is not None and nodes[p][0] not in VIEWS:
                    out.append(p)
            return out
        pairs = collections.Counter()
        for k, (lab, _i, _o) in nodes.items():
            if lab in VIEWS:
                continue
            for p in set(launch_inputs(k)):
                pairs[(nodes[p][0], lab)] += 1
        print("\nadjacent launching-op pairs (producer -> consumer), top %d; a chain of cheap elementwise ops here is one fused kernel under mx.compile:" % a.pairs)
        for (p, c), n in pairs.most_common(a.pairs):
            print("  %-34s -> %-34s %5d" % (p[:34], c[:34], n))


if __name__ == "__main__":
    sys.exit(main())
