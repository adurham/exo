#!/usr/bin/env python3
"""dot_whatif.py FILE.dot [FILE.dot ...] [--us 4.0] [--layers 43] -- Fable's step 0: which launch-removal rewrites shorten the DEPENDENT chain of a decode graph, and by how much (no lane time).

Reads graphs written by mx.export_to_dot (see dot_census2.py for the format), contracts the pure views, and recomputes the longest chain of dependent LAUNCHING primitives after each scenario removes (= merges into a neighbour) a set of nodes:
  S0  baseline
  S1  every AsType removed                              (upper bound for any cast-removal work)
  S2  the 2nd cast of every AsType -> AsType pair        (graph rewrite; exact only when the pair is a round trip through a wider dtype)
  S3  the casts around every QuantizedMatmul             (fp32<->fp16 in/out folded into the qmm kernel: the 'lever C' fp32-in/fp32-out qmm)
  S4  RMSNorm: Square -> Sum and Sum -> Compiled* merged (one rms_norm-style kernel instead of cast, square, sum, compiled tail)
  S5  VERTICAL ELEMENTWISE FUSION (mx.compile): an elementwise node with exactly one launching consumer that is elementwise merges into it
  S6  S3 + S4 + S5                                       (everything that keeps each op's rounding)
  S7  S1 + S4 + S5                                       (theoretical ceiling)
Only the LONGEST CHAIN matters on this GPU (sibling launches overlap: the DSV41_AFFINE_FUSE arm gained 0.0 ms), so a scenario is priced by (chain before - chain after) x --us per launch.
The graphs carry NO dtypes: this tool says WHERE the time is, not whether a rewrite is bit-exact (that is a separate gate: per-layer tensor equality on a Studio).
"""
import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dot_census2 import VIEWS, parse  # noqa: E402

ELEMENTWISE = {"AsType", "Add", "Subtract", "Multiply", "Divide", "Square", "Negative", "Maximum", "Minimum", "Select", "Sigmoid", "Exp", "Log", "Sqrt", "Rsqrt", "Abs", "Tanh", "Erf", "Power", "Remainder",
               "Equal", "NotEqual", "Greater", "GreaterEqual", "Less", "LessEqual", "LogicalNot", "LogicalAnd", "LogicalOr", "Round", "Floor", "Ceil", "Sign", "Clip"}


def is_elementwise(lab: str) -> bool:
    return lab in ELEMENTWISE or lab.startswith("Compiled")


def launching_dag(nodes: dict):
    """-> (order, label, preds, succs) over LAUNCHING nodes only (views contracted)."""
    producer = {}
    for k, (_l, _i, outs) in nodes.items():
        for o in outs:
            producer[o] = k
    pred_all = collections.defaultdict(set)
    succ_all = collections.defaultdict(set)
    for k, (_l, ins, _o) in nodes.items():
        for arr in ins:
            p = producer.get(arr)
            if p is not None and p != k:
                pred_all[k].add(p)
                succ_all[p].add(k)
    indeg = {k: len(pred_all[k]) for k in nodes}
    q = collections.deque(k for k in nodes if indeg[k] == 0)
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in succ_all.get(u, ()):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    via = {}                                         # node -> set of launching ancestors reachable through views only
    for u in order:
        s = set()
        for p in pred_all[u]:
            s |= ({p} if nodes[p][0] not in VIEWS else via[p])
        via[u] = s
    launch = [u for u in order if nodes[u][0] not in VIEWS]
    label = {u: nodes[u][0] for u in launch}
    preds = {u: via[u] for u in launch}
    succs = collections.defaultdict(set)
    for u in launch:
        for p in preds[u]:
            succs[p].add(u)
    return launch, label, preds, succs


def chain_len(launch, preds, zero: set) -> int:
    d = {}
    best = 0
    for u in launch:
        base = max((d[p] for p in preds[u]), default=0)
        d[u] = base + (0 if u in zero else 1)
        best = max(best, d[u])
    return best


def scenarios(launch, label, preds, succs) -> dict:
    A = [u for u in launch if label[u] == "AsType"]
    s1 = set(A)
    s2 = {u for u in A if any(label[p] == "AsType" for p in preds[u])}
    s3 = {u for u in A if succs[u] and all(label[v] == "QuantizedMatmul" for v in succs[u])} | {u for u in A if preds[u] and all(label[p] == "QuantizedMatmul" for p in preds[u])}
    s4 = {u for u in launch if label[u] == "Square" and succs[u] and all(label[v] == "Sum" for v in succs[u])} | {u for u in launch if label[u] == "Sum" and succs[u] and all(label[v].startswith("Compiled") for v in succs[u])}
    s5 = set()
    for u in launch:                                  # topological order: a -> b -> c merges a into b, then b into c
        if is_elementwise(label[u]) and len(succs[u]) == 1:
            (v,) = tuple(succs[u])
            if is_elementwise(label[v]):
                s5.add(u)
    return {"S1 all casts": s1, "S2 cast pairs": s2, "S3 qmm casts": s3, "S4 rmsnorm": s4, "S5 ew-fusion": s5, "S6 S3+S4+S5": s3 | s4 | s5, "S7 S1+S4+S5": s1 | s4 | s5}


def longest_path(launch, preds):
    """-> set of nodes on ONE longest dependent chain."""
    d, par = {}, {}
    for u in launch:
        best, bp = 0, None
        for p in preds[u]:
            if d[p] > best:
                best, bp = d[p], p
        d[u], par[u] = best + 1, bp
    end = max(d, key=lambda n: d[n])
    path = set()
    while end is not None:
        path.add(end)
        end = par[end]
    return path


def fusion_groups(launch, label, preds, succs, merged: set) -> list:
    """The vertical elementwise-fusion groups of scenario S5: connected components of the merge edges u -> v (u in `merged`, v its single consumer). -> [(signature, size, on_chain_nodes)]."""
    parent = {u: u for u in launch}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for u in merged:
        (v,) = tuple(succs[u])
        parent[find(u)] = find(v)
    comp = collections.defaultdict(list)
    for u in launch:
        comp[find(u)].append(u)
    chain = longest_path(launch, preds)
    out = []
    for nodes in comp.values():
        if len(nodes) < 2:
            continue
        sig = " ".join("%s%s" % (k, ("x%d" % c) if c > 1 else "") for k, c in sorted(collections.Counter(label[n] for n in nodes).items()))
        out.append((sig, len(nodes), sum(1 for n in nodes if n in chain)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=0, help="print the N most frequent fusion-group signatures (and how many of their nodes sit on the longest chain)")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--us", type=float, default=4.0, help="cost of one DEPENDENT launch (measured 2026-12-20 with the dummy-launch arm: ~4 us)")
    ap.add_argument("--layers", type=int, default=43)
    a = ap.parse_args()
    names = []
    table = []
    for f in a.files:
        nodes, _e, _d = parse(f)
        launch, label, preds, succs = launching_dag(nodes)
        base = chain_len(launch, preds, set())
        sc = scenarios(launch, label, preds, succs)
        row = {"launches": len(launch), "chain": base}
        for name, z in sc.items():
            row[name] = chain_len(launch, preds, z)
            row[name + " L"] = len(launch) - len(z)
        names.append(os.path.basename(f).replace("CEN_s1_dsv41_", "").replace("H_s1_dsv41_", "H:").replace(".dot", ""))
        table.append(row)
    if a.groups:
        for f in a.files:
            nodes, _e, _d = parse(f)
            launch, label, preds, succs = launching_dag(nodes)
            groups = fusion_groups(launch, label, preds, succs, scenarios(launch, label, preds, succs)["S5 ew-fusion"])
            agg = collections.defaultdict(lambda: [0, 0, 0])
            for sig, size, on in groups:
                agg[sig][0] += 1
                agg[sig][1] += size - 1                      # launches saved if each group becomes one kernel
                agg[sig][2] += on
            print("\n%s: %d fusion groups, %d launches saved in total; top signatures (groups, launches saved, nodes on the longest chain):" % (os.path.basename(f), len(groups), sum(g[1] - 1 for g in groups)))
            for sig, (n, saved, on) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:a.groups]:
                print("  %3d groups  -%3d launches  on-chain %3d  | %s" % (n, saved, on, sig[:150]))
    keys = [k for k in table[0] if not k.endswith(" L") and k not in ("launches", "chain")]
    print("%-18s %8s %6s | %s" % ("graph", "launches", "chain", " | ".join("%-13s" % k for k in keys)))
    for n, r in zip(names, table):
        print("%-18s %8d %6d | %s" % (n, r["launches"], r["chain"], " | ".join("%4d (-%2d%%)  " % (r[k], round(100 * (r["chain"] - r[k]) / r["chain"])) for k in keys)))
    layers = [(n, r) for n, r in zip(names, table) if n.startswith("layer")]
    if layers:
        print("\nVERIFY LAYERS (mean over the %d dumped layer graphs, scaled to %d layers at %.1f us per dependent launch):" % (len(layers), a.layers, a.us))
        mean_chain = sum(r["chain"] for _n, r in layers) / len(layers)
        print("  baseline: mean chain %.1f launches/layer -> %.1f ms per round" % (mean_chain, mean_chain * a.layers * a.us / 1000))
        for k in keys:
            d = sum(r["chain"] - r[k] for _n, r in layers) / len(layers)
            print("  %-14s saves %5.1f launches/layer on the chain = %5.2f ms per round (at %.1f us); %5.2f ms at 8 us" % (k, d, d * a.layers * a.us / 1000, a.us, d * a.layers * 8 / 1000))
    for n, r in zip(names, table):
        if n.startswith("H:draft") or n.startswith("draft"):
            print("\nDRAFT HEAD (%s): chain %d launches = %.1f ms at %.1f us" % (n, r["chain"], r["chain"] * a.us / 1000, a.us))
            for k in keys:
                print("  %-14s chain %4d (saves %3d launches = %.2f ms)" % (k, r[k], r["chain"] - r[k], (r["chain"] - r[k]) * a.us / 1000))
    return 0


if __name__ == "__main__":
    sys.exit(main())
