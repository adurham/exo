#!/usr/bin/env python3
"""Cache-policy bounds and one-layer-ahead prefetch predictability on the merged R1 routing traces.

Decode stream only: every conversation's decode passes, in the order they were served, through one expert cache that persists across
conversations (a lane serving sessions one after another). Prefill is assumed to run layer-major through its own streaming buffer and not to
pollute this cache. Policies compared at each resident fraction f of the 40 x 384 routed experts:

  lru        least recently used (what r1_sim.py's curve uses)
  static     the C most used entries of the OTHER conversations (leave-one-conversation-out), pinned; nothing else cached
  hybrid50   half the capacity pinned the same way, the other half LRU
  belady     Belady's MIN with bypass: the optimum for ANY policy that cannot see the future (a lower bound on misses)

Prefetch: before each layer l>=1 the experts it will use are predicted from the layer-(l-1) experts of the same pass (conditional frequencies
learned on the other conversations, leave-one-out), and the top-N not already resident are read ahead. Reports the share of LRU misses that
were predicted, and the extra (wasted) reads. Side effects of prefetched entries on the cache are ignored (optimistic).

  r1_policy.py [--data DIR] [--fracs 0.4,0.5,0.59,0.6,0.7] [--out FILE]
"""
from __future__ import annotations

import argparse
import heapq
import importlib.util
import os
import sys
import time
from collections import OrderedDict

import numpy as np

BIN = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r1_sim", os.path.join(BIN, "r1_sim.py"))
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
NE = sim.N_EXPERTS
L = 40


def build(reqs):
    parts, pass_conv, bounds, conv_idx, conv_tok = [], [], [], {}, {}
    for r in reqs:
        ci = conv_idx.setdefault(r["chain"], len(conv_idx))
        conv_tok[ci] = conv_tok.get(ci, 0) + r["completion_tokens"]
        for p in r["decode"]:
            offs, ks = [0], []
            for l in range(L):
                u = np.unique(p["ids"][l]).astype(np.int32)
                ks.append(l * NE + u)
                offs.append(offs[-1] + len(u))
            parts.append(np.concatenate(ks))
            pass_conv.append(ci)
            bounds.append(offs)
    names = [None] * len(conv_idx)
    for n, i in conv_idx.items():
        names[i] = n
    return parts, np.array(pass_conv), bounds, names, conv_tok


def run_lru(S, cap, pinned=None):
    """pinned: optional bool array per access; pinned accesses always hit and do not touch the LRU."""
    od, miss = OrderedDict(), np.zeros(len(S), dtype=bool)
    pin = pinned.tolist() if pinned is not None else None
    for i, k in enumerate(S.tolist()):
        if pin is not None and pin[i]:
            continue
        if k in od:
            od.move_to_end(k)
        else:
            miss[i] = True
            if cap > 0:
                od[k] = None
                if len(od) > cap:
                    od.popitem(last=False)
    return miss


def run_belady(S, cap):
    n = len(S)
    order = np.argsort(S, kind="stable")
    sk = S[order]
    nxt = np.full(n, n + 1, dtype=np.int64)
    same = sk[1:] == sk[:-1]
    nxt[order[:-1][same]] = order[1:][same]
    res, heap, miss = {}, [], np.zeros(n, dtype=bool)
    nl = nxt.tolist()
    for i, k in enumerate(S.tolist()):
        nu = nl[i]
        if k in res:
            res[k] = nu
            heapq.heappush(heap, (-nu, k))
            continue
        miss[i] = True
        if len(res) < cap:
            res[k] = nu
            heapq.heappush(heap, (-nu, k))
            continue
        while True:
            negn, kk = heap[0]
            if res.get(kk) == -negn:
                break
            heapq.heappop(heap)
        if -negn > nu:  # the farthest-used resident is needed later than the newcomer: swap them
            heapq.heappop(heap)
            del res[kk]
            res[k] = nu
            heapq.heappush(heap, (-nu, k))
        # else: the newcomer is needed last of all: serve it without caching it (bypass)
    return miss


def pins(counts_by_conv, nconv, cap):
    total = sum(counts_by_conv)
    out = np.zeros((nconv, L * NE), dtype=bool)
    if cap <= 0:
        return out
    for c in range(nconv):
        loo = total - counts_by_conv[c]
        idx = np.argpartition(-loo, min(cap, len(loo) - 1))[:cap]
        out[c, idx] = True
    return out


def prefetch_eval(parts, pass_conv, bounds, nconv, cap, Ns, counts_cooc_by_conv):
    total = sum(counts_cooc_by_conv)
    Pn = []
    for c in range(nconv):
        T = (total - counts_cooc_by_conv[c]).astype(np.float32)
        Pn.append(T / np.maximum(T.sum(2, keepdims=True), 1.0))
    od = OrderedDict()
    res = {N: [0, 0, 0] for N in Ns}  # covered misses, reads, recall-all hits
    look = miss = miss_l0 = acts = 0
    Nmax = max(Ns)
    for q, ks in enumerate(parts):
        offs, P = bounds[q], Pn[pass_conv[q]]
        for l in range(L):
            keys = ks[offs[l]:offs[l + 1]].tolist()
            missing = [k for k in keys if k not in od]
            if l >= 1 and keys:
                prev = ks[offs[l - 1]:offs[l]] - (l - 1) * NE
                score = P[l - 1][prev].sum(0)
                top = np.argpartition(-score, Nmax)[:Nmax]
                top = top[np.argsort(-score[top])]
                mset = set(missing)
                for N in Ns:
                    pred = (top[:N] + l * NE).tolist()
                    reads = [k for k in pred if k not in od]
                    res[N][0] += sum(1 for k in reads if k in mset)
                    res[N][1] += len(reads)
            look += len(keys)
            miss += len(missing)
            if l == 0:
                miss_l0 += len(missing)
            for k in keys:
                if k in od:
                    od.move_to_end(k)
                else:
                    od[k] = None
                    if len(od) > cap:
                        od.popitem(last=False)
    return look, miss, miss_l0, res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/vault/dsv41-1214-4bit/r1/all")
    ap.add_argument("--fracs", default="0.4,0.5,0.59,0.6,0.7")
    ap.add_argument("--out", default="/mnt/vault/dsv41-1214-4bit/r1/POLICY.md")
    ap.add_argument("--slice", default="c100k-01")
    ap.add_argument("--prefetch-fracs", default="0.5,0.59")
    a = ap.parse_args()
    t0 = time.time()
    reqs = sim.load_requests(f"{a.data}/trace_rank0.bin", f"{a.data}/requests.jsonl", "trace_rank0.bin", L, None)
    parts, pass_conv, bounds, names, conv_tok = build(reqs)
    S = np.concatenate(parts)
    plen = np.array([len(p) for p in parts])
    conv_of = np.repeat(pass_conv, plen)
    nconv = len(names)
    cnt = [np.bincount(S[conv_of == c], minlength=L * NE).astype(np.int64) for c in range(nconv)]
    sl = names.index(a.slice) if a.slice in names else None
    out = [f"# R1 cache-policy bounds (decode stream, {len(reqs)} requests, {nconv} conversations, {len(parts)} passes, {len(S)} lookups)", "",
           "Miss = share of expert lookups (unique per layer per pass) not resident. Cache persists across conversations in served order; "
           "prefill does not touch it. Slice = " + (a.slice if sl is not None else "none") + ".", ""]
    per_tok = {c: (conv_of == c).sum() / max(conv_tok[c], 1) for c in range(nconv)}
    out.append(f"lookups per generated token: pooled {len(S) / max(sum(conv_tok.values()), 1):.0f}"
               + (f", {a.slice} {per_tok[sl]:.0f}" if sl is not None else ""))
    out.append("")
    out.append("| f | cap | policy | pooled miss | median conv | worst conv | " + (a.slice + " | " if sl is not None else ""))
    out.append("|---|---|---|---|---|---|" + ("---|" if sl is not None else ""))
    rows = {}
    for f in [float(x) for x in a.fracs.split(",")]:
        cap = int(round(f * L * NE))
        for pol in ("lru", "static", "hybrid50", "belady"):
            if pol == "lru":
                m = run_lru(S, cap)
            elif pol == "static":
                pin = pins(cnt, nconv, cap)
                m = run_lru(S, 0, pinned=pin[conv_of, S])
            elif pol == "hybrid50":
                cp = cap // 2
                pin = pins(cnt, nconv, cp)
                m = run_lru(S, cap - cp, pinned=pin[conv_of, S])
            else:
                m = run_belady(S, cap)
            by = np.bincount(conv_of, weights=m, minlength=nconv) / np.maximum(np.bincount(conv_of, minlength=nconv), 1)
            warm = conv_of >= 1  # the first conversation starts from an empty cache: its compulsory misses are a lane-restart cost, not steady state
            rows[(f, pol)] = (float(m[warm].mean()), float(np.median(by[1:])), float(by[1:].max()), float(by[sl]) if sl is not None else float("nan"))
            r = rows[(f, pol)]
            out.append(f"| {f:.2f} | {cap} | {pol} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f} | " + (f"{r[3]:.3f} | " if sl is not None else ""))
            print(f"f={f:.2f} {pol:9s} pooled(warm) {r[0]:.3f} median-conv {r[1]:.3f} worst {r[2]:.3f} slice {r[3]:.3f}  (first conv alone {by[0]:.3f}) ({time.time() - t0:.0f}s)", flush=True)
    # what the measured miss rates mean for decode speed (a model: SSD bandwidth is assumed, see R2)
    if sl is not None:
        out += ["", "## Decode tok/s implied for the " + a.slice + " slice (EXL3 2.9 bpw: 11.9 MiB/expert, 67% read per rank; compute 33.6 ms/token measured at 100K)", "",
                "| f | policy | miss | 3 GB/s | 5 GB/s | 8 GB/s | 12 GB/s | (5 GB/s, hook folded into weights) |", "|---|---|---|---|---|---|---|---|"]
        for (f, pol), r in rows.items():
            if pol not in ("lru", "hybrid50", "belady"):
                continue
            io_mib = per_tok[sl] * r[3] * 11.9 * 0.67
            cells = [1000.0 / (33.6 + 3.3 + io_mib / (bw * 1000 / 1.048576) * 1000) for bw in (3, 5, 8, 12)]
            fold = 1000.0 / (33.6 + io_mib / (5 * 1000 / 1.048576) * 1000)
            out.append(f"| {f:.2f} | {pol} | {r[3]:.3f} | " + " | ".join(f"{c:.1f}" for c in cells) + f" | {fold:.1f} |")
        pooled_lpt = (len(S) - (conv_of == 0).sum()) / max(sum(v for c, v in conv_tok.items() if c >= 1), 1)
        out += ["", "## Levers at 5 GB/s (LRU): each column adds one change. Compute 33.6 ms (100K) for the slice, 30.4 ms for pooled; hook +3.3 ms",
                "", "| f | view | miss | today (read 67%, hook on) | + per-rank expert files (read 50%) | + hook folded into the weights |", "|---|---|---|---|---|---|"]
        for (f, pol), r in rows.items():
            if pol != "lru":
                continue
            for view, miss, lpt, tc in (("slice " + a.slice, r[3], per_tok[sl], 33.6), ("pooled warm", r[0], pooled_lpt, 30.4)):
                def tps(share, hook):
                    return 1000.0 / (tc + hook + lpt * miss * 11.9 * share / (5000 / 1.048576) * 1000)
                out.append(f"| {f:.2f} | {view} | {miss:.3f} | {tps(0.67, 3.3):.1f} | {tps(0.5, 3.3):.1f} | {tps(0.5, 0.0):.1f} |")
    # co-occurrence for the prefetch predictor
    cooc = [np.zeros((L - 1, NE, NE), dtype=np.int32) for _ in range(nconv)]
    for q, ks in enumerate(parts):
        offs, c = bounds[q], pass_conv[q]
        for l in range(1, L):
            prev = ks[offs[l - 1]:offs[l]] - (l - 1) * NE
            cur = ks[offs[l]:offs[l + 1]] - l * NE
            cooc[c][l - 1][np.ix_(prev, cur)] += 1
    Ns = (8, 16, 24, 32, 48)
    out += ["", "## One-layer-ahead prefetch (predicted from the previous layer's experts, leave-one-conversation-out)", "",
            "Covered = share of the LRU misses whose expert was in the predicted top-N and not resident (so it could be read during the previous "
            "layer). Reads/miss = prefetch reads issued per actual miss (1.0 = no waste). Layer 0 cannot be predicted this way (counted as uncovered).", "",
            "| f | N | covered share of misses | reads per miss | LRU miss |", "|---|---|---|---|---|"]
    for f in [float(x) for x in a.prefetch_fracs.split(",")]:
        cap = int(round(f * L * NE))
        look, miss, miss_l0, res = prefetch_eval(parts, pass_conv, bounds, nconv, cap, Ns, cooc)
        for N in Ns:
            cov, reads, _ = res[N]
            out.append(f"| {f:.2f} | {N} | {cov / max(miss, 1):.3f} | {reads / max(cov, 1):.2f} | {miss / max(look, 1):.3f} |")
            print(f"prefetch f={f:.2f} N={N}: covered {cov / max(miss, 1):.3f} of misses, {reads / max(cov, 1):.2f} reads per covered miss (layer0 share of misses {miss_l0 / max(miss, 1):.3f})", flush=True)
    open(a.out, "w").write("\n".join(out) + "\n")
    print(f"wrote {a.out} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
