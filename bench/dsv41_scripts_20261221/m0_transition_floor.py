#!/usr/bin/env python3
"""Routing-history floor for expert prefetch: how well can layer l+LEAD's experts be guessed from the experts routed at layer l of the SAME pass
(a learned expert-to-expert transition table, no hidden states), judged on NON-RESIDENT experts in a closed-loop cache simulation?

Why: the hidden-state predictor (next layer's router on this layer's stream state) is the biggest remaining speed lever for streaming experts from SSD,
but it can only be measured with a live-lane tap. This script gives the no-window baseline from traces already on the vault, plus a sanity check that the
bookkeeping is right (an oracle predictor must reach recall 1.0), so the later tap result has something honest to be compared with.

Model of the cache: one global LRU over (layer, expert) pairs holding FRAC * layers * 384 entries, decode passes only (prefill is kept out, as the engine
design requires), persistent across the requests of one conversation, cold at the start of each conversation; the first SKIP decode passes of every
conversation are simulated but not scored. A pass looks up the UNION of its positions' experts per layer. After layer l's lookups, the predictor picks up to
K non-resident experts for layer l+LEAD; they enter the cache (a real SSD read each, useful or not). Scoring per layer and pass:
  stalls   = lookups that missed and had not been prefetched (what the lane would wait for)
  reads    = stalls + prefetch reads issued (what the SSD must deliver; the budget at 20 tok/s is ~2.1 per layer per pass per rank)
  recall   = prefetched-and-used / (prefetched-and-used + stalls);   precision = prefetched-and-used / prefetch reads
Predictors: pop (static per-layer popularity), prev (non-resident experts the previous pass used at that layer), trans (sum over the pass's positions of the
learned P(expert at l+LEAD | expert at l)), oracle (cheats: the true non-resident set; bookkeeping check). Train/test split by conversation (round-robin folds);
trans and pop are fitted on ALL passes (prefill and decode) of the training conversations, scored on decode passes of the held-out ones.

  m0_transition_floor.py --trace DIR [--out DIR] [--fracs 0.49,0.59] [--leads 1,2,4] [--ks 1,2,4] [--folds 5] [--skip 40]
  m0_transition_floor.py --selftest
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "r1"))
import r1_sim  # noqa: E402

NE = 384
TOPK = 6


# ----------------------------------------------------------------------------------------------------------- data
def groups_of(reqs):
    """Requests of one conversation are replayed back to back with k = 0, 1, 2, ...; a new group starts at k == 0 or when the chain name changes."""
    groups, cur = [], []
    for r in reqs:
        if cur and (r["k"] == 0 or r["chain"] != cur[-1]["chain"]):
            groups.append(cur)
            cur = []
        cur.append(r)
    if cur:
        groups.append(cur)
    return groups


def all_passes(group):
    return [p for r in group for p in r["prefill"]] + [p for r in group for p in r["decode"]]


def pair_counts(passes, nl, lead):
    """int32 [nl-lead, NE*NE]: over tokens, how often expert a at layer l and expert b at layer l+lead were chosen by the same token."""
    c = np.zeros((nl - lead, NE * NE), np.int32)
    for p in passes:
        ids = p["ids"]
        for l in range(nl - lead):
            a = ids[l].astype(np.int64)
            b = ids[l + lead].astype(np.int64)
            c[l] += np.bincount((a[:, :, None] * NE + b[:, None, :]).ravel(), minlength=NE * NE).astype(np.int32)
    return c


def pop_counts(passes, nl):
    c = np.zeros((nl, NE), np.float64)
    for p in passes:
        for l in range(nl):
            c[l] += np.bincount(p["ids"][l].ravel(), minlength=NE)
    return c


def trans_matrix(c):
    """[nl-lead, NE, NE] float32: expected number of times expert b is chosen at layer l+lead by a token that chose expert a at layer l."""
    c = c.reshape(c.shape[0], NE, NE).astype(np.float64)
    row = np.maximum(c.sum(2, keepdims=True), 1.0)
    return (TOPK * c / row).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------- cache
class Cache:
    def __init__(self, cap, nl):
        self.cap = cap
        self.od = OrderedDict()
        self.res = np.zeros((nl, NE), bool)
        self.tag = np.zeros((nl, NE), bool)
        self.n_tag_evicted = 0

    def access(self, l, e):
        """returns (hit, covered_by_prefetch)"""
        key = l * NE + e
        if key in self.od:
            self.od.move_to_end(key)
            cov = bool(self.tag[l, e])
            if cov:
                self.tag[l, e] = False
            return True, cov
        self.insert(l, e, False)
        return False, False

    def insert(self, l, e, prefetched):
        if len(self.od) >= self.cap:
            old, _ = self.od.popitem(last=False)
            ol, oe = divmod(old, NE)
            self.res[ol, oe] = False
            if self.tag[ol, oe]:
                self.tag[ol, oe] = False
                self.n_tag_evicted += 1
        self.od[l * NE + e] = True
        self.res[l, e] = True
        if prefetched:
            self.tag[l, e] = True


def pick(sc, resident_row, k):
    sc = sc.astype(np.float64).copy()
    sc[resident_row] = -1.0
    k = min(k, NE)
    top = np.argpartition(-sc, k - 1)[:k]
    top = top[sc[top] > 0]
    return top[np.argsort(-sc[top])]


def simulate(groups, nl, frac, pred, lead, k, models, skip):
    """-> dict of counters over the scored passes of the given (test) groups"""
    cap = int(round(frac * nl * NE))
    st = dict(lp=0, lookups=0, stalls=0, covered=0, pf_reads=0, pf_wasted=0)
    for g in groups:
        cache = Cache(cap, nl)
        n_dec = 0
        prev = None
        for r in g:
            for p in r["decode"]:
                measure = n_dec >= skip
                ids = p["ids"]
                pf_issued = 0
                for l in range(nl):
                    for e in np.unique(ids[l]):
                        hit, cov = cache.access(l, int(e))
                        if measure:
                            st["lookups"] += 1
                            if cov:
                                st["covered"] += 1
                            elif not hit:
                                st["stalls"] += 1
                    t = l + lead
                    if k > 0 and t < nl and pred != "none":
                        if pred == "pop":
                            sc = models["pop"][t]
                        elif pred == "trans":
                            sc = models["trans"][lead][l][ids[l].ravel()].sum(0)
                        elif pred == "prev":
                            sc = np.bincount(prev["ids"][t].ravel(), minlength=NE).astype(np.float64) if prev is not None else np.zeros(NE)
                        elif pred == "oracle":
                            sc = np.bincount(ids[t].ravel(), minlength=NE).astype(np.float64)
                        else:
                            raise ValueError(pred)
                        for e in pick(sc, cache.res[t], k):
                            cache.insert(t, int(e), True)
                            pf_issued += 1
                            if measure:
                                st["pf_reads"] += 1
                # prefetched entries not used in this pass are wasted reads (their tags are cleared so a later pass cannot claim them)
                unused = int(cache.tag.sum())
                cache.tag[:] = False
                if measure:
                    st["pf_wasted"] += unused + cache.n_tag_evicted
                    st["lp"] += nl
                cache.n_tag_evicted = 0
                prev = p
                n_dec += 1
    return st


def metrics(st):
    lp = max(st["lp"], 1)
    useful = st["covered"]
    stalls = st["stalls"]
    pf = st["pf_reads"]
    return {
        "layer_passes": st["lp"],
        "stalls_per_lp": round(stalls / lp, 3),
        "reads_per_lp": round((stalls + pf) / lp, 3),
        "recall": round(useful / (useful + stalls), 3) if (useful + stalls) else None,
        "precision": round(useful / pf, 3) if pf else None,
    }


# ----------------------------------------------------------------------------------------------------------- driver
def run(groups, nl, fracs, leads, ks, folds, skip, preds=("pop", "prev", "trans", "oracle")):
    t0 = time.time()
    per_group_pair = {lead: [pair_counts(all_passes(g), nl, lead) for g in groups] for lead in leads}
    per_group_pop = [pop_counts(all_passes(g), nl) for g in groups]
    print(f"  counted transitions for {len(groups)} conversations in {time.time() - t0:.0f} s", file=sys.stderr)
    fold_of = [i % folds for i in range(len(groups))]
    results = {}
    cells = [(f, "none", 1, 0) for f in fracs]
    cells += [(f, "oracle", 1, k) for f in fracs for k in ks]
    cells += [(f, "pop", 1, k) for f in fracs for k in ks]
    cells += [(f, "prev", 1, k) for f in fracs for k in ks]
    cells += [(f, "trans", lead, k) for f in fracs for lead in leads for k in ks]
    cells = [c for c in cells if c[1] == "none" or c[1] in preds]
    acc = {c: dict(lp=0, lookups=0, stalls=0, covered=0, pf_reads=0, pf_wasted=0) for c in cells}
    for fold in range(folds):
        train = [i for i in range(len(groups)) if fold_of[i] != fold]
        test = [groups[i] for i in range(len(groups)) if fold_of[i] == fold]
        if not test or not train:
            continue
        models = {"pop": sum(per_group_pop[i] for i in train), "trans": {}}
        for lead in leads:
            models["trans"][lead] = trans_matrix(sum(per_group_pair[lead][i].astype(np.int64) for i in train).astype(np.int64))
        for (f, pred, lead, k) in cells:
            s = simulate(test, nl, f, pred, lead, k, models, skip)
            for key in acc[(f, pred, lead, k)]:
                acc[(f, pred, lead, k)][key] += s[key]
        print(f"  fold {fold + 1}/{folds} done ({time.time() - t0:.0f} s)", file=sys.stderr)
    for c, st in acc.items():
        results[c] = metrics(st)
    return results


def render(results, title):
    lines = [f"## {title}", "", "| resident | predictor | lead | prefetch budget K | stalls/layer/pass | total reads/layer/pass | recall (non-resident) | precision |",
             "|---|---|---|---|---|---|---|---|"]
    for (f, pred, lead, k), m in sorted(results.items(), key=lambda kv: (kv[0][0], {"none": 0, "oracle": 1, "pop": 2, "prev": 3, "trans": 4}[kv[0][1]], kv[0][2], kv[0][3])):
        lines.append(f"| {f:.2f} | {pred} | {lead if pred in ('trans',) else '-'} | {k if pred != 'none' else 0} | {m['stalls_per_lp']} | {m['reads_per_lp']} | {m['recall']} | {m['precision']} |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------- selftest
def make_synthetic(nl=8, n_groups=6, passes_per=70, seed=1, sticky=0.8):
    """Routing where layer l+1 follows layer l through a fixed per-layer permutation with probability `sticky` (else uniform random): a transition
    table can learn it, popularity cannot (experts are uniform), the previous pass cannot (tokens are independent)."""
    rng = np.random.default_rng(seed)
    perm = [rng.permutation(NE) for _ in range(nl)]

    def one_pass(ntok):
        ids = [None] * nl
        a = np.stack([rng.choice(NE, TOPK, replace=False) for _ in range(ntok)])
        ids[0] = a.astype(np.uint16)
        for l in range(1, nl):
            prev = ids[l - 1].astype(np.int64)
            follow = perm[l][prev]
            rnd = rng.integers(0, NE, size=prev.shape)
            ids[l] = np.where(rng.random(prev.shape) < sticky, follow, rnd).astype(np.uint16)
        return {"ntok": ntok, "ids": ids}

    groups = []
    for _ in range(n_groups):
        pre = [one_pass(64) for _ in range(6)]
        dec = [one_pass(4) for _ in range(passes_per)]
        groups.append([{"chain": f"syn{_}", "k": 0, "kind": "syn", "prefill": pre, "decode": dec}])
    return groups


def selftest():
    nl = 8
    groups = make_synthetic(nl=nl)
    # this routing misses ~12 experts per layer and pass (4 positions x 6 random experts against a 50% cache), so a budget of 24 exceeds every miss set
    res = run(groups, nl, fracs=[0.5], leads=[1], ks=[6, 24], folds=3, skip=10)
    g = lambda pred, k: res[(0.5, pred, 1, k)]
    base = res[(0.5, "none", 1, 0)]
    ok = True
    # 1. the oracle with a budget above the miss count covers (nearly) every miss with no waste
    o = g("oracle", 24)
    ok &= o["recall"] is not None and o["recall"] > 0.8 and o["precision"] > 0.99          # layer 0 has no predecessor: 1 of 8 layers stays unprefetched
    # 2. bookkeeping: an oracle limited to K reads removes exactly the stalls it covers (stalls + reads relation), never more than K per layer
    o6 = g("oracle", 6)
    ok &= abs((base["stalls_per_lp"] - o6["stalls_per_lp"]) - 6 * (nl - 1) / nl) < 0.35
    # 3. the learned table beats popularity and persistence by a wide margin on this routing
    t, p, v = g("trans", 24), g("pop", 24), g("prev", 24)
    ok &= (t["recall"] or 0) > 0.45 and (t["recall"] or 0) > 3 * (p["recall"] or 0.01) and (v["recall"] or 0) < 0.1
    print(f"baseline {base}\noracle24 {o}\noracle6  {o6}\ntrans24  {t}\npop24    {p}\nprev24   {v}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trace", help="dir with trace_rank0.bin and requests.jsonl")
    ap.add_argument("--out")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--fracs", default="0.49,0.59")
    ap.add_argument("--leads", default="1,2,4")
    ap.add_argument("--ks", default="1,2,4")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--skip", type=int, default=40)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    reqs = r1_sim.load_requests(os.path.join(a.trace, "trace_rank0.bin"), os.path.join(a.trace, "requests.jsonl"), "trace_rank0.bin", a.layers, None)
    groups = groups_of(reqs)
    n_dec = sum(len(r["decode"]) for g in groups for r in g)
    n_pre = sum(p["ntok"] for g in groups for r in g for p in r["prefill"])
    print(f"{a.trace}: {len(reqs)} requests in {len(groups)} conversations, {n_dec} decode passes, {n_pre} prefill tokens", file=sys.stderr)
    res = run(groups, a.layers, [float(x) for x in a.fracs.split(",")], [int(x) for x in a.leads.split(",")], [int(x) for x in a.ks.split(",")], min(a.folds, len(groups)), a.skip)
    title = f"{os.path.basename(a.trace.rstrip('/'))}: routing-history prefetch floor ({len(groups)} conversations, {n_dec} decode passes, {min(a.folds, len(groups))} folds, first {a.skip} decode passes per conversation unscored)"
    md = render(res, title)
    print(md)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        tag = os.path.basename(a.trace.rstrip("/"))
        with open(os.path.join(a.out, f"floor_{tag}.md"), "w") as fh:
            fh.write(md)
        with open(os.path.join(a.out, f"floor_{tag}.json"), "w") as fh:
            json.dump({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v for k, v in res.items()}, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
