#!/usr/bin/env python3
"""How much headroom does the expert-cache POLICY have, with no predictor at all? (Fable's E5.)

Replays the decode passes of every conversation of the tap dump through different residency policies at the same capacity and reports demand misses (stalls)
per layer per pass, the estimated decode speed (no prefetch: T_pass = 105 ms + (0.3 staging + 1.75 stall) ms per miss, tokens per pass 2.85), and the share of the
misses that no policy could avoid (the first touch of an expert).

  lru_cold       global LRU over (layer, expert), empty at the start of the conversation        (what the main study assumes)
  lru_warm       the same, but the cache first replays the 3 conversations that came before this one (the production situation: it persists between requests)
  slru_warm      segmented LRU (probation + 70% protected): an expert has to be hit twice to be protected, a one-off cannot flush the working set
  pin<X>_lru_warm   the X% of the capacity holding the most popular experts of the OTHER conversations is pinned (never evicted, resident from the start),
                 the rest is LRU
  min_cold / min_warm   Belady's optimum: with full knowledge of the future, evict the expert used farthest ahead. No online policy, and no predictor that sees
                 only 1-4 layers ahead, can beat it: it bounds what ANY cleverness in retention could gain.

Needs only the routed expert ids (L<ll>.idx), the pass tables and the request ranges of the transposed dataset: seconds to read, minutes to simulate.

  m0_tap_cachepolicy.py --tdir DIR --requests D1,D2,... [--fracs 0.39,0.49,0.59,0.70] [--skip 40] [--procs 16] [--out DIR]
  m0_tap_cachepolicy.py --selftest
"""
import argparse
import collections
import heapq
import importlib.util
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T_COMPUTE_MS, T_STAGE_MS, T_STALL_MS, TOK_PER_PASS = 105.0, 0.3, 1.75, 2.85
_CTX = {}


def _an():
    spec = importlib.util.spec_from_file_location("m0_tap_analyze", os.path.join(HERE, "m0_tap_analyze.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------------------------------------------------- policies
def sim_lru(warm, tgt, scored_from, cap, nl, ne):
    """-> (misses, first_touch_misses, misses_by_layer) over tgt[scored_from:]; `warm` is replayed first (unscored)."""
    od = OrderedDict()
    seen = set()
    misses = first = 0
    by_layer = np.zeros(nl, np.int64)
    for i, k in enumerate(warm):
        if k in od:
            od.move_to_end(k)
        else:
            if len(od) >= cap:
                od.popitem(last=False)
            od[k] = True
        seen.add(k)
    for i, k in enumerate(tgt):
        if k in od:
            od.move_to_end(k)
        else:
            if i >= scored_from:
                misses += 1
                first += k not in seen
                by_layer[k // ne] += 1
            if len(od) >= cap:
                od.popitem(last=False)
            od[k] = True
        seen.add(k)
    return misses, first, by_layer


def sim_slru(warm, tgt, scored_from, cap, nl, ne, prot_share=0.7):
    prob, prot = OrderedDict(), OrderedDict()
    pcap = int(prot_share * cap)
    seen = set()
    misses = first = 0

    def touch(k):
        if k in prot:
            prot.move_to_end(k)
            return True
        if k in prob:
            del prob[k]
            prot[k] = True
            if len(prot) > pcap:
                old, _ = prot.popitem(last=False)
                prob[old] = True
            while len(prob) + len(prot) > cap:
                (prob if prob else prot).popitem(last=False)
            return True
        prob[k] = True
        while len(prob) + len(prot) > cap:      # probation is never smaller than 30% of the capacity, so the new entry is not the victim
            (prob if prob else prot).popitem(last=False)
        return False

    for k in warm:
        touch(k)
        seen.add(k)
    for i, k in enumerate(tgt):
        hit = touch(k)
        if not hit and i >= scored_from:
            misses += 1
            first += k not in seen
        seen.add(k)
    return misses, first, None


def sim_lfu(warm, tgt, scored_from, cap, nl, ne, pw, pt, half_life, sample=32, seed=0):
    """Decayed-frequency policy: every expert keeps score * 2^(-age / half_life) (age in decode passes); on a miss the victim is the lowest decayed score among
    `sample` random residents (the Redis-style approximation of 'evict the least frequently AND recently used'). pw/pt: the pass index of every access."""
    rng = np.random.default_rng(seed)
    res_keys, pos, score, last = [], {}, {}, {}
    seen = set()
    misses = first = 0
    decay = 0.5 ** (1.0 / half_life)

    def touch(k, now):
        if k in pos:
            score[k] = score[k] * decay ** (now - last[k]) + 1.0
            last[k] = now
            return True
        if len(res_keys) >= cap:
            idxs = rng.integers(0, len(res_keys), min(sample, len(res_keys)))
            victim = min((res_keys[i] for i in idxs), key=lambda q: score[q] * decay ** (now - last[q]))
            vi = pos.pop(victim)
            tail = res_keys.pop()
            if vi < len(res_keys):
                res_keys[vi] = tail
                pos[tail] = vi
            del score[victim], last[victim]
        pos[k] = len(res_keys)
        res_keys.append(k)
        score[k], last[k] = 1.0, now
        return False

    for k, now in zip(warm, pw):
        touch(k, now)
        seen.add(k)
    for i, (k, now) in enumerate(zip(tgt, pt)):
        hit = touch(k, now)
        if not hit and i >= scored_from:
            misses += 1
            first += k not in seen
        seen.add(k)
    return misses, first, None


def sim_pin(warm, tgt, scored_from, cap, nl, ne, pinned):
    """`pinned`: set of keys that are always resident (and cost capacity); the rest of the capacity is LRU."""
    lru_cap = max(cap - len(pinned), 1)
    od = OrderedDict()
    seen = set(pinned)
    misses = first = 0

    def touch(k):
        if k in pinned:
            return True
        if k in od:
            od.move_to_end(k)
            return True
        if len(od) >= lru_cap:
            od.popitem(last=False)
        od[k] = True
        return False

    for k in warm:
        touch(k)
        seen.add(k)
    for i, k in enumerate(tgt):
        hit = touch(k)
        if not hit and i >= scored_from:
            misses += 1
            first += k not in seen
        seen.add(k)
    return misses, first, None


def next_use(keys):
    """index of the next occurrence of the same key (len(keys) when there is none), vectorised."""
    n = len(keys)
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    nxt = np.full(n, n, np.int64)
    same = ks[1:] == ks[:-1]
    nxt[order[:-1][same]] = order[1:][same]
    return nxt


def sim_min(warm, tgt, scored_from, cap, nl, ne):
    """Belady's optimum with demand fetch: on a miss evict the resident expert whose next use is farthest ahead (the fetched one itself counts: bypass allowed)."""
    seq = np.concatenate([warm, tgt]).astype(np.int64)
    nxt = next_use(seq)
    n_warm = len(warm)
    cur, heap = {}, []
    seen = set()
    misses = first = 0
    seq_l = seq.tolist()
    nxt_l = nxt.tolist()
    for i, k in enumerate(seq_l):
        nu = nxt_l[i]
        if k not in cur:
            if i >= n_warm + scored_from:
                misses += 1
                first += k not in seen
        seen.add(k)
        cur[k] = nu
        heapq.heappush(heap, (-nu, k))
        while len(cur) > cap:
            negnu, ev = heapq.heappop(heap)
            if cur.get(ev) == -negnu:
                del cur[ev]
    return misses, first, None


POLICIES = ("lru_cold", "lru_warm", "slru50_warm", "slru_warm", "slru90_warm", "lfu20_warm", "lfu100_warm", "pin20_lru_warm", "min_cold", "min_warm")


def run_task(task):
    g, frac, pol = task
    c = _CTX
    nl, ne = c["nl"], c["ne"]
    cap = int(round(frac * nl * ne))
    tgt = c["keys"][g]
    scored_from = c["scored_from"][g]
    warm = c["warm"][g] if pol.endswith("_warm") else np.zeros(0, np.int64)
    if pol.startswith("lru"):
        out = sim_lru(warm.tolist(), tgt.tolist(), scored_from, cap, nl, ne)
    elif pol.startswith("slru"):
        share = int(pol[4:].split("_")[0] or 70) / 100.0
        out = sim_slru(warm.tolist(), tgt.tolist(), scored_from, cap, nl, ne, share)
    elif pol.startswith("lfu"):
        hl = int(pol[3:].split("_")[0])
        pw = c["warm_pidx"][g] if len(warm) else np.zeros(0, np.int64)
        out = sim_lfu(warm.tolist(), tgt.tolist(), scored_from, cap, nl, ne, pw.tolist(), (c["pidx"][g] + c["warm_passes"][g]).tolist(), hl)
    elif pol.startswith("pin"):
        share = int(pol[3:].split("_")[0]) / 100.0
        pop = c["popularity"][g]                      # counts over the OTHER conversations
        top = np.argsort(-pop, kind="stable")[:int(share * cap)]
        top = top[pop[top] > 0]
        out = sim_pin(warm.tolist(), tgt.tolist(), scored_from, cap, nl, ne, set(top.tolist()))
    else:
        out = sim_min(warm, tgt, scored_from, cap, nl, ne)
    return task, out


# ------------------------------------------------------------------------------------------------------------------------------------------- data
def build(an, tdir, request_dirs, skip, warm_conversations=3):
    r1 = an.load_r1()
    ts = an.TSource(tdir, r1)
    reqs = an.requests_table(request_dirs)
    pg, groups = an.group_passes(ts.idx0, ts.passes, reqs)
    nl, ne = ts.layers, 384
    dec_rows = ts.kind_row == 1
    # per layer, per decode pass: the unique routed experts (rows of one pass are contiguous)
    st = an.pass_starts(ts.pass_row)
    en = np.r_[st[1:], len(ts.pass_row)]
    pass_of = ts.pass_row[st]
    dec_pass = [(int(p), int(s), int(e)) for p, s, e in zip(pass_of, st, en) if dec_rows[s] and int(p) in pg]
    by_group = collections.defaultdict(list)
    for p, s, e in dec_pass:
        by_group[pg[p]].append((p, s, e))
    idx = [np.fromfile(os.path.join(tdir, f"L{l:02d}.idx"), "<u2").reshape(ts.R, ts.topk) for l in range(nl)]
    keys, scored_from, n_scored, label, pidx = {}, {}, {}, {}, {}
    for g, plist in by_group.items():
        plist.sort()
        parts, starts, pparts = [], [], []
        pos = 0
        for pi, (p, s, e) in enumerate(plist):
            starts.append(pos)
            for l in range(nl):
                u = np.unique(idx[l][s:e]).astype(np.int64) + l * ne
                parts.append(u)
                pparts.append(np.full(len(u), pi, np.int64))
                pos += len(u)
        keys[g] = np.concatenate(parts)
        pidx[g] = np.concatenate(pparts)
        scored_from[g] = starts[skip] if len(starts) > skip else len(keys[g])
        n_scored[g] = max(len(plist) - skip, 0)
        label[g] = groups[g][0]
    order = sorted(keys)                                           # conversations in the order they happened
    warm, popularity, warm_pidx, warm_passes = {}, {}, {}, {}
    total = np.zeros(nl * ne, np.int64)
    per = {g: np.bincount(keys[g], minlength=nl * ne) for g in order}
    n_pass = {g: int(pidx[g].max()) + 1 for g in order}
    for g in order:
        total += per[g]
    for i, g in enumerate(order):
        prev = [q for q in [order[(i - j) % len(order)] for j in range(warm_conversations, 0, -1)] if q != g]
        warm[g] = np.concatenate([keys[q] for q in prev]) if prev else np.zeros(0, np.int64)
        off, parts = 0, []                                          # a continuous pass clock over the warm-up conversations, then the target
        for q in prev:
            parts.append(pidx[q] + off)
            off += n_pass[q]
        warm_pidx[g] = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        warm_passes[g] = off
        popularity[g] = total - per[g]
    return dict(nl=nl, ne=ne, keys=keys, scored_from=scored_from, n_scored=n_scored, label=label, warm=warm, popularity=popularity, groups=groups, order=order,
                pidx=pidx, warm_pidx=warm_pidx, warm_passes=warm_passes)


def tok_s_from(stalls_per_pass):
    return TOK_PER_PASS / ((T_COMPUTE_MS + (T_STAGE_MS + T_STALL_MS) * stalls_per_pass) / 1000.0)


def study(an, tdir, request_dirs, fracs, skip, procs, log=print):
    t0 = time.time()
    data = build(an, tdir, request_dirs, skip)
    _CTX.update(data)
    nl = data["nl"]
    tasks = [(g, f, pol) for f in fracs for pol in POLICIES for g in data["order"] if data["n_scored"][g] > 0]
    log(f"{len(data['order'])} conversations, {sum(len(v) for v in data['keys'].values())} accesses, {len(tasks)} simulations ({time.time() - t0:.0f} s to load)")
    results = {}
    if procs > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(procs) as pool:
            for task, out in pool.imap_unordered(run_task, tasks, chunksize=1):
                results[task] = out
    else:
        for t in tasks:
            task, out = run_task(t)
            results[task] = out
    log(f"simulated in {time.time() - t0:.0f} s")
    table, by_layer = {}, {}
    for f in fracs:
        for pol in POLICIES:
            agg = collections.defaultdict(lambda: [0, 0, 0])      # label -> misses, first touches, scored passes
            for g in data["order"]:
                if (g, f, pol) not in results:
                    continue
                m, ft, bl = results[(g, f, pol)]
                a = agg[data["label"][g]]
                a[0] += m
                a[1] += ft
                a[2] += data["n_scored"][g]
                if pol == "lru_warm" and bl is not None:
                    by_layer.setdefault(str(f), np.zeros(nl, np.int64))
                    by_layer[str(f)] += bl
            tot = [sum(v[i] for v in agg.values()) for i in range(3)]
            # pooled rows (weighted by scored passes): agent traffic is the hard case, prose flatters the average
            for name, members in (("agent (all)", ("tapA", "tapB", "tapC", "tapD")), ("prose (all)", ("tapP", "tapL"))):
                agg[name] = [sum(agg[m][i] for m in members if m in agg) for i in range(3)]
            row = {"stalls_per_lp": round(tot[0] / max(tot[2] * nl, 1), 3), "first_touch_share": round(tot[1] / tot[0], 3) if tot[0] else None,
                   "tok_s": round(tok_s_from(tot[0] / max(tot[2], 1)), 1), "scored_passes": tot[2]}
            row["by_label"] = {lab: {"stalls_per_lp": round(v[0] / max(v[2] * nl, 1), 3), "first_touch_share": round(v[1] / v[0], 3) if v[0] else None,
                                     "tok_s": round(tok_s_from(v[0] / max(v[2], 1)), 1)} for lab, v in sorted(agg.items())}
            table[f"{f}|{pol}"] = row
    return {"table": table, "fracs": fracs, "policies": list(POLICIES), "layers": nl, "misses_by_layer_lru_warm": {k: v.tolist() for k, v in by_layer.items()}}


NAMES = {"tapA": "agent, 8K", "tapP": "prose, short", "tapL": "prose, 28K doc", "tapB": "agent, 32K", "tapC": "agent, 100K #1", "tapD": "agent, 100K #2",
         "agent (all)": "**agent, all depths pooled**", "prose (all)": "prose, pooled"}


def render(res):
    t = res["table"]
    L = ["# expert-cache policy headroom (no predictor)", "",
         "Decode passes of every conversation replayed through one global cache over (layer, expert); misses are demand reads. tok/s = 2.85 / (105 ms + 2.05 ms per miss per pass). "
         "`warm` = the cache first replays the 3 conversations that came before; `min` = Belady's optimum (the bound for any retention policy, predictor or not); "
         "first-touch = the miss is the first time that expert is seen at all, which no policy can avoid.", "",
         "| resident | policy | stalls/layer/pass | tok/s | first-touch share of misses |", "|---|---|---|---|---|"]
    for f in res["fracs"]:
        for pol in res["policies"]:
            v = t[f"{f}|{pol}"]
            L.append(f"| {float(f):.0%} | {pol} | {v['stalls_per_lp']} | {v['tok_s']} | {v['first_touch_share']} |")
    L += ["", "## by traffic type", ""]
    for f in res["fracs"]:
        labs = sorted(t[f"{f}|lru_cold"]["by_label"])
        L += [f"resident {float(f):.0%}: tok/s", "", "| traffic | " + " | ".join(res["policies"]) + " |", "|---|" + "---|" * len(res["policies"])]
        for lab in labs:
            L.append(f"| {NAMES.get(lab, lab)} | " + " | ".join(str(t[f"{f}|{p}"]["by_label"].get(lab, {}).get("tok_s")) for p in res["policies"]) + " |")
        L.append("")
    mb = res.get("misses_by_layer_lru_warm", {})
    if mb:
        L += ["## where the misses are (lru_warm, scored passes): share of all misses by block of 5 layers", ""]
        for f, arr in mb.items():
            tot = max(sum(arr), 1)
            L.append(f"resident {float(f):.0%}: " + ", ".join(f"layers {i}-{min(i + 4, len(arr) - 1)}: {sum(arr[i:i + 5]) / tot:.0%}" for i in range(0, len(arr), 5)))
        L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------------------------------------------- self test
def selftest():
    rng = np.random.default_rng(1)
    nl, ne = 4, 8
    cap = 10
    keys = rng.integers(0, nl * ne, 400).astype(np.int64)
    # LRU reference by brute force
    def ref_lru(seq, cap):
        cache, miss = [], 0
        for k in seq:
            if k in cache:
                cache.remove(k)
            else:
                miss += 1
                if len(cache) >= cap:
                    cache.pop(0)
            cache.append(k)
        return miss
    m_lru, _, _ = sim_lru([], keys.tolist(), 0, cap, nl, ne)
    # Belady reference by brute force
    def ref_min(seq, cap):
        cache, miss = set(), 0
        for i, k in enumerate(seq):
            if k not in cache:
                miss += 1
                cache.add(k)
                if len(cache) > cap:
                    def nxt(x):
                        for j in range(i + 1, len(seq)):
                            if seq[j] == x:
                                return j
                        return len(seq) + 1
                    cache.remove(max(cache, key=nxt))
        return miss
    m_min, _, _ = sim_min(np.zeros(0, np.int64), keys, 0, cap, nl, ne)
    m_slru, _, _ = sim_slru([], keys.tolist(), 0, cap, nl, ne)
    m_pin, _, _ = sim_pin([], keys.tolist(), 0, cap, nl, ne, set())
    # a stream with strong reuse: pinning the hot keys must beat plain LRU on a scan-polluted trace
    hot = np.arange(6)
    scan = np.arange(6, 32)
    seq = []
    for r in range(40):
        seq += hot.tolist() + scan[(r * 5) % 26:(r * 5) % 26 + 5].tolist()
    seq = np.array(seq, np.int64)
    m_lru2, _, _ = sim_lru([], seq.tolist(), 0, 8, nl, 8)
    m_slru2, _, _ = sim_slru([], seq.tolist(), 0, 8, nl, 8)
    m_pin2, _, _ = sim_pin([], seq.tolist(), 0, 8, nl, 8, set(hot.tolist()))
    m_min2, _, _ = sim_min(np.zeros(0, np.int64), seq, 0, 8, nl, 8)
    m_lfu2, _, _ = sim_lfu([], seq.tolist(), 0, 8, nl, 8, [], list(range(len(seq))), 50, sample=64)
    m_lfu_all, ft_all, _ = sim_lfu([], keys.tolist(), 0, nl * ne, nl, ne, [], list(range(len(keys))), 50)
    checks = {
        "decayed-frequency policy beats LRU on the scan-polluted trace": m_lfu2 < m_lru2,
        "decayed-frequency policy with capacity >= distinct keys: only first-touch misses": m_lfu_all == len(set(keys.tolist())) == ft_all,
        "LRU equals the brute-force LRU": m_lru == ref_lru(keys.tolist(), cap),
        "Belady equals the brute-force optimum": m_min == ref_min(keys.tolist(), cap),
        "no online policy beats Belady": m_min <= min(m_lru, m_slru, m_pin) and m_min2 <= min(m_lru2, m_slru2, m_pin2),
        "pin with an empty pin set is plain LRU": m_pin == m_lru,
        "a scan-polluted trace: pinning the hot set and SLRU both beat LRU": m_pin2 < m_lru2 and m_slru2 <= m_lru2,
        "first-touch accounting: the misses of a cold pass over 32 distinct keys are all first touches": sim_lru([], list(range(32)), 0, 10, nl, ne)[:2] == (32, 32),
        "warm start: a key replayed in the warm-up is a hit, and is not a first touch if evicted later": sim_lru([5], [5], 0, 10, nl, ne)[:2] == (0, 0)
        and sim_lru([5] + list(range(8, 20)), [5], 0, 4, nl, ne)[:2] == (1, 0),
    }
    for k, v in checks.items():
        print(("ok   " if v else "FAIL ") + k)
    print("CACHEPOLICY SELFTEST", "PASS" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tdir")
    ap.add_argument("--requests", default="")
    ap.add_argument("--fracs", default="0.39,0.49,0.59,0.70")
    ap.add_argument("--skip", type=int, default=40)
    ap.add_argument("--procs", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    an = _an()
    res = study(an, a.tdir, [d for d in a.requests.split(",") if d], [float(x) for x in a.fracs.split(",")], a.skip, a.procs)
    md = render(res)
    print(md)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, "cachepolicy.json"), "w"), indent=1)
        open(os.path.join(a.out, "cachepolicy.md"), "w").write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
