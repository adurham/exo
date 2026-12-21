#!/usr/bin/env python3
"""The engine's ExpertCache against the tap study's own simulators, on the RECORDED decode traces: the miss counts must match to the unit.

For every conversation of the tap dump and every residency fraction, the same key sequence (the unique routed experts of each layer pass, ascending, the 3
conversations before it as warm-up, the first --skip passes unscored) goes through
  * m0_tap_cachepolicy.sim_lru / sim_slru   (the simulators every number of TAP_RESULT.md came from), and
  * expert_cache.ExpertCache driven one layer pass per resolve() call, protected_share 0.0 (= LRU) and 0.7,
and the scored misses and first-touch misses are compared. Also reports what one resolve() call costs on real batches.

  m0_cache_vs_sim.py --tdir DIR --requests D1,D2,... --cache .../dsv41/expert_cache.py [--fracs 0.39,0.49,0.59,0.70] [--skip 40] [--procs 8] [--out DIR]
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_CTX = {}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses looks its module up here
    spec.loader.exec_module(mod)
    return mod


def edges_of(seq, ne):
    """Layer-pass boundaries of a key sequence: consecutive keys of one pass share a layer, and the next pass's layer always differs (layer 39 -> 0)."""
    lay = seq // ne
    return np.r_[0, np.flatnonzero(np.diff(lay)) + 1, len(seq)], lay


def feed(cache, seq, ne, lo, hi):
    """Drive keys[lo:hi] (pass-aligned) through cache.resolve, one layer pass per call; returns (calls, seconds spent inside resolve)."""
    edges, lay = edges_of(seq, ne)
    sel = edges[(edges >= lo) & (edges <= hi)]
    assert len(sel) and sel[0] == lo and sel[-1] == hi, f"[{lo}, {hi}) is not pass-aligned"
    flat = seq.tolist()
    calls = 0
    spent = 0.0
    for a, b in zip(sel[:-1].tolist(), sel[1:].tolist()):
        layer = int(lay[a])
        base = layer * ne
        ids = [k - base for k in flat[a:b]]
        t = time.perf_counter()
        cache.resolve(layer, ids)
        spent += time.perf_counter() - t
        calls += 1
    return calls, spent


def run(task):
    g, frac, share = task
    c = _CTX
    cp, mod = c["cp"], c["mod"]
    nl, ne = c["nl"], c["ne"]
    cap = int(round(frac * nl * ne))
    tgt, warm, scored_from = c["keys"][g], c["warm"][g], c["scored_from"][g]
    if share == 0.0:
        sim = cp.sim_lru(warm.tolist(), tgt.tolist(), scored_from, cap, nl, ne)[:2]
    else:
        sim = cp.sim_slru(warm.tolist(), tgt.tolist(), scored_from, cap, nl, ne, share)[:2]
    cache = mod.ExpertCache(nl, ne, cap, protected_share=share)
    calls = 0
    spent = 0.0
    if len(warm):
        n, s = feed(cache, warm, ne, 0, len(warm))
        calls += n
        spent += s
    n, s = feed(cache, tgt, ne, 0, scored_from)
    calls += n
    spent += s
    cache.reset_stats()
    n, s = feed(cache, tgt, ne, scored_from, len(tgt))
    calls += n
    spent += s
    cache.validate()
    return task, (int(sim[0]), int(sim[1])), (cache.misses, cache.first_touch), calls, spent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdir", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--fracs", default="0.39,0.49,0.59,0.70")
    ap.add_argument("--skip", type=int, default=40)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    cp = load("m0_tap_cachepolicy", os.path.join(HERE, "m0_tap_cachepolicy.py"))
    mod = load("expert_cache", a.cache)
    data = cp.build(cp._an(), a.tdir, [d for d in a.requests.split(",") if d], a.skip)
    _CTX.update(data, cp=cp, mod=mod)
    fracs = [float(x) for x in a.fracs.split(",")]
    groups = [g for g in data["order"] if data["n_scored"][g] > 0]
    tasks = [(g, f, share) for f in fracs for share in (0.0, 0.7) for g in groups]
    print(f"{len(groups)} conversations, {sum(len(data['keys'][g]) for g in groups)} target accesses, {len(tasks)} replays ({time.time() - t0:.0f} s to load)", flush=True)
    results = []
    with mp.get_context("fork").Pool(a.procs) as pool:
        for r in pool.imap_unordered(run, tasks, chunksize=1):
            results.append(r)
    rows, bad = [], 0
    print(f"| resident | policy | conversations | simulator misses | engine misses | simulator first touch | engine first touch | identical |")
    print("|---|---|---|---|---|---|---|---|")
    for f in fracs:
        for share in (0.0, 0.7):
            sel = [r for r in results if r[0][1] == f and r[0][2] == share]
            sm, sf = sum(r[1][0] for r in sel), sum(r[1][1] for r in sel)
            em, ef = sum(r[2][0] for r in sel), sum(r[2][1] for r in sel)
            per_group_equal = all(r[1] == r[2] for r in sel)
            bad += not per_group_equal
            name = "LRU (share 0)" if share == 0.0 else "segmented LRU (share 0.7)"
            print(f"| {f:.0%} | {name} | {len(sel)} | {sm} | {em} | {sf} | {ef} | {'yes, every conversation' if per_group_equal else 'NO'} |")
            rows.append(dict(frac=f, share=share, conversations=len(sel), sim_misses=sm, engine_misses=em, sim_first=sf, engine_first=ef, identical=per_group_equal))
    calls = sum(r[3] for r in results)
    spent = sum(r[4] for r in results)
    per_call_us = spent / calls * 1e6
    print(f"\nresolve() on real batches: {calls} calls, {per_call_us:.1f} us per call (one layer pass), {per_call_us * 40 / 1000:.2f} ms per 40-layer pass (the pass budget at 20 tok/s is ~142 ms)")
    print("ALL IDENTICAL" if not bad else f"MISMATCH in {bad} (fraction, policy) cells")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(dict(rows=rows, calls=calls, us_per_call=per_call_us), open(os.path.join(a.out, "engine_vs_sim.json"), "w"), indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
