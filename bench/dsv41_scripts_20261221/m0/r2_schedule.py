#!/usr/bin/env python3
"""Build the R2 replay schedule: for each decode pass of the merged R1 traces, how many experts MISS in each layer under an LRU cache of
fraction f (decode stream only, cache persisting across conversations, as r1_policy.py).  Output: one .npz per f.

  r2_schedule.py --out DIR [--fracs 0.49,0.59] [--data /mnt/vault/dsv41-1214-4bit/r1/all]

npz keys: miss [P, 40] int16 (missing experts per pass and layer), lookups [P, 40] int16, tok [P] float32 (accepted tokens per pass: the
request's completion tokens spread over its decode passes), conv [P] int16, names (conversation names).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from collections import OrderedDict

import numpy as np

BIN = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r1_policy", os.path.join(BIN, "r1_policy.py"))
pol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pol)
sim, NE, L = pol.sim, pol.NE, pol.L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/vault/dsv41-1214-4bit/r1/all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fracs", default="0.49,0.59")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    reqs = sim.load_requests(f"{a.data}/trace_rank0.bin", f"{a.data}/requests.jsonl", "trace_rank0.bin", L, None)
    parts, pass_conv, bounds, names, _ = pol.build(reqs)
    tok = []
    for r in reqs:
        n = max(len(r["decode"]), 1)
        tok += [r["completion_tokens"] / n] * len(r["decode"])
    assert len(tok) == len(parts), (len(tok), len(parts))
    for f in [float(x) for x in a.fracs.split(",")]:
        cap = int(round(f * L * NE))
        od = OrderedDict()
        miss = np.zeros((len(parts), L), dtype=np.int16)
        look = np.zeros((len(parts), L), dtype=np.int16)
        for q, ks in enumerate(parts):
            offs = bounds[q]
            for l in range(L):
                keys = ks[offs[l]:offs[l + 1]].tolist()
                m = 0
                for k in keys:
                    if k in od:
                        od.move_to_end(k)
                    else:
                        m += 1
                        od[k] = None
                        if len(od) > cap:
                            od.popitem(last=False)
                miss[q, l] = m
                look[q, l] = len(keys)
        path = os.path.join(a.out, f"schedule_f{f:.2f}.npz")
        np.savez(path, miss=miss, lookups=look, tok=np.array(tok, dtype=np.float32), conv=pass_conv.astype(np.int16), names=np.array(names))
        warm = pass_conv >= 1
        print(f"f={f:.2f}: {len(parts)} passes, {int(miss.sum())} misses / {int(look.sum())} lookups "
              f"(warm {miss[warm].sum() / max(look[warm].sum(), 1):.3f}); {miss[warm].sum(1).mean():.1f} misses per pass, "
              f"{tok[0] if tok else 0:.2f} tok/pass first request; -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
