#!/usr/bin/env python3
"""LRU residency simulator for the R1 router traces (RTR1 format, see r1_instrument.py).

Reads one rank's trace file plus requests.jsonl (byte offsets per request, written by
r1_replay.py --mode trace), rebuilds the sequence of forward passes (prefill chunks and decode
rounds), and replays it through an expert cache of capacity f * (layers * experts) entries,
mirrored on both TP ranks. It reports, per resident fraction f:

  * miss rate per (layer, expert) lookup, decode and prefill separately,
  * SSD bytes per decode token and the stall (ms/token) at a bandwidth grid,
  * the decode tok/s that follows for a given resident-compute time per token,
  * prefill unique-expert fraction per chunk and its extra seconds per 100K tokens,
  * a static "oracle" (the C most frequently used entries of the decode stream) as an upper bound,
  * what-if prefill chunk sizes by regrouping the per-token ids.

Everything printed is a model fed by the trace: change --expert-mib / --share / --bw / --t-compute-ms
to match what R2 measures. Stdlib + numpy only.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import OrderedDict

import numpy as np

HEADER = struct.Struct("<4sBBHIHHQ")
MAGIC = b"RTR1"
N_EXPERTS = 384
DECODE_MAX_NTOK = 8  # a pass with more positions than this is a prefill chunk


# ----------------------------------------------------------------------------- parsing
def parse_records(buf: bytes):
    off, n = 0, len(buf)
    while off + HEADER.size <= n:
        magic, kind, layer, _p, ntok, topk, _p2, seq = HEADER.unpack_from(buf, off)
        if magic != MAGIC:
            raise ValueError(f"bad magic at offset {off}")
        off += HEADER.size
        sz = ntok * topk * 2
        if off + sz > n:
            raise ValueError("truncated record")
        ids = np.frombuffer(buf, dtype="<u2", count=ntok * topk, offset=off).reshape(ntok, topk)
        off += sz
        yield kind, layer, seq, ids


def passes_from_records(recs, n_layers: int):
    """Group main-layer records into forward passes: dict(ntok, ids=[n_layers] of [ntok, topk])."""
    cur, out = None, []
    for kind, layer, _seq, ids in recs:
        if kind != 1:
            continue
        if layer == 0 or cur is None:
            cur = {"ntok": ids.shape[0], "ids": [None] * n_layers}
            out.append(cur)
        if layer < n_layers:
            cur["ids"][layer] = ids
    return [p for p in out if all(a is not None for a in p["ids"])]


# ----------------------------------------------------------------------------- caches
class GlobalLRU:
    def __init__(self, cap: int):
        self.cap, self.od = cap, OrderedDict()

    def touch_many(self, keys) -> int:
        """Access a set of keys (unique); return the number of misses. Order = ascending key."""
        miss = 0
        od, cap = self.od, self.cap
        for k in keys:
            if k in od:
                od.move_to_end(k)
            else:
                miss += 1
                od[k] = None
                if len(od) > cap:
                    od.popitem(last=False)
        return miss


class PerLayerLRU:
    def __init__(self, cap: int, n_layers: int):
        self.caps = [cap // n_layers + (1 if i < cap % n_layers else 0) for i in range(n_layers)]
        self.od = [OrderedDict() for _ in range(n_layers)]

    def touch_layer(self, layer: int, experts) -> int:
        miss, od, cap = 0, self.od[layer], max(self.caps[layer], 0)
        for e in experts:
            if e in od:
                od.move_to_end(e)
            else:
                miss += 1
                od[e] = None
                if len(od) > cap:
                    od.popitem(last=False)
        return miss


# ----------------------------------------------------------------------------- simulation
def regroup_prefill(p_list, chunk: int, n_layers: int):
    """Re-chunk consecutive prefill passes of one request into passes of `chunk` tokens."""
    if not p_list:
        return []
    toks = [np.concatenate([p["ids"][l] for p in p_list], axis=0) for l in range(n_layers)]
    total = toks[0].shape[0]
    out = []
    for s in range(0, total, chunk):
        e = min(total, s + chunk)
        out.append({"ntok": e - s, "ids": [toks[l][s:e] for l in range(n_layers)]})
    return out


def simulate(requests, n_layers: int, frac: float, policy: str, prefill_chunk: int | None):
    """requests: list of dict(prefill=[pass...], decode=[pass...], completion_tokens).
    Returns per-phase lookup/miss totals and decode tokens."""
    cap = int(round(frac * n_layers * N_EXPERTS))
    cache = GlobalLRU(cap) if policy == "global" else PerLayerLRU(cap, n_layers)
    st = {"dec_lookups": 0, "dec_misses": 0, "pre_lookups": 0, "pre_misses": 0, "dec_tokens": 0,
          "pre_tokens": 0, "dec_passes": 0, "pre_passes": 0}

    def run_pass(p, phase: str):
        look = miss = 0
        for l in range(n_layers):
            u = np.unique(p["ids"][l])
            look += len(u)
            if policy == "global":
                miss += cache.touch_many((l * N_EXPERTS + u).tolist())
            else:
                miss += cache.touch_layer(l, u.tolist())
        st[f"{phase}_lookups"] += look
        st[f"{phase}_misses"] += miss
        st[f"{phase}_passes"] += 1

    for r in requests:
        pre = r["prefill"]
        if prefill_chunk:
            pre = regroup_prefill(pre, prefill_chunk, n_layers)
        for p in pre:
            run_pass(p, "pre")
            st["pre_tokens"] += p["ntok"]
        for p in r["decode"]:
            run_pass(p, "dec")
        st["dec_tokens"] += r["completion_tokens"]
    return st, cap


def oracle(requests, n_layers: int, frac: float):
    """Static best-C residency over the decode stream: share of decode lookups it would serve."""
    cap = int(round(frac * n_layers * N_EXPERTS))
    cnt = np.zeros(n_layers * N_EXPERTS, dtype=np.int64)
    total = 0
    for r in requests:
        for p in r["decode"]:
            for l in range(n_layers):
                u = np.unique(p["ids"][l])
                cnt[l * N_EXPERTS + u] += 1
                total += len(u)
    if total == 0:
        return float("nan")
    top = np.sort(cnt)[::-1][:cap].sum()
    return 1.0 - top / total


def split_request(passes):
    """prefill = leading passes with ntok > DECODE_MAX_NTOK (+ none if all small); decode = the rest."""
    last_big = -1
    for i, p in enumerate(passes):
        if p["ntok"] > DECODE_MAX_NTOK:
            last_big = i
    pre = passes[: last_big + 1]
    dec = passes[last_big + 1:]
    # the final partial prefill chunk can be <= DECODE_MAX_NTOK: the first small pass directly after
    # a big pass of a request that has no other small passes before it is ambiguous; keep it as decode.
    return pre, dec


def load_requests(trace_path: str, req_path: str, rank_file: str, n_layers: int, labels: list[str] | None):
    buf = open(trace_path, "rb").read()
    reqs = []
    for ln in open(req_path):
        r = json.loads(ln)
        if r.get("error") or "off_before" not in r:
            continue
        if labels and r.get("label") not in labels:
            continue
        a, b = r["off_before"].get(rank_file, 0), r["off_after"].get(rank_file)  # a missing file before = empty
        if b is None or b <= a:
            continue
        # both ranks must have traced this request identically: the same number of bytes between the same two stats
        other = "trace_rank1.bin" if rank_file == "trace_rank0.bin" else "trace_rank0.bin"
        if other in r["off_after"] and (r["off_after"][other] - r["off_before"].get(other, 0)) != (b - a):
            print(f"  skipping {r['chain']} k={r['k']}: the two ranks traced different byte counts "
                  f"({b - a} vs {r['off_after'][other] - r['off_before'].get(other, 0)})", file=sys.stderr)
            continue
        passes = passes_from_records(parse_records(buf[a:b]), n_layers)
        pre, dec = split_request(passes)
        reqs.append({"chain": r["chain"], "k": r["k"], "kind": r["kind"], "prompt_tokens": r.get("prompt_tokens") or r.get("est_prompt_tokens"),
                     "completion_tokens": max(int(r.get("completion_tokens") or 0), 1),
                     "prefill": pre, "decode": dec})
    return reqs


# ----------------------------------------------------------------------------- report
def report(requests, a) -> str:
    L = a.layers
    out = []
    n_dec = sum(len(r["decode"]) for r in requests)
    n_pre = sum(len(r["prefill"]) for r in requests)
    dec_tok = sum(r["completion_tokens"] for r in requests)
    pre_tok = sum(p["ntok"] for r in requests for p in r["prefill"])
    out.append(f"## Trace inventory\n\nrequests {len(requests)} | prefill passes {n_pre} ({pre_tok} tokens) | decode passes {n_dec} "
               f"for {dec_tok} completion tokens ({dec_tok / max(n_dec, 1):.2f} tokens per pass) | layers {L}\n")
    if n_dec:
        nt = np.array([p["ntok"] for r in requests for p in r["decode"]])
        un = np.array([np.mean([len(np.unique(p["ids"][l])) for l in range(L)]) for r in requests for p in r["decode"]])
        out.append(f"decode pass positions: mean {nt.mean():.2f}, max {nt.max()} | unique experts per layer per pass: mean {un.mean():.2f} "
                   f"(a single token touches 6)\n")
        # temporal locality: consecutive decode passes, overlap of expert sets per layer
        jac = []
        for r in requests:
            for p0, p1 in zip(r["decode"], r["decode"][1:]):
                for l in range(0, L, 5):
                    s0, s1 = set(p0["ids"][l].ravel().tolist()), set(p1["ids"][l].ravel().tolist())
                    jac.append(len(s0 & s1) / max(len(s0 | s1), 1))
        if jac:
            out.append(f"consecutive-pass expert overlap (Jaccard, every 5th layer): mean {np.mean(jac):.3f}\n")
    if n_pre:
        ntp = np.array([p["ntok"] for r in requests for p in r["prefill"]])
        un = np.array([np.mean([len(np.unique(p["ids"][l])) for l in range(L)]) / N_EXPERTS for r in requests for p in r["prefill"] if p["ntok"] >= 64])
        if len(un):
            out.append(f"prefill chunk: mean {ntp.mean():.0f} tokens; fraction of the 384 experts touched per layer per chunk: mean {un.mean():.3f}\n")

    bytes_per_miss = a.expert_mib * 2**20 * a.share
    out.append(f"## Decode: residency, misses and the tok/s that follows\n\n"
               f"model: expert {a.expert_mib} MiB x share {a.share} = {bytes_per_miss / 2**20:.1f} MiB read per missed expert per rank; "
               f"resident compute {a.t_compute_ms:.0f} ms/token; SSD {a.bw} GB/s effective.\n")
    out.append("| resident | policy | decode miss/lookup | MiB/token | stall ms/token @" + "/".join(f"{b:g}" for b in a.bw) +
               " GB/s | EST tok/s @" + "/".join(f"{b:g}" for b in a.bw) + " GB/s | prefill miss/lookup |")
    out.append("|---|---|---|---|---|---|---|")
    for f in a.fracs:
        for pol in ("global", "perlayer"):
            st, cap = simulate(requests, L, f, pol, None)
            dl, dm = st["dec_lookups"], st["dec_misses"]
            pl, pm = st["pre_lookups"], st["pre_misses"]
            mr = dm / dl if dl else float("nan")
            mib_tok = dm * bytes_per_miss / 2**20 / max(st["dec_tokens"], 1)
            stalls = [mib_tok * 2**20 / (b * 1e9) * 1000 for b in a.bw]
            toks = [1000.0 / (a.t_compute_ms + s) for s in stalls]
            out.append(f"| {f:.2f} ({cap}) | {pol} | {mr:.3f} | {mib_tok:.1f} | " + " / ".join(f"{s:.1f}" for s in stalls) +
                       " | " + " / ".join(f"{t:.1f}" for t in toks) + f" | {pm / pl if pl else float('nan'):.3f} |")
        orc = oracle(requests, L, f)
        out.append(f"| {f:.2f} | oracle (static best-C) | {orc:.3f} | - | - | - | - |")
    out.append("")
    out.append("## Prefill: chunk size what-if (global LRU, extra seconds per 100K prompt tokens at the stated bandwidth)\n")
    out.append("| resident | chunk | prefill miss/lookup | MiB per 1K tokens | extra s per 100K @" + "/".join(f"{b:g}" for b in a.bw) + " GB/s |")
    out.append("|---|---|---|---|---|")
    for f in a.fracs:
        for ch in a.chunks:
            st, cap = simulate(requests, L, f, "global", ch)
            if not st["pre_tokens"]:
                continue
            mib_1k = st["pre_misses"] * bytes_per_miss / 2**20 / st["pre_tokens"] * 1000
            extra = [mib_1k * 100 * 2**20 / (b * 1e9) for b in a.bw]
            out.append(f"| {f:.2f} | {ch} | {st['pre_misses'] / max(st['pre_lookups'], 1):.3f} | {mib_1k:.0f} | " + " / ".join(f"{x:.0f}" for x in extra) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------- self-test + synthetic trace
def make_synthetic(path: str, req_path: str, n_layers: int = 6, seed: int = 0):
    """Zipf-popularity experts with persistence; 2 requests (prefill chunks of 64 then decode)."""
    rng = np.random.default_rng(seed)
    # popularity ~ 1/(rank+1)^0.7, a different random order per layer: broad support, real skew
    pop = np.stack([(1.0 / (np.arange(N_EXPERTS) + 1) ** 0.7)[rng.permutation(N_EXPERTS)] for _ in range(n_layers)])
    pop /= pop.sum(axis=1, keepdims=True)
    buf, seq, reqs = bytearray(), 0, []
    for r in range(2):
        start = len(buf)
        sizes = [64, 64, 20] + [1] * 40
        for ntok in sizes:
            for l in range(n_layers):
                ids = np.stack([rng.choice(N_EXPERTS, size=6, replace=False, p=pop[l]) for _ in range(ntok)]).astype("<u2")
                buf += HEADER.pack(MAGIC, 1, l, 0, ntok, 6, 0, seq) + ids.tobytes()
                seq += 1
        reqs.append({"chain": f"syn-{r}", "k": 0, "kind": "syn", "label": "syn", "completion_tokens": 40, "prompt_tokens": 148,
                     "off_before": {"trace_rank0.bin": start}, "off_after": {"trace_rank0.bin": len(buf)}})
    open(path, "wb").write(bytes(buf))
    with open(req_path, "w") as f:
        for r in reqs:
            f.write(json.dumps(r) + "\n")


def selftest() -> int:
    # exact LRU behaviour on a hand-made sequence
    c = GlobalLRU(2)
    assert c.touch_many([1, 2]) == 2 and c.touch_many([1]) == 0 and c.touch_many([3]) == 1  # evicts 2 (LRU)
    assert c.touch_many([2]) == 1 and c.touch_many([1]) == 1  # 1 was evicted by 2's insertion
    p = PerLayerLRU(4, 2)
    assert p.caps == [2, 2] and p.touch_layer(0, [5, 6, 5]) == 2 and p.touch_layer(0, [7]) == 1 and p.touch_layer(0, [6]) == 1
    # f=1.0 never misses after the first touch
    import os, tempfile
    d = tempfile.mkdtemp()
    make_synthetic(os.path.join(d, "t.bin"), os.path.join(d, "r.jsonl"))
    reqs = load_requests(os.path.join(d, "t.bin"), os.path.join(d, "r.jsonl"), "trace_rank0.bin", 6, None)
    assert len(reqs) == 2 and len(reqs[0]["prefill"]) == 3 and len(reqs[0]["decode"]) == 40, (len(reqs[0]["prefill"]), len(reqs[0]["decode"]))
    st, _ = simulate(reqs, 6, 1.0, "global", None)
    assert st["dec_misses"] <= 6 * N_EXPERTS and st["dec_tokens"] == 80
    lo, _ = simulate(reqs, 6, 0.1, "global", None)
    hi, _ = simulate(reqs, 6, 0.6, "global", None)
    assert lo["dec_misses"] > hi["dec_misses"] >= st["dec_misses"], (lo["dec_misses"], hi["dec_misses"], st["dec_misses"])
    # the oracle can never miss more than LRU at the same capacity
    for f in (0.1, 0.3, 0.6):
        s, _ = simulate(reqs, 6, f, "global", None)
        assert oracle(reqs, 6, f) <= s["dec_misses"] / s["dec_lookups"] + 1e-9
    # regrouping prefill into one huge chunk can only merge lookups (never add)
    a, _ = simulate(reqs, 6, 0.3, "global", 4096)
    b, _ = simulate(reqs, 6, 0.3, "global", 32)
    assert a["pre_lookups"] <= b["pre_lookups"]
    print("selftest ok:", {"decode misses f=0.1/0.6/1.0": (lo["dec_misses"], hi["dec_misses"], st["dec_misses"])})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace")
    ap.add_argument("--requests")
    ap.add_argument("--rank-file", default="trace_rank0.bin")
    ap.add_argument("--labels", default="", help="comma list of requests.jsonl labels to include")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--fracs", default="0.2,0.3,0.4,0.5,0.6,0.7")
    ap.add_argument("--chunks", default="512,2048")
    ap.add_argument("--expert-mib", type=float, default=11.9, help="whole-expert bytes (EXL3 2.9 bpw ~11.9 MiB)")
    ap.add_argument("--share", type=float, default=0.67, help="fraction of an expert one TP rank reads (0.67 w2 column split, 0.5 row split)")
    ap.add_argument("--bw", default="3,5,8", help="effective SSD GB/s per rank, comma list")
    ap.add_argument("--t-compute-ms", type=float, default=33.0, help="resident decode ms/token (33 with DSpark, ~45 without)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    a.fracs = [float(x) for x in a.fracs.split(",")]
    a.chunks = [int(x) for x in a.chunks.split(",")]
    a.bw = [float(x) for x in a.bw.split(",")]
    labels = [x for x in a.labels.split(",") if x] or None
    reqs = load_requests(a.trace, a.requests, a.rank_file, a.layers, labels)
    if not reqs:
        print("no usable requests (check offsets / labels / rank file name)", file=sys.stderr)
        return 1
    print(report(reqs, a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
