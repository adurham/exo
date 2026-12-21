#!/usr/bin/env python3
"""Offline study of the hidden-state tap: can the hidden state at layer l tell us which experts layer l+LEAD will need that are NOT in memory?

Input: the tap dump (r1_instrument TAP1 records written by the lane: collapsed gate input h for every layer, the 4-stream state x every 4th layer, the two
collapse-weight vectors, the routed ids), the per-request byte ranges (requests.jsonl of the tap phases, which say which conversation each record belongs to) and
the checkpoint's gate/norm tensors. Pure numpy; runs on a Studio next to the dump.

Method
  1. Integrity: rebuild the gate offline (RMSNorm in fp32 rounded to bf16 as the model does, logits = norm(h) W^T / temp, score = sqrt(softplus), selection by
     score + bias) from the RECORDED h and compare with the RECORDED ids. A predictor result is only meaningful if this reproduces them (~99%+).
  2. Predictors for layer l+LEAD from layer-l information:
       A    layer l+LEAD's own norm + gate applied to h_l                                      (no training)
       A2   the same on the collapse of the 4-stream state x_l with ffn_pre_l                   (no training; x layers only)
       AB   A plus a ridge-regression correction from norm_l(h_l) to the true logits' residual (trained on other conversations' rows)
       POP  static popularity, the floor to beat
     Targets for training are the TRUE logits of layer l+LEAD recomputed from its recorded h.
  3. Split by conversation (folds over groups). Training rows: every recorded row (prefill samples and decode) of the training conversations. Test rows: decode
     passes of the held-out ones, ALL rows of a pass (speculative rows that get rejected still cost reads).
  4. Open loop: share of a row's true top-6 inside the predicted top-M (M = 6, 12, 24), and of a pass's union.
  5. Closed loop (the number that matters): decode passes of the held-out conversations run through one global LRU over (layer, expert) holding FRAC of all
     experts, cold per conversation; after layer l's lookups the predictor picks up to K NON-resident experts for layer l+LEAD, which enter the cache (a read each,
     useful or not). stalls = demand misses nobody prefetched; reads = stalls + prefetch reads. Throughput model (reproduces R2b's 17.2 tok/s at 59% resident with no
     prefetch and 25 tok/s with a perfect one):  T_pass = max(T_c + 0.3 ms * reads + 1.75 ms * stalls, 1.6 ms * reads), T_c = 105 ms, tokens per pass 2.85.
  Go / no-go (Fable, 2026-12-16): 59% resident: non-resident recall >= 0.55 at precision >= ~0.5 is a go, recall < 0.3 means ship without a predictor;
  49%: recall >= 0.6 at precision >= 0.7, otherwise 49% is dead and the Qwen4 diet is a prerequisite.

  m0_tap_analyze.py --tap FILE --requests DIR[,DIR...] --model DIR [--out DIR] [--folds 3] [--lam 0.1] [--leads 1,2] [--ks 1,2,4] [--fracs 0.49,0.59]
  m0_tap_analyze.py --selftest
"""
import argparse
import collections
import importlib.util
import json
import os
import re
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NE_DEFAULT, TOPK_DEFAULT = 384, 6
T_COMPUTE_MS, T_STAGE_MS, T_STALL_MS, T_READ_MS, TOK_PER_PASS = 105.0, 0.3, 1.75, 1.6, 2.85
TAP_NAME = re.compile(r"tap_rank\d+\.bin")


def load_r1(path=None):
    cands = [path] if path else []
    cands += [os.path.expanduser(f"~/repos/{r}/src/exo/worker/engines/mlx/dsv41/r1_instrument.py") for r in ("exo", "exo-tap")]
    for p in cands:
        if p and os.path.exists(p):
            spec = importlib.util.spec_from_file_location("r1_instrument", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
    raise SystemExit("r1_instrument.py not found (pass --r1)")


def load_floor():
    spec = importlib.util.spec_from_file_location("m0_transition_floor", os.path.join(HERE, "m0_transition_floor.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------------- numerics
def bf16_round(x):
    """float32 -> nearest-even bf16 -> float32 (what a bf16 array holds). uint32 and in place: the uint64 version allocated several 868 MB temporaries per call."""
    u = np.array(x, dtype=np.float32, copy=True).view(np.uint32)   # a finite float32 plus 0x8000 cannot overflow uint32
    t = u >> 16
    t &= 1
    t += 0x7FFF
    u += t
    u &= 0xFFFF0000
    return u.view(np.float32)


def rmsnorm(x, w, eps, bf16=True):
    """fp32 RMSNorm returning bf16-rounded values, like mlx_lm's RMSNorm on a bf16 input (bf16=False skips the rounding: fine for a PREDICTOR's input,
    which the model never computes; the integrity check and the true logits keep it)."""
    ms = np.mean(np.square(x, dtype=np.float32), axis=-1, keepdims=True, dtype=np.float32)
    y = x * (1.0 / np.sqrt(ms + eps, dtype=np.float32)) * w
    return bf16_round(y) if bf16 else y


def softplus_sqrt(z):
    return np.sqrt(np.logaddexp(0.0, z, dtype=np.float32)).astype(np.float32)


class Checkpoint:
    """Reads individual tensors out of safetensors shards without loading them (header parse + one seek)."""

    def __init__(self, d):
        self.dir = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self._h = {}

    def _header(self, shard):
        if shard not in self._h:
            with open(os.path.join(self.dir, shard), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._h[shard] = (json.loads(f.read(n)), 8 + n)
        return self._h[shard]

    def tensor(self, name):
        shard = self.map[name]
        hdr, base = self._header(shard)
        meta = hdr[name]
        a, b = meta["data_offsets"]
        with open(os.path.join(self.dir, shard), "rb") as f:
            f.seek(base + a)
            raw = f.read(b - a)
        dt = meta["dtype"]
        if dt == "BF16":
            arr = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            arr = np.frombuffer(raw, "<f2").astype(np.float32)
        elif dt == "F32":
            arr = np.frombuffer(raw, "<f4")
        else:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        return arr.reshape(meta["shape"]).astype(np.float32)


def model_params(model_dir, layers):
    ck = Checkpoint(model_dir)
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tc = cfg.get("text_config", cfg)
    P = {"eps": float(tc.get("rms_norm_eps", tc.get("norm_eps", 1e-20))), "temp": float(tc.get("gate_temp", 1.0)),
         "topk": int(tc.get("num_experts_per_tok", TOPK_DEFAULT)), "ne": int(tc.get("n_routed_experts", NE_DEFAULT)), "W": [], "b": [], "nw": []}
    for l in range(layers):
        P["W"].append(ck.tensor(f"layers.{l}.ffn.gate.weight"))
        P["b"].append(ck.tensor(f"layers.{l}.ffn.gate.bias"))
        P["nw"].append(ck.tensor(f"layers.{l}.ffn_norm.weight"))
    return P


def own_logits(P, l, h):
    """h [R, dim] float32 -> (layer l's normed gate input, its logits [R, ne])."""
    xn = rmsnorm(h, P["nw"][l], P["eps"])
    return xn, (xn @ P["W"][l].T) / P["temp"]


def biased(P, l, z):
    return softplus_sqrt(z) + P["b"][l]


# ------------------------------------------------------------------------------------------------------- the dump
def scan(path, r1):
    """-> structured array of record headers (offset, kind, layer, flags, dtype code, nrows, dim, hc, topk, pass_id). A truncated tail is ignored."""
    hs = r1.TAP_HEADER.size
    size = os.path.getsize(path)
    rows, pos = [], 0
    with open(path, "rb") as f:
        while pos + hs <= size:
            f.seek(pos)
            magic, kind, layer, flags, code, nrows, dim, hc, topk, pass_id, _seq = r1.TAP_HEADER.unpack(f.read(hs))
            if magic != r1.TAP_MAGIC:
                raise ValueError(f"bad magic at byte {pos}")
            esz = 2 if code in (1, 2) else 4
            body = nrows * 4 + nrows * topk * 2 + 2 * nrows * hc * 4 + nrows * dim * esz + (nrows * hc * dim * esz if flags & 1 else 0)
            if pos + hs + body > size:
                break
            rows.append((pos, kind, layer, flags, code, nrows, dim, hc, topk, pass_id))
            pos += hs + body
    return np.array(rows, dtype=[("off", "i8"), ("kind", "u1"), ("layer", "u1"), ("flags", "u1"), ("code", "u1"), ("nrows", "u4"), ("dim", "u2"), ("hc", "u1"),
                                 ("topk", "u1"), ("pass_id", "i8")])


def complete_passes(idx, layers):
    have = collections.defaultdict(set)
    for p, l in zip(idx["pass_id"].tolist(), idx["layer"].tolist()):
        have[p].add(l)
    return sorted(p for p, s in have.items() if s == set(range(layers)))


class TSource:
    """The per-layer files written by m0_tap_transpose.py: every layer is one sequential read (the dump itself is too big to seek through on a spinning disk)."""

    def __init__(self, tdir, r1):
        self.dir, self.r1 = tdir, r1
        self.meta = json.load(open(os.path.join(tdir, "meta.json")))
        m = self.meta
        self.layers, self.dim, self.topk, self.code, self.R = int(m["layers"]), int(m["dim"]), int(m["topk"]), int(m["dtype_code"]), int(m["n_rows"])
        self.x_layers = set(m["x_layers"])
        self.pass_row = np.fromfile(os.path.join(tdir, "pass.i64"), "<i8")
        self.kind_row = np.fromfile(os.path.join(tdir, "kind.u8"), "u1")
        assert len(self.pass_row) == self.R == len(self.kind_row), "per-row arrays and meta disagree"
        pa = np.fromfile(os.path.join(tdir, "passes.bin"), np.dtype([("pass_id", "<i8"), ("off", "<i8"), ("nrows", "<u4"), ("kind", "u1")]))
        self.idx0 = np.zeros(len(pa), dtype=[("off", "i8"), ("layer", "u1"), ("pass_id", "i8")])  # what group_passes needs: the layer-0 record of every pass
        self.idx0["off"], self.idx0["pass_id"] = pa["off"], pa["pass_id"]
        self.passes = sorted(int(p) for p in pa["pass_id"])

    def read_layer(self, layer, passes):
        keep = np.isin(self.pass_row, np.asarray(passes, dtype=np.int64))
        everything = bool(keep.all())
        dt = "<u2" if self.code in (1, 2) else "<f4"

        def load(name, dtype, width):
            arr = np.fromfile(os.path.join(self.dir, f"L{layer:02d}.{name}"), dtype).reshape(self.R, width)
            return arr if everything else arr[keep]

        def f32(arr):
            return self.r1.bf16_to_f32(arr) if self.code in (1, 2) else arr.astype(np.float32)

        return {"h": f32(load("h", dt, self.dim)), "idx": load("idx", "<u2", self.topk).astype(np.int32), "pass": self.pass_row[keep], "kind": self.kind_row[keep].astype(np.int8),
                "hx": f32(load("hx", dt, self.dim)) if layer in self.x_layers else None}


def read_layer(path, idx, layer, passes, r1):
    """All records of one layer for the given passes (in pass order) -> dict of concatenated arrays. x is collapsed with ffn_pre on the spot (hx) and dropped."""
    order = {p: i for i, p in enumerate(passes)}
    sel = sorted((r for r in idx[idx["layer"] == layer] if int(r["pass_id"]) in order), key=lambda r: order[int(r["pass_id"])])
    hs = r1.TAP_HEADER.size
    out = collections.defaultdict(list)
    with open(path, "rb") as f:
        for r in sel:
            n, dim, hc, topk, code = int(r["nrows"]), int(r["dim"]), int(r["hc"]), int(r["topk"]), int(r["code"])
            esz = 2 if code in (1, 2) else 4
            dt = "<u2" if esz == 2 else "<f4"
            f.seek(int(r["off"]) + hs)
            f.read(n * 4)  # row positions
            ids = np.frombuffer(f.read(n * topk * 2), "<u2").reshape(n, topk)
            f.read(n * hc * 4)  # attn_pre
            ffn_pre = np.frombuffer(f.read(n * hc * 4), "<f4").reshape(n, hc)
            h = np.frombuffer(f.read(n * dim * esz), dt).reshape(n, dim)
            out["h"].append(r1.bf16_to_f32(h) if code in (1, 2) else h.astype(np.float32))
            out["idx"].append(ids.astype(np.int32))
            out["pass"].append(np.full(n, int(r["pass_id"]), np.int64))
            out["kind"].append(np.full(n, int(r["kind"]), np.int8))
            if int(r["flags"]) & 1:
                x = np.frombuffer(f.read(n * hc * dim * esz), dt).reshape(n, hc, dim)
                x = r1.bf16_to_f32(x) if code in (1, 2) else x.astype(np.float32)
                out["hx"].append(np.einsum("rk,rkd->rd", ffn_pre, x).astype(np.float32))
    res = {k: np.concatenate(v) for k, v in out.items() if v}
    res.setdefault("hx", None)
    return res


def requests_table(dirs):
    """[(label, chain, k, start, end, t)] from the tap phases' requests.jsonl: the byte range each request added to the writer's dump, which is whichever
    tap_rank<R>.bin grew (which Studio is rank 0 changes between launches; trace files are ignored), in time order."""
    out = []
    for d in dirs:
        fp = os.path.join(d, "requests.jsonl")
        if not os.path.exists(fp):
            continue
        for ln in open(fp):
            r = json.loads(ln)
            before, after = r.get("off_before") or {}, r.get("off_after") or {}
            grew = {f: after[f] - before.get(f, 0) for f in after if TAP_NAME.fullmatch(f)}
            if r.get("error") or not grew or max(grew.values()) <= 0:
                continue
            f = max(grew, key=grew.get)
            out.append((r.get("label", ""), r["chain"], int(r["k"]), int(before.get(f, 0)), int(after[f]), float(r.get("t_start", 0))))
    out.sort(key=lambda t: t[5])
    return out


def group_passes(idx, passes, reqs):
    """pass -> conversation id, by the byte offset of the pass's layer-0 record; a conversation = consecutive requests of one (label, chain), restarting at k == 0."""
    gid, groups, last = {}, [], None
    for i, (lab, ch, k, _a, _b, _t) in enumerate(reqs):
        key = (lab, ch)
        if key != last or k == 0:
            groups.append(key)
            last = key
        gid[i] = len(groups) - 1
    starts = np.array([r[3] for r in reqs])
    ends = np.array([r[4] for r in reqs])
    pset, out = set(passes), {}
    for r in idx[idx["layer"] == 0]:
        p = int(r["pass_id"])
        if p not in pset or not len(starts):
            continue
        j = int(np.searchsorted(starts, r["off"], side="right")) - 1
        if j >= 0 and r["off"] < ends[j]:
            out[p] = gid[j]
    return out, groups


# ------------------------------------------------------------------------------------------------------- predictors
def ridge_fit(F, T, lam_rel):
    """B = (F^T F + lam I)^-1 F^T T with lam = lam_rel * mean diag(F^T F); F [R, d], T [R, ne]."""
    G = F.T @ F
    G[np.diag_indices_from(G)] += lam_rel * float(np.trace(G)) / G.shape[0]
    return np.linalg.solve(G, F.T @ T)


def top_m(pred, M):
    return np.argpartition(-pred, M - 1, axis=1)[:, :M]


def row_recall(top, true_idx):
    """share of each row's true ids inside its predicted set; top [R, M], true_idx [R, k]."""
    return (top[:, None, :] == true_idx[:, :, None]).any(2).mean(axis=1)


def pass_starts(rows_pass):
    """first row of every run of equal pass ids (the rows of one pass are contiguous in the dump)."""
    if len(rows_pass) == 0:
        return np.zeros(0, np.int64)
    return np.flatnonzero(np.r_[True, rows_pass[1:] != rows_pass[:-1]])


def union_recall(top, true_idx, rows_pass):
    tot = hit = 0
    st = pass_starts(rows_pass)
    for s, e in zip(st, np.r_[st[1:], len(rows_pass)]):
        t = set(true_idx[s:e].ravel().tolist())
        tot += len(t)
        hit += len(t & set(top[s:e].ravel().tolist()))
    return hit, tot


_CTX = {}
FIELDS = ("lp", "stalls", "covered", "pf", "first", "passes", "full_passes")


def stats_of(st, layers):
    lp = max(st["lp"], 1)
    useful, stalls, pf = st["covered"], st["stalls"], st["pf"]
    return {"layer_passes": st["lp"], "stalls_per_lp": round(stalls / lp, 3), "reads_per_lp": round((stalls + pf) / lp, 3),
            "recall": round(useful / (useful + stalls), 3) if (useful + stalls) else None, "precision": round(useful / pf, 3) if pf else None,
            "tok_s": round(tok_s(stalls / lp, (stalls + pf) / lp, layers), 1),
            "first_touch_share": round(st["first"] / stalls, 3) if stalls else None,          # stalls on an expert never touched before in this conversation (no policy can avoid them)
            "full_cache_passes": round(st["full_passes"] / max(st["passes"], 1), 3)}          # share of scored passes that started with a full cache (the rest still measure the cold fill)


def make_cache(floor, cap, layers, tail):
    """tail=True: a prefetched expert enters at the LRU END (it is the next victim unless it is used, and a use promotes it), so a wrong prefetch costs one slot
    for one pass instead of displacing a useful expert for good."""
    if not tail:
        return floor.Cache(cap, layers)

    class TailCache(floor.Cache):
        def insert(self, l, e, prefetched):
            super().insert(l, e, prefetched)
            if prefetched:
                self.od.move_to_end(l * floor.NE + e, last=False)

    return TailCache(cap, layers)


def run_cell(cell):
    """One closed-loop cell (resident fraction, predictor, lead, K, rank gate) over every test conversation: global LRU over (layer, expert), cold per conversation,
    the first `skip` decode passes unscored. Reads its inputs from _CTX so that a forked pool shares them without copying; returns (key, stats)."""
    c = _CTX
    frac, name, lead, k, R, tail = (tuple(cell) + (0,))[:6]
    floor, layers, ne, union, scores, row_of_pass, pops = c["floor"], c["layers"], c["ne"], c["union"], c["scores"], c["row_of_pass"], c["pops"]
    by_lab = collections.defaultdict(lambda: dict.fromkeys(FIELDS, 0))          # per traffic type (the label of the tap phase the conversation came from)
    for g in sorted(c["test_groups"]):
        ps = sorted(c["by_group"].get(g, []))
        if not ps:
            continue
        st = by_lab[c["groups"][g][0]]
        cs = make_cache(floor, int(round(frac * layers * ne)), layers, tail)
        seen = set()
        if c.get("warm_n"):
            # the cache of a running lane persists between requests: replay the decode passes of the conversations that came before (plain demand accesses, unscored)
            order = sorted(c["by_group"])
            i0 = order.index(g) if g in order else 0
            for q in [order[(i0 - j) % len(order)] for j in range(c["warm_n"], 0, -1)]:
                if q == g:
                    continue
                for p in sorted(c["by_group"][q]):
                    for l in range(layers):
                        for e in union[(p, l)]:
                            cs.access(l, int(e))
                            seen.add(l * ne + int(e))
            cs.tag[:] = False
        for n_i, p in enumerate(ps):
            scored = n_i >= c["skip"]
            if scored:
                st["passes"] += 1
                st["full_passes"] += int(len(cs.od) >= cs.cap)
            for l in range(layers):
                for e in union[(p, l)]:
                    key_ = l * ne + int(e)
                    hit, cov = cs.access(l, int(e))
                    if scored:
                        if cov:
                            st["covered"] += 1
                        elif not hit:
                            st["stalls"] += 1
                            st["first"] += int(key_ not in seen)
                    seen.add(key_)
                t = l + lead
                if k > 0 and name != "none" and t < layers:
                    if name == "pop":
                        sc = pops[t]
                    elif name == "oracle":
                        sc = np.bincount(union[(p, t)], minlength=ne).astype(np.float64)
                    else:
                        arr = scores.get((name, lead, l))
                        sc = None if arr is None else arr[row_of_pass[p]]
                    if sc is not None:
                        for e in (floor.pick(sc, cs.res[t], k) if R == 0 else pick_rank(sc, cs.res[t], R, k)):
                            cs.insert(t, int(e), True)
                            st["pf"] += int(scored)
            st["lp"] += layers if scored else 0
            cs.tag[:] = False
    key = f"{frac}|{name}|{lead if name in c['preds_avail'] else '-'}|{k if R == 0 else f'{k}r{R}'}{'t' if tail else ''}"
    out = stats_of({f_: sum(v[f_] for v in by_lab.values()) for f_ in FIELDS}, layers)
    out["by_label"] = {lab: stats_of(v, layers) for lab, v in sorted(by_lab.items())}
    return key, out


def save_stage2(path, sig, integ, pops, union, x_layers, scores, dec_ids, counters, layers):
    """The stage-1/2 products as arrays (PATH.npz) plus a JSON sidecar (PATH.json): no pickle, so a cache file can never run code when it is loaded."""
    off, flat = [0], []
    for p in dec_ids.tolist():
        for l in range(layers):
            u = np.asarray(union[(p, l)], np.int16)
            flat.append(u)
            off.append(off[-1] + len(u))
    arrays = {"pops": pops, "dec_ids": dec_ids, "union_off": np.array(off, np.int64), "union_flat": np.concatenate(flat) if flat else np.zeros(0, np.int16)}
    keys = []
    for i, ((name, lead, l), arr) in enumerate(sorted(scores.items())):
        arrays[f"s{i}"] = arr
        keys.append([name, int(lead), int(l)])
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path + ".npz")
    side = {"sig": sig, "integ": {str(k): v for k, v in integ.items()}, "x_layers": sorted(x_layers), "score_keys": keys,
            "counters": {f"{n}|{lead}": dict(c) for (n, lead), c in counters.items()}}
    json.dump(side, open(path + ".json.tmp", "w"))
    os.replace(path + ".json.tmp", path + ".json")


def load_stage2(path, meta, layers):
    z = np.load(path + ".npz")
    dec_ids = z["dec_ids"]
    off, flat = z["union_off"], z["union_flat"].astype(np.int64)
    union = {}
    for i, p in enumerate(dec_ids.tolist()):
        for l in range(layers):
            j = i * layers + l
            union[(p, l)] = flat[off[j]:off[j + 1]]
    scores = {(n, int(lead), int(l)): z[f"s{i}"] for i, (n, lead, l) in enumerate(meta["score_keys"])}
    counters = {(k.rsplit("|", 1)[0], int(k.rsplit("|", 1)[1])): c for k, c in meta["counters"].items()}
    return {"integ": {int(k): v for k, v in meta["integ"].items()}, "pops": z["pops"], "union": union, "x_layers": set(meta["x_layers"]), "scores": scores,
            "row_of_pass": {int(p): i for i, p in enumerate(dec_ids.tolist())}, "counters": counters}


def pick_rank(sc, resident_row, R, kmax):
    """confidence-gated prefetch: the NON-resident experts that sit inside the predictor's top-R over all experts, best first, at most kmax of them (so a layer where
    the predictor is unsure, or where its favourites are already resident, costs no read)."""
    top = np.argpartition(-sc, R - 1)[:R]
    top = top[~resident_row[top]]
    return top[np.argsort(-sc[top])][:kmax]


def tok_s(stalls_lp, reads_lp, layers):
    stalls, reads = stalls_lp * layers, reads_lp * layers
    t = max(T_COMPUTE_MS + T_STAGE_MS * reads + T_STALL_MS * stalls, T_READ_MS * reads)
    return TOK_PER_PASS / (t / 1000.0)


# ------------------------------------------------------------------------------------------------------- the study
def analyse(a, log=print):
    r1, floor, t0 = load_r1(a.r1), load_floor(), time.time()
    tsrc = TSource(a.tdir, r1) if getattr(a, "tdir", None) else None
    if tsrc is not None:
        idx, layers, passes = tsrc.idx0, min(tsrc.layers, a.layers or tsrc.layers), tsrc.passes   # --layers N: only the first N layers (profiling, quick looks)
        log(f"transposed dump {a.tdir}: {len(passes)} complete passes, {tsrc.R} rows per layer, {layers} layers, x layers {sorted(tsrc.x_layers)}")
    else:
        idx = scan(a.tap, r1)
        layers = a.layers or int(idx["layer"].max()) + 1
        passes = complete_passes(idx, layers)
        log(f"tap {a.tap}: {len(idx)} records, {len(passes)} complete passes of {layers} layers ({time.time() - t0:.0f} s)")
    P = model_params(a.model, layers)
    ne, topk = P["ne"], P["topk"]
    floor.NE = ne          # the cache helper keys (layer, expert) pairs with this module constant (384 for the real model; the self-test uses fewer)
    reqs = requests_table([d for d in a.requests.split(",") if d])
    pg, groups = group_passes(idx, passes, reqs)
    passes = [p for p in passes if p in pg]
    log(f"{len(reqs)} requests in {len(groups)} conversations; {len(passes)} complete passes mapped")
    if not passes:
        raise SystemExit("no pass could be mapped to a conversation (check --requests)")
    leads = [int(v) for v in a.leads.split(",")]
    folds = max(1, min(a.folds, len(groups)))
    fold_of_group = np.array([g % folds for g in range(len(groups))])
    test_groups = set(range(len(groups))) if folds > 1 else {g for g in range(len(groups)) if g % 3 == 0}
    rng = np.random.default_rng(0)
    cache = {}

    def load(k):
        d = tsrc.read_layer(k, passes) if tsrc is not None else read_layer(a.tap, idx, k, passes, r1)
        up, inv = np.unique(d["pass"], return_inverse=True)
        d["group"] = np.array([pg[int(p)] for p in up], np.int32)[inv] if len(up) else np.zeros(0, np.int32)
        return d

    def window(l):
        """keep only layers l .. l + max(leads) in memory"""
        for k in [k for k in cache if k < l]:
            cache.pop(k)
        for k in range(l, min(l + max(leads), layers - 1) + 1):
            if k not in cache:
                d = load(k)
                d["xn"], d["z"] = own_logits(P, k, d["h"])
                cache[k] = d
        return cache

    # The stage-1/2 products (integrity, open-loop counters, per-pass predictor scores, routed unions) can be cached (--cache FILE): they take ~25 minutes on the
    # full dump, while a new closed-loop POLICY only needs them. The signature ties a cache to the dataset and the settings that produced it.
    cache_sig = [str(getattr(a, "tdir", None) or a.tap), len(passes), layers, ne, folds, list(leads), a.lam, a.max_train_rows, str(a.requests), len(groups)]
    stage2 = None
    if getattr(a, "cache", None) and os.path.exists(a.cache + ".json") and os.path.exists(a.cache + ".npz") and not getattr(a, "rebuild", False) \
            and not getattr(a, "integrity_only", False):
        cmeta = json.load(open(a.cache + ".json"))
        if cmeta.get("sig") == cache_sig:
            stage2 = load_stage2(a.cache, cmeta, layers)
            log(f"stage 1+2 restored from {a.cache}.npz")
        else:
            log(f"{a.cache} was made for another dataset or other settings: recomputing")

    # 1. integrity -------------------------------------------------------------------------------------------------
    integ = {}
    if stage2 is not None:
        integ = stage2["integ"]
    else:
        for l in sorted({0, 1, layers // 4, layers // 2, 3 * layers // 4, layers - 1}):
            d = load(l)                               # this one layer only (a window of five far-apart layers would be read for nothing)
            sel = rng.choice(len(d["h"]), size=min(4000, len(d["h"])), replace=False)
            _xn, z_sel = own_logits(P, l, d["h"][sel])
            top = np.argsort(-biased(P, l, z_sel), axis=1)[:, :topk]
            integ[l] = float(np.mean([set(t.tolist()) == set(r.tolist()) for t, r in zip(top, d["idx"][sel])]))
    log("integrity (offline gate on recorded h reproduces recorded ids): " + ", ".join(f"layer {l} {v:.4f}" for l, v in integ.items()))
    if getattr(a, "integrity_only", False):
        return {"integrity": integ, "layers": layers, "n_passes": len(passes), "groups": [list(g) for g in groups]}

    # 2. predictors: open-loop counters, pass-level scores and the routed unions of the decode passes, in ONE sweep (every layer is read once) -------------
    pops = np.zeros((layers, ne))
    counters = collections.defaultdict(lambda: collections.defaultdict(float))
    union = {}                                        # (pass, layer) -> unique routed experts of a DECODE pass
    x_layers = set()
    scores, row_of_pass, dec_ids = {}, {}, np.zeros(0, np.int64)   # scores: (pred, lead, l) -> float32 [n_decode_passes, ne], the best predicted score over a pass's rows
    if stage2 is None:
        d0 = window(0)[0]
        dec_ids = np.unique(d0["pass"][d0["kind"] == 1])           # the decode passes: the same rows, in the same order, in every layer
        row_of_pass = {int(p): i for i, p in enumerate(dec_ids)}
    else:
        integ, pops, union, x_layers, scores, row_of_pass = stage2["integ"], stage2["pops"], stage2["union"], stage2["x_layers"], stage2["scores"], stage2["row_of_pass"]
        for key_, c_ in stage2["counters"].items():
            counters[key_].update(c_)
    if folds > 1:   # parts of conversations; a fold tests on one part and trains on the others
        part_of_group, n_parts = fold_of_group, folds
        evals = [(f, [q for q in range(folds) if q != f]) for f in range(folds)]
    else:
        part_of_group, n_parts = np.array([0 if g in test_groups else 1 for g in range(len(groups))]), 2
        evals = [(0, [1])]
    cap = max(2000, a.max_train_rows // max(1, n_parts - 1))   # training rows per part (a fold trains on n_parts - 1 parts)
    for l in (range(layers) if stage2 is None else ()):
        d = window(l)[l]
        pops[l] = np.bincount(d["idx"].ravel(), minlength=ne)
        if d["hx"] is not None:
            x_layers.add(l)
        part, dec = part_of_group[d["group"]], d["kind"] == 1
        st = pass_starts(d["pass"])                                   # the rows of one pass are contiguous
        for s, e in zip(st, np.r_[st[1:], len(d["pass"])]):
            if dec[s]:
                union[(int(d["pass"][s]), l)] = np.unique(d["idx"][s:e])
        usable = [lead for lead in leads if l + lead < layers]
        if not usable:
            continue
        sub = {}
        for q in range(n_parts):
            rows_q = np.flatnonzero(part == q)
            sub[q] = rows_q if len(rows_q) <= cap else np.sort(rng.choice(rows_q, cap, replace=False))
        # Gram matrix of the normed gate input per part: shared by every lead and every fold of this layer (a fold's training Gram is the sum of the other
        # parts' Grams, so the expensive product runs once per layer instead of once per fold and lead)
        G = {q: d["xn"][sub[q]].T @ d["xn"][sub[q]] for q in sub if len(sub[q])}
        for lead in usable:
            dt_ = cache[l + lead]
            assert len(d["h"]) == len(dt_["h"]), f"layers {l} and {l + lead} hold different row counts"
            z_A = (rmsnorm(d["h"], P["nw"][l + lead], P["eps"], bf16=False) @ P["W"][l + lead].T) / P["temp"]
            z_A2 = (rmsnorm(d["hx"], P["nw"][l + lead], P["eps"], bf16=False) @ P["W"][l + lead].T) / P["temp"] if d["hx"] is not None else None
            T = dt_["z"] - z_A                                       # what the next layer's own gate misses: the target of the ridge correction
            C = {q: d["xn"][sub[q]].T @ T[sub[q]] for q in G}
            for test_part, train_parts in evals:
                tq = [q for q in train_parts if q in G]
                test = (part == test_part) & dec
                if not tq or test.sum() == 0 or sum(len(sub[q]) for q in tq) < 200:
                    continue
                Gt = sum(G[q] for q in tq).astype(np.float64)
                Gt[np.diag_indices_from(Gt)] += a.lam * float(np.trace(Gt)) / Gt.shape[0]
                B = np.linalg.solve(Gt, sum(C[q] for q in tq).astype(np.float64)).astype(np.float32)
                preds = {"A": z_A[test], "AB": z_A[test] + d["xn"][test] @ B}
                if z_A2 is not None:
                    preds["A2"] = z_A2[test]
                true, ptest = dt_["idx"][test], d["pass"][test]
                pst = pass_starts(ptest)
                for name, zz in preds.items():
                    sc = softplus_sqrt(zz) + P["b"][l + lead]
                    stats = {"rows": int(test.sum())}
                    for M in (6, 12, 24):
                        tp = top_m(sc, M)
                        stats[f"row{M}"] = float(row_recall(tp, true).sum())
                        if M == 12:
                            stats["u_hit"], stats["u_tot"] = union_recall(tp, true, ptest)
                    # A2 exists only on the layers where the 4-stream state was recorded: A and AB are also counted on exactly those layers ("A[x]", "AB[x]"),
                    # so the three can be compared like for like
                    for key in [name] + ([name + "[x]"] if z_A2 is not None and name in ("A", "AB") else []):
                        for k_, v_ in stats.items():
                            counters[(key, lead)][k_] += v_
                    best = np.maximum.reduceat(sc, pst, axis=0).astype(np.float32)   # per pass: the best score of its rows
                    arr = scores.get((name, lead, l))
                    if arr is None:
                        arr = scores[(name, lead, l)] = np.zeros((len(dec_ids), ne), np.float32)
                    arr[[row_of_pass[int(p)] for p in ptest[pst]]] = best
        window(l + 1) if l + 1 < layers else None
        if l % 4 == 0:
            log(f"  layer {l} done ({time.time() - t0:.0f} s)")
    open_tab = {f"{n}|{lead}": {"rows": int(c["rows"]), "row_recall@6": round(c["row6"] / c["rows"], 3), "row_recall@12": round(c["row12"] / c["rows"], 3),
                                "row_recall@24": round(c["row24"] / c["rows"], 3), "pass_union_recall@12": round(c["u_hit"] / max(c["u_tot"], 1), 3)}
                for (n, lead), c in counters.items()}
    if stage2 is None and getattr(a, "cache", None):
        save_stage2(a.cache, cache_sig, integ, pops, union, x_layers, scores, dec_ids, counters, layers)
        log(f"stage 1+2 saved to {a.cache}.npz ({os.path.getsize(a.cache + '.npz') / 1e9:.2f} GB)")

    # 3. closed loop ------------------------------------------------------------------------------------------------
    by_group = collections.defaultdict(list)
    for p in passes:
        if (p, 0) in union:
            by_group[pg[p]].append(p)
    preds_avail = sorted({k[0] for k in scores})
    ranks = [int(x) for x in str(getattr(a, "ranks", "") or "").split(",") if x.strip()]   # confidence-gated policy: only experts inside the predictor's top-R
    cells = [(f, "none", 1, 0, 0, 0) for f in a.fracs_l] + [(f, nm, 1, k, 0, 0) for f in a.fracs_l for nm in ("pop", "oracle") for k in a.ks_l]
    cells += [(f, nm, L, k, 0, 0) for f in a.fracs_l for nm in preds_avail for L in leads for k in a.ks_l]
    cells += [(f, nm, L, max(a.ks_l), R, 0) for f in a.fracs_l for nm in preds_avail if nm in ("A", "AB") for L in leads for R in ranks]
    # the fair retest of the predictor: prefetched experts enter at the LRU tail (no pollution), with and without the confidence gate
    tail_ks = [int(x) for x in str(getattr(a, "tail_ks", "") or "").split(",") if x.strip()]
    cells += [(f, "A", L, k, R, 1) for f in a.fracs_l if "A" in preds_avail for L in leads for k in tail_ks for R in [0] + ranks]
    _CTX.update(floor=floor, layers=layers, ne=ne, union=union, scores=scores, row_of_pass=row_of_pass, pops=pops, by_group=by_group, groups=groups, test_groups=test_groups,
                skip=a.skip, preds_avail=preds_avail, warm_n=int(getattr(a, "warm", 0) or 0))   # module state the (forked) workers read; only the returned stats come back
    procs = max(1, int(getattr(a, "procs", 1) or 1))
    loop = {}
    if procs > 1 and len(cells) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(min(procs, len(cells))) as pool:
            for key, out in pool.imap_unordered(run_cell, cells, chunksize=1):
                loop[key] = out
                log(f"  closed loop {key}: { {k_: v_ for k_, v_ in out.items() if k_ != 'by_label'} }")
    else:
        for cell in cells:
            key, out = run_cell(cell)
            loop[key] = out
            log(f"  closed loop {key}: { {k_: v_ for k_, v_ in out.items() if k_ != 'by_label'} }")
    return {"integrity": integ, "open_loop": open_tab, "closed_loop": loop, "x_layers": sorted(x_layers), "layers": layers, "groups": [list(g) for g in groups],
            "n_passes": len(passes), "folds": folds, "lam": a.lam}


def render(res):
    L = ["# hidden-state tap study", "",
         f"{res['n_passes']} passes, {len(res['groups'])} conversations, {res['folds']} folds, ridge strength {res['lam']}, x layers {res['x_layers']}", "",
         "## 1. integrity: offline gate on recorded h vs recorded ids (share of rows with the identical id set)", "",
         ", ".join(f"layer {l}: {v:.4f}" for l, v in res["integrity"].items()), "",
         "## 2. open loop: the true expert ids that a predictor's top-M (per row) contains, held-out conversations, all decode rows", "",
         "| predictor | lead | rows | top-6 | top-12 | top-24 | pass union @12 |", "|---|---|---|---|---|---|---|"]
    for k, v in sorted(res["open_loop"].items()):
        n, lead = k.split("|")
        L.append(f"| {n} | {lead} | {v['rows']} | {v['row_recall@6']} | {v['row_recall@12']} | {v['row_recall@24']} | {v['pass_union_recall@12']} |")
    L += ["", "## 3. closed loop on NON-resident experts (global LRU, decode only, cold per conversation)", "",
          "| resident | predictor | lead | K | stalls/layer/pass | reads/layer/pass | recall | precision | est. tok/s |", "|---|---|---|---|---|---|---|---|---|"]
    order = {"none": 0, "oracle": 1, "pop": 2, "A": 3, "A2": 4, "AB": 5}

    def ksort(s):   # "2", "4r6", "2t", "4r6t" -> (K, R, tail)
        tail = s.endswith("t")
        kk, _, rr = s.rstrip("t").partition("r")
        return int(kk), int(rr or 0), int(tail)

    for k, v in sorted(res["closed_loop"].items(), key=lambda kv: (float(kv[0].split("|")[0]), order.get(kv[0].split("|")[1], 9), kv[0].split("|")[2], ksort(kv[0].split("|")[3]))):
        f, n, lead, kk = k.split("|")
        L.append(f"| {f} | {n} | {lead} | {kk} | {v['stalls_per_lp']} | {v['reads_per_lp']} | {v['recall']} | {v['precision']} | {v['tok_s']} |")
    L += ["", "## 4. verdict against the go lines", ""]
    best = {}
    for k, v in res["closed_loop"].items():
        f, n, _lead, _kk = k.split("|")
        if n in ("none", "oracle", "pop") or v["recall"] is None or v["precision"] is None:
            continue
        if f not in best or v["tok_s"] > best[f][1]["tok_s"]:
            best[f] = (k, v)
    for f, (k, v) in sorted(best.items()):
        base = res["closed_loop"].get(f"{f}|none|-|0")
        if float(f) >= 0.55:
            verdict = "GO" if (v["recall"] >= 0.55 and v["precision"] >= 0.45) else ("USELESS: ship without a predictor" if v["recall"] < 0.3 else "MARGINAL: between the go and the useless line")
        else:
            verdict = "GO" if (v["recall"] >= 0.6 and v["precision"] >= 0.7) else "NO-GO: this residency is dead without the Qwen4 diet"
        _f, n, lead, kk = k.split("|")
        orc = res["closed_loop"].get(f"{f}|oracle|-|2")
        L.append(f"- {float(f):.0%} resident: plain LRU {base['tok_s'] if base else '?'} tok/s; best predictor policy {n} lead {lead} K {kk}: {v['tok_s']} tok/s "
                 f"({v['tok_s'] - base['tok_s']:+.1f}), recall {v['recall']}, precision {v['precision']}; a perfect prefetch of 2 reads/layer would give {orc['tok_s'] if orc else '?'} "
                 f"-> {verdict}   [lines: ~59%: GO at recall >= 0.55 and precision >= ~0.5, useless below recall 0.3; ~49%: GO at >= 0.6 and >= 0.7]")
    be = T_STAGE_MS / (T_STAGE_MS + T_STALL_MS)
    L += ["", f"A prefetched expert pays for itself only when it is used more often than {T_STAGE_MS} ms (its staging) / {T_STAGE_MS + T_STALL_MS:.2f} ms (what an avoided demand miss saves: "
          f"the stall plus the staging that miss would also have paid) = {be:.1%} of the time; below that precision every prefetch is a net loss however good the recall looks. "
          "Policy names: K = reads per layer; rR = only experts inside the predictor's top-R; a trailing t = prefetched experts enter at the LRU tail.", "",
          "## 5. by traffic type (the tap phase a conversation came from): estimated decode speed", ""]
    names = {"tapA": "agent, 8K contexts", "tapP": "prose, short prompts", "tapL": "prose, 28K-token document", "tapB": "agent, 32K contexts", "tapC": "agent, 100K context 1", "tapD": "agent, 100K context 2"}
    for f, (k, v) in sorted(best.items()):
        base, orc = res["closed_loop"].get(f"{f}|none|-|0"), res["closed_loop"].get(f"{f}|oracle|-|2")
        if not base or "by_label" not in base:
            continue
        L += [f"resident {float(f):.0%} (best predictor policy: {' '.join(k.split('|')[1:])})", "",
              "| traffic | stalls/layer/pass (LRU) | first-touch share of those stalls | passes starting with a full cache | tok/s plain LRU | tok/s best predictor | tok/s perfect prefetch, 2 reads/layer |",
              "|---|---|---|---|---|---|---|"]
        for lab, b in base["by_label"].items():
            pv = v["by_label"].get(lab, {})
            ov = (orc or {}).get("by_label", {}).get(lab, {})
            L.append(f"| {names.get(lab, lab)} | {b['stalls_per_lp']} | {b.get('first_touch_share')} | {b.get('full_cache_passes')} | {b['tok_s']} | {pv.get('tok_s')} | {ov.get('tok_s')} |")
        L.append("")
    # E2: the same counts under other cost models, the best policy re-chosen each time (fully asynchronous prefetch = free staging; a faster demand read = shorter stall)
    cl, nl = res["closed_loop"], res["layers"]

    def tk(v, stage, stall):
        reads, stalls = v["reads_per_lp"] * nl, v["stalls_per_lp"] * nl
        return TOK_PER_PASS / (max(T_COMPUTE_MS + stage * reads + stall * stalls, T_READ_MS * reads) / 1000.0)

    L += ["## 6. sensitivity to the cost model (counts from section 3, the best predictor policy re-chosen under each setting)", "",
          "| staging ms per read | stall ms | resident | plain LRU | best predictor policy | tok/s | perfect prefetch (2 reads/layer) |", "|---|---|---|---|---|---|---|"]
    for stage in (0.3, 0.15, 0.0):
        for stall in (1.75, 1.2):
            for f in sorted({k.split("|")[0] for k in cl}, key=float):
                base, orc = cl.get(f"{f}|none|-|0"), cl.get(f"{f}|oracle|-|2")
                cand = [(k, v) for k, v in cl.items() if k.startswith(f"{f}|") and k.split("|")[1] in ("A", "AB", "A2")]
                if not base or not cand:
                    continue
                kb, vb = max(cand, key=lambda kv: tk(kv[1], stage, stall))
                L.append(f"| {stage} | {stall} | {float(f):.0%} | {tk(base, stage, stall):.1f} | {' '.join(kb.split('|')[1:])} | {tk(vb, stage, stall):.1f} | {tk(orc, stage, stall):.1f} |"
                         if orc else f"| {stage} | {stall} | {float(f):.0%} | {tk(base, stage, stall):.1f} | {' '.join(kb.split('|')[1:])} | {tk(vb, stage, stall):.1f} | ? |")
    L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------- selftest
def _write_safetensors(path, tensors):
    meta, blob, off = {}, [], 0
    for name, arr in tensors.items():
        b = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        meta[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blob.append(b)
        off += len(b)
    hdr = json.dumps(meta).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for b in blob:
            f.write(b)


def selftest(scale=False):
    """Synthetic end-to-end run. scale=True uses the real dimensions (5120 wide, 384 experts, 40 layers) with a few conversations: it only has to run to the end
    in sensible time and memory (the planted structure is not tuned for it), so it prints timings instead of asserting recall levels."""
    import tempfile
    r1 = load_r1()
    D, NE, TOPK, L, HC = (5120, 384, 6, 40, 4) if scale else (64, 48, 6, 8, 4)
    n_conv, n_pre, n_dec, pre_rows = (6, 2, 30, 32) if scale else (6, 3, 40, 64)
    wstd = 0.04 if scale else 0.25
    rng = np.random.default_rng(3)
    scratch = os.path.expanduser("~/.hermes/cache/scratch")
    tmp = tempfile.mkdtemp(prefix="tapanalyze.", dir=scratch if os.path.isdir(scratch) else None)
    W = [(rng.standard_normal((NE, D)) * wstd).astype(np.float32) for _ in range(L)]
    b = [rng.standard_normal(NE).astype(np.float32) * 0.05 for _ in range(L)]
    nw = [np.ones(D, np.float32) for _ in range(L)]
    tens = {}
    for l in range(L):
        tens[f"layers.{l}.ffn.gate.weight"], tens[f"layers.{l}.ffn.gate.bias"], tens[f"layers.{l}.ffn_norm.weight"] = W[l], b[l], nw[l]
    mdir = os.path.join(tmp, "model")
    os.makedirs(mdir)
    _write_safetensors(os.path.join(mdir, "model.safetensors"), tens)
    json.dump({"weight_map": {k: "model.safetensors" for k in tens}}, open(os.path.join(mdir, "model.safetensors.index.json"), "w"))
    json.dump({"text_config": {"rms_norm_eps": 1e-20, "num_experts_per_tok": TOPK, "n_routed_experts": NE, "hidden_size": D}}, open(os.path.join(mdir, "config.json"), "w"))
    assert np.array_equal(Checkpoint(mdir).tensor("layers.2.ffn.gate.weight"), W[2]), "safetensors reader"
    # synthetic world: the state drifts slowly from layer to layer, so layer l's hidden state predicts layer l+1's routing; x_l collapses to the NEXT layer's state
    x_layers, reqs, pid = (set(range(1, L, 4)) if scale else {1, 3, 5}), [], 0
    path = os.path.join(tmp, "tap_rank0.bin")
    f = open(path, "wb")
    for c in range(n_conv):
        for k, (n_pre_k, n_dec_k) in enumerate(((n_pre, n_dec), (0, n_dec))):
            start = f.tell()
            for kind, rows_n, count in ((2, pre_rows, n_pre_k), (1, 4, n_dec_k)):
                for _ in range(count):
                    s = rng.standard_normal((rows_n, D)).astype(np.float32)
                    states = []
                    for _l in range(L):
                        states.append(s)
                        s = 0.85 * s + 0.5 * rng.standard_normal((rows_n, D)).astype(np.float32)
                    states.append(s)
                    for l in range(L):
                        h = bf16_round(states[l])
                        ids = np.argsort(-(softplus_sqrt(rmsnorm(h, nw[l], 1e-20) @ W[l].T) + b[l]), axis=1)[:, :TOPK].astype("<u2")
                        hasx = l in x_layers
                        pre = np.full((rows_n, HC), 0.25, np.float32)
                        f.write(r1.TAP_HEADER.pack(r1.TAP_MAGIC, kind, l, 1 if hasx else 0, 1, rows_n, D, HC, TOPK, pid, 0))
                        f.write(np.arange(rows_n, dtype="<u4").tobytes() + ids.tobytes() + pre.tobytes() + pre.tobytes() + (h.view(np.uint32) >> 16).astype("<u2").tobytes())
                        if hasx:
                            xs = bf16_round((states[l + 1][:, None, :] + 0.1 * rng.standard_normal((rows_n, HC, D))).astype(np.float32))
                            f.write((xs.view(np.uint32) >> 16).astype("<u2").tobytes())
                    pid += 1
            f.flush()
            # the decoy trace file grows by far more than the tap file: it must be ignored, and the requests carry the writer's real file name
            reqs.append({"label": "syn", "chain": f"c{c}", "k": k, "t_start": float(len(reqs)), "off_before": {"tap_rank0.bin": start, "trace_rank1.bin": 0},
                         "off_after": {"tap_rank0.bin": f.tell(), "trace_rank1.bin": 10**12}})
    f.close()
    os.makedirs(os.path.join(tmp, "req"))
    open(os.path.join(tmp, "req", "requests.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in reqs))
    a = argparse.Namespace(tap=path, tdir=None, max_train_rows=80000, ranks="6", tail_ks="2", warm=0, requests=os.path.join(tmp, "req"), model=mdir, r1=None, layers=L, folds=3, lam=0.1, leads="1,2",
                           skip=5, fracs_l=[0.5], ks_l=[4, 24])
    if scale:
        import resource

        t0 = time.time()
        print(f"scale selftest: dump {os.path.getsize(path) / 1e9:.2f} GB, {len(reqs)} requests, {L} layers x {D} wide x {NE} experts")
        a.fracs_l, a.ks_l = [0.5, 0.6], [1, 2, 4]
        res = analyse(a, log=lambda m: print(f"  [{time.time() - t0:6.0f} s] {m}"))
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)   # bytes on macOS, KiB on Linux
        print(render(res)[:3000])
        ok = all(v > 0.99 for v in res["integrity"].values())
        print(f"scale selftest: {time.time() - t0:.0f} s, peak RSS {rss:.1f} GB, integrity ok: {ok}")
        print("TAP ANALYZE SCALE SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    res = analyse(a, log=lambda *_: None)
    o, cl = res["open_loop"], res["closed_loop"]
    # the same study through the transposed per-layer layout must give the same answers (A and AB see identical inputs; A2's collapse is stored in bf16)
    spec_t = importlib.util.spec_from_file_location("m0_tap_transpose", os.path.join(HERE, "m0_tap_transpose.py"))
    mt = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(mt)
    tdir = os.path.join(tmp, "tdir")
    with open(path, "rb") as src:
        mt.transpose(src, tdir, layers=L, log=lambda *_: None, an=sys.modules[__name__])
    a_t = argparse.Namespace(**{**vars(a), "tdir": tdir})
    res_t = analyse(a_t, log=lambda *_: None)
    ot, clt = res_t["open_loop"], res_t["closed_loop"]
    same = all(abs(o[k]["row_recall@12"] - ot[k]["row_recall@12"]) <= (0.03 if k.startswith("A2") else 1e-9) for k in o) and set(o) == set(ot)
    same &= clt["0.5|oracle|-|24"] == cl["0.5|oracle|-|24"] and clt["0.5|none|-|0"] == cl["0.5|none|-|0"]
    # the stage-1/2 cache and the parallel closed loop must not change a single number
    a_c = argparse.Namespace(**{**vars(a), "cache": os.path.join(tmp, "s2cache"), "procs": 3})
    res_c1 = analyse(a_c, log=lambda *_: None)           # computes, saves, runs the cells in a fork pool
    cache_msgs = []
    res_c2 = analyse(a_c, log=cache_msgs.append)         # restores stage 1+2 from the cache
    cache_ok = res_c1 == res and res_c2 == res and any("restored" in m for m in cache_msgs) and os.path.exists(a_c.cache + ".npz")
    a_w = argparse.Namespace(**{**vars(a), "warm": 3, "leads": "1", "folds": 3})
    res_w = analyse(a_w, log=lambda *_: None)
    warm_ok = res_w["closed_loop"]["0.5|none|-|0"]["stalls_per_lp"] <= res["closed_loop"]["0.5|none|-|0"]["stalls_per_lp"] + 1e-9
    md = render(res)
    checks = {
        "a warm start never raises plain LRU's misses": warm_ok,
        "stage-1/2 cache restores identical results; the parallel closed loop equals the sequential one": cache_ok,
        "the report renders (all five sections, the per-traffic table and the break-even note)": all(s in md for s in ("## 3. closed loop", "## 4. verdict", "## 5. by traffic type", "pays for itself", "| syn |")),
        "the transposed layout gives the same answers as the raw dump": same,
        "integrity reproduces the recorded ids": all(v > 0.999 for v in res["integrity"].values()),
        "A beats chance at lead 1 (top-12 of 48 is 25% by chance)": o["A|1"]["row_recall@12"] > 0.6,
        "A2 (collapse of x) is at least as good as A": o["A2|1"]["row_recall@12"] >= o["A|1"]["row_recall@12"] - 0.02,
        "AB is not worse than A": o["AB|1"]["row_recall@12"] >= o["A|1"]["row_recall@12"] - 0.03,
        "a longer lead is harder": o["A|1"]["row_recall@12"] > o["A|2"]["row_recall@12"],
        "oracle covers every misses it is allowed to (layer 0 excepted), no waste": cl["0.5|oracle|-|24"]["recall"] > 0.8 and cl["0.5|oracle|-|24"]["precision"] > 0.99,
        "the learned predictor beats popularity in the cache": (cl["0.5|A|1|24"]["recall"] or 0) > (cl["0.5|pop|-|24"]["recall"] or 0) + 0.05,
        "prefetching raises the modelled speed": cl["0.5|none|-|0"]["tok_s"] < cl["0.5|oracle|-|24"]["tok_s"],
    }
    for name, ok in checks.items():
        print(("ok   " if ok else "FAIL ") + name)
    print(json.dumps({"integrity": res["integrity"], "open@12": {k: v["row_recall@12"] for k, v in o.items()}}))
    print("TAP ANALYZE SELFTEST", "PASS" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--scale", action="store_true", help="with --selftest: real dimensions (5120 x 384 experts x 40 layers), prints timings and peak memory")
    ap.add_argument("--render", help="re-render the report next to a saved tap_study.json (no analysis)")
    ap.add_argument("--integrity-only", action="store_true", help="run only the integrity check (offline gate vs recorded ids) and print it; for a first look at a partial dump")
    ap.add_argument("--tap", help="the raw dump (random access: fine on an SSD, painfully slow on a spinning disk)")
    ap.add_argument("--tdir", help="the per-layer files written by m0_tap_transpose.py (use this one on the vault)")
    ap.add_argument("--max-train-rows", type=int, default=80000, help="cap on the rows a ridge fit trains on per fold (random subset; the Gram product is the big cost)")
    ap.add_argument("--requests", default="")
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--r1")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--leads", default="1,2")
    ap.add_argument("--ks", default="1,2,4")
    ap.add_argument("--cache", help="save the stage 1+2 products to FILE.npz/.json (and restore them next time, if the dataset and settings match): a new closed-loop policy then runs in minutes")
    ap.add_argument("--rebuild", action="store_true", help="with --cache: recompute stage 1+2 even if a matching cache exists")
    ap.add_argument("--procs", type=int, default=min(16, os.cpu_count() or 1), help="processes for the closed-loop cells (fork pool)")
    ap.add_argument("--warm", type=int, default=0, help="closed loop: start every conversation with the cache left by the N conversations before it (0 = cold, the first-draft assumption)")
    ap.add_argument("--tail-ks", default="1,2,4", help="K values for the LRU-tail-insertion variants of predictor A (empty = off)")
    ap.add_argument("--ranks", default="6,12", help="confidence-gated policy: prefetch only experts inside the predictor's top-R (up to the largest K per layer); empty = off")
    ap.add_argument("--fracs", default="0.49,0.59")
    ap.add_argument("--skip", type=int, default=40)
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.scale)
    if a.render:
        res = json.load(open(a.render))
        md = render(res)
        print(md)
        open(os.path.join(os.path.dirname(os.path.abspath(a.render)), "tap_study.md"), "w").write(md)
        return 0
    a.fracs_l, a.ks_l = [float(x) for x in a.fracs.split(",")], [int(x) for x in a.ks.split(",")]
    res = analyse(a)
    if a.integrity_only:
        ok = all(v >= 0.99 for v in res["integrity"].values())
        print(json.dumps(res["integrity"]), f"{res['n_passes']} complete passes in {len(res['groups'])} conversations")
        print("TAP INTEGRITY", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    if a.out:   # the results first: a bug in render() must never cost a finished analysis
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, "tap_study.json"), "w"), indent=1)
    md = render(res)
    print(md)
    if a.out:
        open(os.path.join(a.out, "tap_study.md"), "w").write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
