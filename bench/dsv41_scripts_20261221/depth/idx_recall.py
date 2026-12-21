#!/usr/bin/env python3
"""idx_recall.py DUMP.npz [DUMP.npz ...] -- selection quality of indexer variants on REAL captured inputs, against the exact fp32 oracle.

Dumps come from DSV41_DUMP_INDEXER_DIR (mlx-lm indexer_hierarchical._maybe_dump): q32 [1,n,h,d] fp32, index_k [1,nb,d] bf16, w32 [1,n,h], lens [n,1], production top_v/top_i [1,n,k], meta [k, block, overfetch].
Runs on any box with numpy + mlx (loads the npz with mx.load): fp32 sgemm in 32-row chunks, 8192-key strips.

Variants (each = coarse score -> top blocks -> exact fp32 re-score of those blocks' columns -> top-k columns):
  prod      the selection the live lane produced (bf16 chain coarse, k+overfetch blocks)
  fused     fp32 head sum with bf16-rounded q and weights (what the fused Metal kernel computes), k+overfetch blocks
  blockprune  exact scores for the coarse pass (the upper bound of any coarse method at k+overfetch blocks)
  cH{h}_B{b}  cascade prefilter: coarse pass over the h heaviest heads per row only (|w|), then b candidate blocks
Metrics per row vs the oracle top-k set O (exact scores): misses = |O \\ sel|; first-miss rank (best oracle rank among the missed: small = a strong column lost); top64 misses;
mass = sum of exact scores of sel / sum over O. Also: head-weight concentration, relu positive fraction, adjacent-row overlap of the oracle sets.
"""
import argparse
import json
import sys
import time

import numpy as np

import mlx.core as mx


def rb(x):
    """Round an fp32 array to bf16 precision (round-to-nearest-even), stay fp32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def load(path):
    z = mx.load(path)
    f = lambda a: np.array(a.astype(mx.float32)) if a.dtype in (mx.bfloat16, mx.float16) else np.array(a)
    return dict(q=f(z["q32"])[0], k=f(z["index_k"])[0], w=f(z["w32"])[0], lens=np.array(z["lens"]).reshape(-1).astype(np.int64),
                top_i=np.array(z["top_i"])[0].astype(np.int64), top_v=np.array(z["top_v"])[0], meta=[int(x) for x in np.array(z["meta"])])


def block_max(S, block):
    R, nb = S.shape
    nbb = -(-nb // block)
    pad = nbb * block - nb
    if pad:
        S = np.concatenate([S, np.full((R, pad), -np.inf, np.float32)], axis=1)
    return S.reshape(R, nbb, block).max(axis=2)


def select_from_blocks(bm, S_exact, valid, nblocks, block, k):
    """top `nblocks` blocks by coarse block max, exact top-k columns among their visible columns."""
    R, nbb = bm.shape
    nblocks = min(nblocks, nbb)
    tb = np.argpartition(-bm, nblocks - 1, axis=1)[:, :nblocks]                       # [R, B]
    cols = (tb[:, :, None] * block + np.arange(block)[None, None, :]).reshape(R, -1)  # [R, B*block]
    cols = np.minimum(cols, S_exact.shape[1] - 1)
    ex = np.take_along_axis(S_exact, cols, axis=1)
    ok = np.take_along_axis(valid, cols, axis=1)
    ex = np.where(ok, ex, -np.inf)
    top = np.argpartition(-ex, k - 1, axis=1)[:, :k]
    return np.take_along_axis(cols, top, axis=1)                                      # [R, k] columns


def analyse(path, rows, variants, chunk=16, strip=4096, cand_blocks=2048):
    d = load(path)
    q, kk, w, lens, prod_i, prod_v, (K, block, overfetch) = d["q"], d["k"], d["w"], d["lens"], d["top_i"], d["top_v"], d["meta"]
    n, h, dim = q.shape
    nb = kk.shape[0]
    rows = min(rows, n)
    ridx = np.linspace(0, n - 1, rows).astype(np.int64) if rows < n else np.arange(n)
    q_is_bf16 = bool(np.array_equal(q, rb(q)))
    out = {"path": path.split("/")[-1], "n": n, "nb": nb, "h": h, "k": K, "q_exact_in_bf16": q_is_bf16, "rows_used": int(len(ridx))}
    wabs = np.abs(w)
    out["head_weight_mass_top8"] = float(np.mean(np.sort(wabs, axis=1)[:, -8:].sum(1) / wabs.sum(1)))
    out["head_weight_mass_top16"] = float(np.mean(np.sort(wabs, axis=1)[:, -16:].sum(1) / wabs.sum(1)))
    kfp = kk.astype(np.float32)
    acc = {v: [] for v in variants}
    want_cand = nb >= 400000 and cand_blocks > 0
    cacc = {}
    pos_frac = []
    oracle_sets = []
    t0 = time.time()
    for c0 in range(0, len(ridx), chunk):
        ri = ridx[c0:c0 + chunk]
        R = len(ri)
        qc, wc, lc = q[ri], w[ri], lens[ri]
        qb = qc if q_is_bf16 else rb(qc)
        wb = rb(wc)
        heads = {}
        for v in variants:
            if v.startswith("cH"):
                H = int(v.split("_")[0][2:])
                if H not in heads:
                    top = np.argsort(-np.abs(wc), axis=1)[:, :H]
                    mk = np.zeros_like(wc)
                    np.put_along_axis(mk, top, 1.0, axis=1)
                    heads[H] = wc * mk
        maxcol = int(lc.max())
        S = np.full((R, nb), -np.inf, np.float32)
        Sf = np.full((R, nb), -np.inf, np.float32)
        Sc = {H: np.full((R, nb), -np.inf, np.float32) for H in heads}
        Sch = np.full((R, nb), -np.inf, np.float32) if want_cand else None
        npos = 0
        for s0 in range(0, min(nb, maxcol), strip):
            s1 = min(s0 + strip, nb)
            kt = kfp[s0:s1]
            rl = (qc.reshape(R * h, dim) @ kt.T).reshape(R, h, -1)
            np.maximum(rl, 0, out=rl)
            npos += int((rl > 0).sum())
            S[:, s0:s1] = np.einsum("rh,rht->rt", wc, rl)
            if q_is_bf16:
                rlb = rl
            else:
                rlb = (qb.reshape(R * h, dim) @ kt.T).reshape(R, h, -1)
                np.maximum(rlb, 0, out=rlb)
            Sf[:, s0:s1] = np.einsum("rh,rht->rt", wb, rlb)
            for H, wh in heads.items():
                Sc[H][:, s0:s1] = np.einsum("rh,rht->rt", wh, rlb)
            if want_cand:                                                     # emulate the bf16 chain: bf16 matmul output, relu, bf16 multiply, fp32-accumulated head sum rounded to bf16
                t = (qb.reshape(R * h, dim) @ kt.T).reshape(R, h, -1)
                t = np.maximum(rb(t), 0)
                t = rb(t * wb[:, :, None])
                Sch[:, s0:s1] = rb(t.sum(axis=1))
                del t
        pos_frac.append(npos / float(R * h * min(nb, maxcol)))
        if want_cand:
            # candidate source (layer 20): the top `cand_blocks` blocks by coarse block max (newest block pinned) become the consumers' candidate set.
            valid_c = np.arange(nb)[None, :] < lc[:, None]
            Sx = np.where(valid_c, S, -np.inf)
            Sch2 = np.where(valid_c, Sch, -np.inf)
            Sf2 = np.where(valid_c, Sf, -np.inf)
            pin = (lc - 1) // block
            def top_cand(bmx):
                bmx = bmx.copy()
                bmx[np.arange(R), pin] = np.inf
                return np.argpartition(-bmx, cand_blocks - 1, axis=1)[:, :cand_blocks]
            T = top_cand(block_max(Sx, block))
            orc_c = np.argpartition(-Sx, K - 1, axis=1)[:, :K]
            for name, Sv in (("cand_chain", Sch2), ("cand_fused", Sf2)):
                C = top_cand(block_max(Sv, block))
                for r in range(R):
                    cset = np.zeros(-(-nb // block), bool)
                    cset[C[r]] = True
                    tset = np.zeros_like(cset)
                    tset[T[r]] = True
                    cov = float(cset[orc_c[r] // block].mean())              # share of the oracle top-k columns that live in a candidate block
                    cacc.setdefault(name, []).append((float((cset & tset).sum()) / cand_blocks, cov))
            for r in range(R):
                tset = np.zeros(-(-nb // block), bool)
                tset[T[r]] = True
                cacc.setdefault("cand_exact", []).append((1.0, float(tset[orc_c[r] // block].mean())))
            del Sx, Sch2, Sf2
        cols_all = np.arange(nb)[None, :]
        valid = cols_all < lc[:, None]
        S = np.where(valid, S, -np.inf)
        Sf = np.where(valid, Sf, -np.inf)
        orc = np.argpartition(-S, K - 1, axis=1)[:, :K]
        orc_sorted = np.take_along_axis(orc, np.argsort(-np.take_along_axis(S, orc, 1), axis=1), 1)    # by score desc
        oracle_sets.append(orc)
        sels = {}
        if "prod" in variants:
            pi = prod_i[ri]
            ok = np.isfinite(prod_v[ri])
            sels["prod"] = np.where(ok, pi, -1)
        if "fused" in variants:
            sels["fused"] = select_from_blocks(block_max(Sf, block), S, valid, K + overfetch, block, K)
        if "blockprune" in variants:
            sels["blockprune"] = select_from_blocks(block_max(S, block), S, valid, K + overfetch, block, K)
        for v in variants:
            if v.startswith("cH"):
                H, B = int(v.split("_")[0][2:]), int(v.split("_")[1][1:])
                Sh = np.where(valid, Sc[H], -np.inf)
                sels[v] = select_from_blocks(block_max(Sh, block), S, valid, B, block, K)
        rank_of = np.full((R, nb), 10**6, np.int32)
        np.put_along_axis(rank_of, orc_sorted, np.arange(K, dtype=np.int32)[None, :].repeat(R, 0), axis=1)
        denom = np.take_along_axis(S, orc, 1).sum(1)
        for v, sel in sels.items():
            for r in range(R):
                sr = sel[r][sel[r] >= 0]
                rk = rank_of[r][sr]
                got = int((rk < 10**6).sum())
                missed = np.ones(K, bool)
                missed[rk[rk < 10**6]] = False
                miss_ranks = np.nonzero(missed)[0]
                mass = float(S[r][sr].sum() / denom[r]) if denom[r] != 0 else 1.0
                acc[v].append((K - got, int(miss_ranks.min()) if len(miss_ranks) else K, int((miss_ranks < 64).sum()), mass))
        print("  chunk %d/%d rows done (%.0f s)" % (c0 // chunk + 1, -(-len(ridx) // chunk), time.time() - t0), file=sys.stderr, flush=True)
    out["relu_positive_fraction"] = float(np.mean(pos_frac))
    oc = np.concatenate(oracle_sets, axis=0)
    ov = []
    for r in range(1, len(oc)):
        ov.append(len(np.intersect1d(oc[r - 1], oc[r])) / float(K))
    out["adjacent_oracle_overlap_mean"] = float(np.mean(ov)) if ov else None
    res = {}
    for v, a in acc.items():
        a = np.array(a, dtype=np.float64)
        res[v] = dict(mean_miss=float(a[:, 0].mean()), p99_miss=float(np.percentile(a[:, 0], 99)), rows_with_miss=float((a[:, 0] > 0).mean()),
                      median_first_miss_rank=float(np.median(a[:, 1])), rows_top64_miss=float((a[:, 2] > 0).mean()), mean_mass=float(a[:, 3].mean()), min_mass=float(a[:, 3].min()))
    out["variants"] = res
    if cacc:
        out["candidates"] = {k: dict(block_recall=float(np.mean([a for a, _ in v])), min_block_recall=float(np.min([a for a, _ in v])),
                                     oracle_col_coverage=float(np.mean([b for _, b in v])), min_coverage=float(np.min([b for _, b in v]))) for k, v in cacc.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--rows", type=int, default=913)
    ap.add_argument("--variants", default="prod,fused,blockprune,cH8_B1024,cH8_B2048,cH16_B1024,cH16_B2048")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    variants = a.variants.split(",")
    allres = []
    for p in a.dumps:
        t = time.time()
        r = analyse(p, a.rows, variants)
        allres.append(r)
        print("== %s  n=%d nb=%d  rows=%d  q exact in bf16: %s  (%.0f s)" % (r["path"], r["n"], r["nb"], r["rows_used"], r["q_exact_in_bf16"], time.time() - t))
        print("   |w| mass top8 %.3f top16 %.3f of 32 heads; relu-positive fraction %.3f; adjacent-row oracle overlap %.3f" % (r["head_weight_mass_top8"], r["head_weight_mass_top16"], r["relu_positive_fraction"], r["adjacent_oracle_overlap_mean"] or 0))
        print("   %-14s %9s %9s %10s %12s %10s %9s %9s" % ("variant", "miss/512", "p99 miss", "rows_miss", "1st-miss rk", "rows_t64", "mass", "min mass"))
        for v, m in r["variants"].items():
            print("   %-14s %9.3f %9.1f %10.3f %12.0f %10.3f %9.5f %9.5f" % (v, m["mean_miss"], m["p99_miss"], m["rows_with_miss"], m["median_first_miss_rank"], m["rows_top64_miss"], m["mean_mass"], m["min_mass"]))
        if "candidates" in r:
            print("   candidate set (top-2048 blocks of the coarse maxima): block recall vs the exact top-2048, and share of the oracle top-512 columns inside the candidate blocks")
            for k, m in r["candidates"].items():
                print("   %-12s block_recall mean %.4f min %.4f   oracle_col_coverage mean %.5f min %.5f" % (k, m["block_recall"], m["min_block_recall"], m["oracle_col_coverage"], m["min_coverage"]))
    if a.json:
        json.dump(allres, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
