#!/usr/bin/env python3
"""Where does a variant disagree with the reference? (numpy only)
  plewin_dissect.py ref.npz variant.npz [tokens.npz]
Breaks the disagreement down by the reference's confidence, by position in the window, by window, and by the size of each token's KL contribution, so that a
large mean KL can be told apart from a handful of catastrophic positions or an alignment artifact.
"""
import sys

import numpy as np

ref, q = np.load(sys.argv[1]), np.load(sys.argv[2])
n = min(len(ref["lp_true"]), len(q["lp_true"]))
lp = ref["lp"][:n].astype(np.float64)
lq = q["lp_at_ref"][:n].astype(np.float64)
p = np.exp(lp)
qp = np.exp(lq)
pt = np.clip(1 - p.sum(-1), 1e-9, None)
qt = np.clip(1 - qp.sum(-1), 1e-9, None)
kl = (p * (lp - lq)).sum(-1) + pt * (np.log(pt) - np.log(qt))
agree = q["argmax"][:n] == ref["argmax"][:n]
p1 = p[:, 0]
win, pos = ref["win"][:n], ref["pos"][:n]
dn = (-q["lp_true"][:n]) - (-ref["lp_true"][:n])
print(f"{n} positions; mean KL {kl.mean():.4f}; agreement {100 * agree.mean():.2f}%; mean dNLL {dn.mean():+.4f}")
print("\nby the reference's top-1 probability:")
edges = [0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0001]
for a, b in zip(edges, edges[1:]):
    m = (p1 >= a) & (p1 < b)
    if m.any():
        print(f"  p1 in [{a:.2f},{b:.2f}): {100 * m.mean():5.1f}% of tokens, agreement {100 * agree[m].mean():5.1f}%, mean KL {kl[m].mean():.3f}, share of total KL {100 * kl[m].sum() / kl.sum():5.1f}%")
print("\nby position in the window (more context = more recurrent-state drift?):")
for a, b in [(1023, 1500), (1500, 2000), (2000, 2500), (2500, 3071)]:
    m = (pos >= a) & (pos < b)
    print(f"  pos {a}-{b}: agreement {100 * agree[m].mean():5.1f}%, mean KL {kl[m].mean():.3f}")
print("\nper window (agreement, KL, dNLL):")
labels = ref["win"][:n]
for w in range(int(win.max()) + 1):
    m = win == w
    print(f"  w{w:02d}: agree {100 * agree[m].mean():5.1f}%  KL {kl[m].mean():.3f}  dNLL {dn[m].mean():+.3f}")
order = np.argsort(-kl)
tot = kl.sum()
print("\nconcentration of the KL:")
for frac in (0.001, 0.01, 0.05, 0.2):
    k = int(frac * n)
    print(f"  top {100 * frac:g}% of tokens ({k}) carry {100 * kl[order[:k]].sum() / tot:5.1f}% of the KL; their mean KL {kl[order[:k]].mean():.2f}")
print(f"  median per-token KL {np.median(kl):.4f}, 90th pct {np.percentile(kl, 90):.3f}, 99th pct {np.percentile(kl, 99):.3f}, max {kl.max():.2f}")
rank = np.full(n, -1)
for i in np.flatnonzero(~agree):
    hit = np.flatnonzero(ref["ids"][i] == q["argmax"][i])
    rank[i] = hit[0] if len(hit) else 999
d = rank[~agree]
print(f"\nwhen the variant's argmax differs ({(~agree).sum()} tokens): it is the reference's #2 in {100 * (d == 1).mean():.0f}%, #3 in {100 * (d == 2).mean():.0f}%, #4-10 in {100 * ((d >= 3) & (d < 10)).mean():.0f}%, outside its top-10 in {100 * (d >= 10).mean():.0f}%")
print(f"reference confident (p>0.9) but the variant gives the reference's top token < 50%: {int(((p1 > 0.9) & (qp[:, 0] < 0.5)).sum())} tokens ({100 * ((p1 > 0.9) & (qp[:, 0] < 0.5)).mean():.2f}% of all)")
