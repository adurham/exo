#!/usr/bin/env python3
"""Pairwise agreement between the variants scored against ONE reference (numpy only; runs anywhere).
  plewin_pairwise.py ref.npz name=variant.npz [name=variant.npz ...]
Every file holds, per scored position, the model's log-probs at the REFERENCE's top-128 token ids (variants) or its own top-128 (the reference), its argmax and the log-prob
of the true next token. So all models can be compared on the same coarse partition of the vocabulary {reference top-128 ids} + {everything else}. By the log-sum
inequality the KL over any coarsening is a LOWER bound of the true KL: the numbers below are floors, comparable among themselves.
Prints the top-1 agreement matrix, the partition-KL matrix, and delta NLL between each pair on the true text."""
import sys

import numpy as np

ref = np.load(sys.argv[1])
models = {"ref": dict(lp=ref["lp"].astype(np.float64), argmax=ref["argmax"], lp_true=ref["lp_true"].astype(np.float64), win=ref["win"])}
for spec in sys.argv[2:]:
    name, path = spec.split("=", 1)
    q = np.load(path)
    n = len(q["lp_true"])
    models[name] = dict(lp=q["lp_at_ref"][:n].astype(np.float64), argmax=q["argmax"][:n], lp_true=q["lp_true"][:n].astype(np.float64), win=q["win"][:n])
n = min(len(m["argmax"]) for m in models.values())
names = list(models)


def parts(m):
    p = np.exp(m["lp"][:n])
    tail = np.clip(1.0 - p.sum(-1), 1e-9, None)
    return np.concatenate([p, tail[:, None]], axis=1)


P = {k: parts(v) for k, v in models.items()}


def kl(a, b):
    a, b = P[a], P[b]
    return float((a * (np.log(a) - np.log(np.clip(b, 1e-12, None)))).sum(-1).mean())


print(f"{n} positions, {int(models['ref']['win'][:n].max()) + 1} windows; reference = 'ref' (the live oQ8e)\n")
print("top-1 agreement (row vs column):")
print("| | " + " | ".join(names) + " |")
print("|---|" + "---|" * len(names))
for a in names:
    print(f"| {a} | " + " | ".join("-" if a == b else f"{100 * float((models[a]['argmax'][:n] == models[b]['argmax'][:n]).mean()):.1f}%" for b in names) + " |")
print("\nKL(row || column) over the reference's top-128 + tail partition (lower bounds, nats):")
print("| | " + " | ".join(names) + " |")
print("|---|" + "---|" * len(names))
for a in names:
    print(f"| {a} | " + " | ".join("-" if a == b else f"{kl(a, b):.3f}" for b in names) + " |")
print("\nmean NLL of the true text (nats/token): " + ", ".join(f"{k} {-v['lp_true'][:n].mean():.4f}" for k, v in models.items()))
