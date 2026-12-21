#!/usr/bin/env python3
"""robustness.py [--ours ours] [--hosted hosted1] [--hosted2 hosted2] [--boot 5000] [--out robustness]

The checks a skeptical reviewer asks for AFTER the pooled verdict (written in response to one on 2026-12-20), all from runs that already exist, free:
  1  the pooled difference against EACH hosted run (the two hosted runs differ from each other, so one reference is one draw)
  2  leave-one-task-out: is the verdict carried by any single task?
  3  strata where quantization damage would show first (hard reasoning, reasoning-on, long context) vs the saturated short-answer tasks, each with its own interval
  4  per-task paired differences with their own cluster-bootstrap intervals
  5  representativeness of a task subset: the hosted accuracy on the items ours answered vs on ALL the task's items (a subset that is easier / harder than the whole would bias the pooled number)
Writes results/<out>.md and results/<out>.json (render_baseline.py quotes the JSON, nothing is retyped).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from analyze import Grader, cluster_bootstrap, fmt, load_label, pair_table  # noqa: E402

HARD = ("gpqa", "think", "think_high", "longctx")
REASON_LONG = ("think", "think_high", "longctx")


def row(name: str, r: dict) -> str:
    return "| %s | %d | %s | [%s, %s] | %s [%s, %s] |" % (name, r["n_items"], fmt(r["delta"], 2), fmt(r["lo"], 2), fmt(r["hi"], 2), fmt(r["macro"], 2), fmt(r["macro_lo"], 2), fmt(r["macro_hi"], 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="ours")
    ap.add_argument("--hosted", default="hosted1")
    ap.add_argument("--hosted2", default="hosted2")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--out", default="robustness")
    a = ap.parse_args()
    G = Grader()
    O, H1, H2 = load_label(a.ours), load_label(a.hosted), load_label(a.hosted2)
    r1, _ = pair_table(G, O, H1)
    r2, _ = pair_table(G, O, H2)
    r1, r2 = [r for r in r1 if G.pooled(r[0])], [r for r in r2 if G.pooled(r[0])]
    tasks = sorted({r[0] for r in r1})
    B = a.boot
    J: dict = {"labels": {"ours": a.ours, "hosted": a.hosted, "hosted2": a.hosted2}, "boot": B, "tasks": tasks}
    head = "| subset | items | pooled diff (points) | 95 % CI | task-equal-weight [CI] |\n|---|---|---|---|---|"
    L = ["# Robustness checks of the pooled verdict (%s vs %s / %s)\n" % (a.ours, a.hosted, a.hosted2)]

    L.append("## 1. Against each hosted run\n\n" + head)
    p1, p2 = cluster_bootstrap(r1, B), cluster_bootstrap(r2, B)
    J["vs"] = {"run1": p1, "run2": p2}
    L.append(row("ours - hosted run 1", p1))
    L.append(row("ours - hosted run 2", p2))
    L.append("\nMean of the two point estimates: %s points (the two hosted runs differ from each other by %s points on the same items)." % (fmt((p1["delta"] + p2["delta"]) / 2, 2), fmt(abs(p1["delta"] - p2["delta"]), 2)))

    L.append("\n## 2. Leave one task out (vs hosted run 1)\n\n" + head)
    J["loo"] = {}
    for t in tasks:
        J["loo"][t] = cluster_bootstrap([r for r in r1 if r[0] != t], B)
        L.append(row("without %s" % t, J["loo"][t]))
    J["loo_run2"] = {t: cluster_bootstrap([r for r in r2 if r[0] != t], B) for t in tasks}
    J["loo_min_lo"] = {"run1": min(v["lo"] for v in J["loo"].values()), "run2": min(v["lo"] for v in J["loo_run2"].values())}
    L.append("\nLowest lower bound over the leave-one-out sets: %s against hosted run 1, %s against hosted run 2 (margin -3)." % (fmt(J["loo_min_lo"]["run1"], 2), fmt(J["loo_min_lo"]["run2"], 2)))

    L.append("\n## 3. Where quantization damage would show first vs the saturated tasks\n\n" + head)
    sat = tuple(t for t in tasks if t not in HARD)
    J["subsets"] = {}
    for key, name, ts in (("hard", "hard: " + " + ".join(t for t in HARD if t in tasks), tuple(t for t in HARD if t in tasks)),
                          ("reason_long", "reasoning-on + long context only", tuple(t for t in REASON_LONG if t in tasks)),
                          ("short", "short-answer: " + ", ".join(sat), sat)):
        J["subsets"][key] = {"name": name, "tasks": list(ts)}
        for tag, rr in (("run1", r1), ("run2", r2)):
            sub = [r for r in rr if r[0] in ts]
            if sub:
                J["subsets"][key][tag] = cluster_bootstrap(sub, B)
                L.append(row("%s (vs %s)" % (name, tag.replace("run", "run ")), J["subsets"][key][tag]))

    L.append("\n## 4. Per task (vs hosted run 1; own cluster-bootstrap interval)\n\n" + head)
    J["per_task"] = {}
    for t in tasks:
        J["per_task"][t] = cluster_bootstrap([r for r in r1 if r[0] == t], B)
        L.append(row(t, J["per_task"][t]))

    L.append("\n## 5. Is a task subset representative? Hosted accuracy on the items ours answered vs on all the task's items\n")
    J["representativeness"] = []
    for t in tasks:
        keys_h = {k for k in H1 if k[0] == t}
        keys_o = {k for k in O if k[0] == t}
        if len(keys_o) >= len(keys_h) or not keys_h:
            continue
        for tag, H in (("hosted run 1", H1), ("hosted run 2", H2)):
            def acc(keys, H=H, t=t):
                ok = n = 0
                for k in keys:
                    if k in H:
                        g = G.grade(t, H[k]["req"], H[k]["resp"])
                        ok += sum(g.values())
                        n += len(g)
                return 100.0 * ok / max(n, 1), n
            sub_acc, sub_n = acc(keys_h & keys_o)
            all_acc, all_n = acc(keys_h)
            J["representativeness"].append({"task": t, "arm": tag, "subset_acc": sub_acc, "subset_n": sub_n, "all_acc": all_acc, "all_n": all_n})
            L.append("- **%s**, %s: %.1f %% on the %d items ours answered vs %.1f %% on all %d (difference %+.1f points)" % (t, tag, sub_acc, sub_n, all_acc, all_n, sub_acc - all_acc))
    if not J["representativeness"]:
        L.append("- every task was run in full by ours: nothing to check")
    text = "\n".join(L) + "\n"
    base = os.path.join(HERE, "results", a.out)
    with open(base + ".md", "w") as fh:
        fh.write(text)
    with open(base + ".json", "w") as fh:
        json.dump(J, fh, indent=1, default=str)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
