#!/usr/bin/env python3
"""merge_labels.py NEW BASE OVERRIDE TASK[,TASK...] -- results/NEW = every task file of results/BASE, except TASK files which come from results/OVERRIDE (a more complete run of that task).

Used to put the full GPQA run (made on the final build, byte-identical to the baseline build on the items they share: ``compare_runs.py``) next to the baseline's other tasks under ONE label, so the analysis
sees one lane. Nothing is copied by reference: files are copied, so the source labels stay untouched. NEW's meta.json lists the runs of BASE then the runs of OVERRIDE for the task, each tagged
``source`` (so the builds that produced the numbers stay visible). Refuses to overwrite an existing NEW.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    new, base, over, tasks = sys.argv[1], sys.argv[2], sys.argv[3], [t for t in sys.argv[4].split(",") if t]
    nd = os.path.join(R, new)
    if os.path.exists(nd):
        print("refusing to overwrite %s" % nd)
        return 3
    os.makedirs(nd)
    for f in sorted(os.listdir(os.path.join(R, base))):
        if f.endswith(".jsonl") and f[:-6] not in tasks:
            shutil.copy2(os.path.join(R, base, f), os.path.join(nd, f))
    for t in tasks:
        src = os.path.join(R, over, t + ".jsonl")
        if not os.path.exists(src):
            print("missing %s" % src)
            return 4
        shutil.copy2(src, os.path.join(nd, t + ".jsonl"))
    mb = json.load(open(os.path.join(R, base, "meta.json")))
    mo = json.load(open(os.path.join(R, over, "meta.json")))
    runs = [dict(r, source=base) for r in mb.get("runs", [])]
    runs += [dict(r, source=over) for r in mo.get("runs", []) if any(t in str(r.get("tasks", "")).split(",") for t in tasks)]
    json.dump({"label": new, "arm": mb.get("arm"), "merged_from": {"base": base, "override": over, "tasks": tasks}, "runs": runs}, open(os.path.join(nd, "meta.json"), "w"), indent=1)
    n = {f[:-6]: sum(1 for _ in open(os.path.join(nd, f))) for f in sorted(os.listdir(nd)) if f.endswith(".jsonl")}
    print("merged %s = %s + %s for %s: %s" % (new, base, over, tasks, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
