#!/usr/bin/env python3
"""Make an offload view self-contained (zero downtime, reversible, no new disk). Runs on a Studio with the lane's interpreter.

  prep_view.py --orig ORIGINAL_MODEL_DIR --view VIEW_DIR [--cache-rows N]

prepare_external_ple_model() leaves `source_root` pointing back at the ORIGINAL model directory and the view without the shard files that hold only n-gram
tensors. If the original path is later swapped for a link to the view, that reference would loop. So: hard-link those shard files into the view
(same inodes, no copy) and point the manifest at "." : the view then needs nothing outside itself, whatever the original path resolves to.
Backups: ple-store.json.orig and config.json.orig (first run only). Idempotent.
"""
import argparse
import json
import os
import shutil
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--view", required=True)
    ap.add_argument("--cache-rows", type=int)
    a = ap.parse_args()
    orig, view = os.path.realpath(os.path.expanduser(a.orig)), os.path.realpath(os.path.expanduser(a.view))
    oi = json.load(open(f"{orig}/model.safetensors.index.json"))["weight_map"]
    vi = json.load(open(f"{view}/model.safetensors.index.json"))["weight_map"]
    linked = []
    for f in sorted(set(oi.values())):
        src, dst = f"{orig}/{f}", f"{view}/{f}"
        if os.path.exists(dst):
            if os.stat(src).st_ino != os.stat(dst).st_ino:
                print(f"FAIL {f} exists in the view but is not the original's inode")
                return 1
            continue
        os.link(src, dst)
        linked.append(f)
    for name in ("ple-store.json", "config.json"):
        if not os.path.exists(f"{view}/{name}.orig"):
            shutil.copy2(f"{view}/{name}", f"{view}/{name}.orig")
    m = json.load(open(f"{view}/ple-store.json"))
    m["source_root"] = "."
    tmp = f"{view}/ple-store.json.tmp"
    json.dump(m, open(tmp, "w"), indent=2)
    open(tmp, "a").write("\n")
    os.replace(tmp, f"{view}/ple-store.json")
    if a.cache_rows is not None:
        c = json.load(open(f"{view}/config.json"))
        c["text_config"]["ple_storage"]["cache_rows"] = a.cache_rows
        json.dump(c, open(f"{view}/config.json.tmp", "w"), indent=2)
        os.replace(f"{view}/config.json.tmp", f"{view}/config.json")
    # verify: everything the manifest and the index name is present in the view and is the original's data
    need = {s[t]["file"] for s in m["shards"] for t in ("weight", "scales", "biases")} | set(vi.values())
    bad = [f for f in sorted(need) if not os.path.exists(f"{view}/{f}") or os.path.getsize(f"{view}/{f}") != os.path.getsize(f"{orig}/{f}")]
    if bad:
        print(f"FAIL missing or different in the view: {bad}")
        return 1
    c = json.load(open(f"{view}/config.json"))
    print(f"OK view {view}: hard-linked {len(linked)} more shard file(s) {linked}; manifest source_root='.'; {len(need)} files verified by name and size; "
          f"ple_storage={c['text_config'].get('ple_storage')}; new disk used by the view: {sum(os.path.getsize(f'{view}/{f}') for f in os.listdir(view) if os.stat(f'{view}/{f}').st_nlink == 1) / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
