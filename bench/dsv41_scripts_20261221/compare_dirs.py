#!/usr/bin/env python3
"""Compare dir_sha.py outputs (Studio copies) with each other and with Hugging Face's LFS sha256 values.
usage: compare_dirs.py HF_REPO NAME_A FILE_A [NAME_B FILE_B ...]       e.g.  compare_dirs.py dealignai/X S1 /tmp/a.txt S2 /tmp/b.txt
Prints one verdict line per check and exits 1 on any problem. Files HF does not carry an LFS sha256 for are compared copy-to-copy only."""
import json
import sys
import urllib.request


def load(path):
    d = {}
    for line in open(path):
        h, size, rel = line.rstrip("\n").split(" ", 2)
        d[rel] = (h, int(size))
    return d


def main():
    repo = sys.argv[1]
    copies = [(sys.argv[i], load(sys.argv[i + 1])) for i in range(2, len(sys.argv) - 1, 2)]
    meta = json.load(urllib.request.urlopen("https://huggingface.co/api/models/%s?blobs=true" % repo, timeout=60))
    want = {s["rfilename"]: ((s.get("lfs") or {}).get("sha256"), (s.get("lfs") or {}).get("size", s.get("size"))) for s in meta["siblings"]}
    bad = 0
    for name, d in copies:
        ok = missing_hf = mism = 0
        for rel, (h, size) in d.items():
            if rel.startswith(".cache/"):
                continue
            w = want.get(rel)
            if not w or not w[0]:
                missing_hf += 1
            elif w[0] == h:
                ok += 1
            else:
                mism += 1
                print("  MISMATCH vs HF:", name, rel)
        print("%s: %d files hash-equal to Hugging Face, %d differ, %d have no LFS hash on HF (compared copy-to-copy only)" % (name, ok, mism, missing_hf))
        bad += mism
    if len(copies) > 1:
        (an, a), rest = copies[0], copies[1:]
        for bn, b in rest:
            ka = {k for k in a if not k.startswith(".cache/")}
            kb = {k for k in b if not k.startswith(".cache/")}
            for k in sorted(ka - kb):
                print("  only on %s: %s" % (an, k))
            for k in sorted(kb - ka):
                print("  only on %s: %s" % (bn, k))
            diff = [k for k in sorted(ka & kb) if a[k] != b[k]]
            for k in diff:
                print("  DIFFERENT %s vs %s: %s" % (an, bn, k))
            print("%s vs %s: %d common files, %d different, %d only on %s, %d only on %s" % (an, bn, len(ka & kb), len(diff), len(ka - kb), an, len(kb - ka), bn))
            bad += len(diff) + len(ka ^ kb)
    print("RESULT:", "ALL EQUAL" if not bad else "%d PROBLEMS" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
