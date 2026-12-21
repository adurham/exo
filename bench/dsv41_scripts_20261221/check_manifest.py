#!/usr/bin/env python3
"""Compare a dir_sha.py output ("<sha256> <size> <relpath>" lines) with a hf_pull manifest.json.
usage: check_manifest.py MANIFEST_JSON SHA_LIST [name ...]      (names: only these; default every file in the manifest)
Files with an LFS sha256 in the manifest must match it; files without one (small json/md) must match the size. Exit 1 on any problem.
Prints one verdict line, and the first few offenders."""
import json
import sys

argv = sys.argv[1:]
bad_out = None
if "--bad-out" in argv:                     # append the names of the offending files, one per line, to this file
    i = argv.index("--bad-out")
    bad_out = argv[i + 1]
    del argv[i:i + 2]
man = json.load(open(argv[0]))
have = {}
for line in open(argv[1]):
    h, size, rel = line.rstrip("\n").split(" ", 2)
    have[rel] = (h, int(size))
only = set(argv[2:])
bad, ok, nohash = [], 0, 0
for f in man["files"]:
    n = f["name"]
    if only and n not in only:
        continue
    if n not in have:
        bad.append(f"MISSING {n}")
        continue
    h, size = have[n]
    if size != f["size"]:
        bad.append(f"SIZE {n}: {size} != {f['size']}")
    elif f.get("sha256") and h != f["sha256"]:
        bad.append(f"SHA256 {n}")
    else:
        ok += 1
        nohash += 0 if f.get("sha256") else 1
if bad_out:
    with open(bad_out, "a") as fh:
        fh.write("".join(b.split()[1].rstrip(":") + "\n" for b in bad))
print("%d files match the manifest (%d by size only, no hash on HF); %d problems%s" % (ok, nohash, len(bad), (": " + "; ".join(bad[:6])) if bad else ""))
sys.exit(1 if bad else 0)
