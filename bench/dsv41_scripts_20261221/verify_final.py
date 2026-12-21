#!/usr/bin/env python3
"""Independent re-check of the M0 staging result (does not use check_manifest.py or the m0_stage.sh verdict): for every file in the pinned manifests,
the size and sha256 reported by dir_sha.py on each Studio must equal the manifest (where Hugging Face publishes a sha256), and the two Studios must agree
with each other for every file, including the ones Hugging Face gives no hash for.
usage: verify_final.py            reads ~/.hermes/state/m0_stage/sha_{exl3,eng}_<host>.txt"""
import json
import sys
from pathlib import Path

ST = Path.home() / ".hermes/state/m0_stage"
V = Path("/mnt/vault/dsv41-1214-m0")
JOBS = [
    ("EXL3 (LibertAI rev 2)", V / "libertai-exl3-2.9bpw/manifest.json.newrev.json", "sha_exl3_%s.txt", 55),
    ("Engram (official 1214)", V / "deepseek-ai--DeepSeek-V4.1-Flash-1214-engram/manifest.json", "sha_eng_%s.txt", 4),
]
HOSTS = ["macstudio-m4-1", "macstudio-m4-2"]


def load(path):
    d = {}
    for line in open(path):
        h, size, rel = line.rstrip("\n").split(" ", 2)
        d[rel] = (h, int(size))
    return d


bad = 0
for label, mpath, pat, want_n in JOBS:
    man = json.load(open(mpath))
    files = man["files"]
    rev = man.get("revision") or man.get("sha") or man.get("rev") or "(no revision key: keys %s)" % sorted(man)[:6]
    lists = [load(ST / (pat % h)) for h in HOSTS]
    problems, hashed, same = [], 0, 0
    for f in files:
        n = f["name"]
        got = [h.get(n) for h in lists]
        if any(g is None for g in got):
            problems.append("%s: missing from the hash list of %s" % (n, [HOSTS[i] for i, g in enumerate(got) if g is None]))
            continue
        for host, g in zip(HOSTS, got):
            if g[1] != f["size"]:
                problems.append("%s: size %d on %s, manifest says %d" % (n, g[1], host, f["size"]))
            if f.get("sha256"):
                if g[0] != f["sha256"]:
                    problems.append("%s: sha256 differs from Hugging Face on %s" % (n, host))
        if f.get("sha256"):
            hashed += 1
        if got[0][0] == got[1][0]:
            same += 1
        else:
            problems.append("%s: the two Studios disagree" % n)
    ok = not problems and len(files) == want_n
    bad += 0 if ok else 1
    print("%s  revision %s" % (label, rev))
    print("  manifest files %d (expected %d); sha256-checked against Hugging Face on both Studios: %d; identical between the Studios: %d; problems: %d %s" % (
        len(files), want_n, hashed, same, len(problems), problems[:4] if problems else ""))
sys.exit(1 if bad else 0)
