#!/usr/bin/env python3
"""Which files of a Hugging Face repo changed between the revision a local manifest.json was pinned to and the repo's current main?
usage: rev_diff.py MANIFEST_JSON [NEW_REV_OR_main]      prints the changed / added / removed files with sizes and writes
                                                         <manifest>.newrev.json (same layout as manifest.json, pinned to the new commit)."""
import json
import sys
import urllib.request

man = json.load(open(sys.argv[1]))
new_rev = sys.argv[2] if len(sys.argv) > 2 else "main"
repo = man["repo"]
meta = json.load(urllib.request.urlopen("https://huggingface.co/api/models/%s/revision/%s?blobs=true" % (repo, new_rev), timeout=60))
sha_new = meta["sha"]
new = {s["rfilename"]: ((s.get("lfs") or {}).get("sha256"), (s.get("lfs") or {}).get("size", s.get("size"))) for s in meta["siblings"]}
old = {f["name"]: (f["sha256"], f["size"]) for f in man["files"]}
print("repo %s\n  pinned rev  %s\n  new rev     %s (%s)" % (repo, man["rev"], sha_new, meta.get("lastModified")))
changed = [n for n in old if n in new and (old[n][1] != new[n][1] or (old[n][0] and new[n][0] and old[n][0] != new[n][0]))]
# files without an LFS hash (small json/md): compare size only (a content change with equal size is possible, so also list them for a re-fetch)
small_same_size = [n for n in old if n in new and not old[n][0] and old[n][1] == new[n][1]]
import re
inc = re.compile(man.get("include") or ".*")
added = [n for n in new if n not in old and inc.match(n)]          # only files the original pull pattern would have taken
removed = [n for n in old if n not in new]
tot = sum(new[n][1] for n in changed)
print("changed LFS/size: %d files, %.2f GB" % (len(changed), tot / 1e9))
for n in sorted(changed):
    print("   %-44s old %12s  new %12s  %s" % (n, old[n][1], new[n][1], "hash differs" if old[n][0] != new[n][0] else "size differs"))
print("same size, no LFS hash (re-fetch to be safe, tiny):", ", ".join(sorted(small_same_size)) or "-")
print("added:", added or "-")
print("removed:", removed or "-")
files = [{"name": n, "size": new[n][1], "sha256": new[n][0]} for n in sorted(new) if any(n == f["name"] for f in man["files"]) or n in added]
json.dump({"repo": repo, "rev": sha_new, "include": man.get("include"), "files": files}, open(sys.argv[1] + ".newrev.json", "w"), indent=1)
print("wrote", sys.argv[1] + ".newrev.json")
