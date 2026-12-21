#!/usr/bin/env bash
# Stage the REAP-256E EXL3 2.9bpw build of DeepSeek-V4.1-Flash-1214 (kryat/..., 137 GiB, 256 of 384 routed experts, the same EXL3 mul1 format and DSpark draft head as the
# running LibertAI 2.9bpw build) on the vault, never on the Studios. Candidate for running DeepSeek ALONGSIDE the Qwen4 lanes (memory: ~74 GiB per Studio instead of 104).
# Parallel range connections (hf_pull_par.py, line rate ~117 MB/s), resumable, every LFS file checked against Hugging Face's sha256.
#   pull_reap256.sh            run (idempotent: finished files are skipped)
set -euo pipefail
REPO=kryat/DeepSeek-V4.1-Flash-1214-REAP-256E-EXL3-2.9bpw
DEST=/mnt/vault/dsv41-1214-m0/kryat-reap256-exl3-2.9bpw
PY="${PY:-python3}"
mkdir -p "$DEST"
"$PY" - "$REPO" "$DEST" <<'PYEOF'
import json, re, sys, urllib.request
repo, dest = sys.argv[1], sys.argv[2]
meta = json.load(urllib.request.urlopen(urllib.request.Request(
    f"https://huggingface.co/api/models/{repo}/revision/main?blobs=true", headers={"User-Agent": "hermes-dsv41-pull/1"}), timeout=60))
inc = r"^(model-[0-9]+-of-[0-9]+\.safetensors|[^/]+\.(json|md|jinja|txt)|LICENSE|\.gitattributes)$"
files = [{"name": s["rfilename"], "size": s.get("size") or 0, "sha256": (s.get("lfs") or {}).get("sha256")}
         for s in meta["siblings"] if re.search(inc, s["rfilename"])]
json.dump({"repo": repo, "rev": meta["sha"], "include": inc, "files": files}, open(f"{dest}/manifest.json", "w"), indent=1)
open(f"{dest}/filelist.txt", "w").write("\n".join(f["name"] for f in files) + "\n")
print(f"manifest: {len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB, rev {meta['sha'][:8]}")
PYEOF
mapfile -t FILES < "$DEST/filelist.txt"
"$PY" "$HOME/.hermes/scripts/dsv41/hf_pull_par.py" "$DEST" "${FILES[@]}" --jobs 8
echo "$(date -Is) REAP256 ASSETS COMPLETE"
