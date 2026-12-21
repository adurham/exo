#!/usr/bin/env bash
# Archive the old DSv4.1 lane (EXL3 2.9bpw + Engram shards, ~386 GiB) from Studio 1 to the vault, then verify
# every file against HF's LFS sha256. Read-only on the Studio. Resumable (rsync --partial).
# Bulk path: the Tailscale host names relay through DERP (2 MB/s); the LAN address gives ~46 MB/s.
set -euo pipefail
DEST=/mnt/vault/dsv41-old-lane
LIMIT_KBPS="${LIMIT_KBPS:-0}"   # 0 = no cap. Studio -> workstation measured only ~4-5 MB/s (a bwlimit just slows openrsync further); the other direction does 13-46 MB/s.
BW=""
if [ "$LIMIT_KBPS" -gt 0 ]; then BW="--bwlimit=$LIMIT_KBPS"; fi
mkdir -p "$DEST"
SSH="ssh -o BatchMode=yes -o HostKeyAlias=macstudio-m4-1 -i $HOME/.ssh/id_mac_fleet"
for d in dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw deepseek-ai--DeepSeek-V4.1-Flash-engram; do
  echo "$(date -Is) rsync $d"
  rsync -a --partial $BW -e "$SSH" "adam.durham@192.168.86.77:.exo/models/$d/" "$DEST/$d/"
done
echo "$(date -Is) rsync done; verifying sha256 against HF"
python3 "$HOME/.hermes/scripts/dsv41/verify_archive.py" "$DEST" | tee "$DEST/verify.log"
echo "$(date -Is) ARCHIVE VERIFIED"
