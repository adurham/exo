#!/usr/bin/env bash
# Archive the old DSv4.1 lane (EXL3 2.9bpw first, then the Engram shards) from Studio 1 to the vault with chunkcopy (parallel dd over ssh),
# verifying each directory against HF's sha256 and the Studio's file list as soon as it is complete. Resumable: a rerun skips finished chunks.
# Gate files for the Studio-side deletion step (the plan says: no deletion before the archive is sha-verified):
#   $DEST/EXL3_VERIFIED   the third-party EXL3 weights are safe in the vault
#   $DEST/ENGRAM_VERIFIED the old Engram shards (first-party, re-downloadable) are safe in the vault
set -u
DEST=/mnt/vault/dsv41-old-lane
BIN=$HOME/.hermes/scripts/dsv41
SSH1="ssh -c aes128-gcm@openssh.com -o BatchMode=yes -o HostKeyAlias=macstudio-m4-1 -i $HOME/.ssh/id_mac_fleet adam.durham@192.168.86.77"
E=dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw
G=deepseek-ai--DeepSeek-V4.1-Flash-engram
JOBS="${ARCHIVE_JOBS:-6}"
log() { echo "$(date -Is) $*"; }
mkdir -p "$DEST/$E" "$DEST/$G"

for d in "$E" "$G"; do
  $SSH1 "cd ~/.exo/models/$d && for f in *; do [ -f \"\$f\" ] && echo \"\$(stat -f %z \"\$f\") \$f\"; done" > "$DEST/manifest.$d.txt.new" \
    && [ -s "$DEST/manifest.$d.txt.new" ] && mv "$DEST/manifest.$d.txt.new" "$DEST/manifest.$d.txt" || { log "could not write the manifest for $d"; exit 2; }
  cut -d' ' -f2- "$DEST/manifest.$d.txt" > "$DEST/names.$d.txt"
done
log "manifests: $(wc -l < "$DEST/manifest.$E.txt") + $(wc -l < "$DEST/manifest.$G.txt") files"

copy() {  # dir tag
  python3 "$BIN/chunkcopy.py" --src-dir "/Users/adam.durham/.exo/models/$1" --src-ssh "$SSH1" --dst-dir "$DEST/$1" \
    --files "@$DEST/names.$1.txt" --jobs "$JOBS" --chunk-mib 1024 --direct --tag "$2"
}

copy "$E" archive-exl3 || { log "EXL3 copy incomplete: rerun to resume"; exit 1; }
rm -f "$DEST/EXL3_VERIFIED"
python3 "$BIN/verify_archive.py" "$DEST" "$E" > "$DEST/verify-exl3.log" 2>&1 && touch "$DEST/EXL3_VERIFIED" && log "EXL3 VERIFIED"
tail -1 "$DEST/verify-exl3.log"
# The old Engram shards (first-party deepseek-ai/DeepSeek-V4.1-Flash, public, ~35 min to pull again) are NOT archived by default: the vault is a single
# 5400-rpm disk (~40-100 MB/s) and every GB written to it before the Studios' deletion step is time on the critical path. ARCHIVE_ENGRAM=1 includes them.
if [ "${ARCHIVE_ENGRAM:-0}" = 1 ]; then
  rm -f "$DEST/ENGRAM_VERIFIED"
  copy "$G" archive-engram || { log "Engram copy incomplete: rerun to resume"; exit 1; }
  python3 "$BIN/verify_archive.py" "$DEST" "$G" > "$DEST/verify-engram.log" 2>&1 && touch "$DEST/ENGRAM_VERIFIED" && log "ENGRAM VERIFIED"
  tail -1 "$DEST/verify-engram.log"
else
  log "old Engram shards not archived (public, re-downloadable); set ARCHIVE_ENGRAM=1 to include them"
fi
