#!/usr/bin/env bash
# Parallel archive of the old DSv4.1 lane (EXL3 2.9bpw + Engram shards, ~386 GiB) from Studio 1 to the vault, then verify every file against HF's
# LFS sha256. Four rsync streams (two on the EXL3 dir, one per Engram shard) because one openrsync stream tops out at 13-37 MB/s while the line
# does ~117. Read-only on the Studio. Resumable: rsync --partial keeps what it has, a rerun continues.
#   archive_old_lane_par.sh            (replaces archive_old_lane.sh, same destination and same verification)
set -u
DEST=/mnt/vault/dsv41-old-lane
SRC=adam.durham@192.168.86.77
SSH="ssh -o BatchMode=yes -o HostKeyAlias=macstudio-m4-1 -i $HOME/.ssh/id_mac_fleet"
E=dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw
G=deepseek-ai--DeepSeek-V4.1-Flash-engram
mkdir -p "$DEST/$E" "$DEST/$G"

# what the Studio holds right now ("<size> <name>"), so the verifier can prove nothing is missing; written before any copy starts
for d in "$E" "$G"; do
  $SSH "$SRC" "cd ~/.exo/models/$d && for f in *; do [ -f \"\$f\" ] && echo \"\$(stat -f %z \"\$f\") \$f\"; done" > "$DEST/manifest.$d.txt.new" \
    && [ -s "$DEST/manifest.$d.txt.new" ] && mv "$DEST/manifest.$d.txt.new" "$DEST/manifest.$d.txt" || { echo "could not write the manifest for $d"; exit 2; }
done
echo "$(date -Is) manifests: $(wc -l < "$DEST/manifest.$E.txt") + $(wc -l < "$DEST/manifest.$G.txt") files"

worker() {   # name dir file...
  local name=$1 dir=$2; shift 2
  local args=() f
  for f in "$@"; do args+=("--include=$f"); done
  echo "$(date -Is) [$name] start: $# files from $dir"
  rsync -a --partial "${args[@]}" --exclude='*' -e "$SSH" "$SRC:.exo/models/$dir/" "$DEST/$dir/"
  local rc=$?
  echo "$(date -Is) [$name] rc=$rc"
  return $rc
}

mapfile -t EF < <($SSH "$SRC" "ls ~/.exo/models/$E")
mapfile -t GF < <($SSH "$SRC" "ls ~/.exo/models/$G")
[ "${#EF[@]}" -gt 10 ] && [ "${#GF[@]}" -ge 3 ] || { echo "could not list the source dirs (${#EF[@]} / ${#GF[@]} names)"; exit 2; }
A=(); B=(); i=0
for f in "${EF[@]}"; do
  case "$f" in
    model-0*-of-*.safetensors) if [ $((i % 2)) -eq 0 ]; then A+=("$f"); else B+=("$f"); fi; i=$((i+1)) ;;
    *) A+=("$f") ;;
  esac
done
G47=(); G48=()
for f in "${GF[@]}"; do
  case "$f" in
    model-00048-*) G48+=("$f") ;;
    *) G47+=("$f") ;;
  esac
done
worker exl3-a "$E" "${A[@]}" & p1=$!
worker exl3-b "$E" "${B[@]}" & p2=$!
worker engram-47 "$G" "${G47[@]}" & p3=$!
worker engram-48 "$G" "${G48[@]}" & p4=$!
rc=0
for p in $p1 $p2 $p3 $p4; do wait "$p" || rc=1; done
echo "$(date -Is) all rsync workers finished (rc=$rc); verifying sha256 against HF"
[ "$rc" -eq 0 ] || { echo "a worker failed: rerun this script to resume"; exit 1; }
python3 "$HOME/.hermes/scripts/dsv41/verify_archive.py" "$DEST" | tee "$DEST/verify.log"
echo "$(date -Is) ARCHIVE VERIFIED"
