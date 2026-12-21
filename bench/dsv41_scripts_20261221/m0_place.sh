#!/bin/bash
# Run ON a Mac Studio (ssh host 'bash -s' < m0_place.sh). Moves the verified 1214 staging dirs to the model locations exo and the DSv4.1 loader look in.
# Same filesystem: instant renames, nothing is copied and nothing is deleted. Idempotent: does nothing when already placed.
#   LibertAI EXL3  -> ~/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw   (exo maps the model id LibertAIDAI/... to this name)
#   Engram shards  -> ~/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-engram             (the name the loader looks for next to the model dir;
#                     EXO_DSV41_ENGRAM_DIR is not threaded through start_cluster.sh). This directory now holds the 1214 tables: the 1017 ones are gone.
set -eu
M="$HOME/.exo/models"
S="$HOME/.exo/staging"
EXL="$M/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
ENG="$M/deepseek-ai--DeepSeek-V4.1-Flash-engram"
if [ -d "$S/exl3-1214" ]; then
  if [ -e "$EXL" ]; then mv "$EXL" "$S/stale-rev1-metadata-$(date +%H%M%S)"; echo "moved aside a stale $(basename "$EXL") (revision-1 metadata an earlier probe left)"; fi
  mv "$S/exl3-1214" "$EXL"
fi
if [ -d "$S/engram-1214" ]; then
  [ -e "$ENG" ] && { echo "refusing: $ENG already exists"; exit 1; }
  mv "$S/engram-1214" "$ENG"
fi
echo "EXL3 shards in place: $(ls "$EXL" | grep -c -E '^model-[0-9]+-of-00045\.safetensors$') of 45; manifest: $(grep -c '"name"' "$EXL/manifest.json" 2>/dev/null) files"
echo "Engram shards in place: $(ls "$ENG" | grep -c -E '^model-.*\.safetensors$') of 2"
du -sk "$EXL" "$ENG" | awk '{printf "%.1f GiB  %s\n", $1/1048576, $2}' | sed "s|$HOME/||"
df -g / | tail -1 | awk '{print "free: " $4 " GiB"}'
