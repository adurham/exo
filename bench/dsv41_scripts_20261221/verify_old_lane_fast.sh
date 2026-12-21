#!/usr/bin/env bash
# Fast read-back verification of the vault copy of the old EXL3 lane (gate for deleting Studio 1's copy). Writes EXL3_VERIFIED only on a clean pass.
set -u
DEST=/mnt/vault/dsv41-old-lane
E=dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw
rm -f "$DEST/EXL3_VERIFIED"
PRIOR=()
# every earlier log: an OK line there (sha256 equal to Hugging Face, same check) counts, a FAIL line never does, so repaired shards are re-hashed
for f in "$DEST"/verify-exl3.log "$DEST"/verify-exl3-fast.run*.log "$DEST"/verify-exl3-fast.round*.log; do [ -s "$f" ] && PRIOR+=(--prior "$f"); done
python3 "$HOME/.hermes/scripts/dsv41/verify_archive_fast.py" "$DEST" "$E" "${PRIOR[@]}" > "$DEST/verify-exl3-fast.log" 2>&1
rc=$?
tail -1 "$DEST/verify-exl3-fast.log"
if [ "$rc" -eq 0 ]; then touch "$DEST/EXL3_VERIFIED"; echo "$(date -Is) EXL3 VERIFIED"; else echo "$(date -Is) EXL3 VERIFY FAILED rc=$rc (see verify-exl3-fast.log)"; fi
exit $rc
