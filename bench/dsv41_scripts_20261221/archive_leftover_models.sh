#!/usr/bin/env bash
# Archive leftover, publicly re-downloadable model dirs from the two Mac Studios to the vault, then prove the vault copy equals Hugging Face (sha256 of every LFS file).
# Read-only on the Studios; deletes NOTHING. Run it as a transient user unit; follow:  tail -f /mnt/vault/studio-model-archive-20261217/archive.log
# A rerun resumes (rsync --partial). Success per dir is the marker file $DEST/<dir>.VERIFIED; remove_archived_models.sh refuses to touch a dir without it.
#
#   S1: mlx-community--Qwen3.8-Flash-Next-oQ4-mtp              99.0 GiB  (last read 2026-11-30; 2026-12-01 eval: beats Qwen4 on coding benchmarks, 3-4x slower)
#   S2: frogggias--Ripple-65B-Preview-MLX-4bit                 33.9 GiB  (2026-12-07/08 bake-off: unusable for loops)
#       lmstudio-community--Inkling-2-Mini-MLX-4bit            16.1 GiB  (bake-off: 0/54)
#       mlx-community--Inkling-2-Mini-oQ4e-mtp                 15.7 GiB  (bake-off candidate)
# Purpose: ~95 GiB per Studio for the per-rank expert repack of the DSv4.1 stream engine (halves the NVMe bytes read per decode miss).
set -u
DEST=/mnt/vault/studio-model-archive-20261217
mkdir -p "$DEST"
exec >>"$DEST/archive.log" 2>&1
S1=adam.durham@192.168.86.77
SSH1="ssh -o BatchMode=yes -o IdentitiesOnly=yes -o HostKeyAlias=macstudio-m4-1 -i $HOME/.ssh/id_mac_fleet"
S2=macstudio-m4-2
SSH2="ssh -o BatchMode=yes"
TOOLS=$HOME/.hermes/scripts/dsv41
say() { echo "$(date -Is) $*"; }

archive() {   # studio-tag host ssh-cmd dir hf-repo
  local tag=$1 host=$2 ssh=$3 dir=$4 repo=$5
  say "[$tag/$dir] manifest"
  $ssh "$host" "cd ~/.exo/models/$dir && for f in *; do [ -f \"\$f\" ] && echo \"\$(stat -f %z \"\$f\") \$f\"; done" > "$DEST/manifest.$dir.txt.new" \
    && [ -s "$DEST/manifest.$dir.txt.new" ] && mv "$DEST/manifest.$dir.txt.new" "$DEST/manifest.$dir.txt" || { say "[$tag/$dir] FAILED: no manifest"; return 2; }
  mkdir -p "$DEST/$dir"
  say "[$tag/$dir] rsync start ($(wc -l < "$DEST/manifest.$dir.txt") files)"
  nice -n 19 ionice -c3 rsync -a --partial -e "$ssh" "$host:.exo/models/$dir/" "$DEST/$dir/"
  local rc=$?
  say "[$tag/$dir] rsync rc=$rc"
  [ $rc -eq 0 ] || return $rc
  # every file of the manifest is there with the same size
  while read -r size name; do
    [ "$(stat -c %s "$DEST/$dir/$name" 2>/dev/null)" = "$size" ] || { say "[$tag/$dir] FAILED: $name missing or wrong size"; return 3; }
  done < "$DEST/manifest.$dir.txt"
  say "[$tag/$dir] sizes ok; sha256 of the vault copy"
  nice -n 19 ionice -c3 python3 "$TOOLS/dir_sha.py" "$DEST/$dir" "$DEST/sha.$dir.txt" 3 | tail -1
  if python3 "$TOOLS/compare_dirs.py" "$repo" vault "$DEST/sha.$dir.txt" > "$DEST/compare.$dir.txt" 2>&1; then
    say "[$tag/$dir] VERIFIED against $repo: $(tail -1 "$DEST/compare.$dir.txt")"
    date -Is > "$DEST/$dir.VERIFIED"
  else
    say "[$tag/$dir] FAILED verification against $repo: $(tail -2 "$DEST/compare.$dir.txt" | tr '\n' ' ')"
    return 4
  fi
}

( archive S1 "$S1" "$SSH1" mlx-community--Qwen3.8-Flash-Next-oQ4-mtp mlx-community/Qwen3.8-Flash-Next-oQ4-mtp ) & p1=$!
(
  archive S2 "$S2" "$SSH2" frogggias--Ripple-65B-Preview-MLX-4bit frogggias/Ripple-65B-Preview-MLX-4bit
  archive S2 "$S2" "$SSH2" lmstudio-community--Inkling-2-Mini-MLX-4bit lmstudio-community/Inkling-2-Mini-MLX-4bit
  archive S2 "$S2" "$SSH2" mlx-community--Inkling-2-Mini-oQ4e-mtp mlx-community/Inkling-2-Mini-oQ4e-mtp
) & p2=$!
rc=0
wait $p1 || rc=1
wait $p2 || rc=1

cat > "$DEST/RESTORE.md" <<EOF
# Restore notes: leftover model dirs archived from the Studios on 2026-12-17

Archived so that ~95 GiB per Studio could be freed for the DSv4.1 per-rank expert repack. Every file of every dir below was read back from this vault copy and its sha256
compared with Hugging Face's LFS sha256 (compare.<dir>.txt, sha.<dir>.txt, marker <dir>.VERIFIED). The local copies were removed only after that.

| Studio | dir under ~/.exo/models | size | Hugging Face repo |
|---|---|---|---|
| 1 | mlx-community--Qwen3.8-Flash-Next-oQ4-mtp | 99.0 GiB | mlx-community/Qwen3.8-Flash-Next-oQ4-mtp |
| 2 | frogggias--Ripple-65B-Preview-MLX-4bit | 33.9 GiB | frogggias/Ripple-65B-Preview-MLX-4bit |
| 2 | lmstudio-community--Inkling-2-Mini-MLX-4bit | 16.1 GiB | lmstudio-community/Inkling-2-Mini-MLX-4bit |
| 2 | mlx-community--Inkling-2-Mini-oQ4e-mtp | 15.7 GiB | mlx-community/Inkling-2-Mini-oQ4e-mtp |

Restore from the vault (resumable; the line carries ~117 MB/s): chunkcopy.py or  rsync -a --partial -e ssh $DEST/<dir>/ <studio>:.exo/models/<dir>/
Restore from Hugging Face instead (public, checked 2026-12-17): ~/.hermes/scripts/dsv41/hf_pull_par.py <repo> (several connections; one connection is 12-18 MB/s).
EOF
say "ALL DONE rc=$rc"
exit $rc
