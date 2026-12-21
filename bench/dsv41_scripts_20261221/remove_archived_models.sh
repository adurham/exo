#!/usr/bin/env bash
# Remove the leftover model dirs from the Studios ONLY where the vault copy was verified against Hugging Face (archive_leftover_models.sh wrote <dir>.VERIFIED) and the Studio's dir
# still has exactly the files and sizes that were archived. Prints the free space before and after. Refuses anything else; touches nothing by itself without those two proofs.
#   remove_archived_models.sh [S1|S2|all]        (default all)
set -u
DEST=/mnt/vault/studio-model-archive-20261217
WHICH=${1:-all}
S1=adam.durham@192.168.86.77
SSH1="ssh -o BatchMode=yes -o IdentitiesOnly=yes -o HostKeyAlias=macstudio-m4-1 -i $HOME/.ssh/id_mac_fleet"
S2=macstudio-m4-2
SSH2="ssh -o BatchMode=yes"
rc=0

remove_one() {   # tag host ssh dir
  local tag=$1 host=$2 ssh=$3 dir=$4
  [ -f "$DEST/$dir.VERIFIED" ] || { echo "[$tag/$dir] SKIP: no $dir.VERIFIED marker (vault copy not verified against Hugging Face)"; rc=1; return; }
  local want have
  want=$(sort -k2 "$DEST/manifest.$dir.txt" | md5sum | cut -c1-12)
  have=$($ssh "$host" "cd ~/.exo/models/$dir 2>/dev/null && for f in *; do [ -f \"\$f\" ] && echo \"\$(stat -f %z \"\$f\") \$f\"; done" | sort -k2 | md5sum | cut -c1-12)
  if [ "$want" != "$have" ]; then echo "[$tag/$dir] SKIP: the Studio's files differ from what was archived (manifest $want vs now $have)"; rc=1; return; fi
  # nothing may have the directory open
  if $ssh "$host" "lsof +D ~/.exo/models/$dir 2>/dev/null | grep -q ." ; then echo "[$tag/$dir] SKIP: a process has files in it open"; rc=1; return; fi
  local before after
  before=$($ssh "$host" "df -g / | tail -1 | awk '{print \$4}'")
  $ssh "$host" "rm -rf ~/.exo/models/$dir" && after=$($ssh "$host" "df -g / | tail -1 | awk '{print \$4}'")
  echo "[$tag/$dir] removed (vault copy verified, files matched the manifest); free ${before} -> ${after} GiB"
}

if [ "$WHICH" = all ] || [ "$WHICH" = S1 ]; then
  remove_one S1 "$S1" "$SSH1" mlx-community--Qwen3.8-Flash-Next-oQ4-mtp
fi
if [ "$WHICH" = all ] || [ "$WHICH" = S2 ]; then
  for d in frogggias--Ripple-65B-Preview-MLX-4bit lmstudio-community--Inkling-2-Mini-MLX-4bit mlx-community--Inkling-2-Mini-oQ4e-mtp; do
    remove_one S2 "$S2" "$SSH2" "$d"
  done
fi
exit $rc
