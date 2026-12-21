#!/bin/bash
# Read-only: could cron on this Studio start the lane through ssh to ITSELF with a key it already has? Prints, for each key pair in ~/.ssh, whether its public key
# is in this host's own authorized_keys, the options on the authorized entries, and one real self-ssh attempt with the exo automation key (no host-key side effects).
cd "$HOME/.ssh" || exit 1
echo "== key pairs here, and whether the public half is in this host's own authorized_keys"
for k in id_ed25519_exo_automation id_ed25519_ootcopy github_macstudio_m4_2; do
  [ -f "$k.pub" ] || continue
  fp=$(ssh-keygen -lf "$k.pub" | awk '{print $2}')
  hit=$(ssh-keygen -lf authorized_keys 2>/dev/null | awk -v f="$fp" '$2 == f {n++} END {print n+0}')
  echo "$k  $fp  in authorized_keys: $hit"
done
echo "== first field of each authorized entry (an option list would show here)"
awk '{print substr($1, 1, 40)}' authorized_keys | sort | uniq -c | sort -rn | head -6
echo "== self-ssh with the exo automation key"
ssh -o BatchMode=yes -o ConnectTimeout=5 -o IdentitiesOnly=yes -i "$HOME/.ssh/id_ed25519_exo_automation" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null localhost 'echo self-ssh ok as $(whoami), SSH_CONNECTION set: ${SSH_CONNECTION:+yes}' 2>&1 | grep -v 'Warning: Permanently' | head -2
