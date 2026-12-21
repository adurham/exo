#!/bin/bash
# gh_push_retry.sh -- push both repos' current branch tips to GitHub as soon as github.com answers (ship.sh arms this when GitHub refused its push). Exits when both are pushed, or after 12 h.
END=$(( $(date +%s) + 43200 ))
while [ "$(date +%s)" -lt "$END" ]; do
  if git -C "$HOME/repos/mlx-lm-streaming" push -q origin stream/verify-cut-20261217 2>/dev/null \
     && git -C "$HOME/repos/exo-tap" push -q https://github.com/adurham/exo.git stream/engine-20261217:stream/engine-20261217 2>/dev/null; then
    echo "$(date '+%F %T') pushed both branches to GitHub"
    exit 0
  fi
  sleep 90
done
echo "$(date '+%F %T') gave up after 12 h"
exit 1
