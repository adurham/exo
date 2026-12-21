#!/bin/bash
# ship.sh EXO_MSGFILE [ML_MSGFILE]
#  1. (ML_MSGFILE given) commit the STAGED mlx-lm changes with that message
#  2. bump the mlx-lm submodule pointer in exo-tap to mlx-lm HEAD; commit staged exo-tap changes (+ the bump) with EXO_MSGFILE
#  3. push both to GitHub. If GitHub does not answer (github.com:443 is refused from the LAN now and then, Studios included), push the SAME signed commits straight to both
#     Studios over SSH instead (mlx-lm into the submodule repo as refs/heads/ship-direct, exo into refs/remotes/origin/<branch>) and arm the gh-push-retry unit, which pushes to
#     GitHub as soon as it answers. The Studios end up on exactly the same SHAs either way.
#  4. fast-forward both Studios and print what they run
KEY="$HOME/.ssh/id_ed25519_amdworkstation_signing.pub"
D="$HOME/.hermes/scripts/dsv41/depth"
EXO_MSG="$1"; ML_MSG="${2:-}"
BR_ML=stream/verify-cut-20261217; BR_EXO=stream/engine-20261217

cd ~/repos/mlx-lm-streaming || exit 1
if [ -n "$ML_MSG" ] && ! git diff --cached --quiet; then
  git -c user.signingkey="$KEY" commit -q -F "$ML_MSG" || { echo "mlx-lm commit FAILED"; exit 2; }
fi
GH=1
git push -q origin "$BR_ML" 2>/dev/null || { GH=0; echo "mlx-lm push to GitHub failed -> direct SSH deploy"; }
SHA=$(git rev-parse HEAD)
cd ~/repos/exo-tap || exit 1
git update-index --add --cacheinfo 160000,"$SHA",mlx-lm
if ! git diff --cached --quiet; then
  git -c user.signingkey="$KEY" commit -q -F "$EXO_MSG" || { echo "exo commit FAILED"; exit 4; }
fi
if [ "$GH" = 1 ]; then
  git push -q https://github.com/adurham/exo.git "$BR_EXO:$BR_EXO" 2>/dev/null || { GH=0; echo "exo push to GitHub failed -> direct SSH deploy"; }
fi

# Direct deploy of the two commits into one Studio's repos (no GitHub): $1 = ssh command, $2 = ssh:// URL of ~/repos/exo on that Studio.
direct() {
  GIT_SSH_COMMAND="$1" git -C ~/repos/mlx-lm-streaming push -q -f --receive-pack="git receive-pack" "$2/mlx-lm" "$SHA:refs/heads/ship-direct" || return 1
  GIT_SSH_COMMAND="$1" git -C ~/repos/exo-tap push -q -f --receive-pack="git receive-pack" "$2" "HEAD:refs/remotes/origin/$BR_EXO" || return 1
}

S1_SSH="ssh -i $HOME/.ssh/id_mac_fleet -o IdentitiesOnly=yes -o HostKeyAlias=macstudio-m4-1 -o BatchMode=yes -o ConnectTimeout=10"
S1_URL="ssh://adam.durham@192.168.86.77/Users/adam.durham/repos/exo"
S2_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
S2_URL="ssh://macstudio-m4-2/Users/adam.durham/repos/exo"
FAIL=0
for st in 1 2; do
  if [ "$st" = 1 ]; then H="$HOME/.hermes/bin/s1"; SSHC="$S1_SSH"; URL="$S1_URL"; else H="ssh -o BatchMode=yes macstudio-m4-2"; SSHC="$S2_SSH"; URL="$S2_URL"; fi
  FETCH="git fetch -q origin && "
  if [ "$GH" = 0 ]; then
    direct "$SSHC" "$URL" || { echo "studio $st direct push FAILED"; FAIL=1; continue; }
    FETCH=""
  fi
  $H "cd ~/repos/exo && ${FETCH}git merge --ff-only -q origin/$BR_EXO && git submodule update --init mlx-lm 2>&1 | tail -n 1; echo exo \$(git rev-parse --short HEAD) mlx-lm \$(git -C mlx-lm rev-parse --short HEAD)"
done

if [ "$GH" = 0 ]; then
  if systemctl --user is-active --quiet gh-push-retry.service; then
    echo "gh-push-retry already running (it pushes the current branch tips)"
  else
    systemd-run --user --quiet --unit=gh-push-retry --collect "$D/gh_push_retry.sh" && echo "gh-push-retry armed: GitHub gets both branches as soon as it answers (journalctl --user -u gh-push-retry)"
  fi
fi
exit $FAIL
