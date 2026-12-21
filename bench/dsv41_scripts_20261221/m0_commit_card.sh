#!/bin/bash
# Run ON Studio 1 (ssh macstudio-m4-1 'bash -s' < m0_commit_card.sh): commit only the 1214 model card on branch m0/1214-20261216 and push it,
# so start_cluster.sh (which refuses a HEAD that is not on origin) can deploy it. uv.lock stays modified-and-uncommitted exactly as it was for R1.
set -eu
cd "$HOME/repos/exo"
CARD=resources/inference_model_cards/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw.toml
[ -f "$CARD" ] || { echo "card missing: $CARD"; exit 1; }
if git ls-files --error-unmatch "$CARD" >/dev/null 2>&1 && git diff --quiet -- "$CARD" && git diff --cached --quiet -- "$CARD"; then
  echo "card already committed"
else
  git add "$CARD"
  git -c commit.gpgsign=false -c user.name="$(git config user.name || echo adurham)" -c user.email="$(git config user.email || echo adam@localhost)" \
    commit -q -m "model card: LibertAIDAI DeepSeek-V4.1-Flash-1214 EXL3 2.9bpw (M0)" \
    -m "Same engine and geometry as the dealignai 1017 card. What differs in the checkpoint: six plain FP16 modules (indexer.wk on layers 2/8/14/20, engram.wkv on layers 1/14), gate.bias_vl inside the checkpoint, LibertAI revision 2 (40b48425), Engram tables from the official 1214 release (shards 47-48). storage_size is the revision-2 index total_size."
fi
git log --oneline -2 | cut -c1-110
git push -q -u origin m0/1214-20261216 2>&1 | tail -2
echo "HEAD / origin: $(git rev-parse --short HEAD) $(git rev-parse --short origin/m0/1214-20261216)"
git status --short | head -5
