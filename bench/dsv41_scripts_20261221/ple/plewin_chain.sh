#!/bin/bash
# Sequential quality-eval pipeline on Studio 2 (the reference run ref_oQ8e.npz must exist):
#   plewin_chain.sh control            determinism control: oQ8e against itself on the first 4 windows (must give KL ~ 0 and 100% agreement)
#   plewin_chain.sh variant NAME DIR   build the offload view of a downloaded checkpoint DIR, score it against the reference, save q_NAME.npz
# The name starts with plewin_ so that the dead-man's restore also stops it.
D="$HOME/llm/offload-view"
cd "$D" || exit 1
say() { echo "$(date '+%F %T') [chain] $*"; }
case "$1" in
control)
  say "control run (oQ8e vs the reference, 4 windows)"
  ./plewin_run.sh run --model "$D/qwen4-oQ8e-ple" --tokens tokens.npz --out ctl_oQ8e.npz --ref ref_oQ8e.npz --windows 4 2>&1 | grep -v -iE "warn|deprecat"
  ;;
variant)
  NAME="$2"; SRC="$3"
  say "building the offload view for $NAME from $SRC"
  ./mkview.sh "$SRC" "$SRC-view" 0 || { say "FAIL mkview"; exit 1; }
  say "scoring $NAME"
  ./plewin_run.sh run --model "$SRC-view" --tokens tokens.npz --out "q_$NAME.npz" --ref ref_oQ8e.npz 2>&1 | grep -v -iE "warn|deprecat"
  say "done $NAME"
  ;;
*) echo "usage: plewin_chain.sh control | variant NAME DIR"; exit 2;;
esac
