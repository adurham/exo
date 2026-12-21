#!/bin/bash
# Remove one downloaded Qwen4 variant and its offload view from Studio 2 after it has been scored:
#   plewin_cleanup.sh oQ6e
# Only names of the form oQ<digits/letters> and only under ~/llm/offload-view/dl/ are accepted; refuses while a process of mine still uses the directory.
D="$HOME/llm/offload-view/dl"
N="$1"
case "$N" in oQ[0-9a-z]*) ;; *) echo "REFUSED: bad name '$N'"; exit 2;; esac
case "$N" in *[!0-9A-Za-z]*) echo "REFUSED: bad characters in '$N'"; exit 2;; esac
[ -d "$D/$N" ] || { echo "nothing to remove: $D/$N"; exit 0; }
if pgrep -f "[p]lewin_logits.py.*$N" >/dev/null 2>&1 || pgrep -f "[d]l_hf.py.*$N" >/dev/null 2>&1; then echo "REFUSED: a process still uses $N"; exit 3; fi
before=$(df -k / | tail -1 | awk '{print $4}')
rm -rf "$D/$N-view" "$D/$N"
after=$(df -k / | tail -1 | awk '{print $4}')
echo "removed $N and $N-view; disk free $(( before / 1048576 )) GiB -> $(( after / 1048576 )) GiB"
