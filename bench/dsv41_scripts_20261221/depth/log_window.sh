#!/bin/bash
# log_window.sh STUDIO(1|2) 'YYYY-MM-DD HH:MM:SS.s' 'YYYY-MM-DD HH:MM:SS.s' [REGEX] -- every ~/exo.log line (ANSI stripped) of that Studio whose loguru timestamp lies in [from, to] (string compare on the
# "YYYY-MM-DD HH:MM:SS.mmm" stamp, so give both ends in that exact layout); optional REGEX filters the text. Read-only; works on the live log of a running lane.
ST=$1; FROM=$2; TO=$3; RX=${4:-.}
CMD="sed -e 's/\\x1b\\[[0-9;]*m//g' ~/exo.log | awk -v f='$FROM' -v t='$TO' '{ if (match(\$0, /^\\[ [0-9-]+ [0-9:.]+/)) { s = substr(\$0, 3, 23); if (s >= f && s <= t) print } }' | grep -a -E '$RX' | cut -c1-300"
if [ "$ST" = "1" ]; then
  $HOME/.hermes/bin/s1 "$CMD"
else
  ssh -o BatchMode=yes macstudio-m4-2 "$CMD"
fi
