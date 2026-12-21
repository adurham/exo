#!/bin/bash
# fixbad_remote.sh DIR NAME...   (runs on a Mac Studio)
# Forget everything about these files (final copy, .ok, .part, chunk markers) so hf_pull_par.py fetches them again from scratch, then fetch them from Hugging Face.
# DIR must hold the manifest.json the files were pinned to.
d=$1; shift
cd "$d" || exit 1
for n in "$@"; do
  rm -f -- "$n" "$n.ok" "$n.part"
  rm -f -- ".parchunks/$n".*
done
cd /tmp && python3 /tmp/hf_pull_par.py "$d" "$@" --jobs 6
