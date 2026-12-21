#!/usr/bin/env bash
# Run the hidden-state tap study on the transposed dataset in the vault (workstation; the Studios are not touched).
#   m0_tap_study.sh OUTNAME REQDIRS...      e.g.  m0_tap_study.sh tap_study_full tapA tapP tapL tapB tapC tapD
# Writes $V/OUTNAME/tap_study.md and tap_study.json; the log goes to $V/OUTNAME.log. Stage 1+2 (the 25-40 minute part) is cached in $V/OUTNAME.cache.{npz,json}:
# run it again with other FRACS / KS / RANKS / SKIP and only the closed-loop cells are recomputed (minutes). Set REBUILD=1 to recompute the cache.
# Env: TDIR (dataset), LEADS, KS, RANKS, FRACS, FOLDS, SKIP, PROCS (closed-loop workers), CACHE (cache base path, default $V/OUTNAME.cache).
set -euo pipefail
V=/mnt/vault/dsv41-1214-m0/window
OUT=${1:?output name}; shift
REQS=""
for d in "$@"; do REQS="${REQS:+$REQS,}$V/$d"; done
# PY: the interpreter whose numpy is linked to OpenBLAS (the Hermes venv's). A transient systemd unit has a bare PATH, so plain `python3` there is the system one,
# whose numpy uses the reference BLAS: 33 GFLOP/s on one thread instead of ~700 on many, i.e. a 20x slower study. Launch units with  -E PY="$(which python3)".
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-24} OMP_NUM_THREADS=${OMP_NUM_THREADS:-24}
cd "$HOME/.hermes/scripts/dsv41"
"${PY:-python3}" -u -I m0_tap_analyze.py --tdir "${TDIR:-$V/tap_t_full}" --requests "$REQS" --model /mnt/vault/dsv41-1214-m0/libertai-exl3-2.9bpw \
  --out "$V/$OUT" --cache "${CACHE:-$V/$OUT.cache}" ${REBUILD:+--rebuild} --procs "${PROCS:-16}" \
  --warm "${WARM:-0}" --tail-ks "${TAILKS:-1,2,4}" --leads "${LEADS:-1,2,4}" --ks "${KS:-1,2,4}" --ranks "${RANKS:-6,12}" --fracs "${FRACS:-0.39,0.49,0.59,0.70}" --folds "${FOLDS:-3}" --skip "${SKIP:-40}" > "$V/$OUT.log" 2>&1
echo "study $OUT finished rc=$?"
tail -n 25 "$V/$OUT.log" | cut -c1-260
