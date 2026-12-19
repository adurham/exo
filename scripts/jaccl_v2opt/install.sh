#!/bin/bash
# install.sh -- build libjaccl.dylib with the MLX_JACCL_V2_OPT patch (jaccl_patch_all.py [+ jaccl_patch_aor.py]) on Studio 2 from a SCRATCH copy of its jaccl sources, and install the result into the
# venv of BOTH Studios (atomic mv, the stock library is kept once as libjaccl.dylib.orig). Run from the Linux box. `install.sh --revert` puts the stock library back on both.
#
# Why a scratch copy: start_cluster.sh rsyncs the canonical checkout over ~/repos/exo on every lane launch (rsync --delete), so edits inside it vanish, and a dirty git tree under mlx/ forces a full MLX
# rebuild. The patch is applied to a copy, compiled with the flags of the venv's own build (CMakeFiles/jaccl.dir/flags.make + link.txt), 12 s, no cmake.
# The patched library is a drop-in: with MLX_JACCL_V2_OPT unset / 0 it behaves like the stock one (it only adds phase timers to the JACCL_TRACE_TIMING line).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
S1="$HOME/.hermes/bin/s1"
S2="ssh -o BatchMode=yes -o IdentitiesOnly=yes macstudio-m4-2"
VENV_LIB=/Users/adam.durham/repos/exo/.venv/lib/python3.13/site-packages/mlx/lib
PY=/Users/adam.durham/repos/exo/.venv/bin/python
if [ "$1" = "--revert" ]; then
  for H in "$S1" "$S2"; do $H "cd $VENV_LIB && [ -f libjaccl.dylib.orig ] && cp libjaccl.dylib.orig libjaccl.dylib.new && mv libjaccl.dylib.new libjaccl.dylib && shasum -a 256 libjaccl.dylib | cut -c1-16"; done
  exit 0
fi
PATCHES="/tmp/jaccl_patch_all.py"
[ "${WITH_AOR:-0}" = 1 ] && PATCHES="$PATCHES /tmp/jaccl_patch_aor.py"
scp -q -o IdentitiesOnly=yes "$HERE/jaccl_patch_all.py" "$HERE/jaccl_patch_aor.py" "$HERE/build.sh" macstudio-m4-2:/tmp/
$S2 "chmod +x /tmp/build.sh && nice -n 19 /tmp/build.sh /tmp/jaccl_ph $PATCHES 2>&1 | tail -n 6 && mkdir -p /tmp/jaccl_new && cp /tmp/jaccl_ph/libjaccl.dylib /tmp/jaccl_new/libjaccl.dylib"
TMP=$(mktemp)
$S2 "cat /tmp/jaccl_new/libjaccl.dylib" > "$TMP"
$S1 "mkdir -p /tmp/jaccl_new; cat > /tmp/jaccl_new/libjaccl.dylib" < "$TMP"
rm -f "$TMP"
for H in "$S1" "$S2"; do
  $H "cd $VENV_LIB && [ -f libjaccl.dylib.orig ] || cp -p libjaccl.dylib libjaccl.dylib.orig; cp /tmp/jaccl_new/libjaccl.dylib libjaccl.dylib.new && mv libjaccl.dylib.new libjaccl.dylib && shasum -a 256 libjaccl.dylib | cut -c1-16 && $PY -c 'import mlx.core as mx; print(\"import ok\", mx.distributed.is_available())'"
done
echo "installed. Enable per lane with MLX_JACCL_V2_OPT=7 (1 persistent assembly buffer, 2 header-only re-arm zeroing, 4 multi-threaded copy/reduce); start_cluster.sh forwards it."
