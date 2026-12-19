#!/bin/bash
# build.sh OUTDIR [PATCH.py ...] -- build libjaccl.dylib from a scratch copy of the Studio's jaccl sources with the given patch scripts applied (JACCL_ROOT = the scratch jaccl/ dir).
# Why a scratch copy: start_cluster.sh rsyncs the canonical checkout over ~/repos/exo (rsync -a --delete) at EVERY lane launch, so edits inside it vanish within minutes.
# Flags are the ones of the venv's own build (CMakeFiles/jaccl.dir/flags.make + link.txt). Output: OUTDIR/libjaccl.dylib
set -e
OUT="$1"; shift
SRC=$HOME/repos/exo/mlx/mlx/distributed/jaccl/lib
JSON=$HOME/repos/exo/mlx/build/temp.macosx-26.0-arm64-cpython-313/mlx.core/_deps/json-src/single_include/nlohmann
rm -rf "$OUT"; mkdir -p "$OUT"
cp -R "$SRC" "$OUT/lib"
for P in "$@"; do JACCL_ROOT="$OUT/lib/jaccl/" /usr/bin/python3 "$P"; done
cd "$OUT"
FLAGS="-O3 -DNDEBUG -std=gnu++20 -arch arm64 -mmacosx-version-min=27.0 -fPIC -DACCELERATE_NEW_LAPACK -DMLX_USE_ACCELERATE -Djaccl_EXPORTS -I$OUT/lib -I$JSON"
for f in tcp rdma mesh ring jaccl; do
  /usr/bin/c++ $FLAGS -c "$OUT/lib/jaccl/$f.cpp" -o "$OUT/$f.o" &
done
wait
/usr/bin/c++ -O3 -DNDEBUG -arch arm64 -mmacosx-version-min=27.0 -dynamiclib -Wl,-headerpad_max_install_names -o "$OUT/libjaccl.dylib" -install_name @rpath/libjaccl.dylib "$OUT"/tcp.o "$OUT"/rdma.o "$OUT"/mesh.o "$OUT"/ring.o "$OUT"/jaccl.o
ls -la "$OUT/libjaccl.dylib"
strings "$OUT/libjaccl.dylib" | grep -c "pre_us" || true
