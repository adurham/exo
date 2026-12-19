#!/bin/bash
# build.sh [OUT_DIR=.]  -- build residency_counter.dylib (+ the test program) for arm64 macOS. Run on a Mac Studio from this directory.
set -eu
OUT=${1:-.}
HERE="$(cd "$(dirname "$0")" && pwd)"
clang -arch arm64 -O2 -dynamiclib -framework Foundation -o "$OUT/residency_counter.dylib" "$HERE/residency_counter.m"
clang -arch arm64 -fobjc-arc -framework Metal -framework Foundation -o "$OUT/test_residency_counter" "$HERE/test_residency_counter.m"
shasum -a 256 "$OUT/residency_counter.dylib"
