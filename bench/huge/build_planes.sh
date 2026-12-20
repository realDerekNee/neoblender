#!/bin/sh
# Optional shared library for the project CPU compositor. Run from the repo root.
set -eu
mkdir -p target/release
clang -std=c11 -O3 -ffp-contract=off -fblocks -Wall -Wextra -Werror -dynamiclib \
  bench/huge/film_planes.c -o target/release/libnbplanes.dylib
