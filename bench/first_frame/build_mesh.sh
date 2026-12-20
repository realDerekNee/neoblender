#!/bin/sh
# Run from the repository root. No Blender, Metal or scene data required.
set -eu
mkdir -p target/release
clang -std=c11 -O3 -ffp-contract=off -fblocks -Wall -Wextra -Werror -dynamiclib \
  bench/first_frame/bulk_mesh.c -o target/release/libnbmesh.dylib
clang -std=c11 -O3 -fblocks -Wall -Wextra -Werror -dynamiclib \
  bench/first_frame/source_stream.c -lz -o target/release/libnbsource.dylib
