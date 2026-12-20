#!/bin/zsh
set -eu -o pipefail
o=../../neoblender-renderer/integrated/r13
target=.integrate/directional13
rev=d4b69a442f04b012b2b04eb5f411d219305547f7
test "$(git branch --show-current)" = explore/renderer-integrated
# Untracked, isolated build. Never substitute this program for the R13 timer.
test ! -e "$target"
mkdir "$target"
git archive "$rev" Cargo.toml Cargo.lock crates | tar -xf - -C "$target"
patch -s -p1 -d "$target" < "$o/directional/directional.patch"
metal=crates/neoblender-render/src/metal_pt.metal
test "$(shasum -a 256 "$target/$metal"|cut -d' ' -f1)" = 6c7bcb72a04fde1611f92bff0b611bd3647288fb0e9b3c1d61960f781ba5f2bf
CARGO_TARGET_DIR="$PWD/$target/target" cargo build --manifest-path "$target/Cargo.toml" --release --locked --offline -p neoblender-render --features bench-linear --example gpu_bench -j3
../.nb-venv/bin/python3 .integrate/directional_test13.py
