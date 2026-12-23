#!/bin/bash
# Copy only the archived sources. No checkout and no change to the caustics worktree.
set -euo pipefail
src=target/single/source-ring
test ! -e "$src"
mkdir -p "$src" target/single/ring
git archive 17f802c Cargo.toml Cargo.lock crates | tar -x -C "$src"
r=crates/neoblender-render
for f in metal_pt.rs metal_still.rs metal_pt.metal oidn.rs lightmix.rs; do
    git show "fdc556b:$r/src/$f" > "$src/$r/src/$f"
done
git diff 2665ccf fdc556b -- "$r/src/pathtracer.rs" | git apply --directory="$src" -
git show fdc556b:bench/caustics/crop.rs > "$src/$r/examples/core_bench.rs"
git show fdc556b:bench/caustics/ring.nb > target/single/ring/ring.nb
python3 bench/core/ring_probe.py "$src"
cargo build --offline --release --manifest-path "$src/Cargo.toml" --target-dir target/single/build \
    -p neoblender-render --example core_bench
cp target/single/build/release/examples/core_bench target/single/ring/
