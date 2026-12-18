#!/bin/bash
# Run at repo root. The archived checkout gets ONLY the shared benchmark driver.
set -euo pipefail
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
root="$PWD"
mkdir -p .experiment
src="$(mktemp -d .experiment/baseline.XXXXXXXX)"
git archive 11d87b0ca85cdd4fd11d2566b9e746c484f73e3a -- crates Cargo.lock Cargo.toml rustfmt.toml README.md SKILL.md | tar -x -C "$src"
cp crates/neoblender-render/examples/shot_bench.rs "$src/crates/neoblender-render/examples/"
(
    cd "$src"
    cargo build --locked --release -p neoblender-render --example shot_bench
    cp target/release/examples/shot_bench "$root/.experiment/stock-v1"
)
cargo build --locked --release -p neoblender-render --example shot_bench
