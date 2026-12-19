#!/bin/sh
# Build the stock renderer locally. Only the benchmark harness crosses the boundary.
set -eu
r=.experiment/r9
f=crates/neoblender-cli/examples/film.rs
mkdir -p "$r/stock"
git archive 01534e0 Cargo.toml Cargo.lock crates rustfmt.toml profiles neoblender_bridge SKILL.md interop/three | tar -xf - -C "$r/stock"
mkdir -p "$r/stock/$(dirname "$f")"
sed 's/#\[cfg(target_os = "macos")\]/#[cfg(any())]/g' "$f" > "$r/stock/$f"
cargo build --manifest-path "$r/stock/Cargo.toml" --offline --locked --release -p neoblender-cli --example film
cp "$r/stock/target/release/examples/film" "$r/original"
