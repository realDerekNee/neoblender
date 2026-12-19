#!/bin/sh
# No changes to the stock renderer. Add a file sink to the common benchmark driver.
set -eu
r=.experiment/r10
f=crates/neoblender-cli/examples/film.rs
mkdir -p "$r/stock"
git archive 01534e0 Cargo.toml Cargo.lock crates rustfmt.toml profiles neoblender_bridge SKILL.md interop/three | tar -xf - -C "$r/stock"
mkdir -p "$r/stock/$(dirname "$f")"
git show b3c244c:"$f" | sed 's/#\[cfg(target_os = "macos")\]/#[cfg(any())]/g' > "$r/stock/$f"
python3 reports/video-10x/round10/sink.py "$r/stock/$f"
cargo build --manifest-path "$r/stock/Cargo.toml" --offline --locked --release -p neoblender-cli --example film
cp "$r/stock/target/release/examples/film" "$r/original"
