#!/bin/sh
# Preserve the exact original RGBA even when duplicate-frame QA blocks delivery.
set -eu
r=.experiment/r9
f=crates/neoblender-cli/examples/film.rs
mkdir -p "$r/diagnostic"
sed 's/assert!(previous != img.rgba, "duplicate source frame {i}");/if previous == img.rgba { eprintln!("duplicate source frame {i}"); }/' "$r/stock/$f" > "$r/stock/${f%film.rs}evidence.rs"
cargo build --manifest-path "$r/stock/Cargo.toml" --offline --locked --release -p neoblender-cli --example evidence
cp "$r/stock/target/release/examples/evidence" "$r/diagnostic/original"
diff -u "$r/stock/$f" "$r/stock/${f%film.rs}evidence.rs" || test "$?" = 1
