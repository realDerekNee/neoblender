#!/bin/sh
set -eu
cargo fmt --all -- --check
cargo clippy --offline --locked -j 2 --workspace --all-targets -- -A clippy::all -D clippy::correctness -D clippy::suspicious -D warnings
cargo test --offline --locked -j 2 -p neoblender-render --lib pathtracer::volume
cargo test --offline --locked -j 2 -p neoblender-render --lib metal_still::
cargo test --offline --locked -j 2 -p neoblender-kernel --lib smoke::
cargo test --offline --locked -j 2 -p neoblender-dsl --test fog
