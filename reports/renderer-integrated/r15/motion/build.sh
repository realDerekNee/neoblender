#!/bin/zsh
set -euo pipefail
rr=../../neoblender-renderer/integrated/r15
proof=$rr/motion
revision=$(cat "$rr/revision.txt")
test "$revision" = "$(git rev-parse 730e21b4)"
test "$(git branch --show-current)" = explore/renderer-integrated
tmp="$PWD/.integrate/rr15/motion-r1"
if [[ ! -d "$tmp" ]];then
    mkdir "$tmp"
    git archive "$revision" Cargo.toml Cargo.lock crates | tar -x -C "$tmp"
fi
mkdir -p "$tmp/crates/neoblender-render/src/bin"
cp "$proof/motion_r1.rs" "$tmp/crates/neoblender-render/src/bin/motion_r1.rs"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_TARGET_DIR=$tmp/target
cargo build --manifest-path "$tmp/Cargo.toml" --release --offline --locked -j2 -p neoblender-render --features huge-scenes,bench-linear --bin motion_r1
cp -c "$tmp/target/release/motion_r1" .integrate/rr15/test-tools/motion_r1
shasum -a256 "$proof/motion_r1.rs" "$proof/input.json" .integrate/rr15/test-tools/motion_r1 > "$proof/manifest.sha256"
