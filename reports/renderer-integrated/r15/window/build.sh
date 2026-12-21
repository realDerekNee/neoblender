#!/bin/zsh
set -euo pipefail
p=../../neoblender-renderer/integrated/r15/window
w=.integrate/rr15
rev=$(cat "$p/../revision.txt")
test "$rev" = "$(git rev-parse 730e21b4)"
test "$(git branch --show-current)" = explore/renderer-integrated
root="$PWD/$w/motion-r1"
name=crates/neoblender-render/src/lib.rs
git show "$rev:$name" |cmp - "$root/$name"
dest="$root/crates/neoblender-render/src/bin/test_window.rs"
{
    echo 'use neoblender_ir::{Aabb,Camera,EnvPreset,EvaluatedFrame,Light,LightKind,Material,ProceduralTex,Scene,SceneObject,Transform,TriMesh,Vec3};'
    echo 'use std::collections::BTreeMap;'
    sed -n '104,359p' "$root/$name"
    cat "$p/probe.rs"
} > "$dest"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_TARGET_DIR="$root/target"
cargo build --manifest-path "$root/Cargo.toml" --release --offline --locked -j2 -p neoblender-render --features huge-scenes,bench-linear --bin test_window
cp -c "$root/target/release/test_window" "$w/test-tools/test_window"
shasum -a 256 "$p/probe.rs" "$w/test-tools/test_window" "$name" > "$p/manifest.sha256"
