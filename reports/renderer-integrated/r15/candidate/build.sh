#!/bin/zsh
set -euo pipefail
proof=../../neoblender-renderer/integrated/r15/candidate
w=.integrate/rr15
test "$(git branch --show-current)" = explore/renderer-integrated
test "$(cat "$proof/../freeze.txt")" = "$(git rev-parse 730e21b4)"
git apply --check "$proof/native-coverage.patch"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_TARGET_DIR="$PWD/$w/motion-r1/target"
test -d "$CARGO_TARGET_DIR"
for label in before after;do
    tmp="$PWD/$w/sheet-$label"
    test -f "$tmp/crates/neoblender-render/examples/sheet.rs"
    cmp "$tmp/crates/neoblender-render/examples/sheet.rs" "$proof/sheet.rs"
    # A new package fingerprint is required even if the archives carry the same commit time.
    touch "$tmp"/crates/neoblender-render/{build.rs,src/lib.rs,src/metal_pt.rs,src/metal_pt.metal,src/pathtracer.rs,src/pathtracer/transport.rs,examples/sheet.rs}
    cargo build --manifest-path "$tmp/Cargo.toml" --release --locked --offline -j2 -p neoblender-render --features huge-scenes,bench-linear --example sheet
    cp -c "$CARGO_TARGET_DIR/release/examples/sheet" "$w/test-tools/sheet-$label"
done
if cmp -s "$w"/test-tools/sheet-{before,after}; then echo 'expected distinct executables'; exit 1;fi
shasum -a 256 "$w"/test-tools/sheet-{before,after} "$w"/sheets/* "$proof/sheet.rs" "$proof/native-coverage.patch" > "$proof/manifest.sha256"
