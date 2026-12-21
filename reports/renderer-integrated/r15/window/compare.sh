#!/bin/zsh
set -euo pipefail
rr=../../neoblender-renderer/integrated/r15
w=.integrate/rr15
r=$rr/window
test "$(git branch --show-current)" = explore/renderer-integrated
if [[ ! -d "$w/crop-cpu" ]];then ../.nb-venv/bin/python3 -B "$r/isolate.py";fi
git apply --check "$r/intrinsic-energy.patch"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_TARGET_DIR="$PWD/$w/motion-r1/target"
cargo build --manifest-path "$w/crop-cpu/Cargo.toml" --release --offline --locked -j2 -p neoblender-render --features huge-scenes,bench-linear --bin crop_cpu
cp -c "$CARGO_TARGET_DIR/release/crop_cpu" "$w/test-tools/crop_cpu"
shasum -a 256 "$r/intrinsic-energy.patch" "$w/test-tools/crop_cpu" "$w/crop-cpu/crates/neoblender-render/src/pathtracer.rs" > "$r/cpu.sha256"
mkdir "$r/isolated"
env -i HOME="$HOME" PATH="$PATH" NB_BENCH_LINEAR=1 RAYON_NUM_THREADS=3 "$w/test-tools/crop_cpu" "$r/isolated"
shasum -a 256 "$r/isolated/"* > "$r/outputs.sha256"
