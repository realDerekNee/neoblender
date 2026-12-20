#!/bin/zsh
set -eu -o pipefail
o=../../neoblender-renderer/integrated/r13
a=.integrate/dirprobe13
test ! -e "$a"
mkdir -p "$a/.audit" "$o/directional/gate"
cp -R .integrate/r8-r13/bench "$a/"
cp -R .integrate/r8-r13/.audit/src "$a/.audit/"
cp .integrate/r8-r13/.audit/cornell-*.f32 "$a/.audit/"
s=crates/neoblender-render/src/metal_pt.metal
cmp "$s" "$a/.audit/src/$s"
cp ".integrate/directional13/$s" "$a/.audit/src/$s"
shasum -a256 -c "$o/directional/candidate.sha256"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_OPT_LEVEL=2 CARGO_TARGET_DIR="$PWD/$a/target"
cargo build --release --offline --manifest-path "$a/.audit/src/Cargo.toml" -p neoblender-render --bin physics_probe -j2
cp "$a/target/release/physics_probe" "$a/.audit/dirprobe13"
echo "$(cat "$o/revision.txt")+directional" > "$a/.audit/dirprobe13.sha"
cp "$a/.audit/dirprobe13.sha" "$o/directional/gate/revision.txt"
../.nb-venv/bin/python3 .integrate/dir_gate13.py cpu > "$o/directional/gate/cpu.log" 2>&1
shasum -a256 "$a/.audit/dirprobe13" "$a/.audit/src/$s" .integrate/dir_gate13.py > "$o/directional/probe.sha256"
