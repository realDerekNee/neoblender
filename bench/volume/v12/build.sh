#!/bin/bash
set -euo pipefail
j="$PWD/../.nb-vol12"
name="$1"
out=$j/bin/$name
mkdir -p "$out"
export CARGO_TARGET_DIR="$j/cargo" CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
args=(--locked --offline --release -j 2 -p neoblender-render)
git rev-parse HEAD > "$out/rev"
LANG=C git diff -- crates | shasum -a 256 >> "$out/uncommitted"
git rev-parse HEAD:crates >"$out/crates"
if [[ "${2:-all}" == all ]]; then
cargo build "${args[@]}" --example volume_frames --example gpu_bench
for exe in volume_frames gpu_bench; do cp "$j/cargo/release/examples/$exe" "$out/"; done
fi
cargo test "${args[@]}" --lib --no-run --message-format=json > "$out/test-build.jsonl"
testexe="$(python3 -c 'import json,sys;print(next(t["executable"] for t in map(json.loads,sys.stdin) if t.get("executable") and t["target"]["name"]=="neoblender_render"))' <"$out/test-build.jsonl")"
cp "$testexe" "$out/test-core"
test "$(git rev-parse HEAD)" = "$(cat "$out/rev")"
LANG=C git diff -- crates | shasum -a 256 >> "$out/uncommitted"
(cd "$out"; shasum -a 256 test-core > hashes)
cat "$out/hashes"
