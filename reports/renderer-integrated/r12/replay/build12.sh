#!/bin/zsh
set -eu
root=$PWD
o=../../neoblender-renderer/integrated/r12
z="$o"
p="$PWD/../.nb-venv/bin/python3"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4
test "$(git rev-parse HEAD)" = "$(cat "$z/revision.txt")"
test "$(wc -l < "$z/r7-mapping.csv"|tr -d ' ')" = 5
test "$(git branch --show-current)" = explore/renderer-integrated
date
if [[ ! -d .integrate/r7-r12/crates ]]; then
 mkdir -p .integrate/r7-r12/crates/neoblender-render
 cp -cR crates/neoblender-render/src .integrate/r7-r12/crates/neoblender-render/
fi
(cd .integrate/r7-r12; "$p" -m unittest discover -s bench/physics -p 'test_*.py') >"$z/python-audit-native.log" 2>&1 || { tail -16 "$z/python-audit-native.log";exit 1; }
cargo check --offline --release --workspace --all-targets -j4 > "$z/check-final.log" 2>&1 || { tail -25 "$z/check-final.log"; exit 1; }
date
mkdir -p target/intbin12
cargo build --offline --release -j4 -p neoblender-render -p neoblender-cli --bin neoblender --example gpu_bench --example production --example volume_ir --example volume_frames > "$z/build.log" 2>&1 || { tail -25 "$z/build.log"; exit 1; }
cp -cf target/release/neoblender target/release/examples/{gpu_bench,production,volume_ir,volume_frames} target/intbin12/
shasum -a 256 target/intbin12/* > "$z/executables.sha256"
date
"$p" .integrate/r7gate12.py build cpu > "$z/cpu.log" 2>&1 || { tail -19 "$z/cpu.log"; exit 1; }
date
# Restore the full workspace manifests for the examples on a disposable probe export.
w="$PWD/.integrate/r7-r12/.audit"
for f in Cargo.toml Cargo.lock crates/neoblender-render/Cargo.toml;do
 git show "HEAD:$f" > "$w/src/$f"
done
if [[ -e "$w/src/crates/neoblender-render/src/bin/physics_probe.rs" ]];then
 mv "$w/src/crates/neoblender-render/src/bin/physics_probe.rs" "$w/physics-probe12.rs"
fi
( cd "$w/src"; CARGO_TARGET_DIR=$w/target CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_OPT_LEVEL=2 cargo build --offline --release -j 4 -p neoblender-render --example gpu_bench --example production --example volume_frames ) >"$z/probe-build.log" 2>&1 || { tail -25 "$z/probe-build.log";exit 1; }
date
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo test --offline --release --workspace --no-run -j4 >"$z/no-run.log" 2>&1 || { tail -36 "$z/no-run.log";exit 1; }
date
export NB_PHYSICS_REFERENCE=1
cargo test --offline --release -p neoblender-render --lib physics_reference_tests -- --ignored --nocapture --test-threads=1 > "$z/strict.log" 2>&1 || { tail -27 "$z/strict.log";exit 1; }
unset NB_PHYSICS_REFERENCE
cargo test --offline --release -p neoblender-render --lib r7_ -- --test-threads=1 > "$z/transport.log" 2>&1 || { tail -21 "$z/transport.log";exit 1; }
cargo test --offline --release -p neoblender-render --lib furnace -- --test-threads=1 > "$z/furnace.log" 2>&1 || { tail -21 "$z/furnace.log";exit 1; }
shasum -a 256 -c "$z/executables.sha256"
shasum -a 256 .integrate/r7-r12/.audit/integrated12 .integrate/r7-r12/.audit/target/release/examples/{gpu_bench,production,volume_frames} > "$z/probes.sha256"
date
touch "$z/ready"
