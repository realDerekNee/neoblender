#!/bin/sh
# Run only inside an extracted source kit. No Blender, scripts from projects, Metal device or tests are dispatched.
set -eu
cd "$(dirname "$0")/../.."
test "$(uname -s)" = Darwin
test "$(uname -m)" = arm64
test -f KIT.json
export CARGO_TARGET_DIR="$PWD/target"
export CARGO_PROFILE_RELEASE_LTO=false
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export NEOBLENDER_DAEMON=0
export PYTHONDONTWRITEBYTECODE=1
mkdir -p target/.host
export TMPDIR="$PWD/target/.host"
python3 -B bench/unified/run.py plan
python3 -B -c 'import sys;sys.path.insert(0,"bench/unified");import run;print(run.source_tree())'
# Do not carry over a prebuilt shader from a different Mac or SDK.
NB_STILL_BUILD_KEY=$(python3 -B bench/unified/still_build.py)
export NB_STILL_BUILD_KEY
cargo build -j4 --locked --release --workspace --bins \
  --features neoblender-render/huge-scenes,neoblender-render/bench-linear,neoblender-render/still-metallib,neoblender-render/bench-oidn-commands \
  --example physics_audit --example production --example gpu_bench --example volume_ir --example volume_frames --example instanced
sh bench/first_frame/build_mesh.sh
sh bench/huge/build_planes.sh
python3 -B -m unittest discover -s bench/unified -p 'test_*.py'
python3 -B bench/unified/audit.py "target/.host/probe-$$"
python3 -B bench/unified/run.py stamp
python3 -B bench/unified/run.py verify
