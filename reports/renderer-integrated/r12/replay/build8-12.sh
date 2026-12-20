#!/bin/zsh
set -eu
d=../../neoblender-renderer
o=$d/integrated/r12
z=$o/post-r8
p=$PWD/../.nb-venv/bin/python3
test "$(git branch --show-current)" = explore/renderer-integrated
test "$(git status --porcelain)" = ""
test "$(git rev-parse HEAD)" = "$(cat "$z/revision.txt")"
test "$(git branch --show-current)" = explore/renderer-integrated
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4
function check_cpu {
  export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
  cargo test --offline --release -j3 -p neoblender-render --lib furnace -- --test-threads=1 > "$z/furnace.log" 2>&1
  NB_PHYSICS_REFERENCE=1 cargo test --offline --release -j3 -p neoblender-render --lib physics_reference_tests -- --ignored --nocapture --test-threads=1 > "$z/strict.log" 2>&1
  cargo test --offline --release -j3 -p neoblender-render --lib r7_ -- --test-threads=1 > "$z/transport.log" 2>&1
  cargo test --offline --release -j3 -p neoblender-render --lib r8_ -- --test-threads=1 > "$z/light-tests.log" 2>&1
  cargo check --offline --all-targets --workspace -j3 > "$z/check.log" 2>&1
  cargo test --offline --release --workspace --no-run -j3 > "$z/no-run.log" 2>&1
}
function native_gate {
  "$p" .integrate/r8gate12.py build cpu >"$z/cpu.log" 2>&1
}
check_cpu &
one=$!
native_gate &
two=$!
status1=0
status2=0
while kill -0 "$one" 2>/dev/null || kill -0 "$two" 2>/dev/null; do sleep 2; done
wait "$one" || status1=$?
wait "$two" || status2=$?
for f in "$z"/{furnace,strict,transport,check,no-run,cpu}.log;do [[ ! -f $f ]] || tail -4 "$f";done
if ((status1+status2));then exit 1;fi
shasum -a256 .integrate/r8-r12/.audit/integrated12 >"$z/native.sha256"
test "$(git rev-parse HEAD)" = "$(cat "$z/revision.txt")"
date >"$z/ready"
