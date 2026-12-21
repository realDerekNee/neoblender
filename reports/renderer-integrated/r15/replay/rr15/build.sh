#!/bin/zsh
set -eu -o pipefail
z=../../neoblender-renderer/integrated/r15
w=.integrate/rr15
test "$(git branch --show-current)" = explore/renderer-integrated
git diff --quiet "$(cat "$z/base.txt")" HEAD -- Cargo.toml Cargo.lock crates
test ! -e target/r15bench
export CARGO_TARGET_DIR=$PWD/$w/build CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 NEOBLENDER_DAEMON=0
features=neoblender-render/huge-scenes,neoblender-render/bench-linear
args=(--release --workspace --locked --offline -j3 --features "$features")
cargo build "${args[@]}" --bins --example production --example gpu_bench --example volume_ir --example volume_frames --example instanced --message-format=json > "$w"/compile.jsonl 2> "$z"/build.log || { tail -4 "$z"/build.log; grep 'compiler-message' "$w"/compile.jsonl|tail -2|cut -c1-310; exit 1; }
mkdir target/r15bench
cp "$CARGO_TARGET_DIR/release/neoblender" "$CARGO_TARGET_DIR"/release/examples/{production,gpu_bench,volume_ir,volume_frames,instanced} target/r15bench/
cp target/release/libnbmesh.dylib target/r15bench/
shasum -a256 target/r15bench/* >"$z"/bench.sha256
../.nb-venv/bin/python3 - "$w/compile.jsonl" > "$z/features.json" <<'PY'
import sys,json
objects=[json.loads(x) for x in open(sys.argv[1])]
result={r['target']['name']:r['features'] for r in objects if r.get('reason')=='compiler-artifact' and r['target']['name'] in ['neoblender_render','production','instanced','gpu_bench','volume_ir','volume_frames','neoblender']}
print(json.dumps(result,indent=2))
assert 'neoblender' in result and 'neoblender_render' in result and all(set(['huge-scenes','bench-linear'])<=set(f) for k,f in result.items() if k!='neoblender')
PY
date
cargo test "${args[@]}" --no-run --message-format=json > "$w"/all-tests.jsonl 2>"$z"/no-run.log
../.nb-venv/bin/python3 - "$w/all-tests.jsonl" "$z" <<'PY'
from pathlib import Path
import json,sys
out=Path(sys.argv[2])
for line in open(sys.argv[1]):
 r=json.loads(line)
 if r.get('executable') and r.get('profile',{}).get('test'):
  name=r['target']['name']
  if name in ('neoblender_render','neoblender_cli','neoblender_wasm'):(out/(name.split('_')[-1]+'.path')).write_text(r['executable']+'\n')
assert (out/'render.path').exists()
PY
render=$(cat "$z/render.path")
for pair in furnace:furnace physics_reference_tests:strict r7_:transport r8_:light-tests material_nodes:node-tests;do
 name="${pair%:*}"; tag="${pair#*:}"
 if [[ "$tag" == strict ]];then NB_PHYSICS_REFERENCE=1 "$render" "$name" --ignored --nocapture --test-threads=1 > "$z/$tag.log" 2>&1
 else "$render" "$name" --test-threads=1 > "$z/$tag.log" 2>&1;fi
done
date
touch "$z/ready"
