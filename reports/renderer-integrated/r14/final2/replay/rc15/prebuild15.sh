#!/bin/zsh
set -eu -o pipefail
w=.integrate/rc15
o=../../neoblender-renderer/integrated/r14/final2
tag="$1"
export CARGO_TARGET_DIR=$PWD/$w/build CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 NEOBLENDER_DAEMON=0
features=neoblender-render/huge-scenes,neoblender-render/bench-linear
args=(--release --workspace --locked --offline -j3 --features "$features")
cargo test "${args[@]}" --no-run --message-format=json > "$w"/all-tests.jsonl 2>"$o"/no-run-$tag.log
../.nb-venv/bin/python3 - "$w/all-tests.jsonl" "$o" <<'PY'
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
