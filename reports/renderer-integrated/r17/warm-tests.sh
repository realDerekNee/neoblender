#!/bin/zsh
set -euo pipefail
w=$PWD/.integrate/rr17
o=$PWD/../../neoblender-renderer/integrated/r17/qa
mkdir -p "$o"
py=$PWD/../.nb-venv/bin/python3
test "$(cat "$w/current")" = "$(tail -1 "$o/../stages.csv"|cut -d, -f3)"
export CARGO_TARGET_DIR=$w/cargo CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 NEOBLENDER_DAEMON=0
cd "$w/src"
cargo test --release --workspace --features neoblender-render/huge-scenes,neoblender-render/bench-linear --locked --offline -j3 --no-run --message-format=json > "$w"/all-tests.jsonl 2>"$o"/no-run.log
"$py" - "$w/all-tests.jsonl" "$o" <<'PY'
from pathlib import Path
import json,sys
out=Path(sys.argv[2])
for line in open(sys.argv[1]):
 r=json.loads(line)
 if r.get('executable') and r.get('profile',{}).get('test'):
  name=r['target']['name']
  if name in ('neoblender_render','neoblender_cli','neoblender_wasm'):(out/(name.split('_')[-1]+'.path')).write_text(r['executable']+'\n')
assert (out/'render.path').exists()
(out/'ready').touch()
PY
