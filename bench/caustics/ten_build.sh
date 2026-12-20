#!/bin/bash
# Run from the dedicated integrated checkout. Use a new snapshot name
# for every source revision. This script never runs a renderer.
set -euo pipefail
label=${1:?provide b14 for an unmodified baseline or a fresh g14 label}
[[ $label == b14 || $label =~ ^g14[b-z][a-z0-9]*$ ]]
[[ $(basename "$PWD") == nb-caustics-final ]]
[[ $(git branch --show-current) == explore/integrated-glass-survival ]]
anchor=1458ecdc802da8571b0c753793793767eefe1b62
git diff --quiet "$anchor" -- Cargo.toml Cargo.lock bench/integrated bench/huge
t=target/$label
test ! -e "$t"
mkdir -p "$t"
git rev-parse "$anchor" >"$t/head.txt"
git diff "$anchor" -- crates/neoblender-render >"$t/change.diff"
if [[ $label == b14 ]]; then
    git diff --quiet "$anchor" -- crates
else
    test -s "$t/change.diff"
fi
bash bench/first_frame/build_mesh.sh
export CARGO_TARGET_DIR="$PWD/target/rc14"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 NEOBLENDER_DAEMON=0
cargo build --release --workspace --locked --offline -j3 \
    --features neoblender-render/huge-scenes,neoblender-render/bench-linear \
    --bins --example production --example gpu_bench --example volume_ir \
    --example volume_frames --example instanced --message-format=json \
    >"$t/compile.jsonl" 2>"$t/build.log"
cp "$CARGO_TARGET_DIR/release/neoblender" "$CARGO_TARGET_DIR"/release/examples/{production,gpu_bench,volume_ir,volume_frames,instanced} target/release/libnbmesh.dylib "$t/"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=bench/integrated ../.nb-venv/bin/python3 - "$t" <<'PY'
from pathlib import Path
import sys
import json
import release_policy as rules
dest=Path(sys.argv[1])
with (dest/'compile.jsonl').open() as f:
    features={i["target"]["name"]:i["features"] for i in map(json.loads,f)
              if i.get("reason")=="compiler-artifact" and i["target"]["name"] in rules.ARTIFACTS|{"neoblender"}}
rules.require_build(features)
(dest/'features.json').write_text(json.dumps(features,indent=2)+'\n')
PY
shasum -a 256 "$t"/{gpu_bench,instanced,change.diff}
