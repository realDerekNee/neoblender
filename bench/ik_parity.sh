#!/usr/bin/env bash
# IK parity of a .nb scene against Blender's own IK solve.
#   bench/ik_parity.sh scene.nb out_dir [segments, e.g. 1-30,31-60]
# Needs a release build (neoblender + examples/ik_pose_dump), NEOBLENDER_BLENDER, and numpy for $PYTHON.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
scene="$1"
out="$2"
segments="${3:-}"
blender="${NEOBLENDER_BLENDER:-blender}"
python="${PYTHON:-python3}"
mkdir -p "$out"
name="$(basename "$scene" .nb)"
# Unbaked rigs: Blender's IK constraint stays live in the exported .blend.
NEOBLENDER_LIVE_IK=1 "$here/target/release/neoblender" eval "$scene" --blend "$out/$name.blend" >"$out/$name.export.log" 2>&1
"$blender" -b "$out/$name.blend" --python "$here/bench/ik_parity.py" -- --out "$out/$name.blender.json" >"$out/$name.blender.log" 2>&1
"$here/target/release/examples/ik_pose_dump" "$scene" "$out/$name.neoblender.json" 2>/dev/null
args=("$out/$name.blender.json" "$out/$name.neoblender.json" --label "$name")
[ -n "$segments" ] && args+=(--segments "$segments")
"$python" "$here/bench/ik_compare.py" "${args[@]}"
