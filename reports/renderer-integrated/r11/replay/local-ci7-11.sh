set -eu
export HB_DEVICE=cpu NB_DEVICE=cpu RAYON_NUM_THREADS=2 NEOBLENDER_DAEMON=0
out=$PWD/target/ci-check7-11
mkdir -p "$out"
cli=$PWD/target/intbin11r7/neoblender
"$cli" bpy examples/05_bpy_compat.py --native-only --out "$out/native.glb"
for src in examples/01_precision_flange.nb examples/02_studio_product_turntable.nb examples/03_robot_arm_ik.nb examples/04_architectural_pavilion.nb; do
  "$cli" eval "$src" --lint
done
(cd interop/three && npm test)
"$cli" three import 'interop/three/fixtures/index.html?case=product&variant=0' --out "$out/three-capture.json" --width 160 --height 120 --frames 2 --json > "$out/import.json"
"$cli" render "$out/three-capture.json" --pathtrace "$out/three-preview.png" --samples 2 --device cpu --out "$out/three-scene.glb" --json > "$out/render.json"
"$cli" three export "$out/three-capture.json" --out "$out/three-viewer" --json > "$out/export.json"
test -s "$out/three-viewer/scene.glb"
python3 - <<'PY'
import json,pathlib
for name in ('import','render','export'):
 r=json.loads(pathlib.Path(f'target/ci-check7-11/{name}.json').read_text())
 assert r['schema']=='neoblender-cli-v1' and r['ok'] and r['artifacts']
 for a in r['artifacts']:
  assert pathlib.Path(a['path']).stat().st_size==a['bytes']>0
print('Three.js CLI roundtrip passed')
PY
if [[ -n "${INTEGRATED_LOCK_OWNER:-}" ]];then
  unset HB_DEVICE NB_DEVICE
  ../.nb-venv/bin/python3 .integrate/cloth-micro7-11.py r7 > ../../neoblender-renderer/integrated/r11/post-r7/cloth-micro.log 2>&1
  ../.nb-venv/bin/python3 .integrate/window-check7-11.py
fi
