#!/usr/bin/env bash
# Install smoke test: `npm pack` this package, install the tarball into an empty project (offline, it has no
# dependencies) and run the CLI and the library API from there, as a user would. Nothing is published.
#   npm/test/pack_smoke.sh [--hb path/to/portable-math hb]   # with --hb, also checks the .glb is byte-identical
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
root="$(cd "$here/.." && pwd)"
hb=""
[ "${1:-}" = "--hb" ] && hb="$2"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/hb-pack-smoke.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

(cd "$here" && npm pack --silent --pack-destination "$tmp" >/dev/null)
tgz="$(ls "$tmp"/hyperblend-*.tgz)"
echo "packed $(basename "$tgz"): $(wc -c < "$tgz" | tr -d ' ') bytes, $(tar -tzf "$tgz" | wc -l | tr -d ' ') files"

mkdir "$tmp/app" && cd "$tmp/app"
npm init -y >/dev/null
npm install --offline --no-audit --no-fund "$tgz" >/dev/null
cp "$root/examples/02_studio_product_turntable.hb" scene.hb

npx --offline hyperblend --version
npx --offline hyperblend eval scene.hb --lint --out a.glb --render quad.png --filmstrip film.png --draw a.svg \
  --pathtrace pt.png -W 160 -H 120 | grep -E '^(EXPORT|STUDIO|FILMSTRIP|PATHTRACE|SVG|DONE)'
npx --offline hyperblend eval - --out b.glb < "$root/examples/04_architectural_pavilion.hb" | grep '^EXPORT'
npx --offline hyperblend skill | grep -q '^name: hyperblend' && echo "skill: ok"
if npx --offline hyperblend eval scene.hb --blend x.blend 2>/dev/null; then echo "--blend should fail in wasm"; exit 1; fi
echo "native-only flag rejected: ok"

cat > use.mjs <<'EOF'
import { readFileSync } from 'node:fs';
import { evaluate, init, Scene, HyperBlendError } from 'hyperblend';
const src = readFileSync('scene.hb', 'utf8');
const r = await evaluate(src, { lint: true, glb: true, render: 'quad', svg: true, width: 160, height: 120 });
if (!(r.glb.length > 0 && r.render.length > 0 && r.svg.length > 0 && r.lint)) throw new Error('evaluate output missing');
await init();
const s = new Scene();
s.eval(src);
s.snapshot('a');
s.eval('extra = box(0.2,0.2,0.2) | ground() | move(2,0,0)', { reset: false });
const added = s.summary().object_count;
s.rollback('a');
let typed = false;
try { s.eval('bxo(1)'); } catch (e) { typed = e instanceof HyperBlendError; }
console.log(`api (ESM): evaluate ok, objects ${s.summary().object_count} -> ${added} -> rollback ${s.summary().object_count}, typed error ${typed}`);
if (added !== s.summary().object_count + 1 || !typed) throw new Error('Scene API check failed');
s.free();
EOF
node use.mjs
node -e "require('hyperblend').evaluate('a = box(1,1,1)', { glb: true }).then((r) => console.log('api (CommonJS require): glb', r.glb.length, 'bytes'))"

if [ -n "$hb" ]; then
  "$hb" eval scene.hb --out native.glb >/dev/null
  cmp -s a.glb native.glb || { echo "FAIL: .glb differs from $hb (needs a --features portable-math build)"; exit 1; }
  echo "glb byte-identical to $hb"
fi
echo "pack smoke test passed"
