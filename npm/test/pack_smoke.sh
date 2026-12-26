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
tgz="$(ls "$tmp"/neoblender-*.tgz)"
echo "packed $(basename "$tgz"): $(wc -c < "$tgz" | tr -d ' ') bytes, $(tar -tzf "$tgz" | wc -l | tr -d ' ') files"

tar -tzf "$tgz" > "$tmp/files"
for name in THIRD_PARTY_NOTICES.md docs/licenses/rattle/LICENSE docs/licenses/rattle/NOTICE; do
  grep -Fx "package/pkg/$name" "$tmp/files" >/dev/null
done
mkdir "$tmp/app" && cd "$tmp/app"
npm init -y >/dev/null
npm install --offline --no-audit --no-fund "$tgz" >/dev/null
cp "$root/examples/02_studio_product_turntable.nb" scene.hb

npx --offline neoblender --version
npx --offline neoblender eval scene.hb --lint --out a.glb --render quad.png --filmstrip film.png --draw a.svg \
  --pathtrace pt.png -W 160 -H 120 | grep -E '^(EXPORT|STUDIO|FILMSTRIP|PATHTRACE|SVG|DONE)'
npx --offline neoblender eval - --out b.glb < "$root/examples/04_architectural_pavilion.nb" | grep '^EXPORT'
npx --offline neoblender skill | grep -q '^name: neoblender' && echo "skill: ok"
if npx --offline neoblender eval scene.hb --blend x.blend 2>/dev/null; then echo "--blend should fail in wasm"; exit 1; fi
echo "native-only flag rejected: ok"

ln scene.hb linked.png
ln -s . current
if npx --offline neoblender eval scene.hb --out untouched.glb --render linked.png 2>issue; then exit 1; fi
grep -q 'path conflict' issue
cmp scene.hb "$root/examples/02_studio_product_turntable.nb"
if npx --offline neoblender eval scene.hb --out untouched.glb --render current/new/a.png --filmstrip new/a.png 2>issue; then exit 1; fi
grep -q 'path conflict' issue
mkdir folder.png
if npx --offline neoblender eval scene.hb --out untouched.glb --render folder.png 2>issue; then exit 1; fi
grep -q 'path conflict' issue
if npx --offline neoblender eval scene.hb --out untouched.glb --render current/untouched.glb/a.png 2>issue; then exit 1; fi
grep -q 'path conflict' issue
if npx --offline neoblender eval scene.hb --out new/a.glb --render new 2>issue; then exit 1; fi
grep -q 'path conflict' issue
test ! -e untouched.glb
test ! -e new
echo "input, output and directory conflicts rejected: ok"

printf '%s\n' 'part=cube(1)|mat("oak",tex="wood",scale=3)' > oak.nb
npx --offline neoblender eval oak.nb --out compact.glb >/dev/null
npx --offline neoblender eval oak.nb --out oak.glb --bake-materials 128 >/dev/null
test "$(wc -c < oak.glb)" -gt "$(wc -c < compact.glb)"
if npx --offline neoblender eval oak.nb --out bad.glb --bake-materials 63 2>/dev/null; then exit 1; fi
test ! -e bad.glb
echo "portable GLB maps and bounds: ok"

cat > use.mjs <<'EOF'
import { readFileSync } from 'node:fs';
import { agxProfile, setAgxLut, createTracer, evaluate, init, openLightMix, resolveSums, Scene, NeoBlenderError } from 'neoblender';
const src = readFileSync('scene.hb', 'utf8');
const r = await evaluate(src, { lint: true, glb: true, render: 'quad', svg: true, width: 160, height: 120 });
if (!(r.glb.length > 0 && r.render.length > 0 && r.svg.length > 0 && r.lint)) throw new Error('evaluate output missing');
await init();
const s = new Scene();
s.eval(src);
const preview = s.createPreview({ width: 32, height: 20 });
if (preview.advance() !== 1 || preview.rgba().length !== 32 * 20 * 4) throw new Error('preview pixels missing');
preview.free();
const guided = s.createPreview({ width: 32, height: 20, denoise: 'guided' });
if (guided.step(33) !== 607 || guided.partialPixels !== 33) throw new Error('partial sampling failed');
guided.advance(2);
if (guided.partialPixels !== 0) throw new Error('unfinished sample pass');
const pixels = guided.rgba();
guided.setDenoise(false);
guided.setDenoise('guided');
if (guided.samples !== 2 || !Buffer.from(pixels).equals(Buffer.from(guided.rgba()))) throw new Error('filter changed film');
guided.free();
const mix = s.captureLightMix({ width: 32, height: 20, samples: 2, glassSamples: 5, seed: 0 });
if (!mix.groups.includes('world') || mix.layer('world').length !== 1920 ||
    mix.rgba({ gains: { world: 0 } }).length !== 2560) throw new Error('light groups missing');
const loaded = openLightMix(mix.exr({ compression: 'zip' }));
if (loaded.settings.seed !== 0) throw new Error('lost capture seed');
if (loaded.settings.glassSamples !== 5 || loaded.settings.samples !== 2) throw new Error('lost glass budgets');
if (!Buffer.from(loaded.png()).equals(Buffer.from(mix.png()))) throw new Error('lost LightMix capture');
const base = loaded.png();
const id = setAgxLut('LUT_3D_SIZE 2\n' + '1 0 0\n'.repeat(8));
if (agxProfile() !== id || Buffer.from(base).equals(Buffer.from(loaded.png()))) throw new Error('AgX table missing');
if (setAgxLut(null) !== 'analytic' || !Buffer.from(base).equals(Buffer.from(loaded.png()))) throw new Error('AgX reset failed');
loaded.free();
mix.free();
const viewer = createTracer();
if (viewer.prepare(2) !== 0) throw new Error('empty viewer should have no triangles');
viewer.free();
const rgba = resolveSums(new Float32Array(9), { width: 1, height: 1, samples: 1, look: 'standard' });
if (rgba.join() !== '0,0,0,255') throw new Error('worker display output missing');
s.snapshot('a');
s.eval('extra = box(0.2,0.2,0.2) | ground() | move(2,0,0)', { reset: false });
const added = s.summary().object_count;
s.rollback('a');
let typed = false;
try { s.eval('bxo(1)'); } catch (e) { typed = e instanceof NeoBlenderError; }
console.log(`api (ESM): evaluate ok, objects ${s.summary().object_count} -> ${added} -> rollback ${s.summary().object_count}, typed error ${typed}`);
if (added !== s.summary().object_count + 1 || !typed) throw new Error('Scene API check failed');
s.free();
EOF
node use.mjs
if node -e 'process.exit(process.features.require_module ? 0 : 1)'; then
  node -e "require('neoblender').evaluate('a = box(1,1,1)', { glb: true }).then((r) => console.log('api (CommonJS require): glb', r.glb.length, 'bytes'))"
fi

if [ -n "$hb" ]; then
  "$hb" eval scene.hb --out native.glb >/dev/null
  cmp -s a.glb native.glb || { echo "FAIL: .glb differs from $hb (needs a --features portable-math build)"; exit 1; }
  "$hb" eval oak.nb --out native-oak.glb --bake-materials 128 >/dev/null
  cmp -s oak.glb native-oak.glb || { echo "FAIL: portable maps differ from $hb"; exit 1; }
  echo "glb byte-identical to $hb"
fi
echo "pack smoke test passed"
