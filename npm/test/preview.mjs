// A fixed animation frame should refine to exactly the same output at each
// checkpoint. Resolving an image must never change the next samples.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { features, init, NeoBlenderError, Scene } from '../index.js';

await init();
const source = new URL('../../examples/02_studio_product_turntable.nb', import.meta.url);
const scene = new Scene();
if (!features().includes('pathtrace')) {
  assert.throws(() => scene.createPreview(), /does not include path tracing/);
  scene.free();
  console.log('Preview feature gating passed');
  process.exit(0);
}
const script = readFileSync(source, 'utf8') + '\nlook("cinema")';
scene.eval(script);
const size = { width: 43, height: 27, frame: 26.125 };
for (const bad of [{ width: 0 }, { height: -1 }, { frame: NaN }, { seed: 2 ** 32 },
  { width: 0xFFFFFFFF, height: 0xFFFFFFFF }, { maxBounces: 1.5 }, { denoise: 1 }]) {
  assert.throws(() => scene.createPreview({ ...size, ...bad }));
}
for (const denoise of [false, true]) {
  const opts = { ...size, denoise };
  const p = scene.createPreview(opts);
  try {
    assert.equal(p.samples, 0);
    assert.throws(() => p.rgba(), /advance/);
    assert.throws(() => p.advance(0), RangeError);
    assert.throws(() => p.advance(-1), RangeError);
    for (const samples of [1, 3, 4, 8]) {
      assert.equal(p.advance(samples - p.samples), samples);
      assert.equal(p.samples, samples);
      const png = p.png();
      assert.deepEqual(png, scene.renderPathtrace({ ...opts, samples }).png);
      const plain = p.rgba();
      assert.equal(plain.length, size.width * size.height * 4);
      const display = { look: 'standard', exposure: -0.75 };
      assert.notDeepEqual(p.rgba(display), plain);
      assert.deepEqual(p.png(display), scene.renderPathtrace({ ...opts, samples, ...display }).png);
      assert.deepEqual(p.png(), png);
      assert.equal(p.samples, samples);
    }
    assert.throws(() => p.advance(0xFFFFFFFF), /overflow/);
    assert.throws(() => p.png({ exposure: NaN }), /finite/);
    assert.throws(() => p.rgba({ look: 'unknown' }), NeoBlenderError);
    assert.equal(p.samples, 8);
  } finally {
    p.free();
    p.free();
  }
  assert.throws(() => p.advance(), /freed/);
}
const snapshot = scene.createPreview(size);
const expected = scene.renderPathtrace({ ...size, denoise: false, samples: 3 }).png;
assert.equal(snapshot.advance(), 1);
scene.eval('x = box(1,2,3)');
scene.free();
assert.throws(() => scene.createPreview(size), /freed/);
assert.equal(snapshot.advance(2), 3);
assert.deepEqual(snapshot.png(), expected);
snapshot.free();
console.log('Preview snapshots and 16 progressive PNG comparisons passed');
