// Standalone JS API and lifetime tests. No native renderer or GPU required.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { features, init, openLightMix, Scene } from '../index.js';

await init();
const scene = new Scene();
if (!features().includes('pathtrace')) {
  assert.equal(features().includes('glass-samples'), false);
  assert.throws(() => scene.renderPathtrace({ samples: 1, glassSamples: 2 }), /path tracer/);
  assert.throws(() => scene.captureLightMix({ samples: 1, glassSamples: 2 }), /does not include path tracing/);
  assert.throws(() => scene.captureLightMix(), /does not include path tracing/);
  assert.throws(() => openLightMix(new Uint8Array()), /does not include path tracing/);
  scene.free();
  console.log('LightMix feature gating passed');
  process.exit(0);
}
const source = new URL('../../examples/02_studio_product_turntable.nb', import.meta.url);
const script = readFileSync(source, 'utf8') + '\nlook("cinema")';
const size = { width: 41, height: 23, frame: 17.25, samples: 4 };
scene.eval(script);
assert.ok(features().includes('glass-samples'));
for (const glassSamples of [null, false, '7', NaN, 0, 3, 4.1, Infinity, 2 ** 32]) {
  assert.throws(() => scene.renderPathtrace({ ...size, glassSamples }), RangeError);
  assert.throws(() => scene.captureLightMix({ ...size, glassSamples }), RangeError);
}
assert.throws(() => scene.createPreview({ ...size, glassSamples: 8 }), /glassSamples/);
for (const denoise of [false, true]) {
  const base = { ...size, denoise };
  const opts = { ...base, glassSamples: 9 };
  const ordinary = scene.renderPathtrace(base);
  const same = scene.renderPathtrace({ ...base, glassSamples: size.samples });
  assert.deepEqual(ordinary.png, same.png);
  assert.ok(!('requested_glass_spp' in same.stats));
  const focused = scene.renderPathtrace(opts);
  assert.equal(focused.stats.requested_spp, size.samples);
  assert.equal(focused.stats.requested_glass_spp, opts.glassSamples);
  assert.notDeepEqual(focused.png, ordinary.png);
  assert.notDeepEqual(focused.png, scene.renderPathtrace({ ...base, samples: 9 }).png);
  const mix = scene.captureLightMix(opts);
  const uniform = scene.captureLightMix({ ...base, glassSamples: size.samples });
  try {
    assert.ok(!('glassSamples' in uniform.settings));
    assert.equal(mix.settings.glassSamples, opts.glassSamples);
    assert.deepEqual(mix.png(), focused.png);
    for (const compression of ['none', 'zip']) {
      const reopened = openLightMix(mix.exr({ compression }));
      try {
        assert.deepEqual(reopened.settings, mix.settings);
        assert.deepEqual(reopened.png(), focused.png);
        assert.deepEqual(reopened.layer('key'), mix.layer('key'));
        assert.deepEqual(reopened.png({ gains: { key: 2 } }), mix.png({ gains: { key: 2 } }));
      } finally { reopened.free(); }
    }
  } finally { mix.free(); uniform.free(); }
}
for (const bad of [{ width: 0 }, { height: -1 }, { samples: 2 ** 32 }, { frame: NaN },
  { width: 9000, height: 9000 }, { maxBounces: 1.5 }, { denoise: 'yes' }, { seed: null },
  { aliases: { none: 'foo' } }, { aliases: { key: 'world' } }, { aliases: { key: undefined } }, { aliases: [] }]) {
  assert.throws(() => scene.captureLightMix({ ...size, ...bad }));
}
for (const denoise of [false, true]) {
  const opts = { ...size, denoise };
  const mix = scene.captureLightMix(opts);
  const grouped = scene.captureLightMix({ ...opts, aliases: { key: 'both', fill: 'both' } });
  try {
    assert.deepEqual(mix.groups, ['emissive', 'fill', 'key', 'rim', 'world']);
    assert.deepEqual(grouped.groups, ['both', 'emissive', 'rim', 'world']);
    mix.groups.length = 0;
    assert.equal(mix.groups.length, 5);
    const all = mix.png();
    assert.deepEqual(all, scene.renderPathtrace(opts).png);
    assert.deepEqual(all, grouped.png());
    const key = mix.layer('key'), fill = mix.layer('fill'), both = grouped.layer('both');
    assert(key instanceof Float32Array);
    assert.equal(key.length, size.width * size.height * 3);
    assert(key.some(x => x > 0));
    for (let i = 0; i < both.length; i++) {
      assert(Math.abs(both[i] - key[i] - fill[i]) < 2e-5 * (1 + both[i]));
    }
    key.fill(-1);
    assert(mix.layer('key').some(x => x > 0));
    assert.throws(() => grouped.layer('key'), /unknown light group/);
    const gains = { key: [1, 0.55, 0.15], world: 0, fill: 0, rim: 1.8 };
    const edit = mix.rgba({ gains });
    assert.equal(edit.length, size.width * size.height * 4);
    assert.notDeepEqual(edit, mix.rgba());
    assert.notDeepEqual(edit, mix.rgba({ gains, look: 'neutral', exposure: -1 }));
    for (const bad of [true, [], null, new Map(), { absent: 1 }, { key: null }, { key: 1e90 },
      { rim: [] }, { key: -1 }, { rim: [1, 1] }, { rim: [1, , 0] }, { world: [0, '1', 0] },
      { key: undefined }, { key: NaN }, { fill: Infinity }]) assert.throws(() => mix.rgba({ gains: bad }));
    assert.throws(() => mix.png({ exposure: NaN }));
    assert.throws(() => mix.png({ look: 'invalid' }));
    assert.deepEqual(mix.rgba({ gains }), edit);
    const saved = mix.exr();
    assert.equal(new DataView(saved.buffer, saved.byteOffset).getUint32(0, true), 20000630);
    assert.throws(() => openLightMix(saved.subarray(0, saved.length - 8)), /EXR/);
    assert.throws(() => openLightMix(saved.buffer), TypeError);
    assert.deepEqual(mix.exr({ compression: 'none' }), saved);
    for (const compression of [true, null, 0, 'lossy', 'ZIP']) {
      assert.throws(() => mix.exr({ compression }), /compression/);
    }
    assert.throws(() => mix.exr('zip'), TypeError);
    const packed = mix.exr({ compression: 'zip' });
    assert.ok(packed.length < saved.length);
    assert.throws(() => openLightMix(packed.subarray(0, packed.length - 1)), /EXR/);
    const compressed = openLightMix(packed);
    try {
      assert.deepEqual(compressed.exr(), saved);
      assert.deepEqual(compressed.exr({ compression: 'zip' }), packed);
      assert.deepEqual(compressed.rgba({ gains }), edit);
    } finally { compressed.free(); }
    const loaded = openLightMix(saved);
    try {
      assert.equal(loaded.settings.width, size.width);
      assert.deepEqual(loaded.settings, mix.settings);
      assert.deepEqual(loaded.exr(), saved);
      assert.deepEqual(loaded.groups, mix.groups);
      assert.deepEqual(loaded.layer('fill'), fill);
      assert.deepEqual(loaded.png(), all);
      assert.deepEqual(loaded.rgba({ gains }), edit);
    } finally { loaded.free(); }
    assert.deepEqual(mix.png(), all);
    assert.deepEqual(mix.png({ look: 'standard', exposure: -1 }),
      scene.renderPathtrace({ ...opts, look: 'standard', exposure: -1 }).png);
  } finally {
    mix.free();
    grouped.free();
  }
  mix.free();
  assert.throws(() => mix.groups, /freed/);
  assert.throws(() => mix.rgba(), /freed/);
}
const snapshot = scene.captureLightMix({ ...size, aliases: { rim: '__proto__' } });
const opts = { gains: { ['__proto__']: 0 } };
const before = snapshot.png(opts);
assert.notDeepEqual(before, snapshot.png());
scene.eval('base = cube(1)');
scene.free();
assert.deepEqual(snapshot.png(opts), before);
assert.throws(() => scene.captureLightMix(), /freed/);
snapshot.free();
console.log('LightMix groups, gain validation, capture lifetime, glass budgets and direct PNG comparisons passed');
