// Standalone JS API and lifetime tests. No native renderer or GPU required.
import assert from 'node:assert/strict';
import { decodePng } from './png.mjs';
import { readFileSync } from 'node:fs';
import { agxProfile, features, init, openLightMix, resolveSums, Scene, setAgxLut } from '../index.js';

await init();
const scene = new Scene();
if (!features().includes('pathtrace')) {
  assert.equal(features().includes('glass-samples'), false);
  assert.equal(features().includes('pathtrace-seed'), false);
  assert.equal(features().includes('transparent-film'), false);
  assert.equal(features().includes('contact-shadow'), false);
  assert.throws(() => scene.renderPathtrace({ transparent: true }), /path tracer/);
  assert.throws(() => scene.renderPathtrace({ samples: 1, seed: 0 }), /path tracer/);
  assert.equal(features().includes('agx-lut'), false);
  assert.throws(() => agxProfile(), /AgX table support/);
  assert.throws(() => setAgxLut(null), /AgX table support/);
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
assert.ok(features().includes('pathtrace-seed'));
assert.ok(features().includes('transparent-film'));
assert.ok(features().includes('contact-shadow'));
const plane = { z: -.75, radius: .5, opacity: .875 };
assert.throws(() => scene.renderPathtrace({ ...size, contactShadow: plane }), /transparent/);
assert.throws(() => scene.captureLightMix({ ...size, contactShadow: plane }), /contactShadow/);
assert.throws(() => scene.createPreview({ contactShadow: plane }), /contactShadow/);
for (const contactShadow of [null, 1, false, {}, [], [0, 1, .5], { ...plane, x: 0 },
  { z: 0, height: 1, opacity: 1 }, { ...plane, z: Infinity }, { ...plane, z: 1e60 },
  { ...plane, radius: 1e-80 }, { ...plane, radius: -1 }, { ...plane, radius: '.5' },
  { ...plane, opacity: null }, { ...plane, opacity: -1e-80 }, { ...plane, opacity: 1.00000001 }]) {
  assert.throws(() => scene.renderPathtrace({ ...size, transparent: true, contactShadow }), /contactShadow/);
}
for (const transparent of [null, 0, 1, 'true', 'false', {}]) {
  assert.throws(() => scene.renderPathtrace({ ...size, transparent }), /transparent must be a boolean/);
}
assert.throws(() => scene.captureLightMix({ ...size, transparent: true }), /transparent/);
assert.throws(() => scene.createPreview({ transparent: true }), /transparent/);
assert.throws(() => scene.renderPathtrace({ width: 8192, height: 8192, transparent: true }), /WASM32/);
const product = new Scene();
try {
  product.eval('p=sphere(.75,16,8) | mat("clear_glass",alpha=1,transmission=.96)\n' +
    'cam("hero",pos=(0,-3.2,0),target=(0,0,0),lens=40)');
  const options = { width: 93, height: 67, samples: 6, glassSamples: 17, transparent: true };
  const a = product.renderPathtrace(options);
  const b = product.renderPathtrace({ ...options, seed: 42 });
  assert.equal(a.stats.transparent, true);
  assert.ok(!('seed' in a.stats));
  assert.equal(b.stats.seed, 42);
  assert.equal(a.stats.requested_glass_spp, 17);
  assert.deepEqual(a.png, b.png);
  const alpha = data => decodePng(data.png).rgba.filter((_, i) => i % 4 === 3);
  const cover = alpha(a);
  assert.ok(!('contact_shadow' in a.stats));
  const matte = product.renderPathtrace({ ...options, contactShadow: plane, seed: 42 });
  assert.deepEqual(matte.stats.contact_shadow, plane);
  assert.equal(matte.stats.seed, 42);
  assert.equal(matte.stats.transparent, true);
  assert.equal(matte.stats.requested_glass_spp, 17);
  const grounded = alpha(matte);
  assert.ok(grounded.some((v, i) => v > 0 && cover[i] === 0));
  assert.ok(grounded.every((v, i) => v >= cover[i]));
  assert.deepEqual(matte.png, product.renderPathtrace({ ...options, contactShadow: plane }).png);
  assert.deepEqual(a.png, product.renderPathtrace({ ...options, contactShadow: { ...plane, opacity: 0 } }).png);
  assert.ok(!('contact_shadow' in product.renderPathtrace(options).stats));
  assert.ok(cover.includes(0) && cover.includes(255) && cover.some(v => v > 0 && v < 255));
  assert.deepEqual(cover, alpha(product.renderPathtrace({ ...options, denoise: false })));
  const bg = product.renderPathtrace({ ...options, transparent: false });
  assert.ok(!('transparent' in bg.stats));
  assert.ok(alpha(bg).every(v => v === 255));
  assert.deepEqual(bg.png, product.renderPathtrace({ ...options, transparent: undefined }).png);
} finally { product.free(); }
for (const seed of [null, false, '7', NaN, -1, 4.1, Infinity, 2 ** 32]) {
  assert.throws(() => scene.renderPathtrace({ ...size, seed }), RangeError);
}
const defaultFilm = scene.renderPathtrace(size);
assert.ok(!('seed' in defaultFilm.stats));
assert.deepEqual(defaultFilm.png, scene.renderPathtrace({ ...size, seed: 42 }).png);
for (const seed of [0, 4294967295]) {
  const options = { ...size, seed, glassSamples: 9, denoise: seed === 0 };
  const direct = scene.renderPathtrace(options);
  assert.equal(direct.stats.seed, seed);
  assert.notDeepEqual(direct.png, scene.renderPathtrace({ ...options, seed: 42 }).png);
  const capture = scene.captureLightMix(options);
  try {
    assert.equal(capture.settings.seed, seed);
    assert.deepEqual(direct.png, capture.png());
    const reopened = openLightMix(capture.exr({ compression: 'zip' }));
    try {
      assert.deepEqual(reopened.settings, capture.settings);
      assert.deepEqual(reopened.png(), direct.png);
    } finally { reopened.free(); }
    if (seed !== 0) {
      // Mock a native 64-bit seed inside the same EXR attribute length.
      const bytes = Buffer.from(capture.exr());
      const budget = '"glass_samples":9,"seed":4294967295';
      const offset = bytes.indexOf(budget);
      assert.ok(offset > 0);
      bytes.write('"seed":18446744073709551614'.padEnd(budget.length), offset);
      const wide = openLightMix(bytes);
      try {
        assert.equal(wide.settings.seed, undefined);
        assert.equal(wide.settings.seed64, '18446744073709551614');
        const roundtrip = openLightMix(wide.exr({ compression: 'zip' }));
        try { assert.deepEqual(roundtrip.settings, wide.settings); }
        finally { roundtrip.free(); }
      } finally { wide.free(); }
    }
  } finally { capture.free(); }
}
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
// Start on the analytic fit. Installing a table must affect existing
// displays without invalidating the captured film, EXR or light groups.
assert.ok(features().includes('agx-lut'));
assert.equal(agxProfile(), 'analytic');
{
  const table = rgb => 'LUT_3D_SIZE 2\n' + (rgb + '\n').repeat(8);
  const capture = scene.captureLightMix(size);
  const frame = scene.createPreview({ width: size.width, height: size.height, frame: size.frame });
  frame.advance();
  try {
    const sample = () => resolveSums(new Float32Array(9), { width: 1, height: 1, samples: 1 });
    const image = capture.png();
    const punchy = capture.png({ look: 'agx-punchy' });
    const standard = capture.png({ look: 'standard' });
    const three = capture.png({ look: 'agx-three' });
    const preview = frame.png();
    const exr = capture.exr();
    const layer = capture.layer('world');
    const red = setAgxLut(table('1 0 0'));
    assert.match(red, /^cube-2-[0-9a-f]{8}$/);
    assert.equal(agxProfile(), red);
    assert.deepEqual([...sample()], [255, 0, 0, 255]);
    assert.notDeepEqual(capture.png(), image);
    assert.notDeepEqual(capture.png({ look: 'agx-punchy' }), punchy);
    assert.deepEqual(capture.png({ look: 'standard' }), standard);
    assert.deepEqual(capture.png({ look: 'agx-three' }), three);
    assert.notDeepEqual(frame.png(), preview);
    assert.equal(scene.renderPathtrace(size).stats.agx_profile, red);
    assert.equal(scene.renderPathtrace({ ...size, look: 'standard' }).stats.agx_profile, undefined);
    assert.equal(setAgxLut(new TextEncoder().encode('# same table\n' + table('1 0 0'))), red);
    for (const broken of ['', 'LUT_3D_SIZE 2', table('NaN 0 0'), new Uint8Array([255])]) {
      assert.throws(() => setAgxLut(broken), /AgX/);
      assert.equal(agxProfile(), red);
      assert.deepEqual([...sample()], [255, 0, 0, 255]);
    }
    for (const bad of [undefined, [], 3, new Float32Array(4)]) assert.throws(() => setAgxLut(bad), TypeError);
    assert.notEqual(setAgxLut(table('0 0 1')), red);
    assert.deepEqual([...sample()], [0, 0, 255, 255]);
    assert.deepEqual(capture.exr(), exr);
    assert.deepEqual(capture.layer('world'), layer);
    assert.equal(setAgxLut(null), 'analytic');
    assert.deepEqual(capture.png(), image);
    assert.deepEqual(frame.png(), preview);
    assert.equal(frame.samples, 1);
  } finally {
    setAgxLut(null);
    frame.free();
    capture.free();
  }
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
