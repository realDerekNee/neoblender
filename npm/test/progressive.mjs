// Run against the built package. Exercise two live views in one WebAssembly instance.
import assert from 'node:assert/strict';
import * as raw from '../pkg/neoblender_wasm.js';
import { createTracer, evaluate, features, init, resolveSums } from '../index.js';

await init();
await assert.rejects(evaluate('x = load("asset.glb")'), /local file.*addMesh/);
await assert.rejects(evaluate('env(hdri="studio.hdr")'), /local file.*addHdr/);
await assert.rejects(evaluate('x = box(1,1,1) | material("paper", image="label.svg")'), /local file.*addImage/);
if (!features().includes('pathtrace')) {
  assert.throws(createTracer, /does not include path tracing/);
  assert.throws(resolveSums, /does not include path tracing/);
  console.log('Path tracing disabled in this build');
  process.exit(0);
}

// Displaying the same sums again must preserve both the float data and
// future sample ranges. Check the guide plane packing against a separate
// three-array invocation of the raw A-Trous binding.
function checkResolve(sums) {
  const size = { width: 8, height: 6, samples: 2, look: 'standard' };
  const snapshot = sums.slice();
  const scaled = sums.map(x => x * 2);
  const planes = [0, 3, 6].map(offset => Float32Array.from({ length: 48 * 3 }, (_, i) =>
    sums[9 * Math.floor(i / 3) + offset + i % 3] * 0.5));
  const filtered = raw.denoise(...planes, 8, 6, 4);
  const reference = sums.slice();
  for (let i = 0; i < 48; i++) reference.set(filtered.subarray(i * 3, i * 3 + 3), i * 9);
  const expected = resolveSums(reference, { ...size, samples: 1 });
  assert.deepEqual(resolveSums(sums, { ...size, denoise: true }), expected);
  const image = resolveSums(sums, size);
  assert.ok(image instanceof Uint8Array);
  assert.equal(image.length, 48 * 4);
  assert.deepEqual(image, resolveSums(scaled, { ...size, samples: 4 }));
  assert.notDeepEqual(image, resolveSums(sums, { ...size, exposure: -2 }));
  assert.deepEqual(sums, snapshot);
  for (const bad of [{ width: 0 }, { width: 3 }, { samples: 0 }, { samples: 0.5 }, { samples: 2 ** 32 },
    { look: 'missing' }, { exposure: NaN }, { denoise: 1 }]) {
    assert.throws(() => resolveSums(sums, { ...size, ...bad }));
  }
  assert.throws(() => resolveSums([...sums], size), /Float32Array/);
  assert.throws(() => raw.resolveSums(sums, 0xFFFFFFFF, 0xFFFFFFFF, 1, false, 'standard', 0), /nine sums/);
  assert.throws(() => raw.denoise(...planes, 0xFFFFFFFF, 0xFFFFFFFF, 1), /RGB triple/);
  assert.throws(() => raw.denoise(planes[0], planes[1], planes[2].subarray(1), 8, 6, 4), /RGB triple/);
  assert.deepEqual(resolveSums(sums, size), image);
}
const rgb = new Float32Array([2, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 2, 0, 1, 1, 0, 0, 1]);
// Reject impossible packed uploads before requesting a matching input.
for (const opts of [{ height: 8192 }, { height: 7000, denoise: true }]) {
  assert.throws(() => resolveSums(rgb, { width: 8192, samples: 1, ...opts }), /WASM32/);
}
assert.deepEqual([...resolveSums(rgb, { width: 2, height: 1, samples: 2, look: 'standard' })],
  [255, 0, 0, 255, 0, 188, 255, 255]);

// The center has the same albedo and orientation as its neighbors,
// but received no radiance. A real normal crease must still be respected.
const flat = new Float32Array(9 * 9 * 9);
for (let i = 0; i < 81; i++) flat.set([1, 1, 1, 1, 1, 1, 0, 0, 1], i * 9);
flat.fill(0, 40 * 9, 40 * 9 + 3);
const filter = { width: 9, height: 9, samples: 1, denoise: 'guided', look: 'standard' };
assert.ok(resolveSums(flat, filter)[40 * 4] > 210);
flat[40 * 9 + 8] = -1;
assert.equal(resolveSums(flat, filter)[40 * 4], 0);

const sky = 'mem:world';
const image = 'mem:label';
const camera = [0, 0, 3, 0, 0, -1, 1, 0, 0, 0, 1, 0, 0.38, 0.29, 0, 1];
const render = (t, lo = 0, hi = 6) => t.render(camera, 8, 6, lo, hi, 2, 42, 0);
const world = (strength = 1) => JSON.stringify({
  environment: { preset: 'solid', strength, hdri_path: sky, bg_color: [0, 0, 0] },
});
const material = JSON.stringify({
  name: 'paper', base_color: [1, 1, 1], metallic: 0, roughness: 1, ior: 1.5,
  transmission: 0, clearcoat: 0, clearcoat_roughness: 0, emission: [0, 0, 0],
  emission_strength: 0, alpha: 1,
  maps: { base_color: { path: image, transform: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    wrap_s: 1000, wrap_t: 1000, flip_y: false, srgb: true } },
});
const floor = (t, scale = 3) => {
  const s = scale;
  t.addMesh('floor', [-s, -s, 0, s, -s, 0, s, s, 0, -s, s, 0],
    [], [0, 0, 1, 0, 1, 1, 0, 1], [], [0, 1, 2, 0, 2, 3], material);
};
// White dielectric reflection contributes slightly to every albedo channel.
function assertTint(sums, channel) {
  for (let c = 0; c < 3; c++) {
    const value = sums[3 + c];
    assert.ok(c === channel ? value > 1.9 : value >= 0 && value < 0.1);
  }
}
const a = createTracer();
const b = createTracer();
const fresh = createTracer();

try {
  // Two Tracers may use identical asset paths, even if both register
  // their images before either view is prepared.
  a.addHdr(sky, 1, 1, [1, 0, 0]);
  b.addHdr(sky, 1, 1, [0, 0, 1]);
  for (const t of [a, b]) {
    t.setWorld(world());
    assert.equal(t.prepare(3), 0);
  }
  const skyB = render(b);
  assert.deepEqual([...render(a).slice(0, 3)], [2, 0, 0]);
  assert.deepEqual([...skyB.slice(0, 3)], [0, 0, 2]);
  a.addHdr(sky, 1, 1, [0, 1, 0]);
  assert.throws(() => render(a), /prepare/);
  a.prepare(3);
  assert.deepEqual([...render(a).slice(0, 3)], [0, 2, 0]);
  b.prepare(3);
  assert.deepEqual(render(b), skyB);

  a.addImage(image, 1, 1, [255, 0, 0, 255]);
  b.addImage(image, 1, 1, [0, 0, 255, 255]);
  for (const t of [a, b]) {
    floor(t);
    t.addHdr(sky, 1, 1, [1, 1, 1]);
    assert.equal(t.prepare(4), 2);
  }
  assertTint(render(a), 0);
  const unchanged = render(b);
  assertTint(unchanged, 2);

  // These values used to reach Rust as valid data after JS integer
  // conversion. An invalid edit must not even invalidate the current view.
  const wrap = 2 ** 32;
  assert.throws(() => b.addImage(image, wrap + 1, 1, [0, 255, 0, 255]), /width/);
  assert.throws(() => b.addImage(image, 1, 1, [256, 255, 0, 255]), /RGBA/);
  assert.throws(() => b.addHdr(sky, 1, 1.5, [1, 0, 0]), /height/);
  for (const index of [NaN, 0.5, wrap]) {
    assert.throws(() => b.addMesh('floor', [0, 0, 0, 1, 0, 0, 0, 1, 0], [], [], [],
      [index, 1, 2], material), /indices/);
  }
  assert.throws(() => b.prepare(1.5), /maxBounces/);
  assert.throws(() => b.render(camera, 8, 6, 0, 6, 2, 42, wrap), /sampleBase/);
  assert.throws(() => b.render(camera, 8, 6, 0, 6, 0.5, 42, 0), /spp/);
  // Empty band keeps the regression cheap even if -1 wraps to 4294967295.
  assert.throws(() => b.render(camera, 8, 6, 0, 0, -1, 42, 0), /spp/);
  assert.deepEqual(render(b), unchanged);

  // Invalid writes must leave a previously prepared frame usable.
  assert.throws(() => b.addHdr(sky, 1, 1, [1, 1, 1, 2]), /RGB/);
  assert.throws(() => b.addHdr(sky, 1, 1, [1, NaN, 1]), /non-finite/);
  assert.throws(() => b.addImage(image, 1, 1, [255]), /RGBA/);
  assert.throws(() => b.setWorld('[]'), /JSON object/);
  assert.throws(() => b.setWorld('{"environment":42}'), /world.environment/);
  assert.throws(() => b.addMesh('floor', [1, 1, 1, 1], [], [], [], [], material), /invalid mesh/);
  assert.throws(() => b.addMesh('floor', [1, NaN, 1], [], [], [], [], material), /non-finite/);
  assert.throws(() => b.render(camera, 0xFFFFFFFF, 8, 0, 8, 1, 42, 0), /dimensions/);
  assert.throws(() => b.render(camera, 8, 6, 0, 6, 2, 42, 0xFFFFFFFF), /sample range/);
  assert.throws(() => b.render([...camera.slice(0, 15), NaN], 8, 6, 0, 6, 2, 42, 0), /camera/);
  assert.deepEqual(render(b), unchanged);

  a.addImage(image, 1, 1, [0, 255, 0, 255]);
  assert.throws(() => render(a), /prepare/);
  a.setWorld(world(0.3));
  a.addHdr(sky, 1, 1, [1, 0.9, 0.6]);
  assert.equal(a.prepare(5), 2);
  const green = render(a);
  assertTint(green, 1);
  checkResolve(green);
  assert.deepEqual([...render(a, 0, 2), ...render(a, 2, 6)], [...green]);
  fresh.addImage(image, 1, 1, [0, 255, 0, 255]);
  fresh.setWorld(world(0.3));
  fresh.addHdr(sky, 1, 1, [1, 0.9, 0.6]);
  floor(fresh);
  fresh.prepare(5);
  assert.deepEqual(render(fresh), green);
  floor(a, 0.15);
  assert.throws(() => render(a), /prepare/);
  a.prepare(5);
  assert.notDeepEqual(render(a), green);
  assert.deepEqual(render(b), unchanged);
} finally {
  a.free();
  b.free();
  fresh.free();
}
console.log('Progressive views isolate images and refresh lighting, geometry and row bands');
