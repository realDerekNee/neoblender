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
// Keep multi-gigabyte test requests on the JS side, even on regression.
const preflight = Object.create(scene);
preflight._s = { createPreview() { throw new Error('unsafe allocation attempted'); } };
for (const opts of [{ height: 8192, denoise: false }, { height: 5440, denoise: true }]) {
  assert.throws(() => preflight.createPreview({ width: 8192, ...opts }), /WASM32/);
}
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
// Filter and view changes resolve the same running film. They never
// discard an existing pass, alter the next pass or require a new scene.
const film = scene.createPreview({ ...size, denoise: 'guided' });
const fresh = scene.createPreview({ ...size, denoise: true });
try {
  film.advance(2);
  const guided = film.png();
  film.setDenoise(true);
  const original = film.png();
  assert.notDeepEqual(original, guided);
  film.setDenoise(false);
  const raw = film.png();
  assert.notDeepEqual(raw, guided);
  assert.deepEqual(raw, scene.renderPathtrace({ ...size, denoise: false, samples: 2 }).png);
  assert.throws(() => film.setDenoise('wrong'));
  assert.deepEqual(film.png(), raw);
  film.setDenoise('guided');
  assert.deepEqual(film.png(), guided);
  assert.equal(film.advance(3), 5);
  fresh.advance(5);
  fresh.setDenoise('guided');
  assert.deepEqual(film.png(), fresh.png());
  assert.deepEqual(film.rgba({ exposure: 0.75 }), fresh.rgba({ exposure: 0.75 }));
  assert.equal(film.samples, 5);
} finally {
  film.free();
  fresh.free();
}
assert.throws(() => film.setDenoise(false), /freed/);
assert.throws(() => scene.createPreview({ width: 3, height: 10, denoise: 'guided' }), /4x4/);
// A worker may pause on an arbitrary pixel and later resume or finish
// the current pass with advance(). Only complete checkpoints can display.
for (const denoise of [false, true, 'guided']) {
  const sliced = scene.createPreview({ ...size, denoise });
  const whole = scene.createPreview({ ...size, denoise });
  const area = size.width * size.height;
  try {
    for (const budget of [37, 103, area, 0xFFFFFFFF]) {
      let left = area;
      do {
        const pixels = sliced.step(budget);
        left = Math.max(0, left - budget);
        assert.equal(pixels, left);
        if (left) {
          assert.equal(sliced.samples, whole.samples);
          assert.throws(() => sliced.rgba(), /partial preview/);
          assert.throws(() => sliced.png(), /partial preview/);
          for (const bad of [0, -1, NaN, 1.5, 2 ** 32]) assert.throws(() => sliced.step(bad), RangeError);
          assert.equal(sliced.partialPixels, area - left);
        }
      } while (left);
      assert.equal(sliced.partialPixels, 0);
      assert.equal(sliced.samples, whole.advance());
      assert.deepEqual(sliced.png(), whole.png());
    }
    assert.equal(sliced.step(75), area - 75);
    assert.throws(() => sliced.advance(0xFFFFFFFF), /overflow/);
    assert.equal(sliced.partialPixels, 75);
    if (denoise) {
      sliced.setDenoise(denoise === true ? 'guided' : true);
      whole.setDenoise(denoise === true ? 'guided' : true);
    }
    assert.equal(sliced.advance(3), whole.advance(3));
    assert.equal(sliced.partialPixels, 0);
    assert.deepEqual(sliced.rgba(), whole.rgba());
  } finally {
    sliced.free();
    whole.free();
  }
  assert.throws(() => sliced.step(1), /freed/);
  assert.throws(() => sliced.partialPixels, /freed/);
}

// A drag uses a small film, then switches back without loading the scene.
const drag = scene.createPreview({ ...size, denoise: 'guided' });
try {
  const original = drag.camera;
  const edit = p => {
    p.setCamera({ position: [2, -3, 1], lens: 39.25 });
    p.setFocus({ distance: 3.25, fstop: 0.7 });
  };
  edit(drag);
  drag.advance();
  drag.setDenoise(false);
  drag.step(51);
  // The turntable moves objects as well as the camera. Reusing this BVH
  // at another time would silently render the wrong geometry.
  assert.equal(drag.canSetFrame, false);
  const before = drag.camera;
  assert.throws(() => drag.setFrame(31.5), /only camera animation/);
  assert.equal(drag.frame, size.frame);
  assert.deepEqual(drag.camera, before);
  assert.equal(drag.resize(size.width, size.height), false);
  for (const bad of [0, -2, 1.5, '10', NaN, 2 ** 32]) {
    assert.throws(() => drag.resize(bad, 20), RangeError);
    assert.throws(() => drag.resize(20, bad), RangeError);
  }
  assert.throws(() => drag.resize(3, 7), /4x4/);
  assert.throws(() => drag.resize(7000, 7000), /WASM32/);
  // 6660² fits eight RGB float planes but not the guide mask.
  assert.throws(() => drag.resize(6660, 6660), /WASM32/);
  assert.throws(() => scene.createPreview({ width: 6660, height: 6660, denoise: true }), /WASM32/);
  assert.equal(drag.samples, 1);
  assert.equal(drag.partialPixels, 51);
  drag.setDenoise('guided');
  for (const [width, height] of [[13, 9], [9, 13], [size.width, size.height]]) {
    assert.equal(drag.resize(width, height), true);
    assert.equal(drag.samples, 0);
    assert.equal(drag.partialPixels, 0);
    assert.throws(() => drag.rgba(), /advance/);
    assert.throws(() => drag.focusDistance(width, 0), /bounds/);
    const rebuilt = scene.createPreview({ width, height, frame: size.frame, denoise: 'guided' });
    try {
      edit(rebuilt);
      assert.deepEqual(drag.camera, rebuilt.camera);
      assert.equal(drag.step(8), width * height - 8);
      drag.advance(2);
      rebuilt.advance(2);
      assert.deepEqual(drag.rgba(), rebuilt.rgba());
      assert.deepEqual(drag.png(), rebuilt.png());
    } finally {
      rebuilt.free();
    }
  }
  drag.setCamera(null);
  assert.deepEqual(drag.camera, original);
} finally {
  drag.free();
}
assert.throws(() => drag.resize(4, 4), /freed/);

// Scrub a camera-only animation after editing and freeing its source.
const animation = `part=box(1,.5,.7) | mat("gold")
cam("hero",pos=(0,-3,0),target=(0,0,0),lens=48)
dolly_cam("hero",0..8,from=(0,-3,0),to=(1,-2,1),target=(0,0,0),ease="smooth")
anim_cam("hero",0..8,lens=(32,64),focus=(2,3),fstop=(.5,2),ease="linear")`;
const sourceScene = new Scene();
const referenceScene = new Scene();
let scrub;
try {
  sourceScene.eval(animation);
  referenceScene.eval(animation);
  const options = { width: 31, height: 21, denoise: 'guided' };
  scrub = sourceScene.createPreview({ ...options, frame: 1.125 });
  assert.equal(scrub.frame, 1.125);
  assert.equal(scrub.canSetFrame, true);
  sourceScene.eval('other=sphere(.4)');
  sourceScene.free();
  scrub.resize(21, 31);
  scrub.advance();
  scrub.step(19);
  for (const invalid of [NaN, Infinity, -Infinity, undefined, '2', null, true]) {
    assert.throws(() => scrub.setFrame(invalid), RangeError);
  }
  assert.equal(scrub.setFrame(1.125), false);
  assert.equal(scrub.samples, 1);
  assert.equal(scrub.partialPixels, 19);
  for (const frame of [6.25, 2, 8]) {
    assert.equal(scrub.setFrame(frame), true);
    assert.equal(scrub.frame, frame);
    assert.equal(scrub.samples, 0);
    assert.equal(scrub.partialPixels, 0);
    const rebuilt = referenceScene.createPreview({ ...options, width: 21, height: 31, frame });
    try {
      assert.deepEqual(scrub.camera, rebuilt.camera);
      scrub.setCamera({ lens: 45 });
      scrub.setCamera(null);
      assert.deepEqual(scrub.camera, rebuilt.camera);
      assert.deepEqual(scrub.focus, rebuilt.focus);
      assert.deepEqual(scrub.focus, { distance: 2 + frame / 8, fstop: 0.5 + 1.5 * frame / 8 });
      const copy = scrub.focus;
      copy.fstop = 8;
      assert.notDeepEqual(copy, scrub.focus);
      scrub.setFocus(null);
      assert.equal(scrub.focus, null);
      assert.equal(scrub.setFrame(frame), true);
      assert.deepEqual(scrub.focus, rebuilt.focus);
      scrub.step(59);
      scrub.advance(2);
      rebuilt.advance(2);
      assert.deepEqual(scrub.rgba(), rebuilt.rgba());
      scrub.step(37);
    } finally {
      rebuilt.free();
    }
  }
  assert.equal(scrub.setFrame(10.5), false);
  assert.equal(scrub.frame, 10.5);
  assert.equal(scrub.samples, 2);
  assert.equal(scrub.partialPixels, 37);
} finally {
  scrub?.free();
  sourceScene.free();
  referenceScene.free();
}
assert.throws(() => scrub.frame, /freed/);
assert.throws(() => scrub.canSetFrame, /freed/);
assert.throws(() => scrub.setFrame(1), /freed/);

// Compare a subframe to an independently authored, fixed lens. Changing
// all three numbers must reach Studio (projection) and both tracer paths.
const optics = new Scene();
const fixed = new Scene();
const subject = `env("solid",color=#131722,strength=.3)
b = box(.55,.4,.5) | mat("emissive_cyan",emission_strength=1)
cam("hero",pos=(0,-2,0),target=(0,0,0),lens=`;
let at;
try {
  optics.eval(subject + '27)\nanim_cam("hero",0..4,lens=(32,64),focus=(.5,1.5),fstop=(.5,1.5),ease="linear")');
  fixed.eval(subject + '52,dof_focus=1.125,dof_fstop=1.125)');
  const opts = { width: 53, height: 35, frame: 2.5, samples: 4, denoise: false };
  const studio = { ...opts, view: 'camera' };
  assert.deepEqual(optics.renderStudio(studio), fixed.renderStudio(studio));
  assert.notDeepEqual(optics.renderStudio({ ...studio, frame: 0 }), fixed.renderStudio(studio));
  const target = fixed.renderPathtrace(opts).png;
  assert.deepEqual(optics.renderPathtrace(opts).png, target);
  at = optics.createPreview(opts);
  at.advance(1);
  at.advance(3);
  assert.deepEqual(at.png(), target);

  // The getter returns a copy of the evaluated camera. Neither the scene
  // nor any subsequent material, geometry or time edits drive this film.
  const original = { position: [0, -2, 0], target: [0, 0, 0], up: [0, 0, 1], lens: 52, sensorWidth: 36 };
  assert.deepEqual(at.camera, original);
  at.camera.position[0] = 3;
  assert.deepEqual(at.camera, original);
  optics.eval('part=sphere(.8) | mat("gold")', { frame: 16 });
  optics.free();
  at.step(45);
  for (const invalid of [undefined, false, [], { frame: 1 }, { lens: 0 }, { sensorWidth: Infinity },
    { lens: '35' }, { position: [1, 2] }, { up: [0, 0, 0] }, { target: [0, NaN, 0] },
    { up: [0, 0, 1, 2] }, { position: [Number.MAX_VALUE, 0, 0] }, { lens: 16, position: original.target }]) {
    assert.throws(() => at.setCamera(invalid));
    assert.deepEqual(at.camera, original);
  }
  assert.equal(at.setCamera({ up: [0, 0, 2] }), false);
  assert.equal(at.setCamera(null), false);
  assert.equal(at.samples, 4);
  assert.equal(at.partialPixels, 45);
  assert.equal(at.setCamera({ position: Float32Array.of(1, -2, 0.25), target: [0, 0, 0.1], lens: 43.5 }), true);
  assert.equal(at.samples, 0);
  assert.equal(at.partialPixels, 0);
  assert.throws(() => at.rgba(), /advance/);
  const side = subject.replace('pos=(0,-2,0),target=(0,0,0)', 'pos=(1,-2,.25),target=(0,0,.1)');
  fixed.eval(side + '43.5,dof_focus=1.125,dof_fstop=1.125)');
  at.step(17);
  at.advance(4);
  assert.deepEqual(at.png(), fixed.renderPathtrace(opts).png);
  assert.equal(at.setCamera(null), true);
  assert.deepEqual(at.camera, original);
  at.advance(4);
  assert.deepEqual(at.png(), target);
  fixed.eval(subject + '52,dof_focus=1.125,dof_fstop=1.125)');

  const distance = at.focusDistance(32, 17);
  assert.ok(Math.abs(distance - 1.8) < 1e-5);
  assert.equal(at.focusDistance(0, 0), undefined);
  assert.equal(at.focusDistanceAt(32.5 / opts.width, 17.5 / opts.height), distance);
  assert.equal(at.focusDistanceAt(0, 1), undefined);
  for (const bad of [1.01, -0.01, '0', NaN, Infinity, null, undefined]) {
    assert.throws(() => at.focusDistanceAt(bad, 0), RangeError);
    assert.throws(() => at.focusDistanceAt(0, bad), RangeError);
  }
  at.step(75);
  for (const v of [-1, 0.5, NaN, Infinity, 2 ** 32, '0']) {
    assert.throws(() => at.focusDistance(v, 0), RangeError);
    assert.throws(() => at.focusDistance(0, v), RangeError);
  }
  assert.throws(() => at.focusDistance(opts.width, 0), /bounds/);
  assert.throws(() => at.focusDistance(0, opts.height), /bounds/);
  for (const v of [undefined, false, [], {}, { distance }, { fstop: 2 }]) {
    assert.throws(() => at.setFocus(v), TypeError);
  }
  for (const v of [null, '2', -1, 0, NaN, Infinity, Number.MAX_VALUE, Number.MIN_VALUE]) {
    assert.throws(() => at.setFocus({ distance: v, fstop: 1 }), RangeError);
    assert.throws(() => at.setFocus({ distance, fstop: v }), RangeError);
  }
  assert.throws(() => at.setFocus({ distance, fstop: 0.099999999 }), RangeError);
  assert.equal(at.setFocus({ distance: 1.125, fstop: 1.125 }), false);
  assert.equal(at.samples, 4);
  assert.equal(at.partialPixels, 75);
  assert.equal(at.advance(), 5);
  assert.deepEqual(at.png(), fixed.renderPathtrace({ ...opts, samples: 5 }).png);

  at.step(79);
  assert.equal(at.setFocus({ distance, fstop: 0.5 }), true);
  assert.deepEqual(at.focus, { distance, fstop: 0.5 });
  assert.equal(at.samples, 0);
  assert.equal(at.partialPixels, 0);
  assert.throws(() => at.png(), /advance/);
  assert.equal(at.focusDistance(32, 17), distance);
  fixed.eval(subject + `52,dof_focus=${distance},dof_fstop=.5)`);
  at.step(61);
  at.advance(4);
  assert.deepEqual(at.png(), fixed.renderPathtrace(opts).png);
  assert.equal(at.setFocus(null), true);
  at.advance(4);
  assert.equal(at.setFocus(null), false);
  assert.equal(at.samples, 4);
  fixed.eval(subject + '52)');
  assert.deepEqual(at.png(), fixed.renderPathtrace(opts).png);
  // Doubling the sensor width on a pinhole has the same projection
  // as halving the lens. This edit must preserve the pinhole override.
  assert.equal(at.setCamera({ sensorWidth: 72 }), true);
  assert.equal(at.camera.lens, 52);
  fixed.eval(subject + '26)');
  at.advance(4);
  assert.deepEqual(at.png(), fixed.renderPathtrace(opts).png);
} finally {
  at?.free();
  fixed.free();
  optics.free();
}
assert.throws(() => at.focusDistance(0, 0), /freed/);
assert.throws(() => at.setFocus(null), /freed/);
assert.throws(() => at.camera, /freed/);
assert.throws(() => at.focus, /freed/);
assert.throws(() => at.focusDistanceAt(0.5, 0.5), /freed/);
assert.throws(() => at.setCamera(null), /freed/);

// An implicit focus plane follows the camera unless explicitly locked.
const tracking = new Scene();
let tracked;
try {
  tracking.eval(`a=sphere(.3)
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=50,dof_fstop=2)`);
  tracked = tracking.createPreview(size);
  assert.deepEqual(tracked.focus, { distance: 4, fstop: 2 });
  tracked.setCamera({ position: [0, -7, 0] });
  assert.deepEqual(tracked.focus, { distance: 7, fstop: 2 });
  tracked.setFocus(tracked.focus);
  tracked.setCamera(null);
  assert.deepEqual(tracked.focus, { distance: 7, fstop: 2 });
} finally {
  tracked?.free();
  tracking.free();
}

// A narrow subject lies between the centre rays of a low-res film.
const pinpoint = new Scene();
let tiny;
try {
  pinpoint.eval(`pin=box(.01,.1,.01)
cam("eye",pos=(0,-3,0),target=(0,0,0),lens=50)`);
  tiny = pinpoint.createPreview({ width: 20, height: 10 });
  assert.equal(tiny.focusDistance(10, 5), undefined);
  const d = tiny.focusDistanceAt(0.5, 0.5);
  assert.ok(Math.abs(d - 2.95) < 1e-5);
  tiny.resize(101, 51);
  assert.equal(tiny.focusDistance(50, 25), d);
  assert.equal(tiny.focusDistanceAt(0.5, 0.5), d);
  assert.equal(tiny.samples, 0);
} finally {
  tiny?.free();
  pinpoint.free();
}

// A masked texture can expose the sky. Picks use the snapshotted maps
// even after the scene has been edited and freed.
const cutout = new Scene();
let masked, opaque;
try {
  cutout.addImage('ink', 1, 1, Uint8Array.of(255, 0, 0, 64));
  cutout.eval(`label=box(2,.1,1) | mat("print",base_color_map="ink",alpha_mode="mask",project="flat")
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=50)`);
  masked = cutout.createPreview(size);
  cutout.addImage('ink', 1, 1, Uint8Array.of(255, 0, 0, 255));
  opaque = cutout.createPreview(size);
  cutout.free();
  assert.equal(masked.canSetFrame, true);
  assert.equal(masked.setFrame(10), false);
  assert.equal(masked.focusDistance(21, 13), undefined);
  assert.ok(Math.abs(opaque.focusDistance(21, 13) - 3.95) < 1e-5);
  assert.equal(opaque.samples, 0);
} finally {
  masked?.free();
  opaque?.free();
  cutout.free();
}

const snapshot = scene.createPreview(size);
assert.throws(() => snapshot.setDenoise('guided'), /denoising enabled/);
const expected = scene.renderPathtrace({ ...size, denoise: false, samples: 3 }).png;
assert.equal(snapshot.advance(), 1);
scene.eval('x = box(1,2,3)');
scene.free();
assert.throws(() => scene.createPreview(size), /freed/);
assert.equal(snapshot.advance(2), 3);
assert.deepEqual(snapshot.png(), expected);
// Even a raw film cannot exceed the single-allocation limit.
assert.throws(() => snapshot.resize(7800, 7800), /WASM32/);
assert.equal(snapshot.resize(1, 1), true);
assert.equal(snapshot.step(1), 0);
assert.equal(snapshot.rgba().length, 4);
snapshot.free();
console.log('Preview snapshots, frame seeking, camera and focus changes, and progressive PNG comparisons passed');
