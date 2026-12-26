// Scene-local DSL images, GLB channel packing and render snapshots, with no browser or native files.
import assert from 'node:assert/strict';
import { evaluate, features, init, Scene } from '../index.js';
import { decodePng } from './png.mjs';

await init();
assert(features().includes('images'));
const rgba = (...bytes) => Uint8Array.from(bytes);
const red = rgba(255, 0, 0, 255);
const blue = rgba(0, 0, 255, 255);
const source = `
units("m")
badge = box(2, 0.1, 1) | mat("paint", base_color_map="art", project="flat")
env("solid", color=#ffffff, strength=1)
cam("hero", pos=(0,-4,0),target=(0,0,0),lens=55)`;

function glbInfo(bytes) {
  const buf = Buffer.from(bytes);
  const n = buf.readUInt32LE(12);
  const doc = JSON.parse(buf.toString('utf8', 20, 20 + n));
  const mat = doc.materials[doc.meshes[0].primitives[0].material];
  function pixels(slot) {
    const image = doc.images[doc.textures[slot.index].source];
    assert.equal(image.mimeType, 'image/png');
    const view = doc.bufferViews[image.bufferView];
    const at = 28 + n + (view.byteOffset ?? 0);
    return [...decodePng(buf.subarray(at, at + view.byteLength)).rgba];
  }
  return { doc, mat, pbr: mat.pbrMetallicRoughness, pixels };
}

const a = new Scene(), b = new Scene();
let preview, mix;
try {
  assert.throws(() => a.eval(source), /art.*addImage/);
  assert.throws(() => a.eval(source, { reset: 1 }), TypeError);
  const input = new Uint8ClampedArray(8);
  input.set(red, 2);
  a.addImage('art', 1, 1, input.subarray(2, 6));
  input.fill(0);
  a.eval(source);
  a.snapshot('red');
  const first = a.glb();
  // The editor keeps its palette across incremental edits. A delivery should
  // only include the textures on the exported primitives.
  const finish = a.summary().objects.badge.mat;
  a.eval('set_material(badge,"gold")', { reset: false });
  const swapped = glbInfo(a.glb());
  assert.equal(swapped.doc.materials.length, 1);
  assert.equal(swapped.mat.name, 'gold');
  for (const key of ['images', 'textures', 'samplers']) assert.equal(swapped.doc[key], undefined);
  assert.throws(() => a.clearImages(), /referenced/);
  a.eval(`set_material(badge,${JSON.stringify(finish)})`, { reset: false });
  assert.deepEqual(a.glb(), first);
  a.eval('hide(badge)', { reset: false });
  const hidden = Buffer.from(a.glb());
  const doc = JSON.parse(hidden.toString('utf8', 20, 20 + hidden.readUInt32LE(12)));
  for (const key of ['meshes', 'materials', 'images']) assert.equal(doc[key], undefined);
  a.rollback('red');
  assert.deepEqual(a.observe().delta.added, ['badge']);
  assert.deepEqual(a.glb(), first);
  const { pbr, pixels } = glbInfo(first);
  assert.deepEqual(pixels(pbr.baseColorTexture), [...red]);
  assert.throws(() => b.eval(source), /addImage/);
  b.addImage('art', 1, 1, blue);
  b.eval(source);
  const second = b.glb();
  assert.notDeepEqual(second, first);
  assert.deepEqual(a.glb(), first);
  assert.throws(() => a.clearImages(), /referenced/);
  for (const args of [
    ['', 1, 1, red], ['a\0b', 1, 1, red], ['界'.repeat(400), 1, 1, red], ['art', 0, 1, red],
    ['art', 1, 1.5, red], ['art', 2 ** 32 + 1, 1, red], ['art', 4097, 4097, red],
    ['art', 1, 1, [1, 2, 3, 4]], ['art', 1, 1, red.subarray(0, 3)],
  ]) assert.throws(() => a.addImage(...args));
  assert.throws(() => a.eval(source.replace('"art"', '"missing"')), /missing.*addImage/);
  assert.deepEqual(a.glb(), first);
  const studioOpts = { width: 85, height: 55, view: 'cam' };
  const studioRed = a.renderStudio(studioOpts);
  const studioBlue = b.renderStudio(studioOpts);
  const middle = png => {
    const { width, height, rgba } = decodePng(png);
    const i = (Math.floor(height / 2) * width + Math.floor(width / 2)) * 4;
    return rgba.slice(i, i + 4);
  };
  const r = middle(studioRed), u = middle(studioBlue);
  assert(r[0] > r[2] + 20 && u[2] > u[0] + 20);
  const quadRed = a.renderStudio({ width: 131, height: 97 });
  const sheetRed = a.renderFilmstrip({ width: 600, height: 450 });
  assert.notDeepEqual(quadRed, b.renderStudio({ width: 131, height: 97 }));
  assert.notDeepEqual(sheetRed, b.renderFilmstrip({ width: 600, height: 450 }));
  const opts = { width: 32, height: 18, samples: 3, denoise: false };
  const tracing = features().includes('pathtrace');
  let frame;
  if (tracing) {
    frame = a.renderPathtrace(opts).png;
    assert.notDeepEqual(frame, b.renderPathtrace(opts).png);
    preview = a.createPreview(opts);
    preview.step(91);
    mix = a.captureLightMix(opts);
  }
  a.addImage('art', 1, 1, blue);
  assert.throws(() => a.observe({ frame: Infinity }), /finite/);
  const replaced = a.observe();
  assert.deepEqual(replaced.delta.modified, ['badge']);
  assert.deepEqual(replaced.summary, a.summary());
  assert.match(replaced.delta_text, /~ badge /);
  assert.deepEqual(a.observe().delta.modified, []);
  a.addImage('art', 1, 1, blue);
  assert.deepEqual(a.eval('', { reset: false }).delta.modified, []);
  assert.deepEqual(a.glb(), second);
  assert.deepEqual(a.renderStudio(studioOpts), studioBlue);
  if (tracing) assert.deepEqual(a.renderPathtrace(opts).png, b.renderPathtrace(opts).png);
  a.eval('');
  a.clearImages();
  assert.throws(() => a.eval(source), /addImage/);
  a.rollback('red');
  assert.deepEqual(a.observe().delta.added, ['badge']);
  assert.deepEqual(a.observe().delta.modified, []);
  assert.deepEqual(a.renderStudio(studioOpts), studioRed);
  assert.deepEqual(a.renderFilmstrip({ width: 600, height: 450 }), sheetRed);
  assert.deepEqual(a.glb(), first);
  if (tracing) assert.deepEqual(a.renderPathtrace(opts).png, frame);
  a.free();
  b.free();
  if (tracing) {
    preview.advance(3);
    assert.deepEqual(preview.png(), frame);
    assert.deepEqual(mix.png(), frame);
  }
  const images = { art: { width: 1, height: 1, rgba: red } };
  assert.deepEqual((await evaluate(source, { images })).glb, first);
  await assert.rejects(evaluate(source, { images: [] }), TypeError);
} finally {
  a.free();
  b.free();
  preview?.free();
  mix?.free();
}

const profile = new Scene();
try {
  const washer = profile.eval('w=revolve([(.6,0),(1,0),(1,.2),(.6,.2)],segs=24,closed=true)');
  assert.equal(washer.summary.objects.w.wt, true);
  assert.equal(washer.summary.objects.w.tris, 192);
  const bytes = profile.glb();
  for (const invalid of [
    'w=loft([[(0,0,0),(1,0,0),(0,1,0)],[]])',
    'w=torus(1,.2,4294967295,4294967295)',
    'w=cube(1) | array(4294967295)',
    'w=revolve([(0,0),(1,0),(1,.2)],closed=true)',
  ]) {
    assert.throws(() => profile.eval(invalid), /rings|mesh limit|closed revolve/);
    assert.deepEqual(profile.glb(), bytes);
  }
} finally {
  profile.free();
}

const changes = new Scene();
try {
  const src = 'a=box(1,2,1)\ntimeline(fps=25, frames=24)\nturntable(a,0..24,deg=90)';
  changes.eval(src);
  const motion = changes.eval(src.replace('deg=90', 'deg=180'));
  assert.equal(motion.delta.anim_changed, true);
  assert.match(motion.delta_text, /animation changed/);
  const frame = changes.observe({ frame: 12 });
  assert.equal(frame.delta.anim_changed, false);
  assert.equal(frame.delta.unchanged_count, 1);
  assert.deepEqual(frame.summary, changes.summary());
  assert.deepEqual(changes.observe({ frame: 0 }).delta.modified, []);
  const light = changes.eval('env("dark_studio",strength=0.3)', { reset: false });
  assert.equal(light.delta.environment_changed, true);
  assert.equal(changes.observe().delta.environment_changed, undefined);
  // Read binary sampler timestamps independently of the native CLI checker.
  changes.eval(`a=box(1,1,1)
cam("main",pos=(4,-7,3),target=(0,0,0))
anim(a,96..192,to_pos=(8,0,0),ease="linear")
dolly_cam("main",96..192,from=(0,-7,3),to=(8,-7,3),target=(0,0,0),ease="linear")
timeline(fps=24,start=120,end=168)`);
  const clip = Buffer.from(changes.glb());
  const jsonLength = clip.readUInt32LE(12);
  const doc = JSON.parse(clip.toString('utf8', 20, 20 + jsonLength));
  const { samplers, channels } = doc.animations[0];
  assert.equal(channels.length, 3);
  for (const { input } of samplers) {
    const { bufferView, byteOffset = 0, count } = doc.accessors[input];
    const at = 28 + jsonLength + (doc.bufferViews[bufferView].byteOffset ?? 0) + byteOffset;
    assert.equal(clip.readFloatLE(at), 0);
    assert.equal(clip.readFloatLE(at + 4 * (count - 1)), 2);
  }
  changes.eval('timeline(fps=24,frames=4294967295)', { reset: false });
  assert.throws(() => changes.glb(), /camera animation.*frames/);
} finally {
  changes.free();
}

const cutout = new Scene();
try {
  const front = source.replace('project="flat"', 'alpha_mode="mask", project="flat"');
  const options = { width: 79, height: 57, view: 'cam' };
  cutout.addImage('art', 1, 1, red);
  cutout.eval(front);
  const full = cutout.renderStudio(options);
  cutout.addImage('art', 1, 1, rgba(255, 0, 0, 0));
  const hole = cutout.renderStudio(options);
  assert.notDeepEqual(full, hole);
  cutout.addImage('art', 1, 1, rgba(255, 0, 0, 64));
  assert.deepEqual(cutout.renderStudio(options), hole);
  cutout.eval(front.replace('"mask"', '"blend"'));
  const partial = cutout.renderStudio(options);
  assert.notDeepEqual(partial, full);
  assert.notDeepEqual(partial, hole);
  cutout.eval(front.replace('"mask"', '"opaque"'));
  assert.deepEqual(cutout.renderStudio(options), full);
} finally {
  cutout.free();
}

const packed = new Scene();
try {
  const channels = {
    ink: [10, 30, 70, 255, 4, 7, 9, 128],
    satin: [0, 63, 241, 255, 0, 98, 240, 255],
    brass: [0, 14, 120, 255, 0, 99, 221, 255],
    opacity: [0, 192, 0, 255, 0, 128, 0, 255],
  };
  for (const [key, bytes] of Object.entries(channels)) packed.addImage(key, 2, 1, rgba(...bytes));
  packed.eval(`a = cube(1) | mat("finish", base_color_map="ink", roughness_map="satin", metallic_map="brass",
    alpha_map="opacity", alpha_cutoff=0.35, normal_map="ink", normal_scale=0.5, emission_map="ink")`);
  const { mat, doc, pbr, pixels } = glbInfo(packed.glb());
  assert.equal(doc.images.length, 3);
  assert.equal(mat.alphaMode, 'MASK');
  assert(Math.abs(mat.alphaCutoff - 0.35) < 1e-6);
  assert.equal(mat.normalTexture.scale, 0.5);
  assert.deepEqual(pixels(mat.normalTexture), channels.ink);
  assert.deepEqual(pixels(pbr.baseColorTexture), [10, 30, 70, 192, 4, 7, 9, 64]);
  assert.deepEqual(pixels(pbr.metallicRoughnessTexture), [255, 63, 120, 255, 255, 98, 221, 255]);
  packed.addImage('tall', 1, 4097, new Uint8Array(4097 * 4));
  packed.addImage('wide', 4097, 1, new Uint8Array(4097 * 4));
  packed.eval('a = cube(1) | mat("finish", roughness_map="tall", metallic_map="wide")');
  assert.throws(() => packed.glb(), /invalid combined size/);
  packed.eval('set_material(a, "gold")', { reset: false });
  assert.equal(glbInfo(packed.glb()).doc.images, undefined);
  packed.eval('a = cube(1) | mat("finish", orm_map="brass")');
  const orm = glbInfo(packed.glb());
  assert.equal(orm.doc.images.length, 1);
  assert.deepEqual(orm.pixels(orm.mat.occlusionTexture), channels.brass);
} finally {
  packed.free();
}
console.log('Named scene images, GLB pixels, quotas, replacement and snapshot isolation passed');

// Bake materials on a temporary copy, with texture slots that need no
// NeoBlender extras, while preserving the compact default delivery.
const oak = '_x=cube(1)|mat("warm",tex="wood",scale=4.5)\ninst(_x,at=[(0,0,0),(2,0,0)])';
const oakScene = new Scene();
try {
  oakScene.eval(oak);
  const original = oakScene.glb();
  const compact = glbInfo(original);
  assert.equal(compact.mat.extras.neoblender.procedural.type, 'wood_grain');
  assert.equal(compact.doc.images, undefined);
  for (const bakeMaterials of [0, 63, 64.1, 2049, -1, NaN, null, '256']) {
    assert.throws(() => oakScene.glb({ bakeMaterials }), /bakeMaterials/);
  }
  const bytes = oakScene.glb({ bakeMaterials: 128 });
  const { doc, mat, pbr, pixels } = glbInfo(bytes);
  assert.equal(doc.images.length, 3);
  assert.equal(doc.meshes.length, 1);
  assert.equal(mat.extras, undefined);
  assert.deepEqual(pbr.baseColorFactor ?? [1, 1, 1, 1], [1, 1, 1, 1]);
  for (const slot of [pbr.baseColorTexture, pbr.metallicRoughnessTexture, mat.normalTexture]) {
    const data = pixels(slot);
    assert.equal(data.length, 128 * 128 * 4);
    assert.ok(new Set(data).size > 8);
  }
  assert.deepEqual(oakScene.glb(), original);
  assert.deepEqual((await evaluate(oak, { bakeMaterials: 128 })).glb, bytes);
  await assert.rejects(() => evaluate(oak, { bakeMaterials: 128, glb: false }), /requires glb/);
} finally {
  oakScene.free();
}
