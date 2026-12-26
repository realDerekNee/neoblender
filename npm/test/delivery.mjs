// Run with node test/delivery.mjs after building the WASM package.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { evaluate, init, Scene, setAgxLut } from '../index.js';

const plate = 'plate = cube(1) | ground()\nknob = cube(0.1) | on(plate)\nexpect("touch", knob, plate)';
const gap = 'knob = knob | move(0,0,0.002)';
await init();
const scene = new Scene();
try {
  const motion = 'a = cube(1)\nanim(a,0..10,move=(2,0,0),ease="linear")';
  assert.equal(scene.eval(motion, { frame: 5 }).summary.objects.a.pos[0], 1);
  const edited = scene.eval('anim(a,0..10,move=(8,0,0),ease="linear")', { reset: false, frame: 5 });
  assert.equal(edited.summary.objects.a.pos[0], 4);
  assert.equal(edited.summary.anim_tracks, 1);
  const clip = scene.glb();
  assert.throws(() => scene.eval('timeline(fps=0)', { reset: false }), /fps must be positive/);
  assert.throws(() => scene.eval('timeline(start=1.5,end=3)'), /whole frame/);
  assert.deepEqual(scene.glb(), clip);

  const arm = `rig("arm") {
    bone("pivot",head=(0,0,0),tail=(0,0,1))
  }
  tool = cube(.2) | move(0,0,1) | attach("arm.pivot")
  ik("arm",tip="pivot",0..20,from=(0,0,1),to=(.5,0,.5))`;
  scene.eval(arm);
  const shortClip = scene.glb();
  const huge = scene.eval('timeline(end=4294967295)', { reset: false });
  assert.throws(() => scene.glb(), /IK bake exceeds/);
  assert.deepEqual(scene.observe().summary, huge.summary);
  scene.eval('timeline(end=20)', { reset: false });
  assert.deepEqual(scene.glb(), shortClip);

  assert.equal(scene.eval(plate, { requireExpect: true }).expect.passed, 1);
  const edit = { reset: false, requireExpect: true };
  assert.equal(scene.eval('plate = plate | scale(1,1,2)', edit).expect.passed, 1);
  const accepted = scene.glb();
  scene.snapshot('warm');
  scene.snapshot('base');
  assert.deepEqual(scene.listSnapshots(), ['base', 'warm']);
  assert.equal(scene.deleteSnapshot('warm'), true);
  assert.equal(scene.deleteSnapshot('warm'), false);
  assert.deepEqual(scene.listSnapshots(), ['base']);
  assert.throws(() => scene.rollback('warm'), /not found/);
  scene.rollback('base');
  assert.equal(scene.deleteSnapshot('base'), true);
  assert.deepEqual(scene.listSnapshots(), []);
  assert.deepEqual(scene.glb(), accepted);
  assert.throws(() => scene.eval(gap, edit), /2\.00 mm apart/);
  assert.throws(() => scene.eval('x = cube(1)', { requireExpect: true }), /no expect/);
  for (const invalid of [0, -1, 1.5, Infinity, NaN, 2 ** 32]) {
    assert.throws(() => scene.renderStudio({ width: invalid }), RangeError);
    assert.throws(() => scene.renderFilmstrip({ height: invalid }), RangeError);
    assert.throws(() => scene.renderPathtrace({ samples: invalid }), RangeError);
  }
  for (const samples of [0, 2, 8, 16.2, '4', null, NaN, 2 ** 32 + 4]) {
    assert.throws(() => scene.renderStudio({ samples }), RangeError);
    assert.throws(() => scene.renderFilmstrip({ samples }), RangeError);
  }
  assert.throws(() => scene.renderStudio({ samples: 16, width: 8192, height: 8192 }), RangeError);
  assert.throws(() => scene.renderStudio({ frame: NaN }), RangeError);
  assert.throws(() => scene.renderFilmstrip({ width: 1, height: 0xFFFFFFFF }), RangeError);
  assert.throws(() => scene.renderPathtrace({ exposure: 1e120 }), RangeError);
  assert.throws(() => scene.renderPathtrace({ width: 65536, height: 65536 }), RangeError);
  assert.throws(() => scene.renderPathtrace({ denoise: 'false' }), TypeError);
  assert.deepEqual(scene.glb(), accepted);

  const hinge = `units("m")
timeline(fps=24,frames=10)
rig("arm") {
  bone("pivot",head=(0,0,0),tail=(0,0,1))
}
pin = box(.2,.2,.2) | move(0,0,1) | skin("arm") | mat("gold")
stop = box(.2,.2,.2) | move(1.2,0,0) | mat("steel")
pose("arm","pivot",0..10,from=(0,0,0),to=(0,90,0),ease="linear")
cam("c",pos=(1,-3,0),target=(1,0,0),lens=120)
expect("apart",pin,stop,frame=0)
expect("touch",pin,stop,frame=10)
expect("in_frame",pin,frame=10)`;
  assert.equal(scene.eval(hinge, { requireExpect: true }).expect.passed, 3);
  const posed = scene.glb();
  const opts = { width: 143, height: 97, view: 'cam', frame: 2.5 };
  const one = scene.renderStudio(opts);
  assert.deepEqual(one, scene.renderStudio({ ...opts, samples: 1 }));
  const four = scene.renderStudio({ ...opts, samples: 4 });
  assert.notDeepEqual(one, four);
  assert.notDeepEqual(four, scene.renderStudio({ ...opts, samples: 16 }));
  assert.deepEqual(four, (await evaluate(hinge, { ...opts, studioSamples: 4, render: 'cam' })).render);
  await assert.rejects(evaluate(hinge, { studioSamples: 4 }), /render or filmstrip/);
  assert.throws(() => scene.eval('rig("a") { bone("b",parent="b",head=(0,0,0)) }'), /cycle/);
  assert.throws(() => scene.eval('limit_loc(pin,min=(0,1,0),max=(0,0,0))', edit), /y limits/);
  assert.deepEqual(scene.glb(), posed);

  const atStill = hinge.replaceAll(',frame=10)', ')');
  for (const frame of [NaN, Infinity, null, '10']) {
    assert.throws(() => scene.eval('a=cube(1)', { frame }), RangeError);
    assert.throws(() => scene.lint({ frame }), RangeError);
  }
  assert.throws(() => scene.eval(atStill, { frame: 0, requireExpect: true }), /EXPECT/);
  assert.deepEqual(scene.glb(), posed);
  const at10 = scene.eval(atStill, { frame: 10, requireExpect: true });
  assert.equal(at10.expect.passed, 3);
  assert.deepEqual(at10.expect.results.map(r => r.frame), [0, 10, 10]);
  assert.equal(scene.summary().objects.pin.pos[0], 1);
  assert.equal(scene.lint({ frame: 10 }).report.contacts.length, 1);
  assert.equal(scene.lint({ frame: 0 }).report.contacts.length, 0);
  assert.deepEqual(scene.glb(), posed);
  const middle = await evaluate(atStill, { frame: 2.5, glb: false });
  assert.ok(Math.abs(middle.summary.objects.pin.pos[0] - Math.sin(Math.PI / 8)) < 1e-12);
  assert.equal(middle.expect.failed, 2);
  assert.equal(middle.lint.report.contacts.length, 0);

  // Loose bounding boxes alone cannot prove contact.
  scene.eval('units("m")\na=torus(.4,.09,32,16)\nb=sphere(.1,32,16)');
  assert.deepEqual(scene.lint().report.contacts, []);
  scene.eval('units("mm")\na=box(20,20,20)\nb=box(4,4,4)');
  const nested = scene.lint();
  assert.match(nested.text, /INSIDE\[b -> a\]/);
  assert.doesNotMatch(nested.text, /INTERSECT\[/);
  assert.equal(nested.report.contacts[0].relation.status, 'NEAR_GAP');
  assert.equal(nested.report.contacts[0].relation.gap_m, 0.008);
} finally {
  scene.free();
}
const loose = await evaluate(plate + '\n' + gap);
assert.equal(loose.expect.failed, 1);
assert.match(loose.expect_text, /2\.00 mm apart/);
await assert.rejects(evaluate(plate + '\n' + gap, { requireExpect: true }), /2\.00 mm apart/);

const dir = mkdtempSync(join(tmpdir(), 'nb-delivery-'));
try {
  const out = join(dir, 'test.glb');
  const cli = fileURLToPath(new URL('../bin/neoblender.js', import.meta.url));
  const run = (input) => spawnSync(process.execPath,
    [cli, 'eval', '-', '--require-expect', '--json', '--lint', '--out', out], { input, encoding: 'utf8' });
  writeFileSync(out, 'kept');
  for (const input of ['a = cube(1)', plate + '\n' + gap]) {
    const r = run(input);
    assert.equal(r.status, 1, r.stderr);
    assert.equal(JSON.parse(r.stdout).error.code, 'EXPECT');
    assert.equal(readFileSync(out, 'utf8'), 'kept');
  }
  for (const args of [['-W', '9px'], ['-H', '-1'], ['-s', '1.2'], ['--frame', 'NaN'], ['--exposure', '1e80'],
    ['--studio-samples', '4'], ['--studio-samples', '8', '--render', join(dir, 'bad.png')],
    ['--transparent'], ['--transparent', '--render', join(dir, 'bad.png')],
    ['--contact-shadow'], ['--contact-shadow', '0,.3,.8', '--pt', join(dir, 'bad.png')],
    ['--transparent', '--pt', join(dir, 'bad.png'), '-W', '8192', '-H', '8192'],
    // Coverage caps the pixel count even without denoising. The size
    // must fail before the GLB from this same command is written.
    ['--transparent', '--no-denoise', '--pt', join(dir, 'bad.png'), '-W', '8192', '-H', '8192'],
    ...['0,0,1', '0,,1', '.5,1', '0,.1,1,1', 'NaN,1,0', '0,.5,1.00000001', '1e60,1,0',
        '0,1e-90,0', '0,.5,-1e-90', '0,0x1,1', '0,.5,'].map(v => [
      '--transparent', '--pt', join(dir, 'bad.png'), '--contact-shadow', v]),
    ['--transparent', '--pt', join(dir, 'bad.png'), '--contact-shadow', '0,1,1', '--contact-shadow', '0,1,1'],
    ['--seed'], ['--seed', '42'], ['--pt', join(dir, 'bad.png'), '--seed', '-1'],
    ['--pt', join(dir, 'bad.png'), '--seed', '4e3'], ['--pt', join(dir, 'bad.png'), '--seed', '4294967296'],
    ['--pt', join(dir, 'bad.png'), '--seed', '0', '--seed', '9'],
    ['--glass-samples'], ['--glass-samples', '24'], ['--glass-samples', '0', '--pt', join(dir, 'bad.png')],
    ['--pt', join(dir, 'bad.png'), '--glass-samples', '7', '-s', '8'],
    ['--pt', join(dir, 'bad.png'), '--glass-samples', '4294967296'],
    ['--render', join(dir, 'large.png'), '-W', '65536', '-H', '65536']]) {
    const r = spawnSync(process.execPath, [cli, 'eval', '-', '--out', out, '--json', ...args],
      { input: plate, encoding: 'utf8' });
    assert.equal(r.status, 1, r.stderr);
    assert.equal(JSON.parse(r.stdout).error.code, 'ARGUMENT');
    assert.equal(readFileSync(out, 'utf8'), 'kept');
  }
  const preview = join(dir, 'aa.png');
  const aa = spawnSync(process.execPath, [cli, 'eval', '-', '--render', preview, '--studio-samples', '4',
    '--view', 'iso', '-W', '109', '-H', '91'], { input: plate, encoding: 'utf8' });
  assert.equal(aa.status, 0, aa.stderr);
  const expected = await evaluate(plate, { render: 'iso', studioSamples: 4, width: 109, height: 91 });
  assert.deepEqual(readFileSync(preview), Buffer.from(expected.render));

  // Native eval inherits shot()'s view and exposure unless independently
  // overridden. Use an explicit grade as a reference on this same engine.
  const gradedSource = 'x=cube(1)\nshot("hero_dark",subject=x,view="standard",exposure=-4)';
  const size = { width: 32, height: 20, samples: 1, denoise: false };
  const shotScene = new Scene();
  let snapshot, mix;
  try {
    shotScene.eval(gradedSource);
    const trace = overrides => shotScene.renderPathtrace({ ...size, ...overrides }).png;
    const reference = trace({ look: 'standard', exposure: -4 });
    const reset = trace({ look: 'agx', exposure: 0 });
    assert.notDeepEqual(reference, reset);
    assert.deepEqual(trace({}), reference);
    assert.deepEqual(trace({ exposure: 0 }), trace({ look: 'standard', exposure: 0 }));
    assert.deepEqual(trace({ look: 'agx' }), trace({ look: 'agx', exposure: -4 }));
    const outPng = join(dir, 'graded.png');
    const node = spawnSync(process.execPath, [cli, 'eval', '-', '--pt', outPng,
      '-s', '1', '-W', '32', '-H', '20', '--no-denoise', '--json'], { input: gradedSource, encoding: 'utf8' });
    assert.equal(node.status, 0, node.stderr);
    assert.equal(JSON.parse(node.stdout).pathtrace.look, 'standard');
    assert.deepEqual(readFileSync(outPng), Buffer.from(reference));
    snapshot = shotScene.createPreview(size);
    mix = shotScene.captureLightMix(size);
    shotScene.eval('x=cube(1)');
    assert.deepEqual(trace({}), trace({ look: 'agx', exposure: 0 }));
    snapshot.advance();
    assert.deepEqual(snapshot.png(), reference);
    assert.deepEqual(snapshot.png({ look: 'agx', exposure: 0 }), reset);
    assert.equal(mix.settings.look, 'standard');
    assert.equal(mix.settings.exposure, -4);
    assert.deepEqual(mix.png(), reference);
  } finally {
    snapshot?.free();
    mix?.free();
    shotScene.free();
  }

  const script = 'p=sphere(.75,16,8) | mat("clear_glass",transmission=.96)\n' +
    'cam("hero",pos=(0,-3.2,0),target=(0,0,0),lens=40)';
  const focused = join(dir, 'glass.png');
  const glass = spawnSync(process.execPath, [cli, 'eval', '-', '--pathtrace', focused, '--json',
    '--glass-samples', '7', '-s', '2', '-W', '51', '-H', '31'], { input: script, encoding: 'utf8' });
  assert.equal(glass.status, 0, glass.stderr);
  const report = JSON.parse(glass.stdout);
  assert.deepEqual(report.pathtrace, { requested_spp: 2, requested_glass_spp: 7, look: 'agx', agx_profile: 'analytic' });
  const direct = await evaluate(script, { glb: false, width: 51, height: 31, pathtrace: { samples: 2, glassSamples: 7 } });
  assert.deepEqual(readFileSync(focused), Buffer.from(direct.pathtrace.png));
  await assert.rejects(evaluate(script, { glassSamples: 7 }), /inside the pathtrace/);
  await assert.rejects(evaluate(script, { seed: 42 }), /inside the pathtrace/);
  await assert.rejects(evaluate(script, { transparent: true }), /inside the pathtrace/);
  const clear = join(dir, 'cutout.png');
  const cutout = spawnSync(process.execPath, [cli, 'eval', '-', '--pt', clear, '--json', '--transparent',
    '--glass-samples', '7', '--seed', '0', '-s', '2', '-W', '51', '-H', '31'], { input: script, encoding: 'utf8' });
  assert.equal(cutout.status, 0, cutout.stderr);
  assert.deepEqual(JSON.parse(cutout.stdout).pathtrace, { ...report.pathtrace, seed: 0, transparent: true });
  const rgba = await evaluate(script, { glb: false, width: 51, height: 31,
    pathtrace: { transparent: true, seed: 0, samples: 2, glassSamples: 7 } });
  assert.equal(rgba.pathtrace.stats.transparent, true);
  assert.deepEqual(readFileSync(clear), Buffer.from(rgba.pathtrace.png));
  await assert.rejects(evaluate(script, { contactShadow: {} }), /inside the pathtrace/);
  const shaded = spawnSync(process.execPath, [cli, 'eval', '-', '--pt', clear, '--json', '--transparent',
    '--contact-shadow', '-.5, 5e-1,0.75', '--glass-samples', '7', '--seed', '0', '-s', '2', '-W', '51', '-H', '31'],
    { input: script, encoding: 'utf8' });
  assert.equal(shaded.status, 0, shaded.stderr);
  const contactShadow = { z: -.5, radius: .5, opacity: .75 };
  assert.deepEqual(JSON.parse(shaded.stdout).pathtrace, { ...report.pathtrace, seed: 0, transparent: true,
    contact_shadow: contactShadow });
  const contact = await evaluate(script, { glb: false, width: 51, height: 31,
    pathtrace: { transparent: true, seed: 0, samples: 2, glassSamples: 7, contactShadow } });
  assert.deepEqual(contact.pathtrace.stats.contact_shadow, contactShadow);
  assert.deepEqual(readFileSync(clear), Buffer.from(contact.pathtrace.png));
  for (const seed of [0, 4294967295]) {
    const shotPath = join(dir, 'seed.png');
    const cliSeed = spawnSync(process.execPath, [cli, 'eval', '-', '--pathtrace', shotPath, '--json',
      '--seed', String(seed), '--glass-samples', '7', '-s', '2', '-W', '51', '-H', '31'], { input: script, encoding: 'utf8' });
    assert.equal(cliSeed.status, 0, cliSeed.stderr);
    assert.equal(JSON.parse(cliSeed.stdout).pathtrace.seed, seed);
    const shot = await evaluate(script, { glb: false, width: 51, height: 31, pathtrace: { samples: 2, glassSamples: 7, seed } });
    assert.equal(shot.pathtrace.stats.seed, seed);
    assert.deepEqual(readFileSync(shotPath), Buffer.from(shot.pathtrace.png));
    assert.notDeepEqual(shot.pathtrace.png, direct.pathtrace.png);
  }
  // Preflight the table and its path before writing any output.
  const lut = join(dir, 'base.cube');
  const cube = 'LUT_3D_SIZE 2\n' + '0 1 0\n'.repeat(8);
  const paint = (...args) => spawnSync(process.execPath,
    [cli, 'eval', '-', '--out', out, '--json', '-W', '51', '-H', '31', '-s', '2', ...args],
    { input: script, encoding: 'utf8' });
  for (const [src, args, code] of [
    [cube, ['--agx-lut', lut], 'ARGUMENT'],
    [cube, ['--pt', focused, '--agx-lut'], 'ARGUMENT'],
    [cube, ['--pt', focused, '--agx-lut', dir], 'ARGUMENT'],
    [cube, ['--pt', focused, '--look', 'standard', '--agx-lut', lut], 'ARGUMENT'],
    [cube, ['--pt', lut, '--agx-lut', lut], 'OUTPUT_CONFLICT'],
    ['LUT_3D_SIZE 2\n', ['--pt', focused, '--agx-lut', lut], 'EVAL'],
  ]) {
    writeFileSync(lut, src);
    const failed = paint(...args);
    assert.equal(failed.status, 1, failed.stderr);
    assert.equal(JSON.parse(failed.stdout).error.code, code);
    assert.equal(readFileSync(lut, 'utf8'), src);
    assert.equal(readFileSync(out, 'utf8'), 'kept');
    assert.deepEqual(readFileSync(focused), Buffer.from(direct.pathtrace.png));
  }
  writeFileSync(lut, cube);
  const green = paint('--pt', focused, '--agx-lut', lut, '--look', 'agx-punchy');
  assert.equal(green.status, 0, green.stderr);
  assert.equal(JSON.parse(green.stdout).pathtrace.agx_profile, setAgxLut(cube));
  const graded = await evaluate(script, { glb: false, width: 51, height: 31, pathtrace: { samples: 2, look: 'agx-punchy' } });
  assert.deepEqual(readFileSync(focused), Buffer.from(graded.pathtrace.png));
  setAgxLut(null);
  const ok = run(plate);
  assert.equal(ok.status, 0, ok.stderr);
  assert.equal(JSON.parse(ok.stdout).expect.passed, 1);
  assert.equal(readFileSync(out).subarray(0, 4).toString(), 'glTF');
} finally {
  rmSync(dir, { recursive: true, force: true });
}
console.log('Node/WASM delivery checks passed');
