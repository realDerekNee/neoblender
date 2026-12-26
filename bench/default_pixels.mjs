// Run from the candidate checkout after building both CLI or both npm packages.
// No baseline PNGs in git. Compare decoded pixels from the same input bytes.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { decodePng } from '../npm/test/png.mjs';

const [backend, base, head = '.'] = process.argv.slice(2);
assert(['cpu', 'web'].includes(backend) && base, 'usage: node bench/default_pixels.mjs cpu|web BASE_ROOT [HEAD_ROOT]');
const roots = [resolve(base), resolve(head)];
assert.notEqual(...roots);
const width = 160, height = 96;
const scenes = [
  'examples/01_precision_flange.nb', 'examples/02_studio_product_turntable.nb',
  'examples/03_robot_arm_ik.nb', 'examples/04_architectural_pavilion.nb',
  'bench/scenes/q01_glass_transmission.nb', 'bench/scenes/q02_caustics.nb',
];
const render = [];
const work = mkdtempSync(join(tmpdir(), 'nb-pixels-'));
try {
  for (const [index, root] of roots.entries()) {
    if (backend === 'cpu') {
      render.push(file => {
        const png = join(work, index + '-' + file.split('/').pop() + '.png');
        const result = execFileSync(join(root, 'target/release/neoblender'),
          ['eval', resolve(file), '--pathtrace', png, '-W', String(width), '-H', String(height),
            '--device', 'cpu', '--json'],
          { cwd: work, env: { ...process.env, NEOBLENDER_DAEMON: '0', NB_CACHE_DIR: join(work, 'cache-' + index) } });
        const record = JSON.parse(result.toString().trim().split('\n').at(-1));
        assert.equal(record.artifacts.find(a => a.details?.device === 'cpu')?.details.device, 'cpu');
        return { trace: readFileSync(png) };
      });
    } else {
      const api = await import(pathToFileURL(join(root, 'npm/index.js')));
      await api.init();
      render.push(file => {
        const scene = new api.Scene();
        try {
          scene.eval(readFileSync(file, 'utf8'));
          return { trace: scene.renderPathtrace({width, height}).png, studio: scene.renderStudio({width, height}) };
        } finally {
          scene.free();
        }
      });
    }
  }
  let failed = 0;
  for (const [i, file] of scenes.entries()) {
    const results = [];
    for (const index of i % 2 ? [1, 0] : [0, 1]) results[index] = render[index](file);
    for (const key of Object.keys(results[0])) {
      const [a, b] = results.map(r => decodePng(r[key]));
      for (const img of [a, b]) {
        assert.equal(img.width, width);
        assert.equal(img.height, height);
        assert.equal(img.rgba.length, width * height * 4);
      }
      let changed = 0, max = 0;
      for (let p = 0; p < a.rgba.length; p += 4) {
        let delta = 0;
        for (let c = p; c < p + 4; ++c) delta = Math.max(delta, Math.abs(a.rgba[c] - b.rgba[c]));
        if (delta) changed++;
        max = Math.max(max, delta);
      }
      console.log(JSON.stringify({ backend, file, key, pixels: width * height, changed, max }));
      if (changed) failed++;
    }
  }
  assert.equal(failed, 0, 'default output changed');
} finally {
  rmSync(work, { recursive: true, force: true });
}
