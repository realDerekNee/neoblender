// Timing: WASM in Node vs the native `hb` CLI, per example (medians of N runs).
//   node npm/test/bench.mjs [--hb path/to/hb] [--runs 7]
// Columns:
//   eval        DSL -> scene (in-process: native `--json` eval_ms; WASM `Scene.eval` warm median, and the
//               very first call in a fresh process = cold, before V8 tiers up)
//   glb/quad/filmstrip   in-process times of each step (native from the CLI's own timing lines)
//   CLI wall    whole process `eval x.hb --out x.glb --render quad.png` (node startup + wasm compile included)
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { init, Scene } from '../index.js';

const here = fileURLToPath(new URL('.', import.meta.url));
const root = join(here, '..', '..');
const argv = process.argv.slice(2);
const opt = (name, d) => {
  const i = argv.indexOf(name);
  return i >= 0 ? argv[i + 1] : d;
};
const hb = opt('--hb', process.env.HB_BIN || join(root, 'target', 'release', 'neoblender'));
const runs = Number(opt('--runs', 7));
const exDir = join(root, 'examples');
const cli = join(here, '..', 'bin', 'neoblender.js');
const tmp = mkdtempSync(join(tmpdir(), 'hb-bench-'));
const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};
const f = (x) => (x < 10 ? x.toFixed(2) : x.toFixed(1));
const wall = (cmd, args) => {
  const t = performance.now();
  execFileSync(cmd, args, { stdio: 'pipe' });
  return performance.now() - t;
};

const examples = readdirSync(exDir).filter((x) => x.endsWith('.nb')).sort();

// Cold first eval in a fresh process (includes V8's baseline-compiled first execution).
const cold = {};
for (const x of examples) {
  const code = `import {init,Scene} from ${JSON.stringify(join(here, '..', 'index.js'))};import {readFileSync} from 'node:fs';
await init();const s=new Scene();const src=readFileSync(${JSON.stringify(join(exDir, x))},'utf8');const t=performance.now();s.eval(src);console.log(performance.now()-t);`;
  cold[x] = median(Array.from({ length: 3 }, () => Number(execFileSync(process.execPath, ['--input-type=module', '-e', code], { encoding: 'utf8' }))));
}

await init();
const rows = [];
for (const x of examples) {
  const src = readFileSync(join(exDir, x), 'utf8');
  const p = join(exDir, x);
  // native: warm up (first launch of a fresh binary is slow on macOS), then N runs
  execFileSync(hb, ['eval', p, '--json'], { stdio: 'pipe' });
  const nEval = [], nStudio = [], nFilm = [], nWall = [], wWall = [];
  for (let i = 0; i < runs; i++) {
    nEval.push(JSON.parse(execFileSync(hb, ['eval', p, '--json'], { encoding: 'utf8' }).trim().split('\n').pop()).eval_ms);
    const o = execFileSync(hb, ['eval', p, '--render', join(tmp, 'q.png'), '--filmstrip', join(tmp, 'f.png')], { encoding: 'utf8' });
    nStudio.push(Number(/STUDIO .*? in ([\d.]+)ms/.exec(o)[1]));
    nFilm.push(Number(/FILMSTRIP .*? in ([\d.]+)ms/.exec(o)[1]));
    const args = ['eval', p, '--out', join(tmp, 'x.glb'), '--render', join(tmp, 'q.png')];
    nWall.push(wall(hb, args));
    wWall.push(wall(process.execPath, [cli, ...args]));
  }
  // wasm in-process
  const s = new Scene();
  s.eval(src); // warm-up
  const wEval = [], wGlb = [], wStudio = [], wFilm = [];
  for (let i = 0; i < runs; i++) {
    let t = performance.now();
    s.eval(src);
    wEval.push(performance.now() - t);
    t = performance.now();
    s.glb();
    wGlb.push(performance.now() - t);
    t = performance.now();
    s.renderStudio({ width: 800, height: 600, view: 'quad' });
    wStudio.push(performance.now() - t);
    t = performance.now();
    s.renderFilmstrip({ width: 800, height: 600 });
    wFilm.push(performance.now() - t);
  }
  s.free();
  rows.push({
    name: basename(x, '.nb'),
    nEval: median(nEval), wEval: median(wEval), wCold: cold[x], wGlb: median(wGlb),
    nStudio: median(nStudio), wStudio: median(wStudio), nFilm: median(nFilm), wFilm: median(wFilm),
    nWall: median(nWall), wWall: median(wWall),
  });
}
rmSync(tmp, { recursive: true, force: true });

console.log(`native: ${hb}\nnode ${process.version}, ${runs} runs, medians (ms)\n`);
console.log('| example | eval native | eval wasm warm | eval wasm cold | glb wasm | quad native | quad wasm | filmstrip native | filmstrip wasm | CLI wall native | CLI wall wasm |');
console.log('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
for (const r of rows) {
  console.log(`| ${r.name} | ${f(r.nEval)} | ${f(r.wEval)} | ${f(r.wCold)} | ${f(r.wGlb)} | ${f(r.nStudio)} | ${f(r.wStudio)} | ${f(r.nFilm)} | ${f(r.wFilm)} | ${f(r.nWall)} | ${f(r.wWall)} |`);
}
