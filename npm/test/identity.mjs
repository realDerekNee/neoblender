// Byte-identity test: WASM build (through the `hyperblend` CLI) vs the native `hb` CLI on examples/*.hb.
//   node npm/test/identity.mjs [--hb path/to/hb] [--examples dir]
// Compares .glb, quad PNG, 3x3 filmstrip PNG, SVG blueprint, and the lint / SCENE text.
// Exit code 1 if any .glb / PNG / text differs.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { comparePng } from './png.mjs';

const here = fileURLToPath(new URL('.', import.meta.url));
const root = join(here, '..', '..');
const argv = process.argv.slice(2);
const opt = (name, d) => {
  const i = argv.indexOf(name);
  return i >= 0 ? argv[i + 1] : d;
};
const hb = opt('--hb', process.env.HB_BIN || join(root, 'target', 'release', 'hb'));
const exDir = opt('--examples', join(root, 'examples'));
const cli = join(here, '..', 'bin', 'hyperblend.js');
const tmp = mkdtempSync(join(tmpdir(), 'hb-identity-'));

/** CLI stdout without lines that contain timings or output paths. */
function stableText(out) {
  return out
    .split('\n')
    .filter((l) => !/^(EXPORT|STUDIO|FILMSTRIP|SVG|DONE|PATHTRACE)\b/.test(l))
    .join('\n');
}

/** SVG with the segments of every path sorted (native edge order comes from a HashMap). */
function normalizeSvg(svg) {
  return svg.replace(/ d="([^"]*)"/g, (_, d) => ` d="${d.split(/(?=M)/).sort().join('')}"`);
}

function glbDiff(a, b) {
  if (a.length !== b.length) return `size ${a.length} vs ${b.length}`;
  let bytes = 0, words = 0;
  for (let i = 0; i < a.length; i += 4) {
    let w = false;
    for (let k = i; k < Math.min(i + 4, a.length); k++) if (a[k] !== b[k]) { bytes++; w = true; }
    if (w) words++;
  }
  return `${bytes} bytes in ${words} 4-byte words differ`;
}

const examples = readdirSync(exDir).filter((f) => f.endsWith('.hb')).sort();
let failed = false;
const rows = [];
for (const f of examples) {
  const n = basename(f, '.hb');
  const src = join(exDir, f);
  const run = (tag, cmd, args) => {
    const o = (ext) => join(tmp, `${n}.${tag}.${ext}`);
    const out = execFileSync(cmd, [...args, 'eval', src, '--lint', '--out', o('glb'), '--render', o('quad.png'), '--view', 'quad',
      '--filmstrip', o('film.png'), '--draw', o('svg')], { encoding: 'utf8' });
    return { out, glb: readFileSync(o('glb')), quad: readFileSync(o('quad.png')), film: readFileSync(o('film.png')), svg: readFileSync(o('svg'), 'utf8') };
  };
  const nat = run('native', hb, []);
  const wsm = run('wasm', process.execPath, [cli]);

  const r = { example: n };
  r.glb = nat.glb.equals(wsm.glb) ? 'identical' : `DIFF (${glbDiff(nat.glb, wsm.glb)})`;
  for (const k of ['quad', 'film']) {
    if (nat[k].equals(wsm[k])) r[k] = 'identical';
    else {
      const c = comparePng(nat[k], wsm[k]);
      r[k] = `DIFF (${c.diffPx}/${c.pixels} px, max delta ${c.maxDelta}, PSNR ${c.psnr.toFixed(1)} dB)`;
    }
  }
  r.svg = nat.svg === wsm.svg ? 'identical' : normalizeSvg(nat.svg) === normalizeSvg(wsm.svg) ? 'same segments (order differs)' : 'DIFF';
  r.text = stableText(nat.out) === stableText(wsm.out) ? 'identical' : 'DIFF';
  if ([r.glb, r.quad, r.film, r.text].some((v) => v !== 'identical') || r.svg === 'DIFF') failed = true;
  rows.push(r);
}

for (const r of rows) {
  console.log(`${r.example}\n  glb:       ${r.glb}\n  quad:      ${r.quad}\n  filmstrip: ${r.film}\n  svg:       ${r.svg}\n  lint+summary text: ${r.text}`);
}
rmSync(tmp, { recursive: true, force: true });
if (failed) {
  console.log(`\nNOT byte-identical against ${hb}.\nIf only last-ulp float / 1-LSB pixel differences remain, the native binary uses the platform libm:` +
    `\nbuild it with \`cargo build --release -p hb-cli --features portable-math\` (see crates/hb-cli/src/portable_math.rs).`);
  process.exit(1);
}
console.log(`\nAll outputs byte-identical to ${hb} (SVG compared by segment set: the native edge order is not deterministic).`);
