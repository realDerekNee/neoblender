#!/usr/bin/env node
// `neoblender` CLI: the `neoblender eval` subset that runs in WebAssembly, with the same flags and output lines.
import { readFileSync, writeFileSync, mkdirSync, lstatSync, statSync, realpathSync } from 'node:fs';
import { basename, dirname, extname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { init, Scene, version, features, setAgxLut, NeoBlenderError } from '../index.js';

const NATIVE_ONLY = {
  '--blend': 'native .blend output needs the Blender bridge',
  '--cycles': 'Cycles rendering needs the Blender bridge',
  '--eevee': 'EEVEE rendering needs the Blender bridge',
  '--mp4': 'video export needs ffmpeg',
  '--mp4-pathtrace': 'video export needs ffmpeg',
};

function usage() {
  return `NeoBlender (neoblender) ${version()} — WebAssembly build of hb (no install, no native deps)

USAGE:
  neoblender eval <script.nb | -> [options]
    --out <file.glb>       Export binary glTF (repeatable; .obj/.stl/.3mf/.usda/.blend need native hb)
    --bake-materials N     Bake GLB procedural maps at N x N pixels (64..2048) for other viewers
    --render <out.png>     CPU studio preview (--view quad|iso|cam|front|right|left|back|top)
    --studio-samples N     Subpixel samples for --render and --filmstrip (1, 4 or 16, default 1)
    --filmstrip <out.png>  3x3 animation contact sheet with 3D motion trails
    --draw <out.svg>       Dimensioned 4-view technical SVG blueprint${
      features().includes('pathtrace')
        ? `
    --pathtrace <out.png>  CPU path tracer (single-threaded here; A-Trous denoiser, analytic AgX by default)
    --samples N --glass-samples N (total on visible glass, at least --samples)
    --seed N (path tracing, 0 through 4294967295)
    --transparent (path-traced PNG with straight alpha)
    --contact-shadow <z,radius,opacity> (ambient contact on a horizontal plane, needs --transparent)
    --no-denoise --look agx|agx-punchy|standard --exposure EV
    --agx-lut <base.cube>  Use a local AgX Base sRGB table with agx or agx-punchy`
        : ''
    }
    --width N --height N --frame F --lint --require-expect --json

  neoblender skill         Print the agent DSL cheatsheet (SKILL.md)
  neoblender --version

Not in the WebAssembly build (use the native hb): --blend, --cycles, --eevee, --mp4, OIDN denoising,
mesh import via load(), neoblender mcp / serve / inspect / blender.`;
}

// Resolve existing links and compare device/inode pairs. For a new file,
// resolve its closest existing ancestor before appending the missing names.
function fileKey(path, parents) {
  const stat = (p) => statSync(p, { bigint: true, throwIfNoEntry: false });
  const name = (p) => 'name:' + (process.platform === 'darwin' || process.platform === 'win32' ? p.toLowerCase() : p);
  const id = (s) => {
    if (s?.isDirectory()) throw new NeoBlenderError(`path conflict: ${path} is a directory`, 'eval');
    return s && s.ino !== 0n ? `file:${s.dev}:${s.ino}` : null;
  };
  if (!path || ['.', '..'].includes(basename(path)) || path.endsWith('/') ||
      (process.platform === 'win32' && path.endsWith('\\'))) {
    throw new NeoBlenderError(`path conflict: expected a file name for ${path}`, 'eval');
  }
  const found = id(stat(path));
  if (found) return found;
  const tail = [];
  let head = path;
  while (!lstatSync(head, { throwIfNoEntry: false })) {
    const parent = dirname(head);
    if (parent === head) throw new Error(`cannot resolve ${path}`);
    tail.push(basename(head));
    head = parent;
  }
  let full = realpathSync.native(head);
  let info = stat(full);
  for (const part of tail.reverse()) {
    // Even a prefix later removed by ".." may have to be created.
    if (!info) parents.add(name(full));
    else if (!info.isDirectory()) throw new NeoBlenderError(`path conflict: ${full} is not a directory`, 'eval');
    full = join(full, part);
    if (lstatSync(full, { throwIfNoEntry: false })) full = realpathSync.native(full);
    info = stat(full);
  }
  return id(info) || name(full);
}

function checkDestinations(source, paths, lutPath) {
  const names = new Map();
  const directories = new Set();
  function add(path, label) {
    const parents = new Set();
    let key;
    try {
      key = fileKey(path, parents);
    } catch (e) {
      if (e.code !== 'ENOTDIR') throw e;
      throw new NeoBlenderError(`path conflict: a parent of ${path} is not a directory`, 'eval');
    }
    if (names.has(key)) {
      throw new NeoBlenderError(`path conflict: ${label} ${path} and ${names.get(key)} refer to the same file`, 'eval');
    }
    for (const dir of parents) {
      if (names.has(dir)) {
        throw new NeoBlenderError(`path conflict: ${path} needs ${names.get(dir)} to be a directory`, 'eval');
      }
      directories.add(dir);
    }
    if (directories.has(key)) {
      throw new NeoBlenderError(`path conflict: ${path} is also required as a directory`, 'eval');
    }
    names.set(key, label + ' ' + path);
  }
  if (source !== null && source !== '-') add(source, 'input');
  if (lutPath !== null) add(lutPath, 'AgX table');
  for (const path of paths) {
    if (path !== null) add(path, 'output');
  }
}

function writeOut(path, data) {
  const dir = dirname(path);
  if (dir && dir !== '.') mkdirSync(dir, { recursive: true });
  writeFileSync(path, data);
}

function readStdin() {
  try {
    return readFileSync(0, 'utf8');
  } catch (e) {
    throw new NeoBlenderError(`read stdin: ${e.message}`, 'eval');
  }
}

function cmdEval(args) {
  const t0 = performance.now();
  let scriptPath = null, lutPath = null;
  const outs = [];
  let studioOut = null, view = 'quad', filmstripOut = null, svgOut = null, ptOut = null;
  let width = 800, height = 600, samples = 12, frame, studioSamples, bakeMaterials, glassSamples, seed, contactShadow;
  let noDenoise = false, transparent = false, look, exposure, doLint = false, requireExpect = false, json = false;

  const num = (v, flag) => {
    const n = Number(v);
    if (!Number.isInteger(n) || n <= 0 || n > 0xFFFFFFFF) {
      throw new RangeError(`${flag} must be a positive 32-bit integer`);
    }
    return n;
  };
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    const hasVal = i + 1 < args.length;
    if (NATIVE_ONLY[a]) {
      throw new NeoBlenderError(`${a} is not available in the WebAssembly build (${NATIVE_ONLY[a]}); use the native hb`, 'eval');
    }
    if ((a === '--out' || a === '-o') && hasVal) outs.push(args[++i]);
    else if ((a === '--render' || a === '--studio') && hasVal) studioOut = args[++i];
    else if (a === '--view' && hasVal) view = args[++i];
    else if (a === '--bake-materials') {
      bakeMaterials = num(args[++i], a);
      if (bakeMaterials < 64 || bakeMaterials > 2048) throw new RangeError('--bake-materials must be from 64 to 2048');
    }
    else if (a === '--agx-lut') {
      if (!hasVal || !args[i + 1] || lutPath !== null) throw new RangeError('--agx-lut expects one file');
      lutPath = args[++i];
    }
    else if (a === '--transparent') transparent = true;
    else if (a === '--contact-shadow') {
      const parts = hasVal ? args[++i].split(',').map(v => v.trim()) : [];
      if (contactShadow || parts.length !== 3 || parts.some(v => !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(v))) {
        throw new RangeError('--contact-shadow expects one z,radius,opacity triple');
      }
      const [z, radius, opacity] = parts.map(Number);
      if (![z, radius, opacity].every(v => Number.isFinite(Math.fround(v))) ||
          !(Math.fround(radius) > 0) || opacity < 0 || opacity > 1) {
        throw new RangeError('--contact-shadow needs finite z, positive radius and opacity in [0, 1]');
      }
      contactShadow = { z, radius, opacity };
    }
    else if (a === '--glass-samples') glassSamples = num(args[++i], a);
    else if (a === '--seed') {
      const value = args[++i];
      if (seed !== undefined || !/^\+?\d+$/.test(value) || Number(value) > 0xFFFFFFFF) {
        throw new RangeError('--seed expects one unsigned 32-bit number');
      }
      seed = Number(value);
    }
    else if (a === '--studio-samples') {
      studioSamples = num(args[++i], a);
      if (![1, 4, 16].includes(studioSamples)) throw new RangeError('--studio-samples must be 1, 4 or 16');
    }
    else if (a === '--filmstrip' && hasVal) filmstripOut = args[++i];
    else if ((a === '--draw' || a === '--svg') && hasVal) svgOut = args[++i];
    else if ((a === '--pathtrace' || a === '--pt') && hasVal) ptOut = args[++i];
    else if ((a === '--width' || a === '-W') && hasVal) width = num(args[++i], a);
    else if ((a === '--height' || a === '-H') && hasVal) height = num(args[++i], a);
    else if ((a === '--samples' || a === '-s') && hasVal) samples = num(args[++i], a);
    else if ((a === '--frame' || a === '-f') && hasVal) {
      const input = args[++i];
      if (!input.trim()) throw new RangeError('frame must be finite');
      frame = Number(input);
      if (!Number.isFinite(frame)) throw new RangeError('frame must be finite');
    } else if (a === '--no-denoise') noDenoise = true;
    else if ((a === '--look' || a === '--view-transform') && hasVal) {
      look = args[++i];
      if (!['agx', 'agx-punchy', 'agx_punchy', 'punchy', 'standard', 'srgb', 'none', 'aces-three', 'neutral', 'agx-three', 'reinhard', 'cineon'].includes(look.toLowerCase())) {
        throw new NeoBlenderError(`unknown view transform '${look}'`, 'eval');
      }
    } else if (a === '--exposure' && hasVal) {
      exposure = Number(args[++i]);
      if (!Number.isFinite(Math.fround(exposure))) throw new RangeError('exposure must be finite in f32');
    } else if (a === '--require-expect') requireExpect = true;
    else if (a === '--lint') doLint = true;
    else if (a === '--json') json = true;
    else if (scriptPath === null) scriptPath = a;
    else throw new NeoBlenderError(`unknown eval option '${a}'`, 'eval');
  }
  // Validate every requested output before the first export.
  if (contactShadow) {
    if (!transparent) throw new RangeError('--contact-shadow requires --transparent');
    if (!features().includes('contact-shadow')) {
      throw new NeoBlenderError('--contact-shadow: this build does not support contact shadows', 'eval');
    }
  }
  if (transparent) {
    if (!ptOut) throw new RangeError('--transparent requires --pathtrace');
    if (!features().includes('transparent-film')) {
      throw new NeoBlenderError('--transparent: this build does not support transparent film', 'eval');
    }
  }
  if (seed !== undefined) {
    if (!ptOut) throw new RangeError('--seed requires --pathtrace');
    if (!features().includes('pathtrace-seed')) {
      throw new NeoBlenderError('--seed: this build does not support a path tracing seed', 'eval');
    }
  }
  if (glassSamples !== undefined) {
    if (!ptOut) throw new RangeError('--glass-samples requires --pathtrace');
    if (glassSamples < samples) throw new RangeError('--glass-samples must be at least --samples');
    if (glassSamples > samples && !features().includes('glass-samples')) {
      throw new NeoBlenderError('--glass-samples: this build does not include glass sampling', 'eval');
    }
  }
  if (bakeMaterials !== undefined && !outs.length) throw new RangeError('--bake-materials requires --out <file.glb>');
  if (studioSamples !== undefined && !studioOut && !filmstripOut) {
    throw new RangeError('--studio-samples requires --render or --filmstrip');
  }
  const studioBytes = (studioSamples ?? 1) === 1 ? 53 : 65;
  const pixelBytes = Math.max(ptOut ? (noDenoise ? 24 : 60) + (transparent ? 5 : 0) : 0, studioOut ? studioBytes : 0);
  const cells = Math.max(200, Math.floor(width / 3)) * Math.max(150, Math.floor(height / 3));
  if (width * height * pixelBytes > 0xFFFFFFFF || (filmstripOut && cells * (9 * 8 + studioBytes) > 0xFFFFFFFF)) {
    throw new RangeError('image dimensions exceed WASM32 memory');
  }
  for (const o of outs) {
    if (extname(o).toLowerCase() !== '.glb') {
      throw new NeoBlenderError(
        `--out ${o}: only .glb export is available in the WebAssembly build (.obj/.stl/.3mf/.usda/.blend need the native hb)`,
        'eval',
      );
    }
  }
  if (ptOut && !features().includes('pathtrace')) {
    throw new NeoBlenderError('--pathtrace: this build was compiled without the path tracer', 'eval');
  }

  if (lutPath !== null) {
    if (!ptOut) throw new RangeError('--agx-lut requires --pathtrace');
    const file = statSync(lutPath, { throwIfNoEntry: false });
    if (!file?.isFile() || file.size > 64 * 1024 * 1024) {
      throw new RangeError('--agx-lut expects a regular .cube file up to 64 MiB');
    }
    setAgxLut(readFileSync(lutPath));
  }

  let src;
  if (scriptPath === null || scriptPath === '-') src = readStdin();
  else {
    try {
      src = readFileSync(scriptPath, 'utf8');
    } catch (e) {
      throw new NeoBlenderError(`read ${scriptPath}: ${e.message}`, 'eval');
    }
  }

  checkDestinations(scriptPath, [...outs, studioOut, filmstripOut, svgOut, ptOut], lutPath);
  const scene = new Scene();
  const tEval = performance.now();
  const r = scene.eval(src, { requireExpect, frame });
  const evalMs = performance.now() - tEval;
  if (ptOut) {
    ({ look, exposure } = scene._display({ look, exposure }));
    if (lutPath !== null && !['agx', 'agx-punchy', 'agx_punchy', 'punchy'].includes(look.toLowerCase())) {
      throw new RangeError('--agx-lut requires the agx or agx-punchy view');
    }
  }

  const lint = doLint ? scene.lint({ width, height, frame }) : undefined;
  if (!json && lint) console.log(lint.cliText);
  if (!json && r.expect_text) console.log(r.expect_text);
  const bytes = outs.length ? scene.glb({ bakeMaterials }) : undefined;
  for (const o of outs) {
    writeOut(o, bytes);
    if (!json) console.log(`EXPORT ${o}: Exported GLB (${bytes.length} bytes) to ${o}`);
  }
  if (studioOut) {
    const t = performance.now();
    writeOut(studioOut, scene.renderStudio({ width, height, view, frame, samples: studioSamples }));
    if (!json) console.log(`STUDIO ${studioOut}: ${width}x${height} in ${(performance.now() - t).toFixed(2)}ms`);
  }
  if (filmstripOut) {
    const t = performance.now();
    const png = scene.renderFilmstrip({ width, height, samples: studioSamples });
    writeOut(filmstripOut, png);
    const cw = Math.max(Math.floor(width / 3), 200), ch = Math.max(Math.floor(height / 3), 150);
    if (!json) {
      console.log(`FILMSTRIP ${filmstripOut}: 3x3 (${cw * 3}x${ch * 3}) in ${(performance.now() - t).toFixed(2)}ms`);
    }
  }
  let profile, contactStats;
  if (ptOut) {
    const { png, stats } = scene.renderPathtrace({ width, height, samples, glassSamples, seed, transparent, contactShadow, frame, denoise: !noDenoise, look, exposure });
    profile = stats.agx_profile;
    contactStats = stats.contact_shadow;
    writeOut(ptOut, png);
    if (!json) {
      console.log(`PATHTRACE ${ptOut}: ${width}x${height} ${samples}spp${glassSamples > samples ? ` (${glassSamples} on glass)` : ''} in ${stats.total_ms.toFixed(1)}ms (single-threaded, denoise via ${stats.denoiser})`);
    }
  }
  if (svgOut) {
    const t = performance.now();
    writeOut(svgOut, scene.blueprintSvg({ frame }));
    if (!json) console.log(`SVG ${svgOut}: ${(performance.now() - t).toFixed(2)}ms`);
  }

  if (json) {
    const report = { ok: true, eval_ms: evalMs, total_ms: performance.now() - t0, frame, summary: r.summary, expect: r.expect, lint };
    if (ptOut) {
      report.pathtrace = { requested_spp: samples, look };
      if (transparent) report.pathtrace.transparent = true;
      if (contactStats) report.pathtrace.contact_shadow = contactStats;
      if (seed !== undefined) report.pathtrace.seed = seed;
      if (glassSamples > samples) report.pathtrace.requested_glass_spp = glassSamples;
      if (profile) report.pathtrace.agx_profile = profile;
    }
    console.log(JSON.stringify(report));
  } else {
    process.stdout.write(r.text);
    console.log(`DONE: eval=${evalMs.toFixed(2)}ms total=${(performance.now() - t0).toFixed(2)}ms`);
  }
  scene.free();
}

async function main() {
  await init();
  const args = process.argv.slice(2);
  const cmd = args[0];
  if (!cmd || cmd === '--help' || cmd === '-h' || cmd === 'help') {
    console.log(usage());
    return;
  }
  if (cmd === '--version' || cmd === '-V' || cmd === 'version') {
    console.log(`neoblender (hb) ${version()} wasm`);
    return;
  }
  if (cmd === 'skill') {
    process.stdout.write(readFileSync(fileURLToPath(new URL('../SKILL.md', import.meta.url)), 'utf8'));
    return;
  }
  if (cmd === 'eval') return cmdEval(args.slice(1));
  if (['mcp', 'serve', 'inspect', 'blender'].includes(cmd)) {
    throw new NeoBlenderError(`'${cmd}' is not available in the WebAssembly build; use the native hb`, 'eval');
  }
  throw new NeoBlenderError(`unknown subcommand '${cmd}' (run \`neoblender --help\`)`, 'eval');
}

main().catch((e) => {
  if (process.argv.includes('--json') && e instanceof Error) {
    const code = e.message.startsWith('EXPECT') ? 'EXPECT'
      : e.message.startsWith('path conflict:') ? 'OUTPUT_CONFLICT'
      : e instanceof RangeError ? 'ARGUMENT' : 'EVAL';
    console.log(JSON.stringify({ ok: false, error: { code, message: e.message } }));
  } else console.error(`error: ${e instanceof Error ? e.message : String(e)}`);
  process.exit(1);
});
