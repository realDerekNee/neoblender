// NeoBlender for JavaScript: the Rust engine compiled to WebAssembly. Works in Node (>=18) and browsers.
//
//   import { evaluate } from 'neoblender';
//   const r = await evaluate(src, { render: 'quad' });   // r.glb, r.render (PNG bytes), r.lint.text, ...
//
// Lower level: `await init()` once, then `new Scene()` for incremental sessions.

// Namespace import: optional exports (e.g. lastPathtraceStats) may be absent in slimmer builds.
import * as wasm from './pkg/neoblender_wasm.js';

const isNode = typeof process !== 'undefined' && process.versions != null && process.versions.node != null;
let readyPromise = null;
let initialized = false;

/**
 * Load and instantiate the WebAssembly module (idempotent). In Node the bundled `.wasm` is read from
 * disk; in browsers it is fetched next to this file. Pass a URL, Response, BufferSource or
 * WebAssembly.Module to load it from elsewhere.
 */
export function init(input) {
  if (!readyPromise) {
    readyPromise = (async () => {
      if (input === undefined && isNode) {
        const fs = await import(/* webpackIgnore: true */ /* @vite-ignore */ 'node:fs/promises');
        wasm.initSync({ module: await fs.readFile(new URL('./pkg/neoblender_wasm_bg.wasm', import.meta.url)) });
      } else {
        await wasm.default(input === undefined ? undefined : { module_or_path: input });
      }
      initialized = true;
    })();
    readyPromise.catch(() => {
      readyPromise = null;
    });
  }
  return readyPromise;
}

/** Synchronous init from `.wasm` bytes or a compiled `WebAssembly.Module`. */
export function initFromBytes(bytesOrModule) {
  wasm.initSync({ module: bytesOrModule });
  initialized = true;
  readyPromise = Promise.resolve();
}

/** Errors from the engine. `kind`: "eval" (script/lint/export error, same text as the CLI) or "panic". */
export class NeoBlenderError extends Error {
  constructor(message, kind) {
    super(message);
    this.name = 'NeoBlenderError';
    this.kind = kind;
  }
}

function call(fn) {
  try {
    return fn();
  } catch (e) {
    if (e instanceof NeoBlenderError) throw e;
    if (typeof WebAssembly !== 'undefined' && e instanceof WebAssembly.RuntimeError) {
      const p = wasm.lastPanic();
      throw new NeoBlenderError(p ? `engine panic: ${p}` : `engine trap: ${e.message}`, 'panic');
    }
    if (e instanceof Error) throw new NeoBlenderError(e.message, 'eval');
    throw e;
  }
}

function requireInit() {
  if (!initialized) throw new Error('neoblender: call `await init()` before using Scene');
}

/** Engine version (same as `hb --version`). Requires init. */
export function version() {
  requireInit();
  return wasm.version();
}

/** Capabilities compiled into this build, e.g. ["eval","lint","glb","studio","filmstrip","svg","pathtrace"]. */
export function features() {
  requireInit();
  return JSON.parse(wasm.features());
}

/** Return the active per-worker AgX display profile. Requires init and path tracing. */
export function agxProfile() {
  requireInit();
  if (typeof wasm.agxProfile !== 'function') {
    throw new NeoBlenderError('This build does not include AgX table support.', 'eval');
  }
  return call(() => wasm.agxProfile());
}

/** Replace this worker's AgX Base grid, or pass null to restore the analytic fit.
 * Rendering and LightMix sessions keep their existing scene-linear samples.
 */
export function setAgxLut(source) {
  requireInit();
  if (typeof wasm.setAgxLut !== 'function' || typeof wasm.clearAgxLut !== 'function') {
    throw new NeoBlenderError('This build does not include AgX table support.', 'eval');
  }
  if (source === null) return call(() => wasm.clearAgxLut());
  const limit = 64 * 1024 * 1024;
  if (typeof source === 'string') {
    if (source.length > limit) throw new RangeError('AgX table exceeds 64 MiB');
    source = new TextEncoder().encode(source);
  }
  if (!(source instanceof Uint8Array)) throw new TypeError('AgX table must be a string, Uint8Array or null');
  if (source.byteLength > limit) throw new RangeError('AgX table exceeds 64 MiB');
  return call(() => wasm.setAgxLut(source));
}

/** A progressive CPU view. Call prepare() after edits and free() when done. */
export function createTracer() {
  requireInit();
  if (typeof wasm.Tracer !== 'function') {
    throw new NeoBlenderError('This build does not include path tracing.', 'eval');
  }
  return new Tracer(call(() => new wasm.Tracer()));
}

function uint(value, name, min = 0) {
  if (!Number.isInteger(value) || value < min || value > 0xFFFFFFFF) {
    throw new RangeError(`${name} must be an integer in [${min}, 4294967295]`);
  }
  return value;
}

// wasm-bindgen narrows integer arguments before Rust can check them.
// Keep the zero-copy JS path for typed input and read plain array entries
// just once so the bytes checked here are the ones sent to the engine.
function unsignedData(data, Type, name) {
  if (data instanceof Type) return data;
  if (!Array.isArray(data) && !(ArrayBuffer.isView(data) && data.length !== undefined)) {
    throw new TypeError(`${name} must be an array or typed array`);
  }
  const copy = new Type(data.length);
  for (let i = 0; i < copy.length; i++) {
    const value = data[i];
    copy[i] = value;
    if (copy[i] !== value) throw new RangeError(`${name}[${i}] must be an unsigned ${8 * Type.BYTES_PER_ELEMENT}-bit integer`);
  }
  return copy;
}

class Tracer {
  constructor(inner) {
    this._tracer = inner;
  }
  _live() {
    if (!this._tracer) throw new Error('Tracer has been freed');
    return this._tracer;
  }
  addImage(path, width, height, rgba) {
    const t = this._live();
    rasterSize(width, height, 4, 4);
    if (rgba?.length !== width * height * 4) throw new RangeError('expected four RGBA bytes per pixel');
    const pixels = unsignedData(rgba, Uint8Array, 'RGBA');
    call(() => t.addImage(path, width, height, pixels));
  }
  addHdr(path, width, height, rgb) {
    const t = this._live();
    rasterSize(width, height, 12, 12);
    if (rgb?.length !== width * height * 3) throw new RangeError('expected three RGB floats per pixel');
    call(() => t.addHdr(path, width, height, rgb));
  }
  addMesh(id, positions, normals, uvs, uv1, indices, material) {
    const t = this._live();
    const corners = unsignedData(indices, Uint32Array, 'indices');
    call(() => t.addMesh(id, positions, normals, uvs, uv1, corners, material));
  }
  setWorld(json) {
    const t = this._live();
    call(() => t.setWorld(json));
  }
  prepare(maxBounces) {
    const t = this._live();
    uint(maxBounces, 'maxBounces');
    return call(() => t.prepare(maxBounces));
  }
  render(camera, width, height, y0, y1, spp, seed, sampleBase) {
    const t = this._live();
    uint(width, 'width', 1);
    uint(height, 'height', 1);
    uint(y0, 'y0');
    uint(y1, 'y1');
    uint(spp, 'spp', 1);
    uint(seed, 'seed');
    uint(sampleBase, 'sampleBase');
    return call(() => t.render(camera, width, height, y0, y1, spp, seed, sampleBase));
  }
  free() {
    this._tracer?.free();
    this._tracer = null;
  }
}

// A separate WASM method keeps older bindings callable and prevents an
// unsupported module from silently discarding an extra JS argument.
function focusedGlass(samples, glassSamples, method) {
  uint(samples, 'samples', 1);
  if (glassSamples === undefined || glassSamples === samples) return false;
  uint(glassSamples, 'glassSamples', samples);
  if (typeof method !== 'function') throw new NeoBlenderError('This build does not include glass sampling.', 'eval');
  return true;
}

// Read each option once so that validation and the WASM call use the
// same triple even when the caller supplied accessors.
function contactPlane(value, transparent, method) {
  if (value === undefined) return undefined;
  if (!transparent) throw new RangeError('contactShadow requires transparent: true');
  if (typeof method !== 'function') throw new NeoBlenderError('This build does not support contactShadow.', 'eval');
  if (!value || typeof value !== 'object' || Array.isArray(value) || Object.keys(value).length !== 3 ||
      !['z', 'radius', 'opacity'].every(k => Object.hasOwn(value, k))) {
    throw new TypeError('contactShadow requires an object with z, radius and opacity');
  }
  const { z, radius, opacity } = value;
  if (![z, radius, opacity].every(v => Number.isFinite(v) && Number.isFinite(Math.fround(v))) ||
      !(Math.fround(radius) > 0) || opacity < 0 || opacity > 1) {
    throw new RangeError('contactShadow needs finite z, positive radius and opacity in [0, 1]');
  }
  return [z, radius, opacity];
}

function frameNumber(frame) {
  if (frame !== undefined && !Number.isFinite(frame)) throw new RangeError('frame must be finite');
}

// Reject wrapped JS inputs and films that cannot fit in WASM32 before
// starting work. Scene assets, post effects and allocator overhead can
// impose tighter limits than these minima.
function rasterSize(width, height, bytesPerPixel, packedBytes = 0) {
  uint(width, 'width', 1);
  uint(height, 'height', 1);
  // Total linear memory uses u32 offsets, but a single Rust allocation
  // (including wasm-bindgen's input copy) is limited to isize::MAX.
  const pixels = width * height;
  if (pixels * bytesPerPixel > 0xFFFFFFFF || pixels * packedBytes > 0x7FFFFFFF) {
    throw new RangeError('image dimensions exceed WASM32 memory');
  }
}

// Visibility, HDR, depth, normals, object, emitter mask, output and
// (for antialiasing only) the linear RGB sum. No film at Nx resolution.
function studioBytes(samples) {
  if (![1, 4, 16].includes(samples)) throw new RangeError('Studio samples must be 1, 4 or 16');
  return samples === 1 ? 53 : 65;
}

function previewFilter(denoise) {
  if (denoise === true) return 'atrous';
  if (denoise === false) return 'off';
  if (denoise === 'guided') return denoise;
  throw new TypeError('denoise must be a boolean or "guided"');
}

/** Display a complete frame from createTracer() sums. Neither input nor tracer is changed. */
export function resolveSums(sums, { width, height, samples, denoise = false, look = 'agx', exposure = 0 } = {}) {
  requireInit();
  if (typeof wasm.resolveSums !== 'function') {
    throw new NeoBlenderError('This build does not include path tracing.', 'eval');
  }
  // The packed upload (36 B), RGBA result (4 B) and deinterleaved
  // guides (36 B if filtering) coexist until resolve_filtered drops sums.
  rasterSize(width, height, denoise ? 76 : 40, 36);
  uint(samples, 'samples', 1);
  if (!(sums instanceof Float32Array)) throw new TypeError('sums must be a Float32Array');
  if (sums.length !== width * height * 9) throw new RangeError('expected nine sums per pixel');
  const mode = previewFilter(denoise);
  if (!Number.isFinite(exposure)) throw new TypeError('exposure must be finite');
  if (mode === 'guided') {
    return call(() => wasm.resolveGuidedSums(sums, width, height, samples, String(look), exposure));
  }
  return call(() => wasm.resolveSums(sums, width, height, samples, denoise, String(look), exposure));
}

function lightMap(input, aliases) {
  const field = aliases ? 'aliases' : 'gains';
  if (input === null || typeof input !== 'object' || Array.isArray(input)
      || (Object.getPrototypeOf(input) !== null && Object.getPrototypeOf(input) !== Object.prototype)) {
    throw new TypeError(`${field} must be an object`);
  }
  // JSON silently drops undefined, functions and symbols. Validate every
  // entry first and copy to a dictionary that also accepts "__proto__".
  const copy = Object.create(null);
  const channel = v => Number.isFinite(v) && v >= 0 && Number.isFinite(Math.fround(v));
  for (const [name, value] of Object.entries(input)) {
    if (aliases) {
      if (typeof value !== 'string' || !value.trim()) throw new TypeError(`invalid group for "${name}"`);
      copy[name] = value;
    } else if (channel(value)) {
      copy[name] = value;
    } else if (Array.isArray(value) && value.length === 3 && channel(value[0]) && channel(value[1]) && channel(value[2])) {
      copy[name] = [value[0], value[1], value[2]];
    } else {
      throw new RangeError(`gains.${name}: expected a non-negative number or [r, g, b]`);
    }
  }
  return JSON.stringify(copy);
}

/** Load a standalone multi-layer EXR previously saved by NeoBlender. */
export function openLightMix(bytes) {
  requireInit();
  if (typeof wasm.openLightMix !== 'function') {
    throw new NeoBlenderError('This build does not include path tracing.', 'eval');
  }
  if (!(bytes instanceof Uint8Array)) throw new TypeError('expected Uint8Array of LightMix EXR bytes');
  if (bytes.byteLength > 512 * 1024 * 1024) throw new RangeError('LightMix EXR exceeds the 512 MiB web limit');
  return new LightMix(call(() => wasm.openLightMix(bytes)));
}

class LightMix {
  constructor(inner) {
    this._mix = inner;
    this._settings = Object.freeze(JSON.parse(inner.settings));
  }
  _live() {
    if (!this._mix) throw new Error('LightMix has been freed');
    return this._mix;
  }
  get settings() {
    this._live();
    return this._settings;
  }
  exr(options = {}) {
    const mix = this._live();
    if (options === null || typeof options !== 'object' || Array.isArray(options)) {
      throw new TypeError('exr expects an options object');
    }
    const { compression = 'none' } = options;
    if (compression !== 'none' && compression !== 'zip') {
      throw new RangeError('EXR compression must be none or zip');
    }
    return call(() => compression === 'zip' ? mix.exrZip() : mix.exr());
  }
  get groups() {
    return this._live().groups;
  }
  layer(name) {
    const mix = this._live();
    if (typeof name !== 'string') throw new TypeError('expected a group name');
    return call(() => mix.layer(name));
  }
  _image(method, { gains = {}, look = this._settings.look, exposure = this._settings.exposure } = {}) {
    const mix = this._live();
    if (!Number.isFinite(exposure) || !Number.isFinite(Math.fround(exposure))) {
      throw new RangeError('exposure must be finite in f32');
    }
    const json = lightMap(gains, false);
    return call(() => mix[method](json, String(look), exposure));
  }
  rgba(options) {
    return this._image('rgba', options);
  }
  png(options) {
    return this._image('png', options);
  }
  free() {
    this._mix?.free();
    this._mix = null;
  }
}

class Preview {
  constructor(inner, grade) {
    this._preview = inner;
    this._grade = grade;
  }
  _live() {
    if (!this._preview) throw new Error('Preview has been freed');
    return this._preview;
  }
  get samples() {
    return this._live().samples;
  }
  get partialPixels() {
    return this._live().partialPixels;
  }
  get frame() {
    return this._live().frame;
  }
  get canSetFrame() {
    return this._live().canSetFrame;
  }
  setFrame(frame) {
    const p = this._live();
    if (!Number.isFinite(frame)) throw new RangeError('frame must be finite');
    return call(() => p.setFrame(frame));
  }
  resize(width, height) {
    const p = this._live();
    // The snapshot owns its film budget, including any hidden guide planes.
    uint(width, 'width', 1);
    uint(height, 'height', 1);
    return call(() => p.resize(width, height));
  }
  get camera() {
    const v = this._live().camera;
    return {
      position: [v[0], v[1], v[2]], target: [v[3], v[4], v[5]], up: [v[6], v[7], v[8]],
      lens: v[9], sensorWidth: v[10],
    };
  }
  setCamera(update) {
    const p = this._live();
    if (update === null) return call(() => p.setCamera());
    if (typeof update !== 'object' || Array.isArray(update) ||
        (Object.getPrototypeOf(update) !== Object.prototype && Object.getPrototypeOf(update) !== null)) {
      throw new TypeError('setCamera requires a camera object or null');
    }
    // The getter returns a copy. Patch it in double precision so a partial
    // edit keeps unmodified subframe coordinates and lens values intact.
    const values = p.camera;
    for (const [name, value] of Object.entries(update)) {
      if (name === 'position' || name === 'target' || name === 'up') {
        if (!(Array.isArray(value) || value instanceof Float32Array || value instanceof Float64Array) || value.length !== 3) {
          throw new TypeError(`camera ${name} requires an xyz triple`);
        }
        const xyz = [value[0], value[1], value[2]];
        if (!xyz.every(Number.isFinite)) throw new RangeError(`camera ${name} requires finite coordinates`);
        values.set(xyz, name === 'position' ? 0 : name === 'target' ? 3 : 6);
      } else if (name === 'lens' || name === 'sensorWidth') {
        if (!Number.isFinite(value) || value <= 0) throw new RangeError(`camera ${name} must be finite and positive`);
        values[name === 'lens' ? 9 : 10] = value;
      } else {
        throw new TypeError(`unknown preview camera field: ${name}`);
      }
    }
    return call(() => p.setCamera(values));
  }
  get focus() {
    const value = this._live().focus;
    return value.length ? { distance: value[0], fstop: value[1] } : null;
  }
  focusDistance(x, y) {
    const p = this._live();
    uint(x, 'x');
    uint(y, 'y');
    return call(() => p.focusDistance(x, y));
  }
  focusDistanceAt(u, v) {
    const p = this._live();
    if (!Number.isFinite(u) || !Number.isFinite(v) || u < 0 || u > 1 || v < 0 || v > 1) {
      throw new RangeError('focus coordinates must be finite and in [0, 1]');
    }
    return call(() => p.focusDistanceAt(u, v));
  }
  setFocus(value) {
    const p = this._live();
    if (value === null) return call(() => p.setFocus());
    if (typeof value !== 'object' || Array.isArray(value) ||
        !Object.hasOwn(value, 'distance') || !Object.hasOwn(value, 'fstop')) {
      throw new TypeError('setFocus requires { distance, fstop } or null');
    }
    const { distance, fstop } = value;
    // Match the renderer's positive, normal f32 range. Keep the original
    // double for computing the lens just as an authored camera would.
    if (!Number.isFinite(distance) || Math.fround(distance) < 2 ** -126 || !Number.isFinite(Math.fround(distance))) {
      throw new RangeError('focus distance must be finite, positive and representable as f32');
    }
    if (!Number.isFinite(fstop) || fstop < 0.1 || !Number.isFinite(Math.fround(fstop))) {
      throw new RangeError('fstop must be finite, at least 0.1 and representable as f32');
    }
    return call(() => p.setFocus(distance, fstop));
  }
  step(maxPixels) {
    const p = this._live();
    uint(maxPixels, 'maxPixels', 1);
    return call(() => p.step(maxPixels));
  }
  advance(samples = 1) {
    const p = this._live();
    uint(samples, 'samples', 1);
    return call(() => p.advance(samples));
  }
  setDenoise(denoise) {
    const p = this._live();
    const mode = previewFilter(denoise);
    call(() => p.setFilter(mode));
  }
  rgba({ look = this._grade.look, exposure = this._grade.exposure } = {}) {
    const p = this._live();
    return call(() => p.rgba(String(look), +exposure));
  }
  png({ look = this._grade.look, exposure = this._grade.exposure } = {}) {
    const p = this._live();
    return call(() => p.png(String(look), +exposure));
  }
  free() {
    this._preview?.free();
    this._preview = null;
  }
}

/** One modeling session. `eval()` replaces the scene by default (like `neoblender eval`); `{reset:false}` edits it. */
export class Scene {
  // Node also needs this check before it writes the first output. The
  // Rust coverage and preview paths cap pixels at isize::MAX / 36 even
  // when denoising is off. Budget one extra byte for the filter mask.
  static _checkPathtraceSize(width, height, denoise, transparent) {
    rasterSize(width, height, (denoise ? 61 : 24) + (transparent ? 5 : 0), transparent ? 36 : 0);
  }

  constructor() {
    requireInit();
    this._s = new wasm.Session();
  }

  /** Supply top-down RGBA8 before eval. Replacing a name affects future renders in this scene. */
  addImage(name, width, height, rgba) {
    if (typeof name !== 'string' || !name.trim() || name.includes('\0') || name.length > 1024) {
      throw new TypeError('expected an image name of 1..1024 UTF-8 bytes without NUL');
    }
    rasterSize(width, height, 4);
    if (width * height > 4096 * 4096) throw new RangeError('scene images allow at most 16777216 pixels each');
    if (!(rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray)) {
      throw new TypeError('expected RGBA bytes in a Uint8Array or Uint8ClampedArray');
    }
    if (rgba.length !== width * height * 4) throw new RangeError('expected four RGBA bytes per pixel');
    call(() => this._s.addImage(name, width, height, rgba));
  }

  /** Drop all current image bindings when unreferenced. Snapshots keep their own image versions. */
  clearImages() {
    call(() => this._s.clearImages());
  }

  /** Evaluate DSL. Returns `{summary, delta, text, delta_text}`; `text` is what the CLI prints. */
  eval(src, { reset = true, requireExpect = false, frame } = {}) {
    frameNumber(frame);
    if (typeof reset !== 'boolean') throw new TypeError('reset must be a boolean');
    if (typeof requireExpect !== 'boolean') throw new TypeError('requireExpect must be a boolean');
    if (frame !== undefined) return JSON.parse(call(() => this._s.evalAt(String(src), reset, requireExpect, frame)));
    return JSON.parse(call(() => requireExpect
      ? this._s.evalGuarded(String(src), reset) : this._s.eval(String(src), reset)));
  }

  /** Consume the edit delta since the last successful eval or observe without running DSL. */
  observe({ frame } = {}) {
    frameNumber(frame);
    return JSON.parse(call(() => this._s.observe(frame)));
  }

  /** Scene summary (objects with material, triangle count, watertightness, bounds). */
  summary() {
    return JSON.parse(this._s.summaryJson());
  }

  /** Compact text summary, identical to the CLI's `SCENE:` block. */
  summaryText() {
    return this._s.summaryText();
  }

  /** Materials by name (PBR parameters, procedural texture). */
  materials() {
    return JSON.parse(this._s.materialsJson());
  }

  /** Lint: `{clean, text, cliText, report}`; `cliText` is exactly what `neoblender eval --lint -W width -H height`
   * prints. Framing is judged for a `width` x `height` picture. */
  lint({ width = 800, height = 600, frame } = {}) {
    frameNumber(frame);
    uint(width, 'width', 1);
    uint(height, 'height', 1);
    const l = JSON.parse(call(() => this._s.lintJson(width, height, frame)));
    return { clean: l.clean, text: l.text, cliText: l.cli_text, report: l.report };
  }

  /** Binary glTF 2.0 bytes. Set bakeMaterials to a square map size for portable textures. */
  glb({ bakeMaterials } = {}) {
    if (bakeMaterials === undefined) return call(() => this._s.glb());
    if (!Number.isInteger(bakeMaterials) || bakeMaterials < 64 || bakeMaterials > 2048) {
      throw new RangeError('bakeMaterials must be an integer from 64 to 2048');
    }
    return call(() => this._s.glbBaked(bakeMaterials));
  }

  /** Studio preview PNG. `view`: quad (default) | iso | cam | front | right | left | back | top. */
  renderStudio({ width = 800, height = 600, view = 'quad', frame, samples = 1 } = {}) {
    frameNumber(frame);
    rasterSize(width, height, studioBytes(samples));
    return call(() => this._s.renderStudio(width, height, String(view), frame, samples));
  }

  /** 3x3 animation filmstrip PNG (cells of width/3 x height/3, at least 200x150). */
  renderFilmstrip({ width = 800, height = 600, samples = 1 } = {}) {
    uint(width, 'width', 1);
    uint(height, 'height', 1);
    rasterSize(Math.max(Math.floor(width / 3), 200), Math.max(Math.floor(height / 3), 150), 9 * 8 + studioBytes(samples));
    return call(() => this._s.renderFilmstrip(width, height, samples));
  }

  /** Dimensioned 4-view technical drawing (SVG text). */
  blueprintSvg({ frame } = {}) {
    frameNumber(frame);
    return call(() => this._s.blueprintSvg(frame));
  }

  // Read from the live scene so incremental edits and rollbacks take
  // effect. Older engines have no grade accessors and use AgX at 0 EV.
  _display({ look = this._s.displayLook?.() ?? 'agx', exposure = this._s.displayExposure?.() ?? 0 } = {}) {
    if (!Number.isFinite(exposure) || !Number.isFinite(Math.fround(exposure))) {
      throw new RangeError('exposure must be finite in f32');
    }
    return { look, exposure };
  }

  /**
   * CPU path tracer (single-threaded in WASM; A-Trous denoiser instead of OIDN; analytic AgX).
   * Returns `{png, stats}`. Only if `features()` includes "pathtrace".
   */
  renderPathtrace({ width = 800, height = 600, samples = 12, glassSamples, seed, transparent = false, contactShadow, frame, denoise = true, look, exposure } = {}) {
    if (!this._s) throw new Error('Scene has been freed');
    if (typeof this._s.renderPathtrace !== 'function') {
      throw new NeoBlenderError('this build was compiled without the path tracer', 'eval');
    }
    if (typeof transparent !== 'boolean') throw new TypeError('transparent must be a boolean for renderPathtrace');
    if (transparent && typeof this._s.renderPathtraceFilm !== 'function') {
      throw new NeoBlenderError('This build does not support transparent film.', 'eval');
    }
    const plane = contactPlane(contactShadow, transparent, this._s.renderPathtraceContact);
    // Coverage counts and the projected tile grid live until the film is finished.
    Scene._checkPathtraceSize(width, height, denoise, transparent);
    frameNumber(frame);
    const focus = focusedGlass(samples, glassSamples, this._s.renderPathtraceGlass);
    if (seed !== undefined) {
      uint(seed, 'seed');
      if (typeof this._s.renderPathtraceSeeded !== 'function') {
        throw new NeoBlenderError('This build does not support a path tracing seed.', 'eval');
      }
    }
    if (typeof denoise !== 'boolean') throw new TypeError('denoise must be a boolean for renderPathtrace');
    ({ look, exposure } = this._display({ look, exposure }));
    const t0 = performance.now();
    const png = call(() => {
      const args = [width, height, samples, frame, denoise, String(look), exposure];
      if (plane) return this._s.renderPathtraceContact(...args, glassSamples ?? samples, seed, ...plane);
      if (transparent) return this._s.renderPathtraceFilm(...args, glassSamples ?? samples, seed, true);
      if (seed !== undefined) return this._s.renderPathtraceSeeded(...args, glassSamples ?? samples, seed);
      if (focus) return this._s.renderPathtraceGlass(...args, glassSamples);
      return this._s.renderPathtrace(...args);
    });
    const st = JSON.parse(wasm.lastPathtraceStats());
    const stats = { total_ms: performance.now() - t0, denoiser: st.denoiser };
    if (/^(agx|agx[-_]punchy|punchy)$/i.test(look) && typeof wasm.agxProfile === 'function') {
      stats.agx_profile = agxProfile();
    }
    if (transparent) stats.transparent = st.transparent;
    if (plane) stats.contact_shadow = st.contact_shadow;
    if (seed !== undefined) stats.seed = st.seed;
    if (focus) Object.assign(stats, { requested_spp: st.requested_spp, requested_glass_spp: st.requested_glass_spp });
    return { png, stats };
  }

  /** Capture a frame for relighting without retracing or mutating the scene. */
  captureLightMix({ width = 800, height = 600, frame, samples = 12, glassSamples, maxBounces = 12, seed = 42,
    denoise = true, aliases = {}, transparent = false, contactShadow } = {}) {
    if (contactShadow !== undefined) throw new RangeError('contactShadow requires renderPathtrace');
    if (transparent !== false) throw new RangeError('transparent requires renderPathtrace and cannot be used with LightMix');
    if (!this._s) throw new Error('Scene has been freed');
    if (typeof this._s.captureLightMix !== 'function') {
      throw new NeoBlenderError('This build does not include path tracing.', 'eval');
    }
    rasterSize(width, height, 76);
    frameNumber(frame);
    const focus = focusedGlass(samples, glassSamples, this._s.captureLightMixGlass);
    uint(maxBounces, 'maxBounces');
    uint(seed, 'seed');
    if (typeof denoise !== 'boolean') throw new TypeError('denoise must be a boolean for captureLightMix');
    const json = lightMap(aliases, true);
    return new LightMix(call(() => focus
      ? this._s.captureLightMixGlass(width, height, samples, frame, maxBounces, seed, denoise, json, glassSamples)
      : this._s.captureLightMix(width, height, samples, frame, maxBounces, seed, denoise, json)));
  }

  /** Snapshot the scene. Later scene edits and display changes leave the sample sums intact. */
  createPreview({ width = 800, height = 600, frame, maxBounces = 12, seed = 42, denoise = false, glassSamples, transparent = false, contactShadow } = {}) {
    if (contactShadow !== undefined) throw new RangeError('contactShadow requires renderPathtrace');
    if (transparent !== false) throw new RangeError('transparent requires renderPathtrace');
    if (glassSamples !== undefined) throw new RangeError('glassSamples requires renderPathtrace or captureLightMix');
    if (!this._s) throw new Error('Scene has been freed');
    if (typeof this._s.createPreview !== 'function') {
      throw new NeoBlenderError('This build does not include path tracing.', 'eval');
    }
    // Film and averaged guide planes, two filter buffers and a byte mask.
    rasterSize(width, height, denoise ? 97 : 24, 36);
    uint(maxBounces, 'maxBounces');
    uint(seed, 'seed');
    frameNumber(frame);
    const mode = previewFilter(denoise);
    const grade = this._display();
    const preview = new Preview(call(() => this._s.createPreview(width, height, frame, maxBounces, seed, mode !== 'off')), grade);
    try {
      if (mode === 'guided') preview.setDenoise('guided');
      return preview;
    } catch (e) {
      preview.free();
      throw e;
    }
  }

  /** Names in stable sorted order. */
  listSnapshots() {
    return this._s.listSnapshots();
  }

  /** Release a saved version. Returns false if that name was absent. */
  deleteSnapshot(name) {
    return this._s.deleteSnapshot(String(name));
  }

  snapshot(name) {
    this._s.snapshot(String(name));
  }

  rollback(name) {
    call(() => this._s.rollback(String(name)));
  }

  /** Release the WASM memory held by this scene (also happens on garbage collection). */
  free() {
    if (this._s) {
      this._s.free();
      this._s = null;
    }
  }
}

/**
 * One-shot: evaluate a script and return what was asked for.
 * @param {string} src NeoBlender DSL
 * @param {object} [opts] `{lint=true, glb=true, bakeMaterials?, render=false|true|view, filmstrip=false, studioSamples=1, svg=false,
 *   pathtrace=false|{samples, glassSamples, seed, transparent, contactShadow, denoise, look, exposure}, width=800, height=600, frame}`
 */
export async function evaluate(src, opts = {}) {
  await init();
  const s = new Scene();
  try {
    if (opts.images !== undefined) {
      if (!opts.images || typeof opts.images !== 'object' || Array.isArray(opts.images)) {
        throw new TypeError('images must be a record of named RGBA images');
      }
      for (const [name, image] of Object.entries(opts.images)) {
        s.addImage(name, image?.width, image?.height, image?.rgba);
      }
    }
    if (opts.contactShadow !== undefined) throw new RangeError('put contactShadow inside the pathtrace options');
    if (opts.transparent !== undefined) throw new RangeError('put transparent inside the pathtrace options');
    if (opts.seed !== undefined) throw new RangeError('put seed inside the pathtrace options');
    if (opts.glassSamples !== undefined) throw new RangeError('put glassSamples inside the pathtrace options');
    if (opts.studioSamples !== undefined && !opts.render && !opts.filmstrip) {
      throw new RangeError('studioSamples requires render or filmstrip');
    }
    const r = s.eval(src, { requireExpect: opts.requireExpect, frame: opts.frame });
    const width = opts.width ?? 800;
    const height = opts.height ?? 600;
    const out = { summary: r.summary, text: r.text, materials: s.materials() };
    if (r.expect) Object.assign(out, { expect: r.expect, expect_text: r.expect_text });
    if (opts.lint !== false) out.lint = s.lint({ width, height, frame: opts.frame });
    if (opts.bakeMaterials !== undefined && opts.glb === false) {
      throw new RangeError('bakeMaterials requires glb');
    }
    if (opts.glb !== false) out.glb = s.glb({ bakeMaterials: opts.bakeMaterials });
    if (opts.render) {
      const view = opts.render === true ? 'quad' : opts.render;
      out.render = s.renderStudio({ width, height, view, frame: opts.frame, samples: opts.studioSamples });
    }
    if (opts.filmstrip) out.filmstrip = s.renderFilmstrip({ width, height, samples: opts.studioSamples });
    if (opts.svg) out.svg = s.blueprintSvg({ frame: opts.frame });
    if (opts.pathtrace) {
      const pt = typeof opts.pathtrace === 'object' ? opts.pathtrace : {};
      out.pathtrace = s.renderPathtrace({ width, height, frame: opts.frame, ...pt });
    }
    return out;
  } finally {
    s.free();
  }
}

export { evaluate as eval };
