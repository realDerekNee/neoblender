/** Subpixel samples per Studio pixel. The default is 1. */
export type StudioSamples = 1 | 4 | 16;
export type StudioView = 'quad' | 'iso' | 'cam' | 'camera' | 'front' | 'right' | 'left' | 'back' | 'top';

export interface ObjectSummary {
  id: string;
  mesh: string;
  mat: string;
  pos: [number, number, number];
  size: [number, number, number];
  tris: number;
  wt: boolean;
  hash: number;
}

export interface SceneSummary {
  object_count: number;
  unique_meshes: number;
  total_tris: number;
  rig_count: number;
  anim_tracks: number;
  frames: [number, number];
  fps: number;
  bounds_min: [number, number, number];
  bounds_max: [number, number, number];
  objects: Record<string, ObjectSummary>;
}

export interface SceneDiff {
  added: string[];
  removed: string[];
  modified: string[];
  unchanged_count: number;
  /** Timeline, keyframes, rigs or constraints changed. */
  anim_changed: boolean;
  /** Scene-wide flags are present only for changed categories. */
  camera_changed?: boolean;
  lights_changed?: boolean;
  environment_changed?: boolean;
  settings_changed?: boolean;
}

export interface ExpectInfo {
  expect?: { passed: number; failed: number; results: Record<string, unknown>[] };
  expect_text?: string;
}

export interface EvalInfo extends ExpectInfo {
  summary: SceneSummary;
  delta: SceneDiff;
  /** The CLI's `SCENE:` block. */
  text: string;
  delta_text: string;
}

export interface LintResult {
  clean: boolean;
  /** Findings, one per line; empty when clean. */
  text: string;
  /** Exactly what `neoblender eval --lint` prints at the same size (`LINT: CLEAN` or `LINT:\n...`). */
  cliText: string;
  /** Full structured report (parts, contacts, framing, temporal issues, warnings). */
  report: Record<string, unknown>;
}

export type DisplayLook =
  'agx' | 'agx-punchy' | 'standard' | 'aces-three' | 'neutral' | 'agx-three' | 'reinhard' | 'cineon';

/** false for raw, true for four A-Trous passes, 'guided' for sample-aware filtering. */
export type PreviewDenoise = boolean | 'guided';

export interface PreviewOptions {
  width?: number;
  height?: number;
  frame?: number;
  maxBounces?: number;
  seed?: number;
  /** Defaults to false. Enable at creation to collect guides for later filter changes. */
  denoise?: PreviewDenoise;
}

export interface DisplayOptions {
  look?: DisplayLook;
  exposure?: number;
}

/** Camera at one frame. Position and target use scene units. Lens and sensor width use millimeters. */
export interface PreviewCamera {
  position: [number, number, number];
  target: [number, number, number];
  up: [number, number, number];
  lens: number;
  sensorWidth: number;
}

type CameraTriple = readonly [number, number, number] | Float32Array | Float64Array;
export interface PreviewCameraUpdate {
  position?: CameraTriple;
  target?: CameraTriple;
  up?: CameraTriple;
  lens?: number;
  sensorWidth?: number;
}

/** Frozen scene with editable framing. Call advance before reading the first image. */
export interface Preview {
  readonly samples: number;
  /** Number of pixels already sampled in an incomplete pass. Zero at a checkpoint. */
  readonly partialPixels: number;
  /** Selected timeline position, including any fractional part. */
  readonly frame: number;
  /** True for self-contained scenes with no animation outside the camera. */
  readonly canSetFrame: boolean;
  /** Current focus plane in scene units and f-number, or null for a pinhole.
   *  This snapshot also reflects target tracking and authored camera animation. */
  readonly focus: { distance: number; fstop: number } | null;
  /** Seek the authored camera and focus, replacing manual edits even at the current
   *  frame. Returns true if sampling restarted. Throws on unsupported scenes or invalid poses. */
  setFrame(frame: number): boolean;
  /** Reproject the current camera without auto-framing. Returns true if the size
   *  changed and all sample progress was reset. Films with guides need at least 4x4. */
  resize(width: number, height: number): boolean;
  /** A detached copy of the current framing, initially the evaluated scene camera. */
  readonly camera: PreviewCamera;
  /** Edit any camera fields or pass null to restore this frame's authored camera. Keeps explicit
   *  focus settings. Returns true if the film restarted, including any partial pass. */
  setCamera(update: PreviewCameraUpdate | null): boolean;
  /** Axial distance in scene units to the first visible surface at an integer pixel
   *  (origin at top left). Returns undefined for sky. Does not affect sampling. */
  focusDistance(x: number, y: number): number | undefined;
  /** Pick a point in the continuous image. Coordinates are normalized to
   *  [0, 1] from the top left. This does not round to preview pixels. */
  focusDistanceAt(u: number, v: number): number | undefined;
  /** Use a positive distance and fstop >= 0.1, or null for a pinhole.
   *  Returns true if optics changed and all passes, including partial progress, were reset. */
  setFocus(value: { distance: number; fstop: number } | null): boolean;
  /** Trace at most maxPixels of one pass. Returns pixels remaining in that pass.
   *  Read rgba() or png() only at a checkpoint, when this returns zero. */
  step(maxPixels: number): number;
  /** Add samples per pixel (one by default), returning the new total.
   *  A pass started with step() counts as the first. */
  advance(samples?: number): number;
  /** Leave samples intact. Enabling filtering requires a film created with guides. */
  setDenoise(denoise: PreviewDenoise): void;
  /** Top-down RGBA8 display pixels. Color settings never retrace the film. */
  rgba(options?: DisplayOptions): Uint8Array;
  png(options?: DisplayOptions): Uint8Array;
  free(): void;
}

export interface LightMixOptions {
  width?: number;
  height?: number;
  frame?: number;
  samples?: number;
  /** Total samples on directly visible glass. Must be at least samples. */
  glassSamples?: number;
  maxBounces?: number;
  seed?: number;
  denoise?: boolean;
  /** Light ID to group name. Active unaliased lights keep their own names. */
  aliases?: Record<string, string>;
}

export interface LightMixDisplayOptions extends DisplayOptions {
  /** Absolute, non-negative multipliers. Groups not listed retain unit gain. */
  gains?: Record<string, number | readonly [number, number, number]>;
}

/** Reopen a NeoBlender LightMix EXR (raw, ZIPS or ZIP). Input and expanded size are limited to 512 MiB. */
export function openLightMix(bytes: Uint8Array): LightMix;

export interface LightMix {
  /** glassSamples is present for larger glass budgets. Native seeds outside
   *  the JS sampling range are returned as exact decimal strings in seed64. */
  readonly settings: Readonly<Required<Omit<PathtraceOptions, 'frame' | 'glassSamples' | 'seed' | 'transparent' | 'contactShadow'>> &
    Pick<PathtraceOptions, 'glassSamples'> &
    ({ seed: number; seed64?: never } | { seed?: never; seed64: string })>;
  /** Original layered capture and display settings, without preview edits. */
  exr(options?: { compression?: 'none' | 'zip' }): Uint8Array;
  /** Includes world and emissive, plus up to eight groups of active lights. */
  readonly groups: string[];
  /** Copy of the group's raw scene-linear RGB triples, in row-major order. */
  layer(name: string): Float32Array;
  rgba(options?: LightMixDisplayOptions): Uint8Array;
  png(options?: LightMixDisplayOptions): Uint8Array;
  free(): void;
}

/** Ambient contact on an invisible horizontal plane. */
export interface ContactShadow {
  /** Height of the receiver in world units. */
  z: number;
  /** Maximum occluder distance in world units, strictly positive. */
  radius: number;
  /** Shadow strength from zero to one, inclusive. */
  opacity: number;
}

export interface PathtraceOptions {
  width?: number;
  height?: number;
  samples?: number;
  /** Total samples on directly visible glass. Must be at least samples. */
  glassSamples?: number;
  /** Straight-alpha still. The world remains visible through glass and in reflections. */
  transparent?: boolean;
  /** Requires transparent: true and the "contact-shadow" feature. */
  contactShadow?: ContactShadow;
  /** CPU sample pattern, 0 through 4294967295. Default 42. */
  seed?: number;
  frame?: number;
  denoise?: boolean;
  look?: DisplayLook;
  exposure?: number;
}

export interface PathtraceResult {
  png: Uint8Array;
  stats: {
    total_ms: number;
    denoiser: string;
    /** Present when an AgX or AgX Punchy display transform was applied. */
    agx_profile?: string;
    /** Present when a transparent film was requested. */
    transparent?: true;
    /** Actual settings in single precision, only for a contact shadow. */
    contact_shadow?: ContactShadow;
    /** Present for an explicitly selected sample pattern. */
    seed?: number;
    /** Both counts are present only when the glass budget exceeds the base. */
    requested_spp?: number;
    requested_glass_spp?: number;
  };
}

export type InitInput = string | URL | Request | Response | BufferSource | WebAssembly.Module;

/** Load the WebAssembly module (idempotent). Node reads the bundled file; browsers fetch it. */
export function init(input?: InitInput): Promise<void>;
/** Synchronous init from `.wasm` bytes or a compiled module. */
export function initFromBytes(bytesOrModule: BufferSource | WebAssembly.Module): void;
export function version(): string;
export function features(): string[];
/** The current worker's AgX profile ("analytic" or a decoded table ID). Full build. */
export function agxProfile(): string;
/** Install a UTF-8 AgX Base .cube, or pass null for analytic AgX. Returns the profile.
 * Affects subsequent display operations in all sessions of this worker. Full build.
 */
export function setAgxLut(source: string | Uint8Array | null): string;

export class NeoBlenderError extends Error {
  kind: 'eval' | 'panic';
}

/** A progressive CPU view with its own image and environment names.
 * Call prepare after edits, restart the running sums and free the view when done.
 */
export interface Tracer {
  addImage(path: string, width: number, height: number, rgba: Uint8Array | number[]): void;
  addHdr(path: string, width: number, height: number, rgb: Float32Array | number[]): void;
  addMesh(id: string, positions: Float32Array | number[], normals: Float32Array | number[],
    uvs: Float32Array | number[], uv1: Float32Array | number[], indices: Uint32Array | number[],
    material: string): void;
  setWorld(json: string): void;
  /** Returns the number of triangles in the prepared view. */
  prepare(maxBounces: number): number;
  /** Nine float sums per pixel in rows [y0, y1). Radiance, albedo and normal each use three. */
  render(camera: Float32Array | number[], width: number, height: number, y0: number, y1: number,
    spp: number, seed: number, sampleBase: number): Float32Array;
  free(): void;
}
/** Requires init() and the pathtrace feature. */
export function createTracer(): Tracer;

/** Convert a complete frame of Tracer.render sums to top-down RGBA8.
 * All pixels must have the same cumulative sample count. Defaults to raw AgX.
 */
export function resolveSums(sums: Float32Array, options: DisplayOptions & {
  width: number;
  height: number;
  samples: number;
  denoise?: PreviewDenoise;
}): Uint8Array;

export class Scene {
  constructor();
  /** Bind decoded top-down RGBA8 to a DSL map name. Existing previews and snapshots retain their pixels. */
  addImage(name: string, width: number, height: number, rgba: Uint8Array | Uint8ClampedArray): void;
  /** Rejects while maps are bound. Use eval('') to reset the current scene first. */
  clearImages(): void;
  /** The frame selects bounds and checks. Explicit expect(...,frame=...) takes priority. */
  eval(src: string, opts?: { reset?: boolean; requireExpect?: boolean; frame?: number }): EvalInfo;
  /** Consume the next edit delta without evaluating DSL or checking expectations. */
  observe(opts?: { frame?: number }): EvalInfo;
  summary(): SceneSummary;
  summaryText(): string;
  materials(): Record<string, Record<string, unknown>>;
  /** Framing is judged for a width x height picture (default 800 x 600, as the CLI). */
  lint(opts?: { width?: number; height?: number; frame?: number }): LintResult;
  /** Optional square map size in pixels (64..2048) for portable procedural textures. */
  glb(opts?: { bakeMaterials?: number }): Uint8Array;
  renderStudio(opts?: { width?: number; height?: number; view?: StudioView; frame?: number; samples?: StudioSamples }): Uint8Array;
  renderFilmstrip(opts?: { width?: number; height?: number; samples?: StudioSamples }): Uint8Array;
  blueprintSvg(opts?: { frame?: number }): string;
  renderPathtrace(opts?: PathtraceOptions): PathtraceResult;
  /** A snapshot with editable framing, independent of the lifetime of the scene. */
  createPreview(options?: PreviewOptions): Preview;
  /** Frozen light groups and display effects. Explicitly free after the last edit. */
  captureLightMix(options?: LightMixOptions): LightMix;
  listSnapshots(): string[];
  deleteSnapshot(name: string): boolean;
  snapshot(name: string): void;
  rollback(name: string): void;
  free(): void;
}

export interface SceneImage {
  width: number;
  height: number;
  rgba: Uint8Array | Uint8ClampedArray;
}

export interface EvaluateOptions {
  images?: Record<string, SceneImage>;
  requireExpect?: boolean;
  lint?: boolean;
  glb?: boolean;
  bakeMaterials?: number;
  render?: boolean | StudioView;
  filmstrip?: boolean;
  studioSamples?: StudioSamples;
  svg?: boolean;
  pathtrace?: boolean | Omit<PathtraceOptions, 'width' | 'height' | 'frame'>;
  width?: number;
  height?: number;
  frame?: number;
}

export interface EvaluateResult extends ExpectInfo {
  summary: SceneSummary;
  text: string;
  materials: Record<string, Record<string, unknown>>;
  lint?: LintResult;
  glb?: Uint8Array;
  render?: Uint8Array;
  filmstrip?: Uint8Array;
  svg?: string;
  pathtrace?: PathtraceResult;
}

/** One-shot evaluate; throws NeoBlenderError with the CLI's error text on script errors. */
export function evaluate(src: string, opts?: EvaluateOptions): Promise<EvaluateResult>;
export { evaluate as eval };
