# neoblender (WebAssembly)

NeoBlender's Rust engine compiled to WebAssembly: the `.nb` modeling DSL, lint, binary glTF export,
studio previews (4-view quad, single views, 3x3 animation filmstrip), dimensioned SVG blueprints and the
CPU path tracer. The package has no native dependencies and runs in Node >= 18 and browsers.
The build script prints the actual WebAssembly size before and after gzip compression.

The identity test compares example GLB files, Studio PNGs and filmstrip PNGs against
the native CLI built with `--features portable-math`. Path-traced pixels can differ
even with matching display settings and denoisers. See [Determinism](#determinism).

## CLI

This package is private and has not been published. Build from source (below), then install the locally generated tarball in your project to use the following offline CLI commands.

```bash
npx --offline neoblender eval scene.nb --out scene.glb --render quad.png
npx --offline neoblender eval scene.nb --lint --filmstrip strip.png --draw plan.svg -W 1200 -H 900
npx --offline neoblender eval scene.nb --pathtrace pt.png -W 640 -H 480 -s 16
cat scene.nb | npx --offline neoblender eval - --json
npx --offline neoblender skill        # DSL cheatsheet for agents
```

Flags and printed lines match `neoblender eval` (`LINT:`, `EXPORT`, `STUDIO`, `SCENE:` ..., errors as
`error: L3: ...` with exit code 1).

Use a distinct file for the script, each GLB, each PNG and the SVG.
The CLI checks for path conflicts before writing the first file, including
existing hard links on Unix and parent directories reached via symlinks.
An output cannot name a directory or a file also needed as a directory
by this command. Outputs may share the same parent folder.
With `--json`, conflicts set `error.code` to `"OUTPUT_CONFLICT"`.
A later run can replace output from an earlier command. Use distinct names
even when compared without regard to case on macOS and Windows.

Use `eval --require-expect` to write outputs only if at least one `expect(...)` was
declared and every check passed. Both `evaluate` and `Scene.eval` support
`{ requireExpect: true }`. A rejected change leaves the session intact, even on reset.
The default returns `expect` and `expect_text` when checks exist. GLB export samples
IK to joint rotations and leaves editable IK targets in the session.

Use `eval --frame 10 --require-expect` to check and preview a specific pose.
In JavaScript, `evaluate(src, { frame: 10, requireExpect: true, render: 'cam' })`
uses that pose for returned bounds, spatial lint, stills and checks without
their own `frame=`. Fractional frames are supported. In a session pass
`{ frame: 10 }` to each of `scene.eval`, `scene.lint` and rendering calls.
Each call has its own frame. GLB and filmstrip exports keep the timeline.

## Library

```js
import { evaluate } from 'neoblender';

const r = await evaluate(src, { render: 'quad', filmstrip: true });
r.summary;      // objects (material, tris, watertight, bounds), frames, ...
r.materials;    // PBR parameters by material name
r.lint.text;    // lint findings ('' when clean); r.lint.cliText is what `neoblender eval --lint` prints
r.glb;          // Uint8Array, binary glTF
r.render;       // Uint8Array, PNG
```

Incremental sessions (like the MCP server's `reset: false`):

```js
import { init, Scene } from 'neoblender';
await init();                       // browsers: fetches neoblender_wasm_bg.wasm next to index.js
const s = new Scene();
s.eval('base = box(1, 1, 0.2) | mat("oak_wood")');
s.snapshot('v1');
s.eval('cap = cyl(0.2, 0.3) | on(base)', { reset: false });
const png = s.renderStudio({ width: 800, height: 600, view: 'iso' });
const { png: pt } = s.renderPathtrace({ width: 640, height: 480, samples: 16 });
s.free();
```

Script errors throw `NeoBlenderError` (`kind: "eval"`) with the CLI's message. In browsers you can pass
your own URL / `Response` / bytes to `init()`, or call `initFromBytes()`.

Each successful `s.eval(...)` or `s.observe({ frame })` reports changes since
the previous successful evaluation or observation. Use `observe()` after
`addImage` or `rollback` to consume the delta without running another script
or checking expectations. `summary()` alone leaves the delta pending.
The optional frame selects the reported bounds. Moving the playhead alone
does not mark objects as edited.

`delta.modified` includes visible objects affected by parent transforms,
mesh attributes, ray visibility, rig bindings, material parameters and
replacement pixels under a bound name. `anim_changed` covers timing,
keyframes, rigs and constraints. Optional `camera_changed`, `lights_changed`,
`environment_changed` and `settings_changed` appear when true. Use these
flags even if no individual object changed. The compact summary's `hash`
remains a rounded geometry and local-transform hint.

To edit a large model, keep the same `Scene` and pass `{reset: false}`.
The session reuses unchanged mesh measurements, including after a rollback.
Snapshots share unchanged geometry across saved versions. Use `s.listSnapshots()`
to list saved names and `s.deleteSnapshot('v1')` to release one version.
It returns `false` when the name was absent. The live scene and pending
delta remain intact.
The first lint computes rigid topology. Later checks still evaluate the
current pose, deformed surfaces, contacts and framing.

## Portable GLB materials

```js
const wood = 'a=box(1,2,1)|mat("oak", tex="wood", scale=3)';
const { glb } = await evaluate(wood, { bakeMaterials: 512 });
```

An existing `Scene` can call `s.glb({ bakeMaterials: 512 })`. The CLI form is
`neoblender eval scene.nb --out model.glb --bake-materials 512`. Choose an
integer side length of 64 to 2048 pixels. The writer packs UVs and bakes
the needed base colour, metallic-roughness and normal maps as embedded
PNGs. The live scene keeps its editable procedures and original UVs.
Shared instances reuse one set of images. High frequencies and fine
bumps can soften, especially on a low-resolution map.

Without this option `glb()` writes compact native recipes in
`extras.neoblender`. Other viewers can use the standard PBR factors.
Baking a material that also has an image map fails before replacing
its UVs. Split complicated folded surfaces if projection overlaps.
The image limit is 256 images and 128 MiB of decoded pixels per scene.

## Use named images without file access

Supply top-down, unpremultiplied RGBA8 pixels before evaluating a script.
A browser's `ImageData.data`, a Node `Buffer`, or any `Uint8Array` works.

```js
import { init, Scene } from 'neoblender';
await init();
const s = new Scene();
try {
  s.addImage('print', 2, 1, Uint8Array.of(230, 150, 44, 255, 0, 104, 112, 255));
  s.addImage('surface', 1, 1, Uint8Array.of(255, 96, 210, 255));
  s.eval('dial = box(2,0.02,1) | mat("dial", base_color_map="print", orm_map="surface", project="flat")');
  const glb = s.glb(); // self-contained, including the two PNGs
  const { png } = s.renderPathtrace({ width: 320, height: 192, samples: 8 });
} finally {
  s.free();
}
```

The one-shot API accepts `evaluate(src, { images: { print: { width, height, rgba } } })`.
The name matches the script exactly and has no network or filesystem meaning.
`image=` tints a label or an emissive screen. Use `base_color_map` and
`emission_map` for separate sRGB slots. Linear `orm_map` holds occlusion in
R, roughness in G and metallic in B. The separate `roughness_map`,
`metallic_map` and `ao_map` use the same channels. `alpha_map` uses G,
`alpha_cutoff=0.5` makes a cutout, and `normal_map` takes OpenGL normals.
For smoother edges and highlights use `s.renderStudio({ view: 'cam', samples: 4 })`
or `s.renderFilmstrip({ samples: 4 })`. The one-shot equivalent is
`evaluate(src, { render: 'cam', studioSamples: 4 })`. The CLI accepts
`--studio-samples 4` with `--render` or `--filmstrip`. Use 1 (default) for
fast edits, 4 for previews and 16 for fine detail. These control Studio only.
The renderer averages linear light before tone mapping and draws labels once.
Higher counts take more CPU time. Both 4 and 16 use one additional RGB sum
per output pixel (12 bytes).

Both builds preview procedural materials in object space, including the
texture frame of a reopened NeoBlender GLB. Studio shares colour and
roughness ramps with the path tracer. It filters subpixel noise and waves,
and reuses heights within a projected face for bump shading. Silhouettes,
thin triangles, checker cells and transparent layers use direct samples.
Lighting, relief and glints can differ from the final path-traced image.

Both builds display image materials in `renderStudio` and `renderFilmstrip`.
Studio applies occlusion maps to ambient light and reflections. Masked
pixels reveal the surface behind them. Blend mode composites up to eight
fractional layers per pixel in linear light. A new render sees replacement
images. The path tracer computes occlusion and handles deeper transparency.

To cut an animated GLB, set `timeline(fps=24, start=120, end=168)` after
authoring the tracks. Object, joint and camera channels share the same
0–2 second playback interval. Keyframes outside the cut still shape
curves inside it. The GLB exporter samples animated cameras every frame
and limits that bake to 1,048,576 frames per camera.

GLB includes only the materials of visible, nonempty meshes. A hidden parent
can still carry a transform. Switching a part back to an earlier finish
restores its images from the editable palette. Save the generated ID
with `const finish = s.summary().objects.badge.mat` before a swap and
use ``s.eval(`set_material(badge, ${JSON.stringify(finish)})`, { reset: false })``
to restore it. When comparing exports, follow each primitive's material
reference as indices can change.

Each scene owns its names. Uploading a replacement changes subsequent renders
and exports. Existing previews, LightMix captures and named snapshots retain
their original pixels. Bindings survive `eval` resets. Use `s.eval('')` and
`s.clearImages()` to release the active set, or `s.free()` to release the
scene and snapshots. A live set can contain 256 names, 128 MiB in total,
at most 16,777,216 pixels per image or combined GLB map. Older snapshots
can hold additional memory. Both builds support image bindings and GLB export.
Rendering examples require the `pathtrace` feature.

## Matching AgX across machines

The Node CLI, `renderPathtrace`, progressive previews and LightMix captures inherit
the scene's `shot(..., view="standard", exposure=-1)` display settings. Explicit
`look` and `exposure` options override their respective settings, including an
explicit zero. Without a scene grade the defaults are AgX and zero exposure.

The full WebAssembly build uses an analytic AgX fit by default. If you
have a local AgX Base sRGB table, use the same one here and with native
`NB_AGX_LUT`. No table is bundled or downloaded.

```js
import { init, features, agxProfile, setAgxLut } from 'neoblender';
await init();
if (features().includes('agx-lut')) {
  // file is a File from a browser picker. Node can pass readFileSync(path).
  const id = setAgxLut(new Uint8Array(await file.arrayBuffer()));
  console.log(id, agxProfile()); // compare with doctor --json → environment.agx_profile
  const image = mix.png({ look: 'agx-punchy' }); // reuses the existing LightMix frame
  setAgxLut(null); // return to analytic AgX
}
```

The API accepts a string or UTF-8 bytes of a 3D `.cube` on the unit input
domain, 2–129 samples per axis, up to 64 MiB. Choose an **AgX Base** table
for the renderer's log-encoded input. A creative grading LUT for display
RGB expects different input. Errors leave the previous table in place.

The setting applies to future `agx` and `agx-punchy` displays in **all
sessions of this worker**, including existing previews and opened LightMix
captures. It does not change accumulated samples, EXR data, `standard`
or `agx-three`. When combining workers, configure the worker that converts
the final film to display pixels. The returned ID identifies decoded
RGB values, so comments and file names can differ.

```sh
npx --offline neoblender eval scene.nb --pathtrace out.png --look agx \
  --agx-lut ./AgX_Base_sRGB.cube --json
```

For the Node CLI, the file must load successfully before any export.
The JSON report includes `pathtrace.agx_profile`. The JS API reports the
same value in `renderPathtrace(...).stats.agx_profile`.

## Repeatable CPU sampling

```js
const shot = { width: 320, height: 240, samples: 12, glassSamples: 24, seed: 0 };
const { stats } = scene.renderPathtrace(shot);
const capture = scene.captureLightMix(shot);
try {
  console.log(stats.seed, capture.settings.seed);
} finally {
  capture.free();
}
```

Check `features().includes('pathtrace-seed')` for direct rendering support.
The optional seed is an integer from 0 through 4294967295. Omitting it
retains the default of 42. The Node CLI accepts `--seed 0` with
`--pathtrace`. Pass `evaluate(src, { pathtrace: { seed: 0 } })` for a
one-shot render. An explicit seed appears in the path trace stats.
Use the same dimensions, camera, samples, denoiser and display transform
when comparing renders.

LightMix reports the actual seed. Files from native Rust callers can
store a larger, 64-bit seed. In that case `settings.seed64` is its exact
decimal string and `settings.seed` is absent. You can relight and export
these captures without changing their seed. Reproducing the original
paths with such a seed requires the native Rust API.

## Transparent product PNGs

```js
if (features().includes('transparent-film')) {
  const { png, stats } = scene.renderPathtrace({
    width: 720, height: 576, samples: 12, glassSamples: 24,
    seed: 42, transparent: true,
  });
  console.log(png.length, stats.transparent); // true for a cutout
}
```

The PNG contains straight RGBA. Composite it directly over a page background.
The world illuminates the subject and stays visible in reflections and
through refractive surfaces. Visible floors stay in the image. Omit them
for a floating product. Material alpha controls cutout coverage.
When adaptive sampling stops early at a partly covered pixel, camera
samples continue to refine alpha without additional lighting work.

Use `evaluate(src, { pathtrace: { transparent: true } })` for a one-shot
render, or `neoblender eval scene.nb --pathtrace cutout.png --transparent`
on Node. A full build is required. The option belongs to path-traced stills.
LightMix captures, progressive previews, volumes, haze and active bloom
cannot be combined with it. Omit it or pass `false` for the normal background.

### Contact shadows

Use a virtual horizontal plane under the product for a local black shadow.
Set its height and maximum occluder distance in world units. Strength ranges
from zero to one. Omit the visible floor. The result estimates ambient
occlusion and has no direct light direction or reflected floor colour.

```js
if (features().includes('contact-shadow')) {
  const { png, stats } = scene.renderPathtrace({
    width: 720, height: 576, samples: 32, transparent: true,
    contactShadow: { z: 0, radius: 0.49, opacity: 0.9 },
  });
  console.log(png.length, stats.contact_shadow);
}
```

The Node CLI accepts `--transparent --contact-shadow 0,0.49,0.9` with
`--pathtrace`. The shadow is already included in the straight-alpha PNG.
For `evaluate`, set both options inside `pathtrace`.

## More samples on visible glass

```js
// The current scene contains a glass vessel against an opaque background.
const opts = { width: 320, height: 240, samples: 12, glassSamples: 24 };
const { png, stats } = scene.renderPathtrace(opts);
const mix = scene.captureLightMix(opts);
try {
  const exr = mix.exr({ compression: 'zip' });
  console.log(stats.requested_spp, stats.requested_glass_spp, mix.settings.glassSamples);
} finally {
  mix.free();
}
```

In the Node CLI, use `--pathtrace out.png -s 12 --glass-samples 24`.
For a one-shot call, pass `evaluate(src, { pathtrace: { samples: 12, glassSamples: 24 } })`.
Check `features().includes('glass-samples')` in the full build. The count
is a positive integer and must be at least `samples` (default 12).
An equal value keeps the original rendering and metadata. When enabled,
`openLightMix` restores both counts from raw or compressed EXR files.

The pixel-center camera ray selects surfaces with transmission above
0.0001. Ordinary pixels get the base budget and visible glass receives
the higher **total**. A center ray can miss a thin rim, glass reflected in
a mirror or a blurred silhouette. Keep enough base samples for fine detail
outside the glass. The progressive preview has an open-ended uniform
sample sequence and rejects `glassSamples`.

## Change lighting after capture

```js
// scene is a Scene after eval(). This example uses lights named key, fill and rim.
const mix = scene.captureLightMix({ width: 400, height: 240, samples: 8 });
try {
  console.log(mix.groups);
  const png = mix.png({ gains: { key: [1.3, 0.8, 0.5], fill: 0.25, rim: 2 } });
  const pixels = mix.rgba({ gains: { world: 0 }, look: 'neutral', exposure: 0.5 });
  const keyOnly = mix.layer('key'); // Float32Array of unfiltered linear RGB
} finally {
  mix.free();
}
```

The capture can outlive its scene. An edit gives **absolute** multipliers. Omitted
groups stay at their original power. Apply a number or a linear RGB triple to
each group. The engine sums the weighted layers before denoising, then applies
display effects. The original and the latest edited balance stay available
for display changes. Neither operation launches new rays.

Use `aliases: { left: 'box', right: 'box' }` at capture time to combine lights.
There are up to eight analytic groups, plus `world` and `emissive`. Zero-energy
lights supply no layer. The capture retains 52 bytes per pixel plus 12 per
group, with additional workspace for tracing, edits and display. Start small
in a worker. Camera haze, raster fog and sun-disc post effects require ordinary
rendering. A gain previews a change with the original sampling and clamping.
Recapture after changing geometry, moving a light or changing a material.

### Save a capture or open one from the desktop

```js
import { openLightMix } from 'neoblender';
// After init(), pass bytes returned by mix.exr() or read from a .exr file.
const stored = openLightMix(bytes);
try {
  const { width, height, samples, look, exposure } = stored.settings;
  const png = stored.png({ gains: { world: 0.35 } });
} finally {
  stored.free();
}
```

`mix.exr()` always exports the original layers and initial display settings.
Keep your gain dictionary separately to reproduce an edit. A saved beauty
pass can be displayed immediately. A new balance uses the host's denoiser.
For exact transfer tests use the standard view and disable denoising at
capture. For lossless ZIP compression, call `mix.exr({ compression: 'zip' })`.
Omit the argument or use `'none'` for legacy readers and faster local saves.
`openLightMix` reads full-frame NeoBlender FLOAT captures with raw, ZIPS or
ZIP scanlines. The file and its expanded form must each fit within 512 MiB.
Allow additional space for JS bytes, WebAssembly memory and frame buffers.

## Progressive previews

For a scene written in `.nb`, start from the authored camera. This example produces
two PNG checkpoints and an alternate display of the same eight samples.

```js
import { init, Scene } from 'neoblender';

await init();
const scene = new Scene();
scene.eval('part = box(1, 1, 0.5) | mat("gold")');
const frame = scene.createPreview({ width: 320, height: 192, denoise: true });
scene.free();  // the preview owns its snapshot
try {
  frame.advance();              // 1 sample per pixel
  const first = frame.png();
  frame.advance(7);             // total of 8 samples
  const refined = frame.png();
  frame.setDenoise('guided');   // reuse all 8 samples with the preview filter
  const guided = frame.png();
  const brighter = frame.rgba({ exposure: 0.5, look: 'agx-punchy' });
  console.log(frame.samples, first.length, refined.length, guided.length, brighter.length);
} finally {
  frame.free();
}
```

`createPreview` defaults to 800 × 600, the timeline's first frame, seed 42,
a bounce limit of 12 and no denoising. Set `frame`, `seed`, `maxBounces` and
`denoise` when creating it. Each `advance(n)` adds the next `n` samples to every
pixel. It returns the new total. Values from `rgba()` are top-down RGBA8 bytes.
The preview keeps linear sums separate from A-Trous, atmosphere, bloom and
display settings. Reading another exposure or view reuses the resolved image.
Create another preview when geometry, materials or lighting change. The preview takes
uniform samples and does not run the liquid pilot passes. Use
`Scene.renderPathtrace` for a standalone still with its normal sampling policy.
Tracing is synchronous. Run larger previews in a Web Worker.

Use `denoise: true` for four A-Trous passes or `denoise: 'guided'` for
three passes tuned for low sample counts. Guided filtering uses the sample
count, local illumination variance, albedo and normals to reduce speckles.
It can soften tiny highlights.
With either option and dimensions of at least 4 × 4, call
`frame.setDenoise(false)`, `frame.setDenoise(true)` or
`frame.setDenoise('guided')` to compare the same samples. The default
`denoise: false` saves memory by omitting guides, so enabling a filter then
requires a new preview. The separate `renderPathtrace` method still takes a
boolean for `denoise`.

#### Scrubbing a camera animation

When `preview.canSetFrame` is true, use `setFrame` to scrub a fractional
timeline without rebuilding geometry or the BVH. The preview retains the
active camera's animation and framing bounds even after `scene.free()`.

```js
const preview = scene.createPreview({ width: 320, height: 192 });
try {
  if (preview.canSetFrame) {
    for (const time of [0, 3.5, 7, 2.25]) {
      preview.setFrame(time);
      preview.advance();
      console.log(preview.frame, preview.rgba().length);
    }
  }
} finally {
  preview.free();
}
```

Each seek restores the selected frame's authored position, target, roll,
lens, aperture and focus. Seeking to `preview.frame` also clears manual
camera and focus edits. Resolution and filtering stay in effect. A changed
view returns `true` and restarts sampling. A hold returns `false` and
preserves complete and partial passes while updating `preview.frame`.

Static scenes and camera-only animation support seeking, including automatic
framing of fixed subjects. Object, bone or IK tracks, external blends, HDRI
files and image maps outside the scene disable seeking. Use
`scene.createPreview({ frame: time })` for those cases. Unsupported seeks,
non-finite times and invalid poses such as coincident eye and target throw
without changing the selected frame or sample progress.

#### Moving the camera

`frame.camera` returns a copy of the current framing, starting with the
evaluated camera at the chosen frame. For a drag around the Z axis, read
the position and target and apply each incremental angle in radians.

```js
function orbit(frame, angle) {
  const { position: [x, y, z], target: [cx, cy] } = frame.camera;
  const c = Math.cos(angle), s = Math.sin(angle);
  return frame.setCamera({
    position: [cx + c * (x - cx) - s * (y - cy), cy + s * (x - cx) + c * (y - cy), z],
  });
}
```

Pass any subset of `position`, `target`, `up`, `lens` and `sensorWidth`.
Position and target are xyz triples in scene units. Use a nonzero up
direction and positive lens and sensor measurements in millimeters.
`frame.setCamera(null)` restores the selected frame's authored framing. Explicit focus
settings survive framing edits. When the scene specifies only an f-stop,
focus follows the distance to the target.

The preview reuses its geometry and lighting even after `scene.free()`.
If the rays change, `setCamera` returns `true` and resets both `samples`
and `partialPixels`. Finish a new pass before displaying it. Equivalent
views return `false` and preserve the film. Invalid updates throw and
leave the previous camera and samples intact.

#### Changing preview resolution

Use a small film while dragging and switch back for refinement. Resizing
keeps the prepared geometry, camera, focus and denoising settings. With
guides enabled, you can also defer filtering until the drag ends.

```js
frame.resize(160, 96);  // at drag start
frame.setDenoise(false);
orbit(frame, 0.1);
frame.advance();
const draft = frame.rgba();
frame.resize(640, 384); // on release
frame.setDenoise('guided');
frame.advance(4);
const refined = frame.rgba();
```

`resize(width, height)` returns `true` when the dimensions change. It
reprojects the current camera for the new aspect ratio and resets both
sample counters. Switching back starts a new film at that resolution.
Auto-framing (`frame="all"`) stays fixed at the selected pose. Identical
dimensions return `false`. Invalid sizes throw. Both preserve progress.
Previews with guides require at least 4 × 4 even with filtering switched
off. Raw previews can shrink to 1 × 1. The film retains buffer capacity
for reuse until `free()`.

#### Click to focus

Pass integer pixel coordinates in the preview's resolution, measured from
the top left. Convert CSS coordinates to image pixels first if the canvas
is scaled. You can pick before the first pass or while a pass is paused.

```js
function focusAt(frame, x, y) {
  const distance = frame.focusDistance(x, y);
  if (distance === undefined) return false;  // sky
  return frame.setFocus({ distance, fstop: 1.4 });
}
```

`focusDistance` casts one ray through the pixel center without lens blur
or sampling the film. It skips camera-hidden surfaces and fully transparent
texels. Partially transparent surfaces and glass can be picked. The distance
is measured along the camera axis in scene units, so a front-facing wall
has the same focus distance across the image.

Use a positive distance and an f-stop of at least 0.1. Both must fit the
normal range of a 32-bit float.
If a worker uses a smaller film while the user drags the camera,
`frame.focusDistanceAt(u, v)` can pick a thin feature between preview
pixels. Pass a point in the displayed image with the same framing,
normalized from `(0, 0)` at the top left to `(1, 1)` at the bottom right.
For an image filling a canvas with no padding or letterboxing:

```js
const rect = canvas.getBoundingClientRect();
const u = (event.clientX - rect.left) / rect.width;
const v = (event.clientY - rect.top) / rect.height;
const distance = frame.focusDistanceAt(u, v);
if (distance !== undefined) frame.setFocus({ distance, fstop: 1.4 });
```

This casts a single ray without resizing the film or changing sample
progress. As with `focusDistance`, sky returns `undefined`.

`frame.focus` returns a fresh `{ distance, fstop }` snapshot or `null` for a
pinhole. Read it after `setFrame` to update aperture and focus controls while
scrubbing. The distance is in scene units and follows the target when the camera
has an aperture but no fixed focus distance. Calling `setFocus(frame.focus)`
locks the current plane even if it does not restart sampling.

`frame.setFocus(null)` disables depth of field. The preview keeps the frame's
focal length, geometry and denoising mode. When the focus plane or aperture
changes, `setFocus` returns `true` and resets both `samples` and `partialPixels`
to zero. Complete a new pass before displaying the image. Equivalent settings
return `false` and preserve all progress. Invalid settings and out-of-bounds
pixels throw without changing the film.

#### Pausing a pass

A Worker can yield between short batches. `step(maxPixels)` traces the
next pixels in row order. It returns the number still needed to finish
one pass. A large budget stops at the next complete pass. The budget
counts pixels, so elapsed time varies with scene complexity.

```js
// Call this on a fresh preview or to resume one that was paused.
// Each invocation stops as soon as one more pass has finished.
async function nextImage(frame, isPaused) {
  while (!isPaused()) {
    if (frame.step(2048) === 0) return frame.rgba();
    await new Promise(resolve => setTimeout(resolve, 0));
  }
  return null;
}
```

While paused, keep the previous image on screen. `frame.samples` counts
complete passes. `frame.partialPixels` tracks progress within the next
one. Calls to `png()` or `rgba()` during a partial pass throw. Resume
with more `step()` calls or use `advance()` to finish that pass in one
call. `advance(3)` advances three checkpoints, including the pending one.
Denoising and encoding still run synchronously at a checkpoint.

Width, height and sample counts must be positive 32-bit integers. Frame
and exposure must be finite numbers. The wrapper rejects unsupported
image sizes before rendering. Memory for scene assets, the film and
post-processing must still fit in the WebAssembly instance. Invalid
numeric CLI arguments with `--json` report `error.code = "ARGUMENT"`.

### Viewers with their own meshes

After `await init()`, `createTracer()` returns a lower-level renderer for
client-supplied geometry. It accepts the following calls.

- `addMesh(id, positions, normals, uvs, uv1, indices, materialJson)` adds or
  replaces a world-space mesh in metres, Z up. Use XYZ triples, UV pairs and
  indexed triangles. Pass empty arrays for absent normals and UVs. Supply a
  serialized NeoBlender material, for example from `Scene.materials()`.
- `addImage(path, w, h, rgba)` accepts top-down RGBA8. `addHdr(path, w, h, rgb)`
  accepts top-down linear RGB floats. Refer to the same names in material maps
  or `environment.hdri_path`. Names are private to one tracer.
- `setWorld(json)` accepts a serialized object with an `environment`, optional
  `lights` and optional `hidden_in_glossy` light IDs.
- `prepare(maxBounces)` returns the triangle count. Call it after every batch
  of edits. Lights, textures and world changes reuse the traversal tree.
  Replacing a mesh rebuilds it. An invalid update leaves the last valid view
  usable. Reset the running sums after changing the view or the camera.
- `render(camera, w, h, y0, y1, spp, seed, sampleBase)` returns nine float
  **sums** per pixel in rows `[y0, y1)` for linear RGB, albedo and normal.
  Supply 16 camera floats in order, comprising eye, forward, right and up
  XYZ, tangents of the horizontal and vertical half angles, lens radius and
  focus distance. For each pixel keep the seed fixed, advance `sampleBase`
  by `spp` and divide the accumulated sums by the total sample count.
- `free()` releases the view and its assets.

Use `resolveSums` once per complete image to convert the linear sums to
top-down RGBA8. Set `samples` to the cumulative count **per pixel**. When
workers render different rows, concatenate their bands in row order.
When workers render different samples for the same rows, add their sums
element by element. Use the same total sample count on every row.

```js
import { resolveSums } from 'neoblender';

// With a prepared tracer and the camera described above
const sums = tracer.render(camera, width, height, 0, height, 4, 42, 0);
const pixels = resolveSums(sums, { width, height, samples: 4, denoise: true });
const image = new ImageData(new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, pixels.length), width, height);
context.putImageData(image, 0, 0);
```

The function leaves the sums intact for further passes. It defaults to AgX
with zero exposure and accepts the same `look` and `exposure` options as
`Preview.rgba`. Use `denoise: true` or `denoise: 'guided'` for the same
filters as `createPreview`. Both use the averaged albedo and normal guides.
Resolve the entire frame to avoid seams at row
boundaries. Camera effects from a scripted scene are available through
`Scene.createPreview`.

For views above 150,000 triangles the low-level tracer skips exact
coincident glass contact pairing. The fixed-scene preview follows the still
renderer for contacts. Both APIs require `features().includes('pathtrace')`.

## What is not in the WebAssembly build

Everything that needs threads, `dlopen`, subprocesses, sockets or the filesystem stays native-only:

- `.blend` output, Cycles / EEVEE renders, `neoblender inspect` (persistent Blender daemon over a Unix socket)
- MP4 / GIF video (ffmpeg subprocess)
- OIDN denoising (dlopen of Blender's library): the path tracer uses the built-in A-Trous filter
- Automatic discovery of Blender's AgX data. You can [supply a local table](#matching-agx-across-machines).
- `load("mesh.glb")` and `.obj` / `.stl` / `.3mf` / `.usda` export (file-based APIs); `.glb` export works
- `neoblender mcp`, `neoblender serve`
- A single WebAssembly instance runs on one thread. Split row bands between workers for parallel rendering.

## Determinism

The native and WASM builds run the same code, but the C math library differs: macOS/glibc `sin`,
`cos`, `powf`, ... and the pure-Rust `libm` used on wasm32 disagree in the last bit for some inputs. That
moves a few `.glb` floats by one ulp and a few preview pixels by one level. `hb` built with
`cargo build --release -p neoblender-cli --features portable-math` uses the same `libm` and is byte-identical
to this package on the example exports and Studio previews in `npm test`.
Use `../target/release/neoblender` or pass `--hb <path>`. Path tracing also
depends on the selected denoiser and view transform. For comparisons with
the browser, use CPU tracing with `NB_DENOISER=atrous NB_AGX_ANALYTIC=1`
or the same [AgX Base table](#matching-agx-across-machines) and A-Trous.
You can also disable denoising on both sides and choose `standard`. Some path-traced
pixels can still differ due to native vector math and floating-point rounding.

## Building from source

```bash
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.130 --bin wasm-bindgen
cargo build --locked --release -p neoblender-cli --features portable-math
brew install binaryen                                # optional: wasm-opt
npm/scripts/build-wasm.sh                            # -> npm/pkg/
cd npm && npm test && npm run test:pack && npm pack
```

`PROFILE=wasm-min` selects opt-level z. `FEATURES=--no-default-features` leaves out the
path tracer. Set `KEEP_WASM_NAMES=1 NO_WASM_OPT=1` together for profiling with function
names. The private tarball includes the project's third-party notices and license files.
