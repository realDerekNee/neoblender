# three.js interoperability (sampled scene capture)

NeoBlender runs a project's own WebGL code in a fresh Chromium context, fixes
the RAF clock and random seed, and observes `WebGLRenderer.render(scene, camera)`.
It snapshots actual evaluated geometry and world transforms, pools identical
assets and feeds the same Z-up native IR used by the DSL and bpy front end.
There is no LLM dependency.

## Quick start

Install Node 20+ and Chromium or Chrome. From the repository root:

```sh
(cd interop/three && npm ci)
cargo build --release -p neoblender-cli --bin neoblender
export PATH="$PWD/target/release:$PATH"
neoblender three import 'interop/three/fixtures/index.html?case=mixer&variant=0' \
  --fps 60 --frames 12 --width 640 --height 480 --out captured.json \
  --screenshots original-frames
neoblender render captured.json --frame 5 --pathtrace preview.png -s 12
neoblender render captured.json --mp4 movie.mp4 --mp4-pathtrace -s 12
neoblender render captured.json --to blend --out capture.blend
neoblender render captured.json --to glb --out capture.glb
neoblender three export captured.json --out viewer
(cd viewer && python3 -m http.server 8080)
```

The input can also be an HTTP(S) URL, a local project directory containing
`index.html`, or a local HTML file. Resolve or build npm imports as you normally
would for a browser; the local server exposes this package's dependencies only
under `/__nb_deps/` for the fixtures. Set `NEOBLENDER_CHROME` to a custom
browser executable, and `NEOBLENDER_THREE_HOME` if the binary is installed
away from the source checkout. The default browser uses SwiftShader; set
`NEOBLENDER_ANGLE` to a supported ANGLE backend for GPU-specific testing.
The browser executes the supplied project's JavaScript: use trusted projects.
A compiled renderer whose render function cannot be intercepted is reported as
a failure, rather than an empty conversion.

## Zoom, focus and shutter

For a rigid capture, a changing perspective FOV uses a focal-length
track. The browser captures the effective FOV, including camera zoom.
The format also accepts per-frame positive `dof_focus_dist` (scene units)
and `dof_fstop` values. Ordinary browser captures leave both unset.
A post-processing depth-of-field effect is not converted automatically.

```sh
neoblender render captured.json --device cpu --mp4 zoom.mp4 -s 12 --shutter 0.5 --motion-steps 4
neoblender render captured.json --device cpu --mp4 clean.mp4 -s 12 --temporal-filter=centered
neoblender render captured.json --out zoom.glb --out zoom.usda
```

The sampled camera values are exact at integer frames. The renderer
interpolates optical properties linearly between them for shutter samples.
The temporal filter needs zero shutter. GLB zoom playback needs
`KHR_animation_pointer` support in the viewer. The first projection
remains available without it. USDA includes focal length, f-stop and
focus distance samples.

The bundled `neoblender three export` viewer plays vertical field-of-view
tracks in both raw and meshopt-compressed GLB files. The CLI computes the
vertical angles at the recorded width and height. Match that aspect in the
viewport to see the same horizontal framing. A recorded static FOV applies
only to the first camera. Orbit controls follow changes in roll between
gestures. Compression remaps the camera index and keeps the first projection
as the fallback. Three.js r185
skips these channels by default. For a custom Three.js viewer, copy
`camera-zoom.mjs` alongside the application and bind it before the first
mixer action.

```js
import {bindCameraZoom} from './camera-zoom.mjs';

const gltf = await loader.loadAsync('./scene.glb');
const updateProjection = await bindCameraZoom(THREE, gltf);
const mixer = new THREE.AnimationMixer(gltf.scene);
mixer.clipAction(gltf.animations[0]).play();
// In the animation loop, or after mixer.setTime(t) when seeking
mixer.update(deltaSeconds);
updateProjection();
renderer.render(gltf.scene, camera);
```

The helper handles LINEAR and STEP `/cameras/{index}/perspective/yfov`
channels in the active scene. It updates every instance of each camera.
The packer rejects other pointer targets to prevent losing their binding.
The WebGL viewer uses a pinhole projection. GLB focus and aperture metadata
remain available to applications that implement depth of field.

Changing the sensor, camera identity or presence of a depth-of-field
field requires individual snapshots. Such clips support zero-shutter
video and selected-frame GLB/USD export. The renderer rejects a
nonzero shutter or a temporal filter before writing a movie when the
source does not provide a stable rig.

## Multiple outputs

A single invocation can deliver a movie, a GLB, a USDA file and stills.

```sh
neoblender render captured.json --device cpu --frame 7 -W 640 -H 400 -s 8 \
  --mp4 clip.mp4 --mp4-range 1:12 --out scene.glb --out scene.usda \
  --render proof.png --view camera --pathtrace final.png
```

This example needs at least 13 frames. The video range is inclusive.
Frame 7 supplies the stills. With a rigid capture, GLB and USDA keep
the full timeline regardless of the video range. When the clip needs
individual snapshots, those two formats receive frame 7 only. The CLI
warns about that choice.

Use `--filmstrip sheet.png` for a nine-view Studio preview of the entire
capture, independently of `--frame`, `--mp4-range` and other outputs.
Rigid motion uses the ordinary timeline, including subframes. When the
scene needs individual snapshots, each cell uses the nearest recorded
frame, rounding halfway cases up. A short recording can repeat a frame.
Each badge gives the source frame number. Studio previews use their own
lighting and a pinhole camera. Path-tracing exposure and depth of field
apply to the traced outputs.

The command transfers existing mesh and material buffers from the capture
pool to the stage and back as needed. A sampled movie can share CPU geometry
between views with changing lights, exposure or camera. A mesh, object,
material assignment or environment change starts a new stage. Each view
has its own image. Native GLB verification still reopens the actual file,
and checks triangle membership and transformed vertex bounds. The common
rigid path reads the vertex and index streams through checked buffer views.
Large native GLBs can write and reopen consecutive groups of buffer views
in separate allocations. This lets the reader reuse memory from the writer.
The file still contains one standard BIN chunk. Other layouts use the
ordinary GLB reader.
Skinning, morph targets and unusual accessor layouts retain full decoding.
USDA file output streams geometry in bounded batches. Exporting a string
still requires storage for the entire text.

For `neoblender three export`, the CLI sends the selected source projection,
texture references and texture manifest to the packer through stdin. The
packer reads geometry from `raw.glb` and resolves thumbnails relative to the
original capture. It can skip reparsing the meshes and the rest of the
animation from the input JSON. Native scene JSON needs no extra metadata.
Direct calls to `pack.mjs` with a source path still read the file.

### Measuring the pipeline

`python3 bench/capture_pipeline.py /path/to/baseline /path/to/candidate --grid 720 --pairs 5 --output results.json`
runs a 1,036,800-triangle height field on macOS or Linux. Run from the
repository root with two release CLIs, Python 3.10+ and FFmpeg. Use a
new output path. For a quick check add `--cases bundle sampled` and
reduce the grid to 128.

The script warms both sides, alternates order and checks the file hashes,
decoded RGB frames, scene summaries and readback counts. It reports medians
for wall time through process exit and the CLI's peak resident size from
`wait4`. The latter does not sum FFmpeg and CLI memory. The 192 × 120,
two-sample movies deliberately expose scene preparation and file costs.
Use larger production frames to measure final rendering throughput.

## Contract and limitations

The capture JSON has format `neoblender-three-capture-v1`: pooled IR meshes and
materials, per-frame scene objects, lights, camera, environment and color
settings, with source projection, bone matrices/morph weights, diagnostics
and capture timings. Each frame is independently renderable. It is sampled
at the requested time, not an inferred description of source code.

| Capability | Treatment |
|---|---|
| BufferGeometry, indices, groups, world TRS, visible meshes, instancing | Captured as actual triangle meshes, UVs, normals, transforms, material groups |
| Core Standard/Physical materials | Principled color, metallic, roughness, IOR, transmission, coat and emission |
| Rigid animation and AnimationMixer | Source-evaluated samples; rigid/static sequences can also export a glTF timeline |
| Skinning and morphs | Deformed vertices sampled at every frame, pose metadata retained; no editable rig reconstruction |
| Dynamic geometry, material changes, visibility | Baked frame snapshots; native MP4 and Blender frame visibility/cameras, GLB selected-frame fallback |
| Perspective camera | Position/direction/up/focal length mapped; clipping and cropped/orthographic projections approximated |
| Lights | Photometric/radiometric approximation, point/spot/directional glTF extension; area lights become point sources in GLB. Pure AmbientLight without a source environment uses optional native diffuse-only source-light replay (visible emission, traced direct shadows, ideal reflection/transmission; no rough opaque GI). Blender retains a physical lighting approximation. |
| Texture maps | Full-resolution PNG sidecars; per-hit interpolated UV0/UV1, texture matrix, wrap S/T, flipY, nearest/bilinear, sRGB or linear, base color, roughness G, metalness B, AO R, emission, normal, alpha G/cutout. No mip/anisotropic filtering parity. Native CPU, specialized Metal still/rigid-resident path and Blender graph support. Metal supports smooth thin sheets and nominal-distance absorption on entry. Texture-aware auxiliary guides remain a limitation. |
| Scene background, HDR, PMREM, fog, display | Separate camera background (color or isolated sky/texture/cube projection) and illumination; true PMREM CubeUV fromScene readback decoded to equirectangular HDR; source depth fog; three.js Standard/ACES/Neutral/AgX/Reinhard/Cineon native display. Environment rotation and prefilter/blur, Blender OCIO variants and some projections approximate. |
| Physical transmission | Smooth fully transmissive `thickness=0` sheet has reflection plus straight-through transmission; positive thickness applies nominal Beer–Lambert loss on entry (Blender graph for pure transmission). Rough/partial thin sheets, nested IOR, object-scaled screen-space thickness and actual volumetric path length remain approximate. |
| Custom shader/postprocessing/DOM/Points | UnrealBloomPass threshold/strength/radius sampled and linear HDR multiscale Gaussian replay (r185 3× composite gain); other custom passes/GLSL/DOM explicitly approximate/skipped. PointsMaterial bounded camera-facing proxies preserve point diameter; quantized colors and raster sprites approximate. |
| GLB reverse interop | Offline viewer with meshopt compression and native environment HDR; source .blend can export with Blender; KTX2 UASTC for restored base color and source GLB textures. Full multi-map reverse IR-to-GLB material export is not yet implemented. |

Native path tracing and WebGL rasterization have different physical lighting
models: passing conversion does **not** imply pixel equality.
Rigid captures export an editable Blender timeline. For dynamic geometry/material captures, the baked `.blend` uses the first frame's world, integer-frame visibility
and sampled poses, not an editable source skeleton; packed HDR is available in
the reverse native viewer. A capture can contain approximated and skipped
features even when it renders successfully. Inspect the embedded `report`.

## Reproducible corpus

`npm test` checks deterministic rigid samples, skinning deformation and texture
diagnostics. `node interop/three/suite.mjs /path/to/output` runs 31 procedural
scene variants exercising APIs used by the linked official examples in
`fixtures/cases.mjs`; they are **not** wholesale copies of the official
examples or their assets. Three cases additionally run an independent
three-gpu-pathtracer reference at 16 spp in the browser (use `NEOBLENDER_ANGLE=metal` on Apple Silicon; software-only compilation/sampling may time out). The suite writes
raster screenshots, capture files and per-case timings/status. Then run
`python3 interop/three/render_suite.py /path/to/output` from the repository root
for paired native/Cycles renders and contact sheets. Use
`NB_SUITE_CASES=product-0,skin-0` for a subset.

## Full-resolution real-project capture (r185 official examples)

For a complete local project with relative imports/assets beyond the HTML's
folder, set the serving root explicitly. Use `--settle` in milliseconds to
wait for request quiescence plus a decode/compile grace period (does not
advance the sampled animation clock):

```sh
neoblender three import /path/to/three.js/examples/webgl_animation_keyframes.html \
  --root /path/to/three.js --settle 3500 --width 1920 --height 1080 \
  --fps 30 --frames 3 --out tokyo.json --screenshots tokyo-original
neoblender render tokyo.json --pathtrace tokyo-native.png -s 12
neoblender render tokyo.json --cycles tokyo-cycles.png -s 12
```

The project file is not modified; instrumentation is injected into the
framework renderer at runtime. Original scenes that render on demand are
captured after their loaders finish. Linear floating/half-float equirectangular
HDR data is retained as a Radiance RGBE sidecar, used by both Native and
Cycles. Camera-only background imagery is captured from the isolated source
background (not a foreground screenshot); PMREM CubeUV fromScene lighting
is read back and sampled into an equirectangular light map. Background
rotation/blur and environmental prefiltering remain approximate.
PointsMaterial can produce **approximate** camera-facing emissive quads;
set `--maxPoints 0` to skip or a larger limit to preserve more points. The
default cap is 50,000 points and the report specifies sampled/omitted counts,
quantized colors and source diameter without area compensation. No per-point texture/alpha parity. Recognizable single-sided `outline` or
`silhouette` material shells are explicitly omitted: the native core uses
two-sided triangles, so rendering these shells would occlude the primary
textured surface. Native per-hit texture sampling currently runs on the CPU.

The `projects/` folder contains three complete original projects: kinetic
sculpture, gallery camera flythrough, premium speaker turntable. All are
source-driven, not hand-translated to the DSL. For two 8-second original
project demos at 1080p and 24fps, as well as seven **unmodified actual**
official HTML pages with the upstream r185 models/textures, use:

```sh
NEOBLENDER_ANGLE=metal NB_REAL_DEMOS=flythrough,product \
  node interop/three/real_projects.mjs /path/to/report /path/to/three.js
python3 interop/three/render_real_projects.py /path/to/report \
  --bin target/release/neoblender --samples 12 --video-samples 8
```

The official checkout must contain the r185 `build/` and `examples/` paths
(no asset substitutions). See upstream example and asset licenses; the
three.js MIT software license does **not** automatically apply to all models
and HDR images. The official glTF loader example fetches DamagedHelmet from
Khronos' model-index and GLB URLs at runtime; the runner also accepts a
local byte-identical Khronos cache when `NB_REAL_OFFLINE_HELMET=1` and the
exact `external-assets/model-index.json` / `DamagedHelmet.glb` are placed in
the report directory. This is recorded in `mirrored_assets`.
DamagedHelmet's non-commercial asset and Soldier (rights not established)
are local-only test inputs: never commit the models, captures/sidecars, stills
or use them in outward-facing demo video. Keep all real-project output outside
the repository; only freely usable original projects are demo candidates.
