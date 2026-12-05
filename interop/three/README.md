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
| Lights | Photometric/radiometric approximation, point/spot/directional glTF extension; area lights become point sources in GLB |
| Texture maps | Base-color image thumbnail preserved; per-triangle palette approximation; other texture channels explicitly reported as skipped |
| HDR/PMREM, renderer tone map | Environment preset approximation, sRGB with AgX or standard; fog, ACES/Neutral and environment rotation not equivalent |
| Custom shader/postprocessing/DOM/Points | Explicit approximate or skipped diagnostic; largest captured triangle scene wins if multiple render passes |
| GLB reverse interop | Offline viewer with meshopt compression and native environment HDR; source .blend can export with Blender; KTX2 UASTC for restored captured thumbnails and source GLB textures; no full-res texture in native IR |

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
