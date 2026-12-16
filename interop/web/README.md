# Blender scenes on the web (real-time view + progressive path tracing)

Turns a published `.blend` into a scene a browser opens in about a second, shows with Cycles' own light,
and then path-traces from any viewpoint with NeoBlender's renderer compiled to WebAssembly. Built for
OpenUniverse's globe (`flowith-ai/openuniverse`, `src/universe/blender/`).

```sh
# Dioramas and interiors: bake Cycles' diffuse light onto the atlas
blender -b --disable-autoexec scene.blend --python interop/web/blend_to_web.py -- \
  --out web/scene --lightmap --atlas 2048 --lm-samples 256 --preview 0.3
# Products with animation: keep it (glTF, sampled per frame), studio reflection probe
blender -b --disable-autoexec scene.blend --python interop/web/blend_to_web.py -- \
  --out web/watch --anim --frame 380 --atlas 4096 --probe-mode studio --preview 0.35
# Pack: meshopt glTF (gltfpack), WebP lightmaps, loading stages
python3 interop/web/pack.py web/scene public/blender/<slug> --gltfpack node_modules/.bin/gltfpack
# The path tracer for the browser
npm/scripts/build-wasm.sh            # -> npm/pkg/neoblender_wasm.js + _bg.wasm
```

## What the converter does

| Step | How |
|---|---|
| Geometry | Modifiers, curves, text, particles and geometry-node instances become plain meshes; hidden and reflection-only objects (`visible_camera` off) stay out. `--decimate-near` thins geometry far from the film camera's path. |
| Materials | Principled + image textures export as glTF. Anything procedural is baked with Cycles onto one UV atlas: base colour, roughness/metal (packed), tangent normal (bump included), emission, transparency (mix/transparent shaders). All parts are joined into one bake proxy, so a pass costs seconds even with hundreds of parts; per-part Object/Generated coordinates are kept as attributes. |
| Light | `--lightmap`: Cycles diffuse light, direct + indirect, without albedo, on the same atlas. The viewer multiplies albedo by it (three.js `lightMap`, intensity π × scale) and drops its own diffuse IBL, so diffuse GI is Cycles'. Baked in passes of about a billion samples (a longer GPU bake can come back black). |
| Reflections | `probe.hdr`: a Cycles panorama from inside the scene (center), at the film camera for landscapes, or a studio probe (world + reflection cards, no object) for products. |
| World | `world.hdr` (small, linear) for the path tracer; HDRI worlds also get `sky.jpg`, rendered through the scene's view transform. |
| Camera | The film camera at `--frame` opens the view; the whole camera path (with focus distance and f-stop) is sampled for "fly the film camera". Motion blur (shutter) goes to `scene.json`. |
| Colour | `tonemap.png` (`tonemap_lut.py`): the scene's view transform, look, exposure and gamma as a 33³ table over log2 linear, so the viewer shows exactly Blender's picture. |
| Lights | Point, spot, area and sun lights for the path tracer; lights with `visible_glossy` off are marked `glossy: false` (they light surfaces but leave no highlights). |
| Animation | `--anim`: keyframes, drivers and constraints sampled per frame; parts keyed hidden (`hide_render`) get `[frame, visible]` switches. |
| Stages | `--preview` writes a decimated, low-texture first stage; the viewer swaps in the full scene when it arrives. |

## Measuring

```sh
blender -b --disable-autoexec scene.blend --python interop/web/reference.py -- --frame 1 --height 720 --out refs/scene
blender -b --python interop/web/score.py -- refs/scene/cycles.png web-raster.png web-pt-256.png
```

`reference.py` renders the film camera with the scene's own engine (`original.png`) and with Cycles
(`cycles.png`); `score.py` gives PSNR / SSIM / mean-luma ratio of browser captures against them.

## Not carried over (yet)

- Python-driven animation (frame-change handlers) — the scene is shown at the converted frame.
  Keyframes, drivers and constraints are sampled (`--anim`).
- Volumes (fog, smoke), hair/curves rendered as strands, displacement, shadow catchers, light linking.
- Scenes with hundreds of thousands of small parts in view (one atlas is too small): `--materials simplify`
  keeps photo textures (UV or world-space triplanar) and `--bake-near` bakes only what the film camera
  sees close up; still experimental.
- In the path tracer: triplanar textures (mean colour), screen-space effects, bloom.
