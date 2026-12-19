# Blender material nodes on Metal

This branch starts at production-scenes `eaef949`. The entry point is the
evaluated Blender snapshot in `bench/production` and the prepared Metal still
renderer used by the `production` example. The public Scene material, CPU,
CUDA and animation paths retain their existing behavior.

## Integrating the branch

* Keep `capture.py`, `materials.py`, `node_graph.py`, `snapshot.py`, the
  production reader, prepared-still buffers, and both Metal files together.
  Recapture old inputs. The snapshot signature includes the compiler and
  the `NB_MATERIAL_NODES` switch. Include the numbered `node*.rgba` and
  `attr*.rgba` sidecars in any other snapshot transport.
* Native export is the default. Set `NB_MATERIAL_NODES=0` **at capture**
  to exercise the earlier translator. Look at each material in
  `audit.json`. The `fixed` path retains ordinary unlinked Principled
  materials. The `nodes` path evaluates the DAG at intersections. A
  `fallback` entry includes the reason and uses the older approximate
  material or chart exporter for the whole surface. Check approximations
  even for native records. Instances can share a material name but need
  different transforms, corner data or object properties.
* The production reader calls `PreparedMetalStill::with_material_nodes`.
  The one-shot path rejects graph snapshots. Keep the original renderer
  for fixed-only scenes. Only a scene with programs requests the separate
  cached `NB_NODES` library and textured, fused still kernel. The Metal
  compiler receives an embedded interpreter. Snapshots supply data only.
* The packing uses the tail of the existing object transform buffer,
  MatG flag 4096 for a program, 8192 for transparency, and pscale as a
  row offset. Reserve these when combining changes to the shader ABI.
  Attribute indices use extra_uv.x. A leaf with subsurface scattering
  uses the existing scattering flag. Avoid combining a graph with the
  older per-material procedural overrides or corner overlays.
* Version 2 extends the 26 socket references of v1 to 28. The added values
  encode scaled RGB radii and weight, then method, anisotropy and skin IOR.
  The reader still accepts v1. An instruction has a float4 header, three
  rows of backward operand references and a checked payload. A terminal
  has a header and seven reference rows. Images and corner attributes are
  little-endian RGBA32F. Shared images are loaded once into a padded atlas.

## What is exercised

| Family | Native inputs and modes |
|---|---|
| Principled | Base Color, Metallic, Roughness, IOR, Alpha, Diffuse Roughness, Normal, subsurface weight, scale, radius, anisotropy and skin IOR, Specular IOR Level and Tint, Anisotropic and rotation, tangent, transmission, coat weight, roughness, IOR, tint and normal, sheen weight, roughness and tint, emission color and strength, Thin Film thickness and IOR, constant Thin Wall |
| Closures | Diffuse including compensated rough diffuse, Glossy, Glass, Refraction, Translucent, Transparent, Emission, Mix Shader and Add Shader |
| Procedurals | Normalized and signed 3D fBM, 3D Euclidean Voronoi F1/F2 without fractal detail, Wave bands and rings, Magic, Gradient, Brick, Checker and 3D White Noise |
| Images | Active UV and Box, Linear or Closest, Repeat, Extend, Mirror or Clip. Byte sRGB, Linear Rec.709, Non-Color and Raw, including alpha. Blender float pixels are already in scene space. |
| Data | Mapping, Texture Coordinate, RGB ColorRamp, Math, Vector Math, Mix Color, RGB/XYZ split and combine, Bump, Normal Map, Fresnel, Layer Weight, Geometry, Attribute and Object Info |
| Additional demo inputs | Value groups, reroutes, static Blackbody, Invert, RGB Curves via a 257-point LUT on [0,1], Hue Saturation Value |

A passing fixture covers its recorded settings. It does not certify every
socket combination, operator, projection, Blender release or mesh.

## Limits and costs

* 64 registers, eight shader leaves, eight scattering lobes, one active
  UV layer and one named point or corner attribute per material. Up to
  4096² pixels per image and less than 1 GiB of RGBA32F images per scene.
  UDIM, animated inputs, secondary UVs, non-RGB ramps, complex shader
  groups, Burley and mixed volumetric subsurface closures fall outside
  this subset. An exported fallback can still look plausible.
* Bump uses finite differences. Tangent normal maps use Blender loop
  tangents where available, otherwise a UV derivative or geometric
  frame. An attribute and tangent map together use the derivative frame.
  Object random uses the evaluated instance ID. Scalar displacement on a
  supported single surface can supply bump. True mesh displacement and
  subdivision are outside this path. Monster's Old white plastic uses
  this approximation.
* The film model integrates dielectric reflectance at 21 wavelengths.
  The tested scattering modes are Legacy, Random Walk and Skin. The
  walk mixes Henyey-Greenstein and Dwivedi proposals, is bounded at 128
  events and uses same-material boundaries. The legacy and skin fits
  approximate nonzero anisotropy. Nested shells and open geometry need
  independent checks.
* Graph scenes use a shifted progressive lattice for camera jitter.
  The first two partially covered camera surfaces and the first opaque
  subsurface interface may split continuations. Up to four small-set
  emitters are sampled explicitly. With one or two entries the area
  samples are paired. Larger local light sets use two stratified draws.
  The corresponding MIS densities are used on BSDF hits. These changes
  can increase shadow and continuation rays at equal camera spp.
  Do not interpret the parity scores as equal-time comparisons.

## Reproduction on the shared Mac

Run from the root of the worktree. `lock.sh` resolves the shared lock two
directories above it. Set `NB_BENCH_LOCK` to the full shared path if using
another layout. Install NumPy and Pillow for the report scripts. Put the
[Monster demo](https://download.blender.org/demo/cycles/monster_under_the_bed_sss_demo_by_metin_seven.blend)
in `target/scenes` and check the digest in `bench/production/scenes.sha256`.
The demo is by Metin Seven from a concept by Blake Stevenson, CC BY.

```sh
export SDKROOT=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
cargo build --release --locked -p neoblender-render --example production
blender=/Applications/Blender.app/Contents/MacOS/Blender
cases=bench/material_nodes/scenes.py
demo=target/scenes/monster_under_the_bed_sss_demo_by_metin_seven.blend
for mode in ref capture
do
  bench/material_nodes/lock.sh "$blender" -b --factory-startup -Y -t 4 --python-exit-code 1 -P "$cases" -- "$mode" target/cases 64 128
  bench/material_nodes/lock.sh "$blender" -b --factory-startup -Y -t 4 --python-exit-code 1 "$demo" -P "$cases" -- "$mode" target/cases 64 180 Monster
done
python3 bench/material_nodes/render.py
python3 bench/material_nodes/report.py target/report
python3 -m unittest discover -s bench/production
cargo test --locked -p neoblender-render --lib material_nodes
```

Both renderers disable denoising and adaptive sampling. Compare unexposed,
linear RGB over every pixel, before the display transform. Pass only when
RMSE(Neo 117, Cycles 42) is strictly smaller than RMSE(Cycles 83, Cycles 42).
The CSV also gives the other cross error and RMS of signed channel means.
The contact sheets are display previews. The NPZ contains the float32
frames with keys such as `Glass__cycles42`, `Glass__cycles83`, `Glass__neo117`.

For speed, copy the release production example built on `eaef949` with the
same toolchain to `target/baseline` before building the new example. Run
`python3 bench/material_nodes/speed.py` after capturing Simple. The script
takes shlock for each alternating pair, rejects competing renderers or
changes in sleeping ffmpeg CPU time, and compares image hashes. Inspect
all launch and warm measurements in `target/simple_bench/timing.json`.

## Recorded comparison

The 64 spp suite on Blender 5.2.3 LTS Release Candidate contains 47 graph
fixtures and seven extended modes. The third round passed the strict
gate in all 54, including the tinted transmissive case, with a median
error ratio of 0.8053 and a maximum of 0.9929 for Refraction. Swapping the
two Cycles seeds also passes all 54. The 128² fixed-only Simple control
remains at 1.0989. Report it separately when tracking the default path.
The 180² Monster render passed at 0.9556. All 39 exported surface
records used the graph path. This includes instance variants. In the
audit, 17 records lack a render UV, one uses UV derivatives, six use
the curve table and one uses bump in place of actual displacement.
These are finite comparisons on one device and three seeds.

To verify an archived third-round report independently of the render
process, run `python3 bench/material_nodes/verify.py target/report`.
