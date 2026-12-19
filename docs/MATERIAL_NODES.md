# Blender material nodes on Metal

This branch starts at production-scenes `eaef949`. The entry point is the
evaluated Blender snapshot in `bench/production` and the prepared Metal still
renderer used by the `production` example. The public Scene material, CPU,
CUDA and native temporal animation paths retain their existing behavior.
Round 4 adds a frame-sequence path through this same production reader.

## Round 4 integration

The additional features live in the evaluated Blender exporter and on
prepared Metal. Rebuild the production example and recapture. The original
public Scene ABI, CPU and CUDA integrators and temporal animation session
do not consume these programs.

* The exporter follows shader and value sockets through nested groups using
  the instance stack. A graph may have eight shader group levels, eight
  shader leaves and 64 values. Arithmetic folding and common subexpression
  elimination happen before the constant Principled check. A
  `compiled-fixed` audit entry contains ordinary scalar material fields.
  A changing parameter is reevaluated when Blender evaluates the next frame.
* V2 leaves extend the shader kind range with Microfiber Sheen, Toon,
  Holdout and single, homogeneous volume closures. Uniform absorption uses
  analytic attenuation. Bounded single scattering uses exponential free
  flight and directional light and environment integration. The reader
  rejects nonconstant volume programs and mixed boundary closures. Nested
  media, multiple scattering, temperature grids, heterogeneous fields,
  simultaneous surface and volume and a camera inside a medium need more
  work. Holdout tests use RGB over an opaque film. They do not check a
  compositor matte.
* The evaluated curve exporter accepts reflected or transmitted legacy
  Hair and the existing direct-color Chiang fiber model. Legacy fibers
  use separate longitudinal and azimuthal distributions. The test uses
  real curve primitives in front of an opaque mesh. Multiple curve
  materials, linked legacy inputs, Melanin, Huang and complex strand
  networks need separate coverage. Inspect the curve export audit.
* The new instructions include Light Path, Camera Data, a surface Light
  Falloff, AO, Bevel, Wireframe, Tangent, UV Map and Color Attribute.
  Named UV binding takes one layer. AO and Bevel share one query per
  surface graph. The probe uses a cosine ray for AO and samples projected
  cubic disks for Bevel. The latter uses the nearest hit on a matching
  object. Strip boundaries and thin geometry may differ from Cycles.
  The path inputs cover common camera, depth and scattering flags.
  Singular, shadow, volume and mixed light paths need separate checks.
* Color support includes RGB Curves, Hue/Saturation, Brightness/Contrast,
  Gamma, Invert, Map Range, Clamp, Blackbody and Wavelength. RGB Curves
  and the two spectral lookups use 257 samples. The wavelength data
  uses the CIE 1931 two-degree standard observer at 5 nm intervals
  from Blender Foundation's Apache-2.0 Cycles tables, converted to
  linear Rec.709. See the note in `node_graph.py`.
* Sky and Environment use Blender's world-only linear panorama export.
  Gabor is evaluated in the hit program. IES currently reads an embedded,
  rotationally symmetric type C table with TILT=NONE. The IES and Light
  Falloff tests exercise surface graphs. They do not validate photometric
  light objects or external IES files.

### Geometry displacement

`displacement.py` evaluates scalar Displacement in object or world space
on the render mesh, moves the triangle vertices and rebuilds flat and
smooth normals before the snapshot and BVH. Inspect `displacement` entries
in `audit.json` for the moved vertex count, maximum distance and number of
changed face normals. The position changes affect silhouettes and shadow
rays. Generated coordinates use undeformed per-corner values for the
surface shader on displaced meshes. The current format cannot bind both
those values and an additional named attribute. UV seam offsets are
averaged within one material block. Seams across slots, custom split
normals and adaptive subdivision need separate tests.

Supported height inputs include constant and Value, Generated, Object,
active UV, Point Mapping, flat and box image projection, undistorted
sine bands and a subset of Math. An unsupported geometry displacement
aborts capture and leaves the reason in `partial-audit.json`. BUMP keeps
the old normal evaluation. BOTH moves the geometry and evaluates the bump
term. The cap on the evaluated stream is 14 million triangles. Set
`NB_COMPRESS_GEOMETRY=1` to gzip the same little-endian stream. The CPU
reader bounds the decoded triangle count and checks for trailing data.
The signature includes the displacement implementation and the compression
flag. Compressed snapshots require a matching reader.

### Shader compilation and animation

`NB_COMPILE_NODES=1` specializes up to 40 operations when all programs
share an instruction layout. The generator emits only bounded structural
integers after graph validation. Texture and attribute payloads, colors
and per-frame values stay in GPU buffers. A one-entry cache compares the
entire generated source and keeps the live device through an Arc. A
structural edit or a change in eligibility for the opaque fixed closure
changes the key. The simple opaque path compiles the socket operations
into the regular fixed shader. Specialized programs use a single
light proposal with matched MIS. Different layouts and large programs
use the interpreter. Library compilation has a cold cost. The default
for individual stills remains the interpreter for dynamic graphs.
Animation selects specialization unless explicitly disabled.

The production example accepts a `frames` array of 1–16 strictly increasing
nonnegative frame numbers. Each numbered directory contains its own
evaluated snapshot. The job checks the snapshot's frame and height.
The runner sets Blender's frame, evaluates material sockets, geometry,
lights and camera, then submits a batch to one Metal process. The frame
outputs are independent. The renderer does not use prior-frame beauty,
temporal denoising or a cached Blender image. Animated image sequences,
out-of-core simulation caches and motion-blurred textures remain outside
this test. Run the commands from the worktree root on macOS.

```sh
cargo build --locked --release -p neoblender-render --example production
B=/Applications/Blender.app/Contents/MacOS/Blender
D=bench/material_nodes
"$D/lock.sh" "$B" -b --factory-startup -Y -t 4 --python-exit-code 1 -P "$D/expanded.py" -- ref target/expanded
"$D/lock.sh" "$B" -b --factory-startup -Y -t 4 --python-exit-code 1 -P "$D/expanded.py" -- capture target/expanded
python3 "$D/suite.py"
"$D/lock.sh" "$B" -b --factory-startup -Y --python-exit-code 1 -P "$D/animated_fixture.py" -- target/Sequence.blend
python3 "$D/animation.py" target/Sequence.blend target/wave.mp4 --first 1 --last 12 --fps 12 --batch 6 --height 192 --samples 64 --keep target/wave --reference
python3 "$D/performance.py" target/Sequence.blend target/wave --baseline target/release/r3-production
python3 "$D/round4.py" target/report4
```

Run the earlier suite's reference and export commands first. Keep a
separate copy of the R3 binary for measurements. The gallery runner uses
`catalog.json` and supports `--ids`, `--height`, `--samples`, `--max-views`
and `--retry`. It records unavailable cameras, export errors, score failures
and remaining files separately. Set `NB_UNTIMED_CPU=1` to prepare unmeasured
CPU references without occupying the GPU lease. Both renderers must have
matching resolution and sample count. Report the first Metal call and
warm medians separately. The Cycles API measurement includes scene sync.
Neo render timings exclude Blender capture and file loading.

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
  UDIM, image sequences, simultaneous UV layers, non-RGB ramps,
  Burley and mixed volumetric subsurface closures fall outside
  this subset. An exported fallback can still look plausible.
* Bump uses finite differences. Tangent normal maps use Blender loop
  tangents where available, otherwise a UV derivative or geometric
  frame. An attribute and tangent map together use the derivative frame.
  Object random uses the evaluated instance ID. See the geometry
  displacement section for the new vertex and normal handling.
* The film model integrates dielectric reflectance at 21 wavelengths.
  The tested scattering modes are Legacy, Random Walk and Skin. The
  walk mixes Henyey-Greenstein and Dwivedi proposals, is bounded at 128
  events and uses same-material boundaries. The legacy and skin fits
  approximate nonzero anisotropy. Nested shells and open geometry need
  independent checks.
* Prepared production renders use a shifted progressive lattice for camera jitter.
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

## Historical comparison through round 3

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
