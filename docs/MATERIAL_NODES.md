# Blender material nodes on Metal

This branch starts at production-scenes `eaef949`. The entry point is the
evaluated Blender snapshot in `bench/production` and the prepared Metal still
renderer used by the `production` example. The public Scene material, CPU,
CUDA and native temporal animation paths retain their existing behavior.
Round 4 adds a frame-sequence path through this same production reader.

## Round 7 snapshot and shading changes

Recapture stills and evaluated animation frames to include the new fields.
The snapshot signature includes the World volume reader. The R6 product
defaults and the two-seed linear RGB gate remain unchanged.

- A perspective camera exports `far` alongside `near`. The prepared Metal
  path tests camera-space depth at each primary intersection, including
  transparent continuations and volume boundaries. A clipped exit is a
  background miss. The test leaves the shadow, glossy and scattered ray
  ranges intact. Old snapshots omit the far plane.
- Each analytic lamp profile exports `cast_shadow`, defaulting to true
  when absent. The prepared lamp flags use bit 32 to suppress shadow
  queries during direct lighting, including illumination inside a volume.
  The existing per-lobe visibility mask remains separate. In Tree Creature,
  changing the far plane moves the diagonal cut across the volume shell.
  Enabling shadows on fakeGroundBounce also darkens the lit side.
- A constant Henyey–Greenstein Volume Scatter connected to the active
  Cycles World output exports `environment.volume_scatter` with color,
  density and anisotropy. The panorama is evaluated on a temporary copy
  with the volume disconnected. These coefficients feed the existing
  homogeneous world fog path. Linked coefficients, other phases and mixed
  volume closures produce capture notes. The current world path samples
  direct illumination from finite emitters and does not cover arbitrary
  multiple scattering or overlapping media.
- A zero vector entering Bump through a group uses the interpolated
  normal. Three-component zero literals are padded to (0, 0, 0, 1)
  in the snapshot and previously escaped a scalar-zero ID test. The
  exporter compares XYZ, and Metal also handles dynamic zeros and old
  snapshots. Barbershop ceiling and wall materials exercise this path.
  The material's Blender displacement mode still controls geometry.
- Run `python3 -m unittest discover -s bench/production` for export
  regressions. The ignored prepared Metal texture test exercises both
  clip planes and invalid far distances. Run it under the shared GPU
  lease with `NB_CLAMP_INDIRECT=1` for its separate clamp assertion.
- `bench/material_nodes/fixtures7.py` accepts `-- ref DIR` or
  `-- capture DIR` inside Blender. Its four 64 spp diagnostic controls
  cover a zero group normal with output displacement in BUMP mode,
  a far-clipped volume with a shadowless sun, World scatter around a
  diffuse sphere and a clamped Add Shader lamp inside two glass shells.
  They are separate from the 89 existing acceptance tests.

## Physics audit R6 on the material branch

The five port commits through 10f2e8e were applied in order after
3f769b2. The corresponding integration head is 6861e8c. Keep the
material graph evaluator and rough-glass conventions together with
the new coat and conductor tables. The prepared reader still passes
the per-snapshot StillLimits. Do not infer a demo's effective clamp
from the independent physics probe defaults. No follow-up change
to Blender scene-limit extraction is included here.

Default product transport uses reciprocal interfaces without glossy
filtering or clamping and a glossy limit of eight. A directional
Cycles BSDF comparison is a separate reference setting. The port
also validates refit corners and extends wavefront dispatch through
the last allowed specular hit. Rebuild the Metal kernels together
with the host library. The two profiles each passed 45 physics and
six small-light checks on this branch, with seven of nine spatial
comparisons passing at the standard settings. The port2 and port60
cases require a separate convergence study.

## Round 6 snapshot changes

The Metal graph interpreter accepts opcodes 40 and 41 for 3D Euclidean
Smooth F1 (distance, color and position, single octave) and 3D Hetero
Terrain noise. The scalar Ambient Occlusion socket is independent of
the input tint. Only the Color output multiplies the tint. Re-export
graphs that previously fell back when either texture was encountered.
An unassigned Image Texture contributes opaque magenta, including
alpha one, and appears in the audit. The remaining texture network
stays live. Actual tiled files and animated sequences still fall back.
Capture permits up to 8192² pixels per image with each dimension
bounded by 65536 and the existing per-scene atlas budget. Texture
indices use integer arithmetic. Byte conversion uses bounded temporary
chunks and keeps the original image dimensions. The graph version and
the public material layout are unchanged.

Snapshots using NB_PACK_IMAGES=1 now use gray8 for equal RGB bytes
with opaque alpha, rgb8 for other opaque bytes, and image8 for RGBA.
The loader validates the file length including 16-byte tail padding
and includes storage width in the shared atlas key. The Metal reader
restores missing channels before interpolation and sRGB conversion.
Upgrade the exporter and reader together. Earlier image and image8
records remain readable. Re-export to reclaim space on atlas overflows.
No resolutions or precision change. The default atlas stays at 1 GiB.

For a planar mesh with automatic texture space, optional subdivision
and one final Displace modifier along the plane normal, Generated now
keeps the undeformed texture bounds. This preserves the constant 0.5
coordinate on the original flat axis. Vertex positions and normals
still come from the evaluated render mesh. Re-export affected scenes.
This rule does not reconstruct arbitrary deformation, shape keys, a
custom texture space or a Geometry Nodes stack.

Unedited packed Radiance environments up to 1024×512 can now go
straight to world.hdr. The shortcut requires a 2:1 equirectangular
image in Linear Rec.709, linear filtering, unit strength and the
default direction or an identity Generated mapping. This avoids
resampling and a second RGBE encoding. The camera background is still
evaluated separately when a Light Path camera switch is present.
Other projections, transforms, filters, color spaces and modified
images use the existing world bake. Re-export to update the HDR.
The new packed_world.py helper is part of the snapshot cache key.

Geometric queries retain the low four flags. For Ambient Occlusion the
high bits now store samples minus one (1–128 samples). Old snapshots use
one probe. Visibility is averaged before the graph evaluates a ramp or
mixer. Bevel uses the projected axes derived from the geometric normal
and the Cycles branch sample index. Both use a separate sampler copy.
The existing single-query restriction and the local AO nearest-hit
approximation are unchanged.

The five audit R5 patches through ea9961d were applied together. Keep
the point and sun hit dispatch after the light falloff patch. The
d58e448 port passed 45/45 physics and 6/6 small-light checks on Metal.
The product profile scored 37/45 and 3/6. Spatial comparisons remain
7/9 for both, with port2 and port60 over the error threshold.

The first near-clipped lens ray now identifies a surrounding volume by
the closest volume boundary, including boundaries behind opaque hits.
Shadow segments accumulate signed medium crossings clamped to the
light distance, including finite lights inside the shell. This handles
one consistently wound closed homogeneous volume and single scattering.
Overlapping interiors and heterogeneous volumes still need a medium stack.
When integrating the R5 physics port, keep the camera, shadow and filter
checks on bit 2 of env_solid. The old field env_solid_color.w now holds
environment rotation. The InsideAbsorption fixture reproduces a bright
unattenuated render if a zero rotation is mistaken for an empty medium.
The shared sun sampler normalizes the solid-angle cone to preserve the
irradiance on a plane facing the sun. Keep the normalization in the
shared light construction when merging the lamp hit and sampling paths.

Use `bench/material_nodes/fixtures6.py` with Blender in background mode,
passing `-- ref DIR` and then `-- capture DIR` in separate processes.
The tests include a black AO tint, interior cameras, a finite lamp,
wide and narrow solar discs and the new procedural outputs.

Use the same source partition for exact glass departures and for host
acceleration builds. A shadow-excluded object or a graph with a transparent
branch belongs to the alpha structure even at a fully opaque camera hit.
Otherwise the zero-distance source can be accepted a second time in the
other structure. This change only identifies the departing primitive and
does not change visibility policy. GlassHiddenShadow and GlassPathShadow
in fixtures6.py exercise the two ways to route the same glass sphere.

The production exporter writes an optional spot_radius in each light
profile. Normalized spots use shadow_soft_size in scene units. The
prepared reader keeps the light order after disabled lamps are removed,
converts intensity to radiance by dividing by the disk area and uses
the existing Metal finite point sampler with the spot cone. This is a
direct-light disk approximation. Glossy hits on finite spots and an
exact Cycles sphere sampler are still missing. Unnormalized lights,
old snapshots and zero radii keep the point behavior. Re-export to
recover the radius. There is no change to the shared Spot IR. SpotSoft
and SpotDelta exercise the same light and shadow caster at two radii.

The legacy reflection fiber path now uses the incident azimuth projected
perpendicular to the fiber as the receiver for the existing projected
light selection. Its positive tail and the same receiver in reverse MIS
keep other emitters accessible. The scattering law and tint are unchanged.

With NB_COMPILE_NODES=1 a graph reduced to fixed Principled sockets can
sample both rectangular emitters individually and trace one visibility
ray. This requires exactly two selectable lights, both rectangular, no
volume or grid, and the standard emitter selection mode. The two
unoccluded estimates use the conditional direction density. Direct and
reverse MIS both use selection density one per rectangle. The chosen
candidate is weighted by the sum of their masses divided by its own
mass. The fixed-material shader, other emitter layouts and the quality
mode keep their existing direct-light estimators.

For repeated timing use the same Wave snapshots as replay.py. Under
the shared GPU lease, run sequence_speed.py SOURCE NEW_OUTPUT with
--mode 1 or --mode quality. Each trial alternates a midpoint-color
control and graph runs in ABBA order. It checks every frame for Metal
specialization, records full process time and reports warm frame medians
without the first frame of each batch. The control has the same geometry,
illumination, roughness, metallic and IOR, with a constant base color.
Use replay.py on the animated graph to measure quality separately.

## Round 5 snapshot changes

The production capture now encodes per-instance ray exclusions as
`hidden_rays` on a material variant. Bits 0 through 4 stand for camera,
diffuse, glossy, transmission and shadow. The shadow-only exclusion goes
through the non-opaque acceleration structure. It does not change surface
alpha. If a primary or scattered ray first hits a hidden triangle,
the Metal beauty path filters all excluded candidates on the original
ray and retains the closest visible triangle with its original distance.
Recasting from each hidden face could re-hit that face for 64 iterations
on the opaque fast path. The shadow and curve paths are separate.
Analytic light profiles carry the three scattering bits, the Light
Falloff output (0 quadratic, 1 linear, 2 constant) and Smooth. Unless
explicitly disabled in the job, Smooth applies to direct samples and lamp
hits. A world visible only to the camera has zero illumination.

Glossy, Glass and Refraction accept distribution tag 2 for Beckmann.
Keep this tag for a sharp surface because Filter Glossy can broaden it
later in the path. Sheen tag 1 selects legacy Ashikhmin velvet. Material
output bump heights may feed several surface closures. DISPLACEMENT and
BOTH still move the evaluated vertices before building the acceleration
structure. Bump-only settings never replace requested geometric movement.

Geometry Random Per Island uses the representative of an ordered
union-by-rank forest over the evaluated edges, stored in attribute mode 5.
Particle Random and Index use coordinate modes 17 and 18. Blocks using
these inputs have an optional fourth integer, the parent particle index.
The production reader places it in the second auxiliary UV lane. Missing
particle records use index zero. Re-export captures to pick up any new
inputs. Use the matching reader and Metal source together.

The environment sampler now reconstructs the alias masses with a tent,
including longitude wrap and pole reflection. The forward and reverse
densities use the same mixture. The panorama for a procedural solar disc
uses a 2048 by 1024 direction grid with four samples per texel. This is a
world-only evaluation. No scene radiance or camera pixels enter the graph.
`NB_CPU_CAPTURE=1` restricts unlit parameter tile evaluation to CPU.

Programs above the binary32 exact integer range use aligned starting
rows. Exact zero and one constants are part of the Metal specialization
key. Ordinary animated scalar and color values stay in the GPU buffer.
`bench/material_nodes/fixtures5.py` provides paired tests and
`demo_controls.py` provides isolated changes to the Cycles inputs. These
controls are for diagnosis only. Use both original seeds for acceptance.

### Reference transport and noise displacement

Commit `146309e` ports `audit/port-material-nodes` at `b5c7d72`.
It includes the path tracer reference tests, straight-through equal-IOR
transmission, focus aperture conversion, transparent fog and the dark
outlier fixes. The two shader overlaps retain the bump projection bounds
and the R5 visibility masks on compensated lobes. Rebuild both the reader
and its embedded Metal kernels. The CPU and Metal reference changes in
this port also affect materials without node graphs.

For geometric displacement the exporter accepts the Factor output of
undistorted 3D or 4D fBM Noise with constant Detail, Roughness and
Lacunarity. Scale, coordinates and W may be connected. The input evaluator
supports safe Divide and the view-layer attributes `frame_current` and
`render.fps`. It moves existing vertices, respecting seams and sharp normals.
No extra subdivision is inferred. These additions concern the CPU mesh
export only. Surface shader support for Noise remains a separate path.
For BOTH, a failed surface graph may still omit the extra shader bump.
The audit records any actual geometric movement independently.

### Separate world lighting from camera backgrounds

Re-export worlds driven by Light Path > Is Camera Ray. When a linked
camera predicate occurs in the active root tree, capture stores the
original backdrop in camera.hdr, then replaces the predicate by zero
on a private World copy for the lighting panorama. The copy is removed
even if baking fails. In particular a textured Background reached
through Mix Shader now retains the scattering lighting. When lighting
uses a directional texture, the exporter checks every decoded camera
texel and stores a uniform backdrop as camera_color. The prepared
reader only has one directional slot. Two nonuniform maps still share
the lighting map and set camera_panorama_omitted in the snapshot.
This also handles a switch on the color or strength of Background.
Other light path tests and switches internal to nested node groups
still require per-ray world evaluation. The renderer format is unchanged.
The lamp-free WorldMix and WorldColor fixtures check the two forms.

### Bevel and geometric visibility

Bevel samples the cubic kernel in the geometric frame and traverses
the local disk segment for all same-object triangle hits. Foreign
geometry does not truncate that segment. Cycles estimates the sum
with a weighted subset when its local hit buffer is full. This path
accumulates the full sum. It preserves the incoming normal by adding
the change from the unmodified shading normal, skips blurry indirect
paths below the Cycles PDF cutoff of 8, and uses a separate sampler
so the bevel sample count does not change the primary light draws.
The local filter operates on the object IDs of the prepared geometry.

### Packed images and muted sockets

The exporter queries the image dimensions before validating the color
space. This loads legacy packed files whose color-space name starts empty.
The same supported-space checks still apply. Muted scalar, vector and color
outputs use the unique matching input from Blender's internal links when
its type agrees with the output. Shader bypass and ambiguous conversions
remain explicit fallbacks. With compressed geometry the JSON snapshot now
omits indentation. Numeric precision, paths and fields are unchanged.
When compilation falls back, the exporter releases the images added by
that traversal. Images already used by a previous graph keep their IDs.
This keeps rejected materials from exhausting the image atlas.

### Long graphs and corner channels

Surface programs keep their v2 instruction IDs in the snapshot. Programs
longer than 64 operations need the new reader and interpreter together.
The exporter checks up to 512 operations against 64 live float4 registers.
The reader validates references and assigns a destination register in the
fourth component of each instruction header. A temporary is reusable after
its last consumer. Slot zero, BSDF parameters and all operands read by the
deferred AO or Bevel query remain live to the end. Small programs retain
identity numbering, including every specialized program.

Pointiness can share a named corner attribute when no output reads its
alpha channel. The exporter places Pointiness in W and records
`pointiness_in_alpha` on the graph. Color, vector and factor sockets keep
the original XYZ. Two distinct named attributes, an alpha conflict and a
second UV map still require a fallback. The mesh estimate still welds
exactly coincident vertices.

### Compiled sockets and paired validation

With `NB_COMPILE_NODES=1`, fixed-socket graphs allocate one register
per validated operation. A graph whose only varying inputs are attributes
loads barycentrics and attribute IDs directly. If material maps, overlays,
camera maps and raster fog are all absent, its Metal source excludes those
lookups while retaining the triangle data. The structural cache key
includes these choices. Changing a graph to read Geometry or Camera Data
must restore construction of the full shading point. Ordinary fixed
scenes use the same function constants as before.

Run `python3 bench/material_nodes/paired_report.py manifest.csv output`
for a completed batch. The header is `name,after,before,sha256`. The two
directory columns are relative to the current directory. Leave before
empty for unpaired cases and sha256 empty for synthetic tests. Duplicate
source digests, different paired scene or reference bytes, or a mix of
executables within either column cause validation errors. Cases with
no AOV stay in the status denominator. The script repacks the linear
images and checks each table against its archive. A historical baseline
with different snapshots belongs in a separate comparison column.

## Round 4 integration

A snapshot contains **one** render view layer. The exporter, Cycles
reference and timing scripts select the first enabled layer. Snapshots
and references record its name. The reader rejects inconsistent names.
Disable other layers during rendering and restore their flags in the
reusable scene. Reject repeated callbacks for the selected layer before
reopening the geometry stream. Composited multi-layer images are outside
this comparison. An empty world branch opposite an Is Camera Ray
panorama contributes zero illumination. Read per-corner UV vectors
before deprecated loop data and check the entire corner count. An
unavailable render UV is noted in the scene and supplied as zero.
A missing named UV is also reported in the per-material audit.

The additional features live in the evaluated Blender exporter and on
prepared Metal. Rebuild the production example and recapture. The original
public Scene ABI, CPU and CUDA integrators and temporal animation session
do not consume these programs.

* The exporter follows shader and value sockets through nested groups using
  the instance stack. A graph may have eight shader group levels, eight
  shader leaves and 64 simultaneously live values. Arithmetic folding and common subexpression
  elimination happen before the constant Principled check. A
  `compiled-fixed` audit entry contains ordinary scalar material fields.
  A changing parameter is reevaluated when Blender evaluates the next frame.
* V2 leaves extend the shader kind range with Microfiber Sheen, Toon,
  Holdout and single, homogeneous volume closures. Uniform absorption uses
  analytic attenuation. Bounded single scattering uses exponential free
  flight and directional light and environment integration. The reader
  rejects spatially varying volume programs and mixed boundary closures.
  An Emission shader connected to Volume integrates radiance over the
  travelled distance with zero extinction. Is Camera Ray can modulate
  this emission through scalar math. It does not create a mesh emitter. Nested
  media, multiple scattering, temperature grids, heterogeneous fields,
  simultaneous surface and volume and a camera inside a medium need more
  work. Holdout tests use RGB over an opaque film. They do not check a
  compositor matte. Homogeneous node media use a tent transform of
  the rotated film lattice, preserving uniform marginals while joining
  the filter endpoints. The selector is in env_solid_color.w. Other
  prepared scenes use the untransformed lattice.
* Opaque objects can have camera and glossy visibility only. The
  prepared still reader accepts this independently of alpha and puts
  the object in the same queryable AS partition as masked surfaces.
  Emissive geometry with this mask still needs light sampling validation.
* The evaluated curve exporter accepts reflected or transmitted legacy
  Hair and the existing direct-color Chiang fiber model. Check the
  number of evaluated strands before reading the offset array. Blender
  can expose an offset sentinel on empty hair data even when the batch
  reader expects no values. Nonempty data must span all control points.
  Legacy fibers
  use separate longitudinal and azimuthal distributions. Reflection draws
  cover the full sampled support even for radial widths above 0.5. Direct
  lighting still tests the strand hemisphere. The shader reverses the
  Blender offset as in the Cycles hair closure setup. The test uses
  real curve primitives in front of an opaque mesh. The Chiang primary
  highlight uses a pair of correlated direct estimates with half weight
  on each estimate, costing up to one extra visibility ray per hit. Multiple curve
  materials, linked legacy inputs, Melanin, Huang and complex strand
  networks need separate coverage. Inspect the curve export audit.
* Preserve the smooth, pre-node shading normal for diffuse evaluation.
  Apply the Cycles hemisphere check and Smith G1 bump visibility to the
  evaluated radiance for both direct and indirect diffuse paths. The
  exporter stores an explicit disabled material switch as
  `node_graph.bump_map_correction=false`. This disables both diffuse
  smoothing and specular reflection normal repair in the graph closures.
  The hemisphere rejection remains. Missing means enabled, including
  old snapshots. The reader uses the inverse-transpose padding in
  `g[8].w` so the vertex and node strides do not change. Fibers, subsurface
  exits and fixed materials have no correction frame. The unperturbed
  tangent probe uses normal XYZ encoded as emission and a zero-strength
  control. Glossy, translucent and mixed closures need further checks.
* The new instructions include Light Path, Camera Data, a surface Light
  Falloff, AO, Bevel, Wireframe, Tangent, UV Map and Color Attribute.
  Named UV binding takes one layer. AO and Bevel share one query per
  surface graph. The probe uses a cosine ray for AO and samples projected
  cubic disks for Bevel. Bevel accumulates same-object hits within each
  finite segment. Split object IDs can still introduce boundaries.
  The path inputs cover common camera, depth and scattering flags.
  Singular, shadow, volume and mixed light paths need separate checks.
* Color support includes RGB Curves, Hue/Saturation, Brightness/Contrast,
  Gamma, Invert, Map Range, Clamp, Blackbody and Wavelength. RGB Curves
  and the two spectral lookups use 257 samples. The wavelength data
  uses the CIE 1931 two-degree standard observer at 5 nm intervals
  from Blender Foundation's Apache-2.0 Cycles tables, converted to
  linear Rec.709. See the note in `node_graph.py`. Pointiness uses
  one-ring smoothing on welded identical vertex positions. The capture
  uses its one attribute slot for the result. Spline and non-RGB
  ColorRamps use a linear lookup of 257 samples from Blender's ramp
  evaluator. Mix Color additionally accepts Value, Color, Hue and Saturation.
* Set `NB_PACK_IMAGES=1` for lossless byte input storage on disk and on
  Metal. The image8 instruction indexes four RGBA8 pixels per 16-byte
  row, padded at the end. The validated reader reserves bit 7 of the
  internal sampler mode for byte storage. Float images and attributes
  retain the finite float32 requirement. Byte and float arrays share a
  1 GiB bound by default. Set `NB_LARGE_ATLAS=1` on both capture and
  render to raise the limit for images to 2 GiB when memory and scratch
  storage permit. This does not relax the checked program offsets.
  Use the same build on both sides of this optional format.
  The tests include all-one bytes, partial rows and malformed lengths.
* Sky and Environment use Blender's world-only linear panorama export.
  Gabor is evaluated in the hit program. IES currently reads an embedded,
  rotationally symmetric type C table with TILT=NONE. The IES and Light
  Falloff tests exercise surface graphs. They do not validate photometric
  light objects or external IES files.

### Geometry displacement

`displacement.py` evaluates scalar Displacement in object or world space
on the render mesh, moves the triangle vertices and rebuilds flat and
smooth normals from a sum of unit face normals before the snapshot and BVH. Inspect `displacement` entries
in `audit.json` for the moved vertex count, maximum distance and number of
changed face normals. The position changes affect silhouettes and shadow
rays. Generated coordinates use undeformed per-corner values for the
surface shader on displaced meshes. The current format cannot bind both
those values and an additional named attribute. UV seam offsets are
averaged within one material block. Seams across slots, custom split
normals and adaptive subdivision need separate tests.

Supported height inputs include constant and Value, Generated, Object,
active UV, Point Mapping, flat and box image projection, undistorted
sine bands, nested value groups, geometry attributes, Invert, Gamma,
Brightness/Contrast, Mix (linear, overlay and multiply) and a subset of Math. An unsupported geometry displacement
aborts capture and leaves the reason in `partial-audit.json`. BUMP keeps
the old normal evaluation. BOTH preserves the input smooth normals
when moving geometry. It requires a supported bump graph for the
additional shading term. Unsupported shading still produces an audit entry. The cap on the evaluated stream is 14 million triangles. Set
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
Animation also defaults to the general path to retain the full light
sampling policy. Use `NB_COMPILE_NODES=1` to request specialization. The
one-light version can have more variance on a moving surface, even
when the shader math and sample count are unchanged.
`NB_COMPILE_NODES=quality` specializes the evaluator while preserving
the general path's light proposals, reverse PDFs and closure dispatch.
This lets the same snapshots test the compiler separately from light
selection. Each variant has its own source key. Unsupported structures
still take the interpreter path. With `NB_DEBUG=1`, check for the
specialized message on every submitted frame.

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
"$D/lock.sh" python3 "$D/replay.py" target/wave target/compiled4 --compiled
"$D/lock.sh" python3 "$D/replay.py" target/wave target/quality4 --quality
python3 "$D/performance.py" target/Sequence.blend target/wave --baseline target/release/r3-production
python3 "$D/timing_report.py" target/wave target/report4 target/wave target/compiled4 --quality target/quality4
python3 "$D/round4.py" target/report4 --frames target/wave --compiled target/compiled4 --quality target/quality4
python3 "$D/check_report.py" target/report4
```

Run the earlier suite's reference and export commands first. Keep a
separate copy of the R3 binary for measurements. The gallery runner uses
`catalog.json` and supports `--ids`, `--height`, `--samples`, `--max-views`
and `--retry`. It records unavailable cameras, export errors, score failures
and remaining files separately. Set `NB_UNTIMED_CPU=1` to prepare unmeasured
CPU references without occupying the GPU lease. Both renderers must have
matching resolution and sample count. Report the first Metal call and
warm medians separately. The Cycles API measurement includes scene sync.
Neo render timings exclude Blender capture and file loading. The
midpoint performance control uses the first evaluated frame of this
particular fixture with the same displaced geometry, lights, roughness,
metallic and IOR and a single color halfway between the two ramp stops.
It measures the cost of a dynamic color. Only Simple and ConstantGraph
are expected to have identical RGB values. For diagnostics only,
`--under-load` records competing processes before and after a locked group.
Keep those timings in a separate directory from uncontested runs.
The graph group measures the interpreter, both specializations and the
midpoint control. Frame metadata records the binary SHA-256 and compilation
mode for the comparison. To compare the packed texture capacity, capture
Junkshop at the default bound into `target/expanded/junkshop`, run it
again with `NB_LARGE_ATLAS=1` into another directory and pass that second
directory to `round4.py --large-atlas`. This verifies matching binary,
source manifest and reference pixels. Black Metal outputs with valid Cycles
references are retained in the gallery as failures when the measured error
exceeds the seed difference. Zero reference noise cannot establish a pass.

For the official Monster benchmark, keep the unpacked archive and
first generate a 64 spp comparison with the same storage flags as the
timed run. The timing helper records the binary and verifies the file,
first frame, camera, evaluated materials and triangle count. It checks
replayed RGB equality only for the same build. When builds differ, it
records the new AOV and evaluates that output against the references before
comparing to Cycles Metal at the same height. Both engines use six
calls at seed 117. Treat a competing process as diagnostic only. Report
the snapshot process wall time separately from loading and rendering.

```sh
D=bench/material_nodes
NB_PACK_IMAGES=1 NB_COMPRESS_GEOMETRY=1 python3 "$D/gallery.py" --ids 6 --max-views 1 --height 128 --samples 64
NB_PACK_IMAGES=1 NB_COMPRESS_GEOMETRY=1 "$D/lock.sh" python3 "$D/demo_performance.py" target/perfmonster/monster/main.blend target/gallery/run/d006/view0 target/monster-timing4
```

`gallery.py --inventory --max-views 1` opens the first candidate in each
archive without rendering. Prefer a non-library `main.blend`, then shallow
non-library entries, with larger sizes first at equal depth. An archive
may contain multiple shots. Check the actual selected name and SHA-256.
This only establishes file availability,
camera, object count and top-level node types. A record in the run
directory takes precedence over preflight. Download index coverage,
geometry export, a numeric result and passing the Cycles gate are
distinct. Re-run failed entries using `--ids ... --retry` and an
appropriate scratch budget. The catalogue is a list of direct downloads
and does not enumerate subscription-only Blender Studio assets.

When GPU access is busy, `gallery.py --references-only --max-views 1`
prepares two untimed Cycles CPU images per entry. Resume with `--retry`
in the same folder and with the same resolution, samples and view limit.
Both raw planes and the matching blend digest and budget are required
for reuse. Capture and Metal rendering share one lease per scene so
the derived geometry is never held across another lock queue. The
reference-only rows have no Neo score.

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
  MatG flags 4096 for a program, 8192 for transparency, 16384 for a
  medium, 32768 for a query, and pscale as a row offset. Reserve these when combining changes to the shader ABI.
  Attribute indices use extra_uv.x. A leaf with subsurface scattering
  uses the existing scattering flag. Avoid combining a graph with the
  older per-material procedural overrides or corner overlays.
* Version 2 extends the 26 socket references of v1 to 28. The added values
  encode scaled RGB radii and weight, then method, anisotropy and skin IOR.
  The reader still accepts v1. An instruction has a float4 header, three
  rows of backward operand references and a checked payload. A terminal
  has a header and seven reference rows. Images and corner attributes are
  little-endian RGBA32F except for opt-in image8 payloads. Shared images are loaded once into a padded atlas.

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

* 512 operations, 64 live registers, eight shader leaves, eight scattering lobes, one active
  UV layer and one named point or corner attribute per material. Up to
  8192² pixels per image and less than 1 GiB of RGBA32F images per scene.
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

Both renderers disable denoising and adaptive sampling. The audit gate
uses every unexposed linear RGB pixel. Require **both** RMSE(Neo 117,
Cycles 42) and RMSE(Neo 117, Cycles 83) to be at most RMSE(Cycles 42,
Cycles 83). Report the larger ratio. Relative to the mean of both
references, the signed RGB mean must be within ±2%, and each channel
within ±3%, with a denominator floor of 1% of that reference mean.
The separate diagnostic compares 4 × 4 tile means for each channel,
with a floor of 5% of the global reference mean. It flags magnitudes
above 6%. Tile indices start at the upper left. Include remainder pixels
in the first tiles for dimensions not divisible by four. Compare raw
pixels before any display transform. The R3 archive keeps the original
scores. To rescore and independently check its alignment with the audit,
then reproduce the switch and lighting experiments, run from this tree:

```sh
D=bench/material_nodes
R=../../neoblender-material-nodes
B=/Applications/Blender.app/Contents/MacOS/Blender
python3 "$D/recheck.py" "$R/r3" "$R/r4/r3-recheck.csv" --audit ../../neoblender-physics-audit/r3/node-measures.csv
NB_UNTIMED_CPU=1 "$B" -b --factory-startup -Y -t 3 --python-exit-code 1 -P "$D/normal_probe.py" -- reference
"$D/lock.sh" python3 "$D/normal_probe.py" target/prod4i
python3 "$D/normal_report.py" "$R/r4"
python3 "$D/check_report.py" "$R/r4"
```

Save the pre-correction release production example (commit `1d7b64f`)
as `target/prod4i` before building the current renderer. The ablations
use eight seeds per renderer. Only the original three seeds count for
the gate. The other samples measure signed bias in the same 32 × 32
tile and never replace an unfavorable seed. The archived float planes
and results are in `normal-linear.npz` and `normal-measures.csv`.
For a sensitivity check, keep 42 and 83 fixed and score all eight
Metal images and the six other Cycles images. Report the two counts,
the RMSE of the two eight-image means, and the ratio of pooled
per-pixel standard deviations. The offline verifier recomputes these
from the linear planes, separately from the gate. The original
Normal Map setup passes for all eight Metal seeds. The two additional
world-only setups miss for all eight despite small tile mean errors.
Use `round4.py --fixtures DIR` for a complete alternate 89-case root.
`check_report.py` independently recomputes both ratios, channel,
energy and local diagnostics for the lists of scored outputs.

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
