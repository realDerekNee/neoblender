# CPU still rendering and regression checks

The CPU path tracer can run in a resident process or in a fresh CLI process.
The two timings answer different questions. Measure both when changing
scene preparation, shader tables or denoising.

## Authoring image materials

A printed dial can take four separate images. Run the script from the directory
containing the images. Check placement with Studio and lighting with the path tracer.

```python
units("m")
dial = box(2, 0.002, 2) | mat("dial", project="flat",
    base_color_map="ink.png", alpha_map="aperture.png", alpha_mode="mask",
    roughness_map="satin.png", metallic_map="alloy.png")
```

The same slots work on `material`, `set_material` and `restyle`. Use PNG or
JPEG files, or SVG artwork rasterized on the native host. One evaluation
checks each raster header once. The renderer and GLB writer read the full pixels
when needed.

| Argument | Input | Effect |
| --- | --- | --- |
| `base_color_map` | sRGB RGB | Multiplies `color` or `base_color`. Use `alpha_mode="blend"` or `"mask"` for the A channel. |
| `emission_map` | sRGB RGB | Multiplies `emission_color` and `emission_strength`. |
| `roughness_map`, `metallic_map` | Linear G, B | Multiply the corresponding scalar. Single-channel grey images work for either. |
| `alpha_map` | Linear G | Multiplies the base image's alpha and scalar `alpha`. Defaults to blending. |
| `normal_map` | Linear RGB | OpenGL tangent normals, with nonnegative `normal_scale` (default 1). |
| `ao_map` | Linear R | glTF occlusion with `ao_strength` in 0..1. The path tracer already computes occlusion. |
| `orm_map` | Linear RGB | Packed occlusion, roughness and metallic. Use this in place of those three slots. |

Explicit map multipliers default to white or 1, even on a preset. Explicit
zeroes work. The older `image=` shorthand keeps the preset tint and selects
emission on a glowing material, base colour otherwise. Use the explicit
slots to control both. A positive `alpha_cutoff` up to 1 selects mask mode.
Mask mode defaults to 0.5. Use `alpha_mode="opaque"` for an opaque base map.

A new image uses `project="auto"` by default. Use `"flat"` for a screen,
`"wrap"` around Z or `"uv"` to preserve existing UVs. Reusing a named
material alone keeps the target's UVs. A projection edit detaches a shared
mesh only when its coordinates change. Newly supplied maps clamp at the
edges. Set `wrap="repeat"` or `wrap="mirror"` for tiling, and `flip_y=true`
for bottom-up UVs such as OBJ. For example, on an imported part use
`set_material(part, "finish", base_color_map="ink.png", project="uv", flip_y=true)`.

GLB stores alpha with base colour and combines roughness and metallic into
one image. Use matching dimensions, samplers and UVs for exact packing.
Different dimensions need resampling. Incompatible samplers or UVs cannot
share one glTF texture, so check the export's read-back findings.

After a material change, hide or delete, GLB packs only the materials of
visible, nonempty meshes. A hidden parent can still carry a child transform.
CPU stills and Studio skip loading the unused material maps. The editable
scene keeps them for reuse and still tracks the camera background separately.
An animated part with a zero scale at the current frame keeps its material.
Use primitive references when comparing GLB files as material indices can change.

## Building hollow profiles

A washer can be made in one operation. The section is expressed as a
sequence of radius and Z coordinates, entirely away from the axis.

```python
bezel = revolve([(.61,0),(1.02,0),(1.15,.13),(1.15,.27),(1.10,.32),(.69,.32),(.61,.24)], segs=80, closed=true)
```

Use a simple, non-self-intersecting polygon with at least three points
and radii of at least 0.000001 scene units. Either orientation works.
Repeating the first off-axis point also requests a closed section.
The last ring connects to the first directly, leaving the bore clear.
Open profiles retain flat end caps. `lathe` is an alias for `revolve`.

Use two or more equal-length rings for `loft`, each with at least three
points. A tube needs two or more path points. A closed loft or tube needs
at least three rings or path points. Adjacent identical samples and an
explicit repeated closing sample are collapsed for closed paths.

Supply positive whole numbers for mesh segment counts, rings, prism sides
and array counts. Before tessellation, array expansion or subdivision,
the DSL estimates the output mesh size. The default per-operation limit
is 1024 MiB on native builds and 256 MiB on WebAssembly. Set
`NB_MAX_MESH_MIB` to a positive integer to change the native limit.
A rejected request leaves the session intact. This estimate excludes
scratch buffers, other objects, snapshots and rendering. Actual memory
requirements can be higher. Use instances for repeated, separate objects.

### Copying an imported assembly

```text
_badge = load("badge.glb")
inst(_badge, at=[(-1,0,0),(1,0,0)], names=["left","right"], pivot="origin")
```

Each copy has a root and one child for every additional material part.
All roots share the first mesh, and each set of matching children shares
its own mesh. The pivot comes from the entire assembly. Moving the root
moves the parts together. An explicit `inst(..., mat="gold")` combines them
under that material. Use `set_material` for a single named part. Automatic
names cannot replace an existing object or variable. The size estimate
above also applies to the object records created by one `inst` call.

`array_linear`, `array_radial` and `mirror` duplicate geometry in each
part and keep both texture coordinate sets. They are suitable for
modeling the result as one assembly. The commands do not weld seams.
Imported meshes remain static. A scene rig can bind the finished geometry
with `skin` or `attach`. An `inst` call does not copy animation tracks or rigs.

## Observing scene edits

The last successful evaluation or delta observation is the baseline.
`nb_observe(mode="delta")` reports pending changes after a snapshot restore.
`mode="full"`, invalid requests and rejected edits leave the baseline intact.
Moving the playhead selects the bounds in the response without changing
edit identity. In the npm session use `scene.observe({ frame })` to read
the next delta without running the script or checking expectations.

The object list tracks visible mesh instances. A change to a parent
transform, material, bound in-memory pixels, mesh attributes, visibility,
tags or rig binding can change multiple objects. The animation flag covers
timing, keys, rigs and constraints. Camera, lights, environment and render
settings have their own flags. The native API does not watch external
files for changes at an unchanged path.

Use `SceneObservation` to compare live scenes in Rust. A serialized
`SceneSummary` keeps its existing format and rounded geometry hash.
`SceneDiff::compute` on summaries compares the fields present in that
format. Session observations also use local 64-bit fingerprints of mesh
data and in-memory images. These are change indicators, with a small
chance of collision. They never authorize geometry reuse. After the
first observation, up to 16 MiB of vertex and triangle bytes can be
retained for the next one. Reusing bounds, topology and the public hash
requires an exact byte comparison. Named snapshots omit this cache.

## Rendering a still

```sh
cargo build --locked --release -p neoblender-cli --bin neoblender
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu NEOBLENDER_DAEMON=0 \
  target/release/neoblender eval examples/02_studio_product_turntable.nb \
  --device cpu --pathtrace product.png -W 640 -H 384 -s 12 --json
```

`NB_DISABLE_METAL=1` takes effect at process startup. On macOS it covers
warm-up, device probes and OIDN as well as tracing. Use `--no-denoise`
to request a color-only image. Explicit guide consumers such as
`NB_DUMP_AOV` still receive albedo and normals. The optional adaptive
sampler uses the actual number of samples accepted at each pixel.

Try `NB_DENOISER=guided` for a low-sample preview. The built-in filter
uses three A-Trous passes above 16 spp. At 1–16 spp it adds a fourth
scale with tighter normal and albedo gates on flat surfaces. It estimates
local noise from diagonal differences
in the illumination after separating the base color. This keeps more detail
in smooth gradients and raises the tolerance in noisy indirect lighting.
Albedo and normals limit mixing across surfaces. This can soften fine detail and isolated
highlights. Use `NB_DENOISER=atrous` for the original four-pass filter.
Both choices bypass OIDN. With no explicit denoiser, native CPU stills use
OIDN when available. If OIDN produces no image, low-sample CPU stills
(up to 16 spp) fall back to guided. Above that limit the existing
A-Trous fallback remains in place. Web previews and Web one-shot renders
keep their existing A-Trous default. For a paired
comparison, set `NB_ADAPTIVE=0` and keep the same scene, seed and sample
count. A decimal zero such as `NB_ADAPTIVE=0.0` also disables adaptation.
Use `NB_ADAPTIVE=auto` for an automatically chosen threshold. The guided
filter uses one sample count for the whole frame.

For short, wide windows the CPU distributes spans of pixels across the
worker pool. Film coordinates determine camera rays and sample sequences,
including the last partial span. Adaptive convergence still uses neighbors
within the requested rectangle. Liquid pilot passes and the optional
`NB_GLASS_SPLIT` diagnostic retain their row-based history.

## Choosing an AgX display table

For a reproducible still, require a specific local AgX Base sRGB table.

```sh
neoblender doctor --agx-lut ./AgX_Base_sRGB.cube --json
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --lightmix shot.exr --pathtrace shot.png --look agx \
  --agx-lut ./AgX_Base_sRGB.cube --json
neoblender relight shot.exr --out contrast.png --look agx-punchy \
  --agx-lut ./AgX_Base_sRGB.cube --json
```

The file option takes precedence over environment variables and runs
in the calling process to keep the daemon's display configuration intact.
A missing or invalid file fails before export. It also works for traced
movies, light sheets and batches of PNG edits containing an AgX view.
Supplying a table for an EXR repack is an error. Each EXR retains the
linear film and its display settings, so the same capture can be
redisplayed with a different table. No table is embedded.

Compare the native PNG's `details.agx_profile` with the
[JavaScript display profile](../npm/README.md#matching-agx-across-machines).
Matching IDs identify the same decoded table or analytic fit. Use the
same scene, view, exposure, sampling and denoiser too. Floating-point
differences remain possible between builds.

For a native process default, set `NB_AGX_LUT` to an absolute path to your local
`AgX_Base_sRGB.cube`. This table takes precedence over automatic discovery.
If the specified file is missing or invalid the renderer warns and uses
analytic AgX. Set `NB_AGX_ANALYTIC=1` to force that fit. The Standard
transform and scene-linear EXR channels are independent of this setting.

The loader accepts a 3D cube on the unit input domain with 2–129 grid
points per axis, finite RGB triples and at most 64 MiB of source text.
The decoded cache is checked against the source version, size and CRC.
Switching files or replacing an override invalidates its cached values.
The old unversioned float cache is ignored. A daemon with an outdated
explicit table declines the request, so the CLI runs it in process.
An environment override is checked by content, even if its file size and
modification time are unchanged. Use an absolute path for daemon reuse.
Restart a long-lived process after changing an automatically discovered
installation. Run `neoblender doctor --json` and compare
`environment.agx_profile` across machines. This identifies the decoded
table or analytic fit without exposing the file path.

For AgX and AgX Punchy stills, `--region` compares the decoded display
table with the last render's record before touching the image. A copy of
the same data is accepted. Switching tables or switching to the analytic
fit requires a full render. Older records without a profile produce a warning.

## Region edits and undo

Keep the same sample count, seed, film background and view when using
`--region`. A cached render record checks integer settings exactly,
including the largest 32-bit seeds. If the original record is missing,
the renderer checks dimensions and warns about possible seams.

`--revert` swaps the last patch with the pixels in
`<image>.region-prev.png`. Keep the two files together. A second revert
reapplies the patch. A failed image rename restores the prior undo file.
Use a single writer for each output across processes. The two renames
are separate operations and a power failure may interrupt them.

NeoBlender writes a standard RGBA PNG with independently compressed
bands of up to 64 rows. Region edits and undo can decode these in
parallel and recompress only the affected bands. This path verifies
block boundaries, row filters and checksums. Other layouts and ambiguous
boundaries use the regular image decoder and a complete PNG encode.
The renderer still reads the whole image to verify the pixel hash.

## Background tiles in CPU renders

For CPU stills, previews, LightMix and movie poses the tracer projects
the binary BVH onto an 8 × 8 pixel grid. It expands the bounds for pixel
jitter and aperture blur before clipping to the requested window. For a
thin lens the bounds include the maximum circle of confusion over the
whole depth interval, on both sides of the focus plane. In a tile outside every
projected bound, primary rays cannot hit a surface. With a solid camera
background the renderer can share sums for colour, albedo, depth and
the adaptive convergence check, preserving the order of floating-point
additions. With a camera texture or a directional sky it still evaluates
each camera sample at the original direction.

Indirect, shadow and transmission rays always see the full scene.
Volumes, bounds crossing the eye plane, the diagnostic glass split and
ill-conditioned lenses (such as an aperture radius larger than the focus
distance) use the ordinary camera path. A scene filling the frame can
spend a little extra time on projection with no tiles to skip.
`NB_DEBUG=1` reports how many tiles can be skipped when projection succeeds.

## Transparent PNG stills

```sh
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu neoblender eval examples/08_amber.nb --device cpu \
  --pathtrace out/amber.png --transparent --seed 42 --glass-samples 192 -s 96 -W 720 -H 576 --json
```

Composite the [Amber camera](../examples/08_amber.nb) over any colour with a
standard PNG viewer. The file contains straight RGBA. Each camera path
contributes to coverage when it reaches its first visible surface. Colour
is averaged over covered, shaded paths before the view transform. Alpha
is the fraction of covered camera samples. The denoiser only edits colour.
A narrow extension of the foreground and its guides protects the edge
during filtering. Fully transparent pixels are stored as zero RGBA.

- A black subject and a clear background can both yield zero radiance.
  When adaptive sampling stops early at a pixel with both hits and
  misses, the renderer finishes the requested camera sample sequence
  for coverage alone. It skips shading the extra samples. Fully clear
  or fully covered prefixes can still miss very thin features. Set
  `NB_ADAPTIVE=off` for uniform sampling. Pixels already traced with
  the extra glass budget keep their full sample count.
- Both pinhole and thin-lens cameras skip 8 × 8 tiles only when the bounds
  exclude every filtered ray across the aperture. Uncertain bounds
  use regular tracing. Set `NB_DEBUG=1` to see the skipped tile count
  when a mask is available.
- Direct camera misses are clear. The environment still lights the subject
  and appears in mirrors and through glass. For a solid glass object use
  `alpha=1` with transmission. Material alpha below one represents
  stochastic cutout coverage. A new backdrop cannot change a reflection or
  bend through the lens of a rendered PNG.
- A floor that the camera sees is part of the subject. Remove it or hide
  it from camera rays if you want clear pixels around the product.
- Use `--transparent` on the full PNG and every `--region` edit. Keep
  dimensions, sampling, view and denoiser settings consistent. Use
  `--revert` alone to restore the previous image.
- This flag selects CPU tracing on auto. Explicit GPU, volume, haze,
  active bloom and LightMix requests are rejected. Studio previews and
  movies retain their usual backgrounds. `artifacts[].details.transparent`
  reports the film mode of a path-traced PNG.
- MCP `nb_render` and HTTP `/render` accept the same request for a still.

  ```json
  {"mode":"pathtrace","device":"cpu","transparent":true,"quality":"draft",
   "seed":42,"look":"agx","exposure":0,"width":720,"height":576}
  ```

  Set `samples` to override the quality tier. Omitting the look and
  exposure uses the scene grade. HTTP returns PNG bytes. MCP can return
  an inline image or write `out`. To patch that file, repeat its options
  with `region: [x, y, width, height]` in MCP. Keep the same transparency
  setting for every patch.
- A full WebAssembly build exposes `scene.renderPathtrace({ transparent: true })`
  and the same Node CLI flag. Check for
  [transparent-film](../npm/README.md#transparent-product-pngs) in `features()`.
- In Rust, call `FilmBackground::Transparent.render(&scene, &frame, &opts)`.
  Use `region::remember_with_background` and `region::render_over_with_background`
  with that same mode for regional updates. The existing entry points
  keep the scene background by default.

### Contact shadows on transparent PNGs

```sh
neoblender eval examples/08_amber.nb --device cpu --transparent \
  --contact-shadow 0,0.49,0.9 --pathtrace out/grounded.png \
  --seed 42 -s 96 --glass-samples 192 -W 720 -H 576 --json
```

Place the object on an invisible horizontal plane. Supply its world
Z height, a positive maximum distance in scene units and a strength from
zero to one. The camera looks down at the plane. Keep the visible floor
out of the scene. A typical starting radius is a quarter of the product
width. Shorten it if the object casts too wide a shadow.

The matte estimates local ambient occlusion. From a point on the plane
a cosine-weighted ray tests the hemisphere above it. An opaque surface
at distance `d` up to radius `R` blocks a fraction `1 - (d/R)^2` on
average. The renderer uses the scene's rules for shadow visibility,
glass and alpha cut-outs. This approximation has no key-light direction,
bounce colour or reflections from a floor. Use a visible floor for
a physically lit background.

The subject is processed with the usual lighting, denoising and
display settings. A black layer appears only through the uncovered
part of a pixel. For coverage `a` and shadow amount `s`, the PNG
alpha is `a + (1 - a) s`. The RGB channels remain unassociated.
Multiplying them by the new alpha recovers the original foreground
contribution to within half a display level on an 8-bit channel.
Combine this asset over a backdrop in the same display colour space.

The extra pass uses at least 16 shadow samples per eligible pixel and
follows the base sample count above that. The camera projects nearby
bounds onto the receiver, including defocus, so empty tiles can be skipped.
For opaque blockers the nearest hit gives the falloff directly. For
layered alpha the tracer samples a distance cutoff and accumulates
transmittance up to it. Surfaces hidden from shadow rays use none of
the transparent bounce budget. Fully covered pixels keep their
original values.

With denoising enabled a first 5×5 pass estimates where the shadow
edges are. A second 5×5 pass uses those differences to weight the
original estimates, excluding pixels covered by the subject. Use
`--no-denoise` to inspect the raw estimates and the raw subject.
Repeat the same three parameters on every
`--region` edit. They appear in `artifacts[].details.contact_shadow`.

Native MCP `nb_render` and HTTP `/render` accept this form.

```json
{"mode":"pathtrace","transparent":true,"samples":96,
 "contact_shadow":{"z":0,"radius":0.49,"opacity":0.9}}
```

In Rust construct `FilmBackground::Contact(ContactShadow::new(0., 0.49,
0.9)?)`. Use the same background when saving the region record.

## More samples on visible glass

```sh
NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu NEOBLENDER_DAEMON=0 \
  neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --pathtrace product.png --lightmix product.exr --glass-samples 24 \
  -W 640 -H 480 -s 12 --frame 0 --json
```

Use this when a bottle or lens is noisy and the rest of the frame is already
clean. The two budgets here are **12 total samples** on ordinary pixels and
**24 total samples** on visible glass. Omitting the flag or setting the same
count as `-s` leaves the usual path unchanged. Smaller counts are rejected.
A higher count selects the CPU, including on `auto`. An explicit GPU request
with a higher count is an error in the CLI and MCP.

- Selection uses the first visible surface along the pixel center ray at
  the pinhole, before the path samples are taken. It tests for material
  transmission greater than 0.0001. Camera-hidden and fully cut-out
  surfaces pass through up to the transparency limit. A partly opaque
  surface can hide glass. Reflections, thin silhouettes and out-of-focus
  highlights may miss the extra samples.
- Every path still uses the original sampler, lens and lighting. With
  adaptive sampling, ordinary pixels may finish early. Selected pixels
  receive the full budget. Guide and light layers use the same counts.
  Denoising and its quality preset still operate on the whole frame using
  the base count. Adjacent pixels can change after filtering.
- Use the same flag on `--region` patches. LightMix saves both budgets in
  the capture. `--lights` uses them for its shared trace. For a traced
  movie (`--mp4-pathtrace`), each budget covers the entire shutter. A moving
  edge can change classification at each pose. The number of poses stays
  bounded by the base count. Fast Studio previews, shot presets and Blender
  renders have separate sampling settings.
- The CLI reports `requested_glass_spp` in the artifact details when active.
  Set `glass_samples` on MCP `nb_render` in `pathtrace` or `relight` mode,
  or on HTTP `/render` in `pathtrace` mode. Rust callers using a complete
  `PathTraceOptions` literal should add `glass_samples: 0` or use
  `..Default::default()`. Exhaustive matches on `VideoSampling` should
  handle `CpuGlass(u32)`, `CpuSeeded` and `CpuReproject`.

On the included turntable scene the bottle improved at similar total cost.
The wider base lost detail compared with 16 uniform samples. Use a higher
base count for textured backgrounds. Measurements below use an M4 Pro,
six CPU workers, 640 × 480, OIDN on CPU and adaptive sampling off. Each
setting covers frames 0, 15, 30, 45 and 60 with seeds 42 and 817. Time is
the median of per-case warm timings, excluding file writes. Quality is
mean display RGB PSNR in dB against separate 512-sample denoised images.

| Base | Glass total | Warm ms | Whole image | Bottle | Base of product |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 12 | 876 | 39.53 | 33.15 | 37.07 |
| 16 | 16 | 1116 | 40.22 | 33.79 | 37.77 |
| 12 | 24 | 1084 | 40.22 | 34.30 | 37.33 |
| 12 | 32 | 1194 | 40.44 | 34.71 | 37.39 |
| 20 | 20 | 1379 | 40.67 | 34.28 | 38.24 |
| 12 | 48 | 1397 | 40.64 | 35.08 | 37.47 |

The bottle crop starts at (220, 68) and ends before (416, 295). The
base runs from (200, 270) to (460, 400), also upper bounds exclusive.
All ten bottle crops improved at 12/24 compared with uniform 16. Seven
of the ten renders finished faster. These results measure still images.
Covering most of the frame in glass can cost as much as a uniform high
count plus the extra visibility test.

## Repeatable CPU sampling

```sh
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --mp4 stable.mp4 --mp4-pathtrace -W 640 -H 480 -s 12 \
  --glass-samples 24 --seed 42 --json
```

Choose a fixed sample pattern with `--seed N` (0 through 4294967295).
The same pattern is used at every frame of a CPU path-traced video.
Camera, geometry and shutter evaluation still follow the animation.
This can reduce dancing noise on smooth surfaces and glass. In exchange,
some residual noise may stay at the same pixel coordinates. Inspect a
moving crop before choosing a pattern. Leave out the flag for the usual
four-phase movie cycle, or use `--no-temporal` alone for a fresh seed
on each frame. The separate still renderer (`NB_VIDEO_DENOISE=still`
or ray visibility with zero shutter) uses the still seed throughout.

The flag also applies to `--pathtrace`, `--lightmix` and `--lights`.
It selects CPU tracing with `--device auto`. An explicit GPU device is
incompatible. Use the same seed for a region update and its original
image. JSON reports an explicit seed under `artifacts[].details.seed`.
A LightMix file carries the actual seed, including the still default.
A seed alone cannot match images across different render backends,
denoisers, colour tables or intentionally animated grain.

For MCP, pass `seed` to `nb_render` in `pathtrace` or `relight` mode.
For HTTP, pass it to `/render` in `pathtrace` mode. Both accept JSON
integers in the same range. Changing the pattern on a relight request
creates a new capture. Leave it unchanged to edit gains without retracing.
The Web and Node APIs accept `seed` in both `renderPathtrace` and
`captureLightMix`, and the Node CLI accepts `--seed` on a path trace.

For one test of the command above, compare frames 0 through 60 with
independent 512-sample stills of the same shot. Use CPU OIDN, the same
AgX table, `NB_ADAPTIVE=0` and lossless RGB (`NB_VIDEO_RGB=1`). Compute
the 8-bit luma difference from the reference at each screen pixel, then
take the RMS of the change in that signed error over consecutive frames.
On the vessel crop (220, 68) to (416, 295), upper bounds exclusive,
changing just the seed policy from cycling to fixed 42 reduced this
metric from 5.89 to 4.44. Full-frame RMS went from 2.95 to 2.28.
Pooled RGB PSNR on the crop went from 34.22 to 34.20 dB. These figures
include reference noise and camera motion. No motion compensation was
applied.

## Filtering adjacent CPU frames

```sh
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --mp4 product.mp4 --mp4-pathtrace -W 640 -H 480 -s 12 \
  --glass-samples 24 --temporal-filter --json
```

At zero shutter, `--temporal-filter` can reduce residual shimmer after
spatial denoising. It checks the preceding frame. For offline rendering,
replace it with `--temporal-filter=centered` to check the following frame
as well. The two-sided filter delays delivery by one frame. Start with
the default seed cycle. Add
`--seed 42` for a more stable pattern if the shot still flickers.
This is optional and adds work. The filter requires a denoised
path-traced movie, zero shutter and at least 4 × 4 pixels. It selects
the CPU on auto and rejects an explicit GPU, `--no-temporal`,
`--no-denoise` or a positive shutter. For Three.js captures, use it
with a rigid movie. A [Three.js capture](../interop/three/README.md#zoom-focus-and-shutter)
can retain its rigid timeline through a perspective zoom, focus pull or
aperture change. Set `--shutter` and `--motion-steps` to sample fractional
poses instead of filtering. A clip composed of separately sampled scenes
cannot guarantee stable object identities.

The one-sided filter leaves the first frame unchanged. The centred
filter uses the next frame at the start and the preceding frame at
the end. A self-contained clip of one frame stays unchanged.
Both match a centre ray against each neighbour's camera and rigid
object pose. They reject incompatible depth, other objects, off-screen
points and skinned surfaces. For depth of field, they also compare the
blur circles at the matched point. This stops a sharp surface from
inheriting stale blur after a focus cut. The test uses depth along
each optical axis, measures both radii in the wider view's pixels and
allows a change of 1.5 pixels plus half the smaller radius. It uses two
numbers per observation and reuses the surface map.
A 3 × 3 neighbourhood tests the projected image against the current one.
A reflection may be more stable at the original screen coordinates.
That candidate needs matching object identities and a smaller patch
error. Coherent colour changes reduce the history weight. When both
predictions pass these tests and agree closely, they get more weight.
Neither neighbour can outweigh the current observation. Corrections
are limited to eight display levels per channel before film grain.
The pinhole estimate is approximate around thin, transparent and
out-of-focus edges. Inspect fast reflections and animated textures.

The filter shares its centre ray with glass sample selection and the
smooth specular guide. A camera-hidden surface may select the guide
even when the visible surface behind it sets the sampling budget.
These decisions cost one temporary byte per pixel when needed.
Randomised lens, path and guide rays keep their own sample sequences.

Each retained observation has a spatially denoised RGBA image and
a surface map, totalling 12 bytes per pixel plus object poses.
The one-sided filter keeps one observation between frames and the
centred filter keeps up to two. The current input, output, bands of
scratch space and optional static frame cache are additional. A blend
never re-enters the filter. Exact holds reuse the original observations.
When all inputs repeat, the CPU can reuse the filtered image before
the film look. The original images have first claim on a shared 32 MiB
cache. If four raw phases fill it, the filter still runs on each frame.
`cpu_filter_reuse_frames` counts these filter hits separately from
`static_reuse_frames`, which counts skipped traces.
An aligned `--mp4-range` starting after the first frame traces one
predecessor. The centred filter also traces one successor when the
range ends early. This matches the corresponding full sequence before
encoding. These extra traces matter for short cuts.

JSON reports `temporal_filter` (`cpu-reproject` or `cpu-centered`),
`temporal_history_pixels`
(the total number of changed pixels), `temporal_ms` (included in CPU
render time) and `cpu_preroll_frames` (zero or one). The centred mode
also reports `cpu_postroll_frames` (zero or one). `cpu_traced_frames`
still counts only delivered frames that required fresh tracing.
In Rust, use `VideoSampling::CpuReproject` or `VideoSampling::CpuCentered`
with the same fields, e.g. `{ seed: None, glass_samples: 24 }`. Use
`VideoRange::on_timeline` for aligned cuts. A standalone range starts
and ends without outside observations.

With CPU OIDN, AgX, `NB_VIDEO_RGB=1` and `NB_ADAPTIVE=0`, these
comparisons use the error metric described under repeatable sampling.
All three runs use the same four-seed cycle. Read each row from
unfiltered, to one-sided, to centred. Higher PSNR in dB is better.
Lower RMS means less change in the signed luma error.

| Scene | Frames | Size | SPP / reference | Pooled RGB PSNR | Temporal RMS |
| --- | --- | --- | --- | --- | --- |
| Studio product | 0–60 | 640 × 480 | 12 with 24 on glass / 512 | 40.18 → 40.50 → 40.78 | 2.95 → 2.76 → 2.62 |
| Robot arm | 12–36 | 320 × 240 | 12 / 256 | 43.48 → 44.22 → 44.78 | 2.08 → 1.76 → 1.55 |
| Pavilion | 18–42 | 384 × 216 | 12 / 256 | 41.06 → 41.48 → 41.91 | 2.92 → 2.72 → 2.53 |
| Zephyr | 3–27 | 400 × 240 | 12 / 256 | 33.05 → 33.22 → 33.35 | 6.41 → 6.16 → 5.99 |

The last three clips use aligned cuts with the extra poses described
above. The reference frames are independently sampled stills and retain
some noise. The results are scene-specific. Fast blades in particular
can still need more samples or an exposure with motion blur.

The cost depends on the clip boundaries and sample budget. This local
CPU run at commit `07e18bc7` used six Rayon workers, lossless RGB video, OIDN and AgX, with
a warm-up followed by the six permutations of the three modes. Entries
are median whole-command milliseconds in the same order as above.
The short timelines stop at the last frame listed. Only the cut of
the product shot has outside observations.

| Shot | Range | Size | SPP | Off / one-sided / centred (ms) |
| --- | --- | --- | --- | --- |
| Product | 0–8 | 320 × 240 | 12 with 24 on glass | 2533 / 2545 / 2559 |
| Same shot, cut | 2–6 | 320 × 240 | 12 with 24 on glass | 1424 / 1742 / 2012 |
| Arm | 0–8 | 320 × 240 | 12 | 956 / 961 / 961 |
| Fan | 0–11 | 480 × 288 | 2 | 897 / 961 / 982 |
| Pavilion | 0–5 | 960 × 540 | 1 | 636 / 704 / 737 |

For a stationary frame, use the same radiance inputs across the hold.
In a separate alternating six-pair test at 640 × 480 and one sample,
reusing exact pre-look results on 60 frames cut one-sided time from
319 to 282 ms and centred time from 442 to 346 ms. This includes
encoding. The filter reused 55 and 54 images respectively. With
`--seed` a stationary input already avoids filtering identical
observations. A moving shot can see little change.

## Changing focal length and focus during a shot

Zoom from 32 to 55 mm while moving focus from the front of a product
to its back. Set the f-number on the camera or animate it alongside focus.

```nb
units("m")
front = box(.18,.2,.25) | move(-.2,-.3,0) | mat("car_paint")
back = sphere(.16) | move(.2,.3,0) | mat("gold")
cam("shot",pos=(0,-1.5,0),target=(0,0,0),lens=32)
anim_cam("shot",0..47,lens=(32,55),ease="smooth")
anim_cam("shot",8..38,focus=(1.2,1.8),fstop=(1.4,2.8))
timeline(fps=24,start=0,end=47)
```

- Focal length uses millimetres. Focus is the perpendicular distance
  along the optical axis **in scene units**. The f-number is dimensionless,
  at least 0.1. A larger number produces a smaller blur disc. Exposure
  stays independent of aperture.
- Each argument takes an absolute value or a pair of endpoints over a
  span. Use `anim_cam("shot",frame=12.5,lens=42)` for a single key. With
  `frame=` or `frames=` the camera name defaults to the active camera.
  A focus track needs `dof_fstop` on the camera or a current or previous
  `fstop` track. A camera with aperture and no focus value focuses at
  the distance to its target.
- The first and last key hold outside their span. Editing a span replaces
  keys only for its named properties. For a timed cut use `ease="step"`.
  Other choices include `linear`, `ease_in`, `ease_out`, `smooth`,
  `bezier`, `bounce` and the default `cubic_in_out`. Spring, spline and
  quaternion curves are rejected. Validation precedes all track edits.
- Combine optics with `orbit_cam` or `dolly_cam` on the same camera.
  Automatic framing uses the original lens to place the camera, then
  zoom changes the view. Fractional shutter samples follow every curve.
- Studio views, filmstrips and Studio movies render the zoom with a
  pinhole camera. Use path tracing or a progressive preview to see depth
  of field. The Blender bridge writes lens and depth-of-field keyframes.
  Cycles measures the aperture in Blender units. To keep framing and
  depth of field consistent, the exported Blender camera displays the
  authored f-number times metres per scene unit. For example, f/2.8 in a
  millimetre scene appears as 0.0028. The camera data property
  `neoblender_aperture_scale` records the multiplier for round trips.
  Edit the physical f-number in the source scene or divide the Blender
  value by this multiplier when reading the exported file.
- GLB uses the first playback frame for its core projection. Viewers
  with `KHR_animation_pointer` support can animate perspective `yfov`.
  Camera motion and zoom are sampled at frame boundaries and authored
  keys. Focus and aperture stay in `extras.neoblenderOptics` with the
  original tracks, clock, scale and sensor width.
- OpenUSD cameras carry position, orientation, focal length, film gate,
  focus distance and f-stop. The writer converts the lens and gate from
  millimetres to tenths of a stage unit. Focus stays in scene units.
  On each format, use `-W` and `-H` to set the aspect for CLI exports.
  The Rust `export_with_aspect` variant also accepts an explicit ratio.
  Legacy entry points use 4:3. Very long, densely sampled camera curves
  are capped at 1,048,576 samples per stream. Between authored samples
  a viewer can approximate the original curve, particularly near cuts.

Try [Relay](../examples/09_relay.nb). The three wheels sit at different
depths. Inspect the stops with `--frame 0`, `--frame 36` and `--frame 71`.

```sh
neoblender eval examples/09_relay.nb --device cpu --mp4 relay.mp4 \
  --mp4-pathtrace -s 48 -W 800 -H 480 --look agx-punchy
```

In Rust, `camera_at` returns a camera with the evaluated overrides.
`EvaluatedFrame::camera_optics` leaves unkeyed fields empty so the
camera's authored defaults remain editable. A literal frame can use
`camera_optics: Default::default()`. Match the new `CameraLens`,
`CameraFocus` and `CameraFstop` channels or use `AnimChannel::is_camera`.

## Motion blur in CPU movies

```sh
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  --mp4 product.mp4 --mp4-pathtrace -W 640 -H 480 -s 12 \
  --shutter 0.5 --motion-steps 4
```

At frame 10 the CPU evaluates the camera and geometry at 10.0625,
10.1875, 10.3125 and 10.4375. Each pose gets three distinct sample
indices. The 12 paths per pixel cover half a frame. The default shutter
is zero. Studio movies use an instantaneous pose.

The CPU defaults to 4 steps and supports up to 64, capped by the number
of samples. GPU sessions retain the 16-step limit. The CPU evaluates
one pose at a time. More steps reduce visible bands on fast edges at
the cost of more pose evaluations and scene preparation. For motion
that spans many pixels, increase both the step count and the samples.
One step gives a sharp midpoint pose. A moving exposure uses fixed
sampling. Even when the sample counts differ by one, each step receives
the same time weight. The renderer mixes linear radiance and guide
planes, then denoises, applies bloom and converts to display colour once.
Haze and the visible sun follow the individual camera poses. A stationary
exposure retains the ordinary still path and its sampling settings.

To render part of a shot, add `--mp4-range 17:28` to the command.
This selects scene frames 17 to 28 inclusive. With a timeline that
starts at 120, use e.g. `--mp4-range 123:130`. The JSON movie artifact
reports `details.frame_range`. The `--frame` option still controls
other outputs. An explicit range takes precedence over the legacy
`NB_MP4_FRAME_RANGE` environment variable, which uses relative offsets
and restarts the sample sequence at each cut.

For CPU path tracing the explicit range aligns sample seeds and film
grain with the full timeline. For a lossless comparison, set
`NB_VIDEO_RGB=1` and decode the videos to RGB first. A separate lossy
encode or GIF palette may alter decoded colours. GPU temporal sessions
start fresh at the selected frame. In Rust, pass a
`video::VideoRange::on_timeline(&scene.timeline, 17..=28)?` for aligned
CPU phases or pass `17..=28` for a standalone shot.

The CLI and Rust `video::render_timeline_mp4_with_sampling` accept an
inclusive range. CPU path tracing reads at most three whole poses up
front to select geometry reuse, then evaluates the rest on demand. The
number of live pose maps stays bounded as the clip grows. The encoder
may still buffer images. Studio streams batches. GPU paths keep the
full trajectory for algorithms that read earlier and later poses.

With a custom slice in `video::render_video_mp4_with_sampling`, pass a
fractional frame evaluator for object,
skeletal and camera motion. Without it, the CPU interpolates camera
position, target and optics present on both frames towards the next
available camera. Object poses stay fixed.

## Delivering an MP4 or GIF

Studio, CPU path tracing and per-frame Three.js captures share the same
FFmpeg writer. Set `NB_VIDEO_RGB=1` to keep display RGB bytes in a
lossless H.264 MP4. This works for odd dimensions as well. The usual
YUV 4:2:0 output pads odd dimensions to the next even value for playback
compatibility. GIF output still uses a palette.

The writer reserves a hidden file beside the destination. Only after
all frames and FFmpeg finish successfully does it rename the result
into place. Allow enough space for both the previous and new movies.
Normal errors remove the temporary file. A force quit or power loss can
leave a `.nb-video-*.part.*` file. An existing link to a writable file
is followed. Read-only files, dangling links and special files are
rejected. Replacing a file changes its inode. Other hard links still
point to the previous data. This applies to the native movie only. It
does not roll back other artifacts already written by the same command.

## Scenes with many lights

The CPU tracer and WebAssembly viewer cull indirect ray intersections with
finite lights using a spatial index. Delta lights have no surface to hit.
Area lights, point-light disks and finite suns still contribute in source
order, including overlapping emitters. With up to 16 analytic lights the
tracer walks a short mask directly. Direct sampling and the corresponding
MIS weights use the same distribution as before, including world and mesh
entries. Large area-light rigs reuse the fixed part of each light's weight
and search the actual rounded CDF boundaries.

## Light groups

`neoblender eval product.nb --device cpu --lights balances.png -W 1080 -H 648 -s 12`
uses the lights of a `shot(...)` preset to build six balances. An unusually large
rig can require a second capture for the scene lights.

For a fixed camera, `render_hdr` or `render_hdr_grouped` returns the original raw
and beauty images, averaged normal and albedo guides, mean primary depth (65000 for
a miss) and named linear-light layers. Each contribution goes to exactly one
layer after clamping. The sum recovers raw radiance to floating-point summation
precision. `LightMixer` also retains the most recent non-unit balance. Reweighting
changes the illumination distribution with the original paths and guides. A new
trace of the edited scene can differ, especially on very bright specular paths.

In MCP, start with `nb_render` and use the same size, samples, denoising and device
for subsequent edits. A second call can use a different `gains`, `look` or
`exposure`. Every accepted scene edit, rollback or reset invalidates the session
capture. Failed edits leave it intact. File-backed maps are rechecked byte for
byte on reuse. Unreadable files and more than 96 MiB of encoded sources disable
retention. The capture supports eight analytic groups plus world and emissive.
Use aliases to group larger rigs. Camera-space haze, sun discs and raster fog
require the ordinary renderer.

```json
{"mode":"relight","device":"cpu","width":400,"height":240,"samples":8,"gains":{"key":[1.3,0.9,0.65],"rim":1.5}}
```

### Save and reopen a LightMix EXR

```sh
neoblender eval examples/02_studio_product_turntable.nb --device cpu \
  -W 640 -H 384 -s 16 --lightmix shot.exr --pathtrace original.png
neoblender relight shot.exr --out warm.png --gains '{"key":[1.3,0.7,0.3],"rim":2}' --json
printf '%s\n' '{"gains":{"key":0.5}}' '{"gains":{"fill":0},"look":"standard","exposure":-0.5}' > edits.jsonl
neoblender relight shot.exr --batch edits.jsonl --out variants --json
```

`--lightmix` and `--pathtrace` together share one trace. An optional
`--light-groups '{"key":"front","fill":"front"}'` merges those lights at capture.
The batch reads one JSON object per non-blank line, checks all fields and
group names first and writes `edit_0.png`, `edit_1.png`, … in order. The
capture need only be loaded once. Each line is independent. Omit gains to
display the saved beauty. The original scene and textures can be offline.

Add `--exr-compression zip` to `eval --lightmix` for smaller files. ZIP
stores up to 16 scanlines per block and preserves full FLOAT precision.
The default `none` saves uncompressed captures for faster local writes
and compatibility with older readers. To repack without rendering, give
a new path and omit all edits and batch options.

```sh
neoblender relight shot.exr --out archive.exr --exr-compression zip
neoblender relight archive.exr --out unpacked.exr --exr-compression none
```

Rust callers can stream `HdrFrame::write_exr` or call `HdrFrame::write_exr_zip`
with an empty, seekable destination. The file uses single-part OpenEXR 2.
RGB is the original beauty, with Raw, Albedo, Normal, Depth and
Group00 through Group09 as applicable. The neoblenderLightGroups attribute maps
each numeric layer to its name. The neoblenderCapture attribute preserves the
sampling and display settings, including bloom and lens effects. Allow roughly
`width × height × (52 + 12 × groups)` bytes plus headers for an expanded file.
The reader accepts this layout with raw, ZIPS or ZIP scanlines. It requires
the light-group map, full-resolution FLOAT channels, zero origin and increasing
scanline order. Both input and expanded file must fit the 2 GiB native limit
or 512 MiB web limit. Older NeoBlender files without settings use defaults.
Rebalancing uses the local CPU denoiser, so a change in denoiser or display
LUT between machines can affect appearance. The unfiltered layers stay intact.

## What is reused

- The CLI and the two stateful APIs choose the renderer for each request.
  A scene with a studio grade uses the alternate core for non-metre
  units or if a visible mesh has local bounds beyond ±20 units. Only
  referenced meshes are inspected, once each. An explicit
  `NB_RENDER_CORE=0` or `1` overrides this choice. The automatic selection
  stays on the calling thread and ends with the request. Replacing a
  millimetre shot with a metre-scale model no longer changes the latter's
  renderer. In Rust, retain the guard from `studio_render_scope(&scene)`
  for the duration of rendering when you want the same selection.
- A CPU movie keeps at most one prepared scene across frames. It checks
  every object and bone transform before reuse. A pan or lens change
  updates the camera rays, projected background and pixel footprint.
  Clips that reference
  an external image or HDRI bypass this reuse so disk edits stay visible.
  The public frame-by-frame renderer also prepares each call separately.
  Set `NB_CPU_BVH_CACHE=0` to bypass cross-frame caching for comparisons.
- A sampled [Three.js capture](../interop/three/README.md#multiple-outputs)
  can have new camera data, exposure and analytic lights every frame.
  On CPU, `pathtracer::CameraSequence` owns the stage and reuses its
  acceleration structures across these independent views. Replacing
  the lights refreshes the full light table, including the selection
  probabilities for mesh emitters and the world. Each view starts a
  fresh film. The CLI replaces the stage on any change to objects,
  material assignments or environment. On-disk images and hardware
  tracing bypass this optimization.
- With temporal stability, the CPU movie sampler cycles through four
  seeds. For an exact hold the movie keeps the first matching pre-look
  RGBA images that fit within 32 MiB. That covers all four phases at
  1920 × 1080, two at 2560 × 1440 and one at 3840 × 2160. With a fixed
  `--seed` only one slot is needed. Larger images above 8,388,608 pixels
  skip the cache. The CPU shares immutable pixels between the cache and
  encoder unless a look needs a writable copy. It compares all sampled
  object, bone and camera data, including camera roll. The writer still
  applies grain per frame. Positive shutter on an animated clip, disk
  images, AOV dumps, separate still rendering and `--no-temporal` skip
  this cache. Set `NB_ANIM_STATIC_REUSE=0` to disable it independently.
- For a native CPU movie with at least three frames and 32,768 to
  1,048,576 faces, the standard builder also checks for sparse motion.
  If the first change in the initial poses moves at most one eighth of the faces and
  leaves the bones alone, the next pose can take ownership of the last
  triangle array. Only objects with changed world transforms are packed
  again. The builder recomputes the top of the tree and reuses a subtree
  only if its depth and ordered input IDs match and no member has changed.
  It rebuilds the full geometry on a changed bone pose, a changed face count
  or an update involving over a quarter of the faces. The per-movie data
  is separate from the shared 32 MiB still cache and is released at the end
  of the clip. `NB_DEBUG=1` reports the number of faces in reused subtrees.
- CPU movies do not allocate the separate local and world geometry stores
  used by hardware animation sessions. The initial face count still
  excludes invalid and degenerate faces.
- The mesh extractor writes directly into triangle storage. It transforms
  authored normals once per vertex. For smooth meshes it groups adjacent
  faces in input order, then counts shared edges in each fan. Boundaries,
  non-manifold edges and sharp creases split the fan. Skinning and negative
  scales still use the evaluated transform. Large native meshes distribute
  vertex and face conversion across workers. Invalid faces are compacted
  in source order. Workers solve independent vertex fans and scatter their
  results back to the original corners. The edge storage of each worker
  covers just its range of neighbors.
  Native runs with multiple workers can also prepare independent objects
  in parallel once there are at least 8,192 triangles. Groups return in
  object order, including meshes with rejected faces. Temporary triangle
  arrays hold up to 131,072 faces per batch (about 18 MiB).
- The default native builder partitions large meshes in parallel. Left and
  right children share one preallocated node array. After they finish, their
  descendants are packed in the original depth-first order. At 16,384
  triangles and above the default builder permutes triangle records in place.
  The opt-in `NB_RENDER_CORE=1` path retains a separate output array and uses
  a parallel gather on large meshes.
- Both CPU builders cap tree depth below the fixed traversal stack limit.
  The default builder switches to balanced halves after 32 levels. The
  four-way traversal tests the entering and exiting faces in ray order
  on all CPU paths, including WebAssembly. A parallel ray on the boundary
  of a box keeps its other distance constraints, for either sign of zero.
  Arm64 uses NEON for four boxes together. Shadow rays consult the material
  only on hits, retaining the near-origin distinction between transparent
  and opaque surfaces. When no material has alpha transparency, an alpha
  map or disabled shadow visibility, the CPU can stop at the first blocker
  without fetching its material. Glass transmission alone still blocks a
  shadow ray. None of this requires enabling `NB_RENDER_CORE`.
- Native CPU stills can retain one binary BVH layout. Before reuse, every
  position and edge component must match bit for bit in input order,
  together with the builder mode. Reordering always reads the new normals,
  UV sets, object indices and material assignments. Transforms that change
  geometry trigger a rebuild. Up to 32 MiB of retained data covers the
  positions, permutation, binary nodes and, when space permits, the wide
  traversal tree and dielectric contact tables. The size check uses the
  actual number of nodes. If full nodes would exceed the budget, the
  cache can retain four bytes of topology per node and reconstruct
  the bounds from the verified triangles on a hit. Non-finite inputs
  skip this compact form. When space permits, the binary and wide trees share a single
  array of triangle vertices and edges, stored in traversal order. Cache
  validation uses the stored permutation to compare fresh input against
  that array. Contact tables take priority when only one of the two fits.
  Their key also checks each face's geometric
  normal, object index and solid dielectric classification. Color or lighting
  edits can reuse the tables. Switching a solid to a thin sheet refreshes
  contact data.
- When those vertices alone would overflow the budget, the cache can
  record the input triangles in their original order with lossless
  references to components of the preceding two faces. Repeated literal
  values can share a table of exact float bits. A size estimate may skip
  an unlikely fit. Only the full record can authorize a hit, including
  the signs of zero. This form rebuilds the wide tree and contact tables
  from fresh shading records. The 32 MiB limit applies to the retained
  cache entry. Building or using the tree needs additional working memory.
- Direct CLI commands with a single traced output skip the initial
  cache entry. A movie can still reuse its own prepared geometry across
  frames. Repeated builds with similar input can start retaining entries
  again, for example when a recording switches materials on an unchanged
  mesh. Set `NB_CPU_BVH_CACHE=1` to allow retention from the first build
  or `NB_CPU_BVH_CACHE=0` to disable the native still cache. Meshes below
  256 triangles, unrepresentable layouts and WebAssembly bypass reuse.
  `NB_DEBUG=1` logs each type of cache hit separately.
- A scene without solid transmitting materials only needs zero contact
  flags. For glass scenes the CPU queries the existing binary BVH and
  allocates partner lists only if it finds exact contacts. CUDA and Metal
  can build an independent spatial index. CPU and CUDA need only a flag for
  nearby faces. Both check it in the same pass as exact matches. Exact
  partner lists retain the original sweep order on every backend, including
  ties. Metal also keeps ordered near-face lists for
  barycentric culling. Preparing the tables before tracing lets their parallel
  work use the full worker pool.
- File-backed PNG and JPEG maps share a pixel snapshot per path while
  preparing a scene. A new scene reads each file again and checks its bytes
  before reusing decoded pixels, even when an older preview is still alive.
  The process keeps up to 64 paths and 96 MiB of encoded files, paths and
  decoded buffers combined. Larger entries bypass retention. Set
  `NB_TEXTURE_CACHE=0` to turn off reuse between scenes. Explicitly
  registered in-memory images still take precedence over files.
  Occlusion, roughness and metallic slots sharing one image and sampler
  use one filtered result per hit. The red, green and blue channels retain
  their original meanings. Different UVs, transforms, color spaces or
  wrap and filtering modes keep independent samples.
- Procedural bump mapping evaluates the center and both tangent offsets
  together. At each octave, points in the same noise cell share corner
  hashes. Their gradients and interpolation weights remain independent.
- Lighting edits can reuse the last world map in a process. Brightness
  and fractional HDR rotation act on source coordinates. Re-registering
  a world invalidates the old source while live renders keep their own
  snapshot. For local files on Unix the cache checks the open file's
  device, inode, size, modification time and change time when the latter
  has sub-millisecond precision. Other cases compare the encoded content
  and bypass retention for encoded buffers above 64 MiB. Preset tables
  use checked, atomic on-disk storage. Importance sampling builds its
  probability and alias arrays in their final allocation. Both running
  masses stay in double precision.
- GGX tables, preset worlds and physical skies are baked per math library.
  Native CLI builds use `tables/<os>-<arch>-system-v1` below `NB_CACHE_DIR`
  (or the platform default). A CLI built with `--features portable-math`
  uses `tables/<os>-<arch>-libm-v1` so either build can run first. Old
  flat files are left in place. The first use of each profile pays for a
  fresh bake. The renderer checks byte length, CRC and finite values
  before reuse. Invalid or unavailable entries are rebuilt.
  Atomic publication keeps concurrent readers from seeing partial data.
  Cache files are optional. Reuse them between processes to measure a
  normal restart, or use a fresh directory to measure initial setup.
- Standard specular denoising uses the same filtered sample offsets and
  lens coordinates across pixels. The pattern is selected once per frame.
  Raw stills without guide consumers omit the guide planes and their
  auxiliary rays. Contact checks and the beauty sample sequence remain active.

## Refining a single camera

`neoblender_render::CpuPreview::new(scene, frame, width, height, max_bounces,
seed, denoise)` snapshots an evaluated camera and scene. Call `advance(1)`
followed by `advance(7)` to see the first and eighth sample checkpoints.
`image(ViewTransform::AgX, exposure)` reuses the resolved HDR image until
the next advance. Linear color and optional guide sums survive every
display change. With `denoise=true` and both dimensions at least four,
the initial filter is A-Trous. Call `set_filter(PreviewFilter::Guided)`,
`set_filter(PreviewFilter::Off)` or `set_filter(PreviewFilter::Atrous)`
to change it. Changing filters requires no new samples. A film caches all three HDR
results until the next advance if the two extra images fit in 32 MiB.
Larger previews retain only the current display result. On the first
filtered display of a scene with sharp glass or mirrors, the renderer
marks pixels with fixed specular guides, using one byte per pixel. These
guides replace the sampled sums in their existing slots and survive later
passes with the same camera.

To reframe this snapshot, copy the evaluated `PreviewCamera` with
`let mut camera = preview.camera()`, edit `position`, `target`, `up`,
`lens_mm` or `sensor_width_mm`, then call `preview.set_camera(Some(camera))`.
`set_camera(None)` restores the selected frame's framing. Both retain explicit
`set_focus` settings. A camera change reuses the prepared geometry and BVH,
updates the background, haze and sun projection, and returns `Ok(true)`
when it clears the film, including any partial pass. Equivalent rays
preserve all progress. See the [orbit example](../npm/README.md#moving-the-camera).

For camera-only animation, check `preview.can_set_frame()` and use
`preview.set_frame(12.5)?` to move along the original camera track.
This replaces manual framing and focus edits, even at the current time.
The geometry, BVH, resolution and filter stay in place. A hold can update
`preview.frame()` without discarding any samples. Use `preview.focus()`
to read back the distance in scene units and the f-number. A pinhole
returns `None`. Pick an axial distance with `preview.focus_distance(x, y)?`
for an integer pixel or `preview.focus_distance_at(u, v)?` for a continuous
point in the image. For the latter, the top left is `(0., 0.)` and the
bottom right is `(1., 1.)`, even when dragging at reduced resolution.
Create a new preview when seeking is unavailable or when changing the
mesh, material or lighting.

Use `preview.resize(width, height)?` to switch from a small interactive
film to the final resolution. The evaluated camera stays fixed, including
the original auto-framing decision. A different aspect ratio changes its
projection. A successful change clears partial and complete samples but
retains focus, guide capability, display filter and the BVH. Equal sizes
are a no-op. A film with guides requires both dimensions to be at least
four pixels, even when the display filter is off. Resizing down keeps
the film's capacity for the return to full size.

The preview computes background tiles once for the camera. A partial
pass advances the shared solid background only on its first step.
For independent workers, `Progressive::render_rows` caches at most 4 MiB
of tiles for the last camera and film dimensions. Each band starts
with fresh sums, so workers can request rows in any order or repeat
a range of sample indices. A change to the lens, focus or camera basis
invalidates those tiles.

Previews created without guides support only `Off`. The uniform passes
skip adaptive stopping and liquid pilot passes. A standalone still with
OIDN or adaptive sampling may look different.

To yield between batches, `step(max_pixels)` visits up to that many
pixels in the next pass. It stops on a complete pass and returns the
number of pixels remaining, zero at a checkpoint. Call `partial_pixels()`
to query progress. Only complete checkpoints can be displayed. A call to
`advance(1)` during a partial pass finishes that pass. No extra film is
allocated. The [JavaScript example](../npm/README.md#pausing-a-pass)
shows how to pause and resume in a Worker.

The [npm package](../npm/README.md#progressive-previews) exposes the same
workflow through `Scene.createPreview`. For external meshes, each
`createTracer()` view keeps separate images and world maps. Its geometry,
wide traversal tree and contact data survive lighting and texture updates.
This per-view snapshot is independent of the native still cache.

Use `resolveSums` with the cumulative per-pixel sample count after joining
worker bands in image order. Wait for every band before requesting A-Trous
filtering so the kernel can use neighbors across the boundaries.

## Studio previews and display output

Quad views and animation sheets render in batches. The renderer estimates
the temporary cost of transformed geometry, projection and pixel buffers
to choose how many views can run together within a 256 MiB target. A
single view may exceed that estimate. Camera moves share world-space
geometry and a single view can still use multiple workers. A Three.js
recording uses the full clip for the [nine-frame sheet](../interop/three/README.md#multiple-outputs),
even when the same command selects a different still or movie range.

For a still or filmstrip, use `--studio-samples 4` to smooth silhouettes,
small holes, texture edges and reflections. Use `16` for more demanding
details. The default `1` samples the centre of each pixel. This setting
is independent of path tracing `--samples` and does not apply to movies.

```sh
neoblender eval examples/01_precision_flange.nb --render part.png --view cam --studio-samples 4
```

The MCP tools `nb_eval` (with `preview`) and `nb_render` and the HTTP
`/render` endpoint accept `studio_samples`. In Rust use
`render_studio_sampled` or `render_filmstrip_sampled` with
`StudioSamples::Four` or `StudioSamples::Sixteen`.

The subpixel pattern is fixed across frames. Each sample tests visibility,
interpolates the material, shades the surface and resolves transparency,
occlusion and outlines. Samples share transformed geometry, tile lists and
ground shadows. The renderer averages linear light before tone mapping.
It draws labels and axes once at output size. More samples cost more CPU
time. Both sampled modes store one extra 12-byte RGB sum per output pixel
(about 24 MiB at 1920 × 1080), independent of sample count. Each view
reuses its shading, guide and transparency buffers across samples. The
tiled renderer also reuses a single depth and visibility buffer. Repeated
passes can cache four bytes of occlusion offsets per pixel (up to 16 MiB
per view). Small four-sample views skip this cache.

Studio previews, filmstrips and Studio movies read base colour, emission,
metallic, roughness, normal and occlusion images. They use the image's UV
set, transform and sampling mode. Studio applies glTF occlusion to its
ambient lighting and reflections. The path tracer computes indirect
occlusion from the scene.

Use `alpha_mode="mask"` for a sharp cutout. A masked pixel below the cutoff
leaves depth unchanged. `alpha_mode="blend"` composites the nearest eight
fractional layers in linear light over the nearest solid surface or the
background. Equal-depth fragments use draw order. Transmissive glass
keeps its Studio reflection approximation. Use a path trace to judge
refraction, light transport and deeper stacks of transparent surfaces.

Studio projects the posed triangles onto a 144 × 144 ground map. The
first eligible overhead light among the four Studio lights sets the
direction, with a fixed fallback in world space. Height softens the
contact, material opacity controls coverage, and objects with
`ray_visibility(..., shadow=false)` do not cast shadows. The grid and
an opaque horizontal floor near the bottom of the model can both
receive shadows. Use a thin object named `floor` or `ground` or tagged
`floor`. The topmost qualifying floor sets the height. A vertical
backdrop or a floor on its own does not cover the whole grid in shadow.

This is a soft contact cue. It takes the strongest contribution per
cell and attenuates glass. Fine holes can disappear. Above 131,072
scene triangles or 995,328 projected cell visits, Studio falls back
to soft object bounds without per-texel opacity. Quad views, filmstrips
and short movie batches can share a ground map at a fixed pose.

Screen-space ambient occlusion measures how far neighbouring samples rise
above the tangent plane at the shaded pixel. A sloping surface no longer
shadows itself merely because its near edge is closer to the camera. A
large depth step within an object also needs a break from that plane to
draw a depth outline. Object boundaries and sharp creases still get lines.
Only surfaces visible in the current view can contribute to this effect.

Studio projects independent groups of triangles in parallel. Rasterization
preserves primitive order and the 32 × 32 tile origins for depth ties and
edge coverage. Each worker can write its row bands directly. Projected
faces reference their source vertices by index and winding. Faces cut
by the near plane also carry interpolated attributes.

For dense opaque previews, Studio can test depth while projecting. It
keeps a projected face only when a sample accepts it. In a shared view,
this applies to static chunks. Chunks affected by motion still need
their full first projection. This path requires at least 65,536 triangles
and four triangles per pixel. Each group resolves its own visibility,
then results merge in primitive order. Sheets with many cameras use up
to four groups per view. A single view can use up to sixteen when the
buffer budget permits. A single worker, including WebAssembly, uses one.
The extra hit buffers for all groups and samples together are limited to
16 MiB per view or half the estimated space for one projected face per
input triangle, whichever is smaller. This limit excludes geometry and
shading. Layers using alpha and larger viewports keep the
normal tile pass.

CLI, MCP and Web timeline previews sample nine evenly spaced times including
the endpoints. In Rust, `render_timeline_filmstrip` takes one cell's width
and height and the Studio sample count. It evaluates just one pose for a
still or a camera-only move. The number of frames in the clip does not
affect the number of samples. Use `render_filmstrip_sampled` for a custom
grid or explicit poses.
If the resolved camera, object and bone poses, and object bounds also stay
fixed, the sheet can reuse the shaded cell. Frame badges and motion trails
are applied individually. Camera roll is part of the comparison.

For larger assemblies with only a few moving objects, a sheet or short
batch of movie frames can also reuse unchanged ranges of world-space
triangles. Moving objects are evaluated from their original meshes and
transforms, even if their scale changes sign. Bone motion, missing object
transforms or a moving object without reference faces cause the batch
to use independent extractions.

For an eligible batch, only chunks of 2,048 triangles touched by a moving
object need a private copy. A change in the number of nondegenerate faces
rebuilds the ordered stream for that pose. An exact match in projection,
viewport and sampling also allows sharing screen triangles. When at least
half the chunks stay fixed and coverage is opaque, Studio can cache their
visibility for each sample, up to 16 MiB of extra pixel data per batch.
The moving triangles still win equal-depth ties if they appeared earlier
in the original draw order. Lighting, ambient occlusion and shadows are
resolved for the current pose. Alpha compositing uses the full draw order.

Studio video reads at most 16 poses ahead. It estimates how many complete
raster jobs can overlap separately from the number of lightweight poses
and output images it can stage. Dense clips can therefore keep a single
raster job in flight while sharing geometry across adjacent poses. The
working-set estimates guide scheduling. One very large view can exceed
the estimate. Frames still reach the encoder in source order.

For filmstrips and Studio movies with several distinct views at the same
resolution, the eight ambient occlusion offsets can share two rotation
seeds per pixel. This uses up to 16 MiB per sequence. Depth is sampled
from each new view. Larger frames compute the offsets on demand.
All views can reuse the integer offsets for a range of rotation angles
at each radius (4 KiB per requested radius, up to 1.8 MiB). Angles near
a rounding boundary use the original per-pixel calculation.

A-Trous filters use the available guides and share clamped tap positions
across rows. A fully sky-classified frame still receives highlight cleanup.
The display pass uses the platform's sRGB rounding thresholds for byte
output. Float output keeps the transfer function. Check the entire positive
float interval from zero to one with the optional exhaustive test.

```sh
NB_DISABLE_METAL=1 NB_DEVICE=cpu NB_OIDN_DEVICE=cpu NEOBLENDER_DAEMON=0 \
  cargo test --locked --release -p neoblender-render --lib -- \
  --ignored image::srgb_tests::srgb_u8_table_matches_exact_encode_exhaustive
```

## Comparing revisions

In each checkout, build both binaries with the same Rust toolchain and
features. The example is named `gpu_bench` and supports explicit CPU mode.

```sh
cargo build --locked --release -p neoblender-cli --bin neoblender
cargo build --locked --release -p neoblender-render \
  --example gpu_bench --features bench-linear,huge-scenes
```

Run from the checkout containing the comparison tool. Supply two release
directories and a new output directory. Keep other rendering jobs idle.

```sh
python3 bench/cpu_still_ab.py --base ../baseline/target/release \
  --candidate target/release --out bench/outputs/cpu-preview \
  --width 320 --height 192 --spp 8 --rounds 8 --repeats 4
```

By default the four numbered examples run in each mode. Repeat
`--scene path/to/file.nb` to select specific inputs. Resolve embedded
asset paths relative to the repository root, or use absolute paths.
Use `--modes hot-raw cli-denoised` to select only those two tests.

Each arm uses its own cache. The script fixes the CPU backend, OIDN
device and adaptive setting, disables the daemon, rotates the scenes
and reverses arm order on alternate rounds. The priming pair is recorded
as trial −1. The hot timing uses the median between the first frame and
a final instrumented capture. CLI timing spans process startup to exit,
including evaluation and PNG output. `runs.json` includes binary and input
hashes, per-run values, denoiser identity, per-arm output cardinalities,
median latency, paired wins and speedup. Check that denoiser names match
before comparing denoised timings.

For a change that should preserve output, add `--require-identical`. It
checks PNG bytes and, in hot mode, finite linear RGB bytes. The intrinsic
roughness correction deliberately changes CPU shading relative to
`7f38fe83`. For this comparison use the parity and physics tests instead
of expecting identical images. Compare pure performance changes against
a revision that already includes the shading correction.

## Reference measurements

Apple M4 Pro, 64 GB, macOS 27, Rust 1.96 release builds, 320 × 192,
8 spp, adaptive sampling off. Times in milliseconds compare `7f38fe83`
to `22824805` using separate primed caches, eight alternating pairs per
scene and four timed frames per hot invocation. CLI measurements include
PNG output. Both denoised arms reported CPU OIDN.

| Example | Hot raw, old → new | CLI raw, old → new | CLI denoised, old → new |
| --- | ---: | ---: | ---: |
| Precision flange | 64.65 → 36.32 | 100.53 → 56.76 | 110.71 → 68.29 |
| Product turntable | 149.85 → 76.74 | 233.01 → 88.75 | 254.63 → 117.18 |
| Robot arm | 64.92 → 37.32 | 120.57 → 46.50 | 128.64 → 58.38 |
| Pavilion | 75.04 → 41.94 | 125.08 → 51.93 | 139.62 → 63.85 |

Each arm was deterministic over the measured runs. The two arms produce
different pixels due to the intrinsic roughness correction. In a separate
comparison against the same stored Metal outputs, the median 64 spp
linear RGB RMSE went from 0.03131 to 0.01755 over nine seeds. This measures
CPU/Metal agreement for the parity fixture. It does not measure Cycles
accuracy or establish a general rendering speedup on other hardware.

## Checks without a GPU

```sh
export NB_DISABLE_METAL=1 NB_OIDN_DEVICE=cpu NEOBLENDER_DAEMON=0
cargo test --locked --release --workspace --exclude neoblender-bridge -- --test-threads=1
NB_PHYSICS_REFERENCE=1 cargo test --locked --release -p neoblender-render \
  --lib pathtracer::physics_reference_tests -- --ignored --test-threads=1
NB_PHYSICS_REFERENCE=1 NB_CYCLES_BSDF=1 cargo test --locked --release -p neoblender-render \
  --lib pathtracer::cycles_directional_bsdf -- --ignored --test-threads=1
```

Device-dependent tests may return early in this mode. A passing run
establishes CPU regression coverage. Hardware validation remains separate.
See [PBR parity](PBR_PARITY.md) for device-specific guide behavior and
current limitations.

### Sawn wood and existing scenes

Wood grain follows mesh X, with a nonperiodic noise field across the
board. Build the board along X and rotate an instance to turn the grain
with it. A direct `| rot(...)` on a box rotates the vertices inside the
mesh, leaving the grain along mesh X.

```text
_board = box(2,0.54,0.04) | mat("oak")
inst(_board, at=[(0,0,0)], rot=[(0,0,90)])
```

`scale` still controls pattern size. The existing serialized `ring_scale`
controls density across the grain. Older scenes with procedural wood will
change appearance. Re-render a full frame before applying local edits to an
old wooden surface or low-sample guided preview. Older render records
also lack the lighting and material settings of generated studio sweeps.
For those scenes a region render asks for a new full frame once, even
with denoising disabled.
