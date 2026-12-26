# PBR path-tracer backend parity

The IR, material interpretation, light-path rules and reference scenes are
backend-independent. CPU and Metal are implemented separately today; any future
CUDA/OptiX backend must preserve the same estimator, not just reuse scene
geometry. A backend-specific optimization must be compared against the same
scene, frame, seed, sample budget, view transform and raw (non-denoised)
linear radiance before measuring a denoiser or frame-time change.

## GGX near-delta numerical contract

The perceptual material roughness `r` maps to GGX alpha `r²`. For the
finite-width lobe approximation used by both CPU and Metal, enforce
`alpha = max(alpha, 1e-4)` in **both** visible-normal sampling and BSDF/PDF
evaluation. Retain the original perceptual roughness for material layering,
multiscatter compensation, and classification of the independent ideal guides.

Use the well-conditioned denominator for the normal distribution:

```text
D = alpha² / (π * (sin²(theta) + cos²(theta)*alpha²)²)
```

For alpha² < 1e-4, recover sin²(theta) via `dot(cross(N,H), cross(N,H))`,
rather than subtracting a nearly-one squared dot product. This prevents
single-precision cancellation at the narrow specular peak and resolves angles
whose cosine rounded to one. Clamp the squared cosine to at most one to
account for normalized-vector roundoff. The physical change alters both
reflection and transmission; it is not a denoiser adjustment.

Keep CPU `microfacet.rs` / `pathtracer.rs::eval_lobe` and Metal
`metal_pt.metal::ggx_d_at` / `eval_lobe` consistent. Dielectric Fresnel uses
relative transmitted/incident IOR, inverted for back-facing walls, and must
obey reciprocal Fresnel/Snell behavior and total internal reflection. Existing
Rust unit tests pin normal-incidence and sub-float-angle GGX values and dielectric
reciprocity/critical-angle behavior; the Metal source should compile and pass
image-level parity on actual hardware. Future CUDA/OptiX code should port these
same expressions and tests, then measure raw CPU/GPU comparisons in both smooth
and rough glass scenes. This document does not assert a validated NVIDIA
backend.

## Optional glass-component diagnosis

This is an experimental, CPU-only diagnostic, not a production denoise mode.
Set `NB_GLASS_SPLIT=<prefix>` together with `NB_DUMP_AOV=<prefix>` and
`--device cpu --no-denoise` to emit a component AOV alongside the unchanged
combined beauty. Default rendering has no component buffers.

```sh
NB_GLASS_SPLIT=/tmp/glass NB_DUMP_AOV=/tmp/glass \
  neoblender eval examples/02_studio_product_turntable.nb \
  --width 640 --height 480 --samples 12 --device cpu --no-denoise \
  --pathtrace /tmp/glass.png
cargo run -p neoblender-render --release --example glass_split -- /tmp/glass /tmp/glass_denoise
```

`<prefix>.glass.aov` has magic `NBG1`, four little-endian u32 fields
(width, height, samples, branch count=3), then pixel-major and branch-major
little-endian f32 records. The branch order is Other/alpha passthrough,
Reflection/non-transmitting first dielectric interaction, Transmission.
Each record contains 11 floats: radiance RGB mean, luminance second moment,
conditional guide albedo RGB, conditional guide normal RGB, guide sample
count. In each branch the radiance is averaged over **all** camera samples,
including zeros. The sum of the three component means reconstructs the original
beauty up to floating-point summation roundoff. Direct lighting at the
first dielectric interface is routed by hemisphere; later path contributions
retain the first BSDF branch. Guides are conditional on the continuation
branch, rather than independent direct-light samples.

The offline example runs CPU OIDN on the combined reference and independently
on each component, then sums the latter in linear radiance. This is a
diagnostic experiment; sparse conditional guides and independent reconstructions
can reduce rather than improve quality. Do not enable in the production
pipeline or infer a GPU speedup without visual comparisons and parity
measurements. A future GPU splitter would require independent per-contribution
accumulators and matching guide semantics rather than classifying an entire
beauty sample by its last bounce.

## Round 8 shared capture/renderer contract (CPU, Metal, future CUDA/OptiX)

The legacy material, DSL, and AgX defaults are unchanged. These optional IR
fields model captured three.js scenes; do not silently ignore them on another
backend. Capability-check and explicitly fall back until implemented.

* `Material.maps` contains image paths (full lossless PNG sidecars), source
  column-major 3×3 UV transforms, independent S/T wrap (1000 repeat, 1001
  clamp, 1002 mirror), flipY, color-space flag, original channel and mapped
  UV set, and nearest/bilinear filter. UV0 is `TriMesh.uvs`, UV1 is
  `TriMesh.extra_uvs`; in the packed CPU triangle each is barycentrically
  interpolated. Decode sRGB **before** filtering; linear channels stay linear.
  Multiply base color/emission by image factors, use roughness G, metallic B,
  AO R, alpha G or base RGBA alpha and alpha-test; normal-map vectors use
  the corresponding UV tangent with source normal scale. Unlit is emitted
  at the visible hit, not used as a mesh NEE light. Per-material image
  emission is visible on hits but spatially importance-sampled mesh NEE is
  not yet implemented. CPU and Metal support native image maps, and
  Blender builds actual image/UV nodes. Packed Metal `TriG`/`MatG` layouts
  remain 48/96 bytes; CPU `PackedTri` gains `extra_uvs`.
* `Material.thickness`, `attenuation_distance`, `attenuation_color` are
  optional capture properties, distinct from legacy DSL glass. Smooth pure
  `thickness=0` uses one Fresnel reflection vs straight-through transmission
  (no finite medium or backface TIR); positive thickness multiplies glass
  transmission on entry by `attenuation_color^(thickness/attenuation_distance)`.
  This is the source nominal-distance approximation, **not** nested medium
  tracking, object-scale-dependent screen-space refraction, or actual measured
  interior path length. Cycles pure-transmission graph uses the squared color
  on entry because its glass interface uses sqrt(base). Rough/partial thin
  sheets remain solid-BSDF approximations. Do not modify legacy DSL material
  transmission to implement this capture-only rule.
* `Environment.camera_background` and `camera_background_map` are independent
  of the lighting HDR. A solid camera miss uses the former on CPU/Metal; the
  map is a camera-projected isolated background render on CPU (never copied
  foreground). Metal `Params` now 288 bytes (was 272), with a `float4`
  `camera_bg` after `env_solid_color`, w=1 for explicit color. The resident
  animation pathway supports solid camera backgrounds; image/fog/thin
  materials fall back. `raster_fog` is source depth fog (linear smoothstep or
  exponential-squared), not homogeneous physical world fog. PMREM fromScene
  largest CubeUV mip is decoded to a linear RGBE lat-long environment. Native
  display has explicit source ACES fit, Neutral, Reinhard, Cineon, AgX-ish
  three.js and Standard choices; `AgX` legacy uses the existing LUT.
* `Environment.bloom` stores threshold, strength and radius sampled from
  UnrealBloomPass. Linear HDR before tone-mapping: half-resolution smooth
  high-pass, five Gaussian levels (r185 radii 6/10/14/18/22, sigma radius/3),
  weighted additive composite. Blender Fog Glow is an approximation.

### Guide and adaptive experiments (not defaults)

The beauty path already carries its first predominantly non-delta hit albedo
and normal through an ideal mirror/glass chain. Keep all AOV RGB sums, number
of completed camera samples in `acc_a.w`, and depth sum in `acc_n.w`. Metal
`NB_GUIDE_MODE=integrated` drops the independent coherent stratified ideal
chain pass and uses those main-path AOVs. `dominant` uses four coherent camera
samples with deterministic largest alpha/lobe/Fresnel decisions; `reduced`
uses 8–12 coherent stochastic guides with original directions and decisions.
Default remains 16–32 dedicated guides; integrated/dominant/reduced can
reduce local detail (q01 especially) and must not become defaults merely
because a benchmark is faster. This is a comparison of reconstruction, not
an unbiased beauty change. `NB_ANIM_ADAPTIVE=<positive relative error>` is an
opt-in full-frame, no-camera-motion, denoised resident animation experiment,
with 4-spp batches, per-pixel luminance mean/second moment, minimum 4 or 8
samples and actual sample-count normalization for NN, RGB, guides and depth.
Do not renormalize by requested spp when pixels terminate early. Shutter
substeps and camera motion keep the fixed-sample path. Temporal motion-vector
radiance reuse is **not** implemented; the existing screen-space temporal
filter and exact whole-frame reuse are not equivalent.

### Coincident interface diagnosis (M4 Max, original turntable)

At frame 0 the vessel is a closed, consistently wound shell, outer bottom z=.22
exactly on the opaque plinth top z=.22. 40 vessel triangles covering .40548 m²
share that plane with 46 plinth faces. A double-precision geometric ideal-ray
probe on 4,608 center rays in the lower-vase ROI found 3,310 coincident-hit
encounters (multiple bounces permitted), zero incorrect inside/outside
ordering for this one-material shell; changing geometric to stored interpolated
vertex normals changes TIR classification on 3,211 of 18,644 interface hits.
The latter is diagnostic only (not final split corner normals, no stochastic
alpha/DOF). Critical angle 42.5066° for IOR 1.48. On the unchanged scene, Metal
2048 spp raw vs frozen Cycles Metal 2048 spp raw yielded 41.01 dB full-frame,
30.55 dB base, +5.82% base linear bias. A same-geometry **diagnostic variant**
with 0.1 mm positive gap in both renderers yielded 43.95/35.44 dB, -2.98% base
bias. It changes the physical scene: do not substitute the easier variant as
an acceptance image. A trial that shifted the opaque ray origin back 5e-7
after transparent hits yielded +101.67% base bias and was reverted. A robust
solution must define explicit coincident-interface priority, front/back IOR,
self-intersection exclusion and geometric-vs-shading-normal validity; do not
blindly widen tmin, insert a gap, or globally replace smooth normals.

## Round 9: image maps, source-light replay and resident history (shared contract)

This section supersedes the Round 8 Metal image/fog fallback and guide/history
status above. The original DSL/bpy physical lighting and material defaults are
unchanged. NVIDIA implementation is **not** claimed validated by these Mac tests.

### Image-map GPU parity

* Metal has a separately specialized textured megakernel (untextured and
  wavefront kernels dead-strip image accesses). Static and rigid resident
  animation support the same image maps as CPU; the resident session keeps the
  atlas and UV buffers alongside its refittable scene. Snapshot/deforming
  captures still render each sampled scene. The same material map factors are
  multiplied **at the hit**, not baked to vertices or approximated by an average.
* RGBA8 pixels packed little-endian into a deduplicated, immutable atlas;
  per-map descriptor is 48 bytes (`uint4 offset,width,height,flags`, 2 affine
  UV rows). UV0/UV1 each at three triangle vertices, 48 bytes per triangle.
  Per-map wrap repeat/clamp/mirror, flipY, nearest/bilinear, sRGB decode **before**
  interpolation; data maps remain linear. Base alpha multiplied by material
  opacity and alpha-map G; alpha-test is a hard cutout, otherwise alpha blend
  is stochastic for path rays and multiplicative in shadow queries. Classify
  alpha-test/transparent map triangles into the non-opaque AS even at opacity 1.
* Base RGB, roughness G, metalness B, emission RGB, AO R; normal tangent frame
  uses the selected transformed UV channel and triangle derivatives (including
  mirrored handedness), normalScale XY; orient shading normal after sampling.
  Unlit maps produce visible emission with no BSDF. Image emission remains
  spatially varying and excluded from the constant-emission triangle sampler.
* Camera image background is the projected source background only (not a light
  probe); raster fog is applied using first accepted primary depth along camera
  forward, smoothstep near/far or `1-exp(-density²*z²)`. Image maps still have no
  mipmapping/anisotropic parity. Captured thickness uses the fused Metal path
  for ordinary and prepared stills, LightMix and resident rigid animation. Its per-material texture
  record carries entry transmittance and a sheet flag. Mapped roughness and
  metalness are resolved before the smooth-sheet decision. Auxiliary ideal
  guides remain unavailable here, so denoising uses the main path AOVs.
* Actual Metal/CPU regression using an original generated 4×4 PNG and all map
  roles, cutout, fog, background, 64 spp: 46.85 dB, backend asserted `metal`.
  Resident animation allocation is also exercised. No external assets in tests.

### Source-light replay (three.js only)

`Environment.raster_lighting` is a new optional backward-compatible field:
`ambient` is source AmbientLight irradiance / pi, `emission_visible_only`
removes material-emission NEE and non-camera emission, `direct_rough` stops
rough opaque continuation (roughness > .075, transmission <= 1e-5) **after**
traced direct lighting/shadows; mirror-like and transmissive paths still trace.
Without a source environment, pure AmbientLight is diffuse-only, not a specular
world: native CPU/Metal use black non-camera world and apply the diffuse ambient
term `base*(1-metallic)*(1-transmission)*ambient` on the camera-visible hit.
The direct-only NEE estimator must use full weight when there is no competing
BSDF continuation. Capture opts into this mode only for actual AmbientLight
without HemisphereLight or HDR/material environment; legacy capture/DSL/bpy
have no field and keep their physical path tracer. This is an explicit
source-appearance approximation (not Cycles physical equivalence); the Blender
bridge keeps the legacy physical world/GI reference. `Params` is now 304 bytes
(16-byte `raster_lighting` tail, flags in w), with function constants 3/4 for
texture and raster modes. Port these *semantics*, not Metal binding indices.

The r185 UnrealBloomPass composite multiplies its five radius-weighted mip
contributions by **3.0 × strength** for backward-compatible intensity. Apply
before the source display transform. Uniform HDR test pins this gain.

### Guide budget and temporal reuse

* The independent specular guide pass starts from an ideal center hit.
  The default kernel visits pixels directly in tiles of up to 32,768 pixels.
  It uses eight samples for transmission without blended transparency, two
  otherwise, and one for blended temporal guides by default. It preserves
  accumulated sample counts and depth. Color-only stills skip this pass unless
  a caller requests guide data. The compact queue (`NB_GUIDE_COMPACT`) is
  experimental. Keep it unset. We have observed missing guide tiles in
  animations and a Metal command error during a still using compact dispatch
  on an M4 Pro. The underlying device failure remains under investigation.
* `NB_ANIM_HISTORY=N` is an **opt-in approximate** render-time reuse mode, not
  the existing postprocess temporal filter. Only complete crisp denoised
  resident frames, no volumetrics, no textured scene, no camera shutter
  substeps. Keep at least four fresh samples per pixel; no adaptive mode in the
  same pass. Previous center hit stores primitive, barycentric coordinates and
  depth; reconstruct the corresponding previous world-space triangle point and
  project through previous camera to derive motion vector. Reject offscreen,
  disoccluded/other primitive, depth mismatch, normal disagreement, defocus,
  emission, specular/transmissive/alpha/coat and roughness < .4 surfaces. This
  uses previous geometry, including deformation. The alternating two-session
  pipeline can use frame N-2 history; each session owns its own data.
* Seed the same RGB/second moment, albedo, normal/depth accumulation, with
  actual recycled sample count. Skip camera sample indices below the seeded
  prefix in raygen/megakernel; `resolve` adds rather than replaces the seeded
  sums. Validate lighting against at least four fresh samples; reject gross
  stale radiance, clamp to a fresh variance-based interval, and normalize by
  *actual* retained sample count (NN/RGB/AOV/depth). `NB_HISTORY_STATS=1` enables
  blocking diagnostic count readback; do not include this in FPS measurement.
  If dirty geometry contains a transmissive material, invalidate the entire
  resident slot's prior history (including unrelated receiving surfaces)
  and trace the full current frame. A moving glass lens can shift a floor
  caustic even when the floor's motion vector and depth remain valid.
  Validation is still heuristic and cannot prove indirect-light visibility;
  moving indirect occluders/emitters and defocused pixels require further
  work. Never default this mode without animation quality/ghosting and
  caustics verification.

### Coincident-boundary trials, unchanged geometry

Cycles' closest traversal excludes the just-hit primitive/object for surface
continuation (`intern/cycles/kernel/integrator/intersect_closest.h`); see
[`shade_surface.h` surface_shader_ray_offset](https://github.com/blender/blender/blob/main/intern/cycles/kernel/integrator/shade_surface.h)
for conditional self-intersection offset, not a uniform epsilon.
Seven R9 Metal 2048 spp raw trials on the original turntable (no model edits):
recover opposite opaque after alpha, recover transparent after opaque, alpha
priority within a narrow interval, opaque priority, exact continuation with
primitive exclusion, unified primary AS + exclusion, exact shadow exclusion.
None reached ±1% linear bias or >=35 dB in the lower-vase ROI. Best diagnostic
unified trial 31.71 dB / +3.92%, vs R8 default 30.55 dB / +5.82%; exact shadow
trial 29.43 dB / +7.57%. Candidates not shipped in default kernels, since
widening epsilon/tie priority can skip a genuinely different coincident surface.
Need object-instance-aware contact event ordering and matched shadow/continuation
semantics, not geometric gaps, arbitrary radiance correction or default
shading-normal clamps. Preserve original q01/caustics reference.

## Round 10 — native pose contract for Blender export

An editable Blender IK constraint is not an equivalent evaluation of the
NeoBlender FK/FABRIK/pole/limit solver. For a rig with animated bone rotation
or IK tracks, the Rust Blender bridge evaluates the canonical native scene
at every integer timeline frame, including both endpoints. Its **bridge-only**
JSON extension `baked_rig_poses[rig_id]` contains per-frame
`{frame, bones: {bone_name: {cols: ...}}}` world-space rest-to-pose deltas.
It is not a new required scene IR field and doesn't change native rendering,
the shared flattening, or CUDA/OptiX kinematics.

For rest bone matrix B in armature space and armature-to-world A, the
desired Blender pose is A^-1 * D * A * B, where D is the native world delta.
Convert that matrix to a parent-relative pose basis using the *desired*
parent matrix and rest parent matrix; key location, quaternion (continuous
sign), and scale at every frame. Keep the armature hierarchy, but disable
connected-bone translation locking for baked rigs. If the rig origin has
nonuniform scale, fold its rest transform into the rest bones first, avoiding
shear in local pose channels. Source IK targets remain editable with the
solver constraint muted: do not evaluate a second IK solver over baked keys.
Interpolation between baked integer frames is linear; fractional native
motion-blur evaluation is not claimed to be identical.

On the unchanged robot showcase, opening the exported .blend in Blender
5.2.3 and evaluating all 61 integer frames changed maximum bone endpoint
error from 0.338 m to 0.000000363 m, and rigid attached mesh vertex error
from 0.392 m to 0.000000489 m (Blender float precision). A renderer using the
native evaluated frame should use the same world delta directly; it must not
re-solve IK independently. No shader, sampling, material or AgX changes are
required for this export fix.

## Round 10 — transparent continuation and shadow-state contract

These two corrections apply to CPU, Metal megakernel, and Metal wavefront;
the CUDA/OptiX implementation should likewise apply them. No scene geometry,
material defaults, sampler dimension schedule, exposure, or tone curve change.

* Alpha/null intersections do not create a new BSDF sample. Keep the previous
  non-null scattering origin and PDF until a real scattering event. Evaluate
  the light-hit MIS density for a rectangular light from that original
  point; for a mesh emitter use the distance from that same point squared.
  In Metal wavefront the existing ray `d_len.w` lane holds the cumulative
  distance across null events rather than unused total path length. Reconstruct
  the previous origin as `current_origin - direction * null_distance`.
  The CPU path retains the explicit origin. When a real scatter occurs,
  reset distance to zero or replace the origin. Environment direction PDFs
  are unchanged.
* A shadow ray inherits the parent's transparent bounce count. Its remaining
  alpha-intersection budget is `max(transparent_max - parent_null_count, 0)`.
  A zero budget still permits a shadow ray that has **no** transparent or
  opaque intersection; it does not permit one extra alpha layer. In Metal
  wavefront the shadow payload packs the existing bounce-for-clamp in low
  eight bits and the parent's null count in the upper bits, maintaining the
  original payload size. The CPU regression test checks two 0.75 layers,
  including zero remaining crossings and unobstructed visibility.

Primary Cycles references:
[`shade_surface.h`](https://github.com/blender/blender/blob/main/intern/cycles/kernel/integrator/shade_surface.h)
(preserves ray origin/PDF on transparent continuation);
[`intersect_shadow.h`](https://github.com/blender/blender/blob/main/intern/cycles/kernel/integrator/intersect_shadow.h)
(inherited shadow budget).

Original, touching turntable 640x480 at 2048 spp without denoising:
R9 lower-vase ROI display PSNR 30.55 dB / scene-linear signed mean +5.82%;
shadow budget alone 30.63 dB / +5.61%; both corrections 30.78 dB / +5.25%.
These are real integrator fixes, **not** a complete coincident-boundary
solution. Keep the original model and `on()` layout. Changing geometry,
tint, exposure or a broad ray epsilon is not a valid parity fix.

Further original-model contact trials (glass back-face exit recovery,
preserving the alpha ray's origin/tmin, barycentric position reconstruction,
and exact source-primitive exclusion with conditional offset) did not meet
the 35 dB / +/-1% target. In particular the latter can count a neighboring
triangle at the same distance or reorder distinct object interfaces; flat
world-space triangles with split opaque/alpha AS are not equivalent to
Cycles' object-aware traversal. Cycles tests reversing object order or
baking the vessel world transformation into its local vertices (same
geometry) remained within 0.06% of the original linear ROI mean. Do not ship
the rejected tie/offset candidates. Next work needs object-aware interface
events and per-path hit/shadow comparison, including contact and genuine
sub-millimeter gaps, not force a glass or opaque winner at all ties.

### Animation and reconstruction gates

R10 tested larger wavefront batches, fused intersect/shade/shadow, primary
material hybrid dispatch, expanded temporal eligibility and overlapping two
GPU slots. None established >=2x R8 for both moving showcases with equal
quality; larger wavefront working sets were slower on the tested M4 Max.
Keep history and alternate guide modes opt-in, and retain the dirty
transmissive-geometry invalidation from R9. The motion of an indirect
occluder or caustic source is not certified by a valid primary hit alone.
A future temporal method must independently validate direct visibility and
indirect radiance, reject disocclusion, and preserve fresh sampling where
glossy/transport history is invalid. Do not merely reduce the global spp.
A weighted rough/specular guide trial and the existing integrated AOV mode
improved some 12-spp pixels but did not solve the low-spp glass clarity gap;
do not make them default on this evidence.

### Contact continuation — explicit source-primitive filtering (Metal)

A late R10 diagnostic identified a concrete Metal traversal issue: an
intersection query over geometry marked opaque can automatically commit the
source triangle, without exposing it as a rejectable candidate. Merely
checking an ID in the candidate loop does not exclude that primitive.
For real BSDF continuation in scenes with physical transmission:

* Reconstruct the surface point from the actual hit triangle and barycentrics;
  for interior hits (all barycentric weights > 2e-7), start the next ray
  there with tmin=0, and carry its uniquely flattened source-triangle ID.
  Reject precisely that triangle, not its entire object or all hits below
  an epsilon. Neighboring distinct surfaces at zero distance are eligible.
* In Metal, force non-opaque candidate enumeration for both ASes, even the
  one built with opaque geometry. Preserve the existing nearest-hit
  comparison across ASes. Use a normal-offset fallback at triangle edges
  where finite precision can hit a neighbor of the source face.
* The high bit of the existing skip-primitive word distinguishes real
  exact-point continuation from the older alpha/null continuation. No
  payload expansion; both megakernel and wavefront use the same rule;
  opaque-only scene specializations retain the prior fast path.

OptiX/CUDA should use per-object + primitive or unique flattened primitive
identity, and confirm that any-hit filtering really runs for that identity
(not disabled by opaque acceleration flags). Do NOT port the Metal marker
literally into a backend with different traversal/payload conventions.
This R10 change is Metal-specific; CPU and NVIDIA numerical contact parity
still need separate validation. Cycles additionally performs a projected
triangle self/neighbor test before conditionally offsetting the origin;
see [math_intersect.h](https://github.com/blender/blender/blob/main/intern/cycles/util/math_intersect.h).
We tested a similar projected-edge guard but it did not materially improve
parity and increased runtime. Alpha original-origin/tmin and exact shadow
ray trials on top of this change also worsened the original ROI; do not
adopt them wholesale based on this result.

Unchanged original 640x480 turntable, 2048 raw, M4 Max vs Cycles Metal:
R9 base ROI 30.55 dB / +5.82% -> 651cd02 30.78 dB / +5.25% ->
explicit source filter 33.46 dB / +0.94%. At 12/32 spp, relative to
same-spp Cycles OIDN, ROI 30.08/31.20 dB (R9) -> 32.70/34.68 dB.
This clears the original 640x480 mean-bias target, not the 35 dB target
and not universal coincident-interface parity.

Independent 24-triangle probes are in `bench/contact/`. At 480x360
2048 raw, signed linear base bias / display ROI PSNR: alpha=.25 contact
+26.52% / 25.56 dB -> +6.22% / 29.45 dB; pure glass alpha=1 contact
+20.85% / 26.51 dB -> -14.99% / 27.79 dB. Both 0.1 mm diagnostic-gap
controls change by <0.001 dB. The pure-glass result overcorrects; the
problem remains for competing distinct co-planar intersections. Need
object-aware hit event ordering and robust paired-interface handling,
not arbitrary substrate/glass material priority. Neither the original
geometry nor `on()` has been changed.

## Round 11 — restrict exact continuation to the transmissive source

The R10 scene-wide test (`FC_HAS_TRANSMISSION`) was too broad: opaque
BSDF scatters in a scene containing one glass material needlessly used exact
candidate enumeration. R11 retains the original, ray-side geometric-normal
origin offset for ordinary opaque and null/alpha paths. Only a *real BSDF
scatter on a material with nonzero physical transmission* can mark the exact
interior-triangle origin, regardless of whether that particular sample reflects
or refracts. The old barycentric edge guard remains. The test must use the
resolved material, not a scene-level `has_transmission` flag alone.

Metal uses one additional bit of the existing skip-primitive word to identify
which acceleration structure owns the source triangle. Only that AS requires
forced non-opaque candidate enumeration to reject the source; the other AS can
use hardware closest-hit. Preserve the strict nearest comparison and the
all-ones no-source sentinel; the remaining 30 bits hold the unique flattened
triangle index. The uncommon exact traversal is outlined to avoid incorporating
its entire live working set into the usual intersection helper. Both the
megakernel and wavefront use these semantics. CPU/OptiX should follow the
semantic rule, not copy the literal payload encoding; this is not a claim of
cross-backend numerical parity. A hardware-first/second-query-on-self-hit
variant gave byte-identical 2048-spp results in the four probes and turntable,
but did not consistently reduce time. It is not the shipped helper.

### Contact parity remains open

M4 Max, unchanged meshes, Cycles Metal raw 2048-spp references and frozen
R10 executable: R10 -> R11 base ROI on the 640x480 turntable
33.464 -> 33.288 dB, signed linear mean error +0.943% -> +1.340%; at 720p
33.437 -> 33.264 dB, +0.998% -> +1.391%. The four independent plate tests
(`bench/contact/`, 480x360): alpha contact +6.218% -> +5.629%; pure physical
contact -14.990% -> -13.875%; alpha 0.1mm gap -1.00603% -> -1.00603%; pure
0.1mm gap -0.16149% -> -0.16144%. Gap ROI PSNR changes <0.001 dB. This does
**not** clear either the four-probe +/-1% criterion or 35 dB; the geometry,
`on()`, texture, light, sampler, and material parameters were not modified.

Tested and rejected: exact continuation for sampled transmission lobes only;
reject a near-zero back-facing opaque hit on a reflected ray; carry exact
barycentrics through alpha null steps; weighted-vertex origin reconstruction;
and substitution of a relative glass/substrate IOR at an approximate paired
interface. For instance the back-facing-hit exclusion brought the turntable
back to +5.39% and pure contact to +20.45%; relative IOR without coordinated
interface/visibility bookkeeping yielded -38.37% in the pure-contact probe.
Do not implement a global zero-distance rejection, material priority, tuned
bias, or geometric displacement. Remaining work needs explicit, object-aware
paired interface events, consistent medium and reflection/transmission state,
and matching path and shadow visibility; distinguish actual duplicates from
neighboring distinct surfaces and verify genuine microscopic air gaps.

### Low-spp reconstruction and equal-quality animation

The additional exact-origin specular-guide experiment, local/full albedo
radiance demodulation and guide-correlated display detail restoration did not
improve the fixed convergence and q01/caustics gates together. Keep the
independent specular-chain guide and existing denoiser defaults; do not treat
albedo detail as measured transmitted radiance. Same-spp Cycles still has
crisper turntable wood grain and glass edges. The static q01 ROI PSNR against
raw Cycles at 12/32 spp stays 43.169/45.560 dB. The q02 fixed-reference PSNR
changes only -0.002/-0.001 dB, within one RGB8 level from R10.

Resident history is not a source of extra independent radiance samples merely
because the reprojected primary surface matches. R11 evaluated extra recursive
history and a nonrecursive two-frame estimator (store fresh-only radiance,
check prior and current variance with geometry/depth/normal/material/motion
rejection); the latter avoids stale accumulation but neither reached both
showcases' R8 12-spp quality at the 2x time target. Reduced global spp, expanded
history and alternate guide modes remain off by default. Preserve the R9
moving-transmission/caustic invalidation; a displaced caustic can invalidate
indirect transport even where primary surface motion is zero.

`NB_ANIM_GPU_POST=1` is a Metal-only, opt-in implementation of the existing
ordered temporal display filter plus exact AgX LUT tetrahedral lookup. It keeps
linear HDR history and guide/depth reprojection on a separate command queue,
uses the same 3x3 variance clamp, disocclusion tests, blend weight, gamut
matrix, log limits and sRGB transfer as the CPU code, and falls back to CPU
when Metal or the exact LUT is unavailable. It does not alter the radiance
estimator, guide samples, history eligibility, AgX reference LUT, exposure, or
sample count. A CPU/Metal test checks individual RGB8 channels within one
level through a static camera, moving camera, sky and disocclusion sequence.
Real video references are independent Cycles Metal raw 2048 spp at frames
0/30/60. The 12-spp option preserves measured showcase image quality but
this is **not** a verified 2x equal-quality default. Preserve the CPU default.
Do not mechanically port the Metal postprocess shader to CUDA; the semantic
shared reference is `temporal.rs` and `tonemap.rs`.

R11 does not replace the existing Metal adaptive convergence criterion while
the separately developed shared `adaptive.rs` and CUDA card validation are
pending. Integrate the reviewed common criterion after that tested revision
is available; do not silently apply the old low-spp threshold as an
alternative to the common policy.

## Round 12 — paired contact events and independently tested gates

Keep the original model, coincident `on()` placement and the true 0.1 mm
controls. Two explicit Metal paired-event experiments identified opposing faces
on different objects at the same geometric point using a floating-point
roundoff bound, not a transport-origin bias. (1) Order the air-boundary exit
before the opaque substrate hit; when transmission is sampled, visit its
partner at zero distance, while reflection remains on its incident side.
(2) Substitute a single glass-to-substrate event on exit, rather than creating
an artificial air interval. The second experiment did **not** implement the
full relative-IOR/medium stack and visibility contract.

Independent Cycles Metal 2048-spp raw reference, identical 480x360 plates and
640x480 turntable, signed scene-linear ROI bias / display PSNR:

| Case | R11 default | Ordered air pair | Direct medium pair |
|---|---:|---:|---:|
| Alpha contact | +5.629% / 30.086 dB | +26.526% / 25.543 dB | +20.763% / 23.440 dB |
| Pure glass contact | -13.875% / 27.116 dB | +21.279% / 26.632 dB | -34.480% / 19.778 dB |
| Turntable base | +1.340% / 33.288 dB | +5.704% / 30.491 dB | +9.083% / 27.516 dB |

Both 0.1 mm gap controls retained their R11 raw AOV values. Neither candidate
passes; **do not port either one** as a fix. The actual R11 rendering code
remains the default. In particular, a zero-distance partner event alone does
not define the scattering process. A robust implementation needs an ordered
hit pair independent of which coincident primitive was found first, incident
and outgoing medium state for both reflection and transmission, matched BSDF
and pdf relative to the incident medium, and consistent shadow/connection
visibility.

Independent reference diagnostic: Blender Cycles itself gives different
results for exactly coincident faces on CPU and Metal. On the pure physical
contact probe (same materials/camera/lights, no denoise, 2048 spp), Cycles CPU
linear ROI mean was 0.063526 vs 0.300172 on Cycles Metal (-78.84%, 9.15 dB).
Reversing object creation order in the prepared scene on Metal reproduced the
original ROI (RGB8 identical; mean difference <0.000001%). For alpha contact,
CPU mean was 0.184777 vs Metal 0.188921 (-2.19%, 25.16 dB); reversed Metal
mean matched within 0.000001%. These are empirical backend differences, not
an excuse to fit an epsilon, treat either device as uniquely physically
correct, or redefine the requested Metal reference. The real 0.1 mm gap
controls are consistent on CPU and Metal (signed ROI mean difference
-0.000125% for pure glass, +0.000331% for alpha), demonstrating that the
large discrepancy is specific to exactly coincident surfaces. Keep the fixed Metal
and NVIDIA targets explicitly labeled, and test real gap controls separately.

R12 also tested staged history: collect four independent current-frame
samples, validate a geometry/depth-reprojected prior candidate via current
albedo, normal and luminance variance, then accept prior sums or trace all
remaining current samples. At 640x480, 61-frame 12-spp runs, mean display
PSNR at f0/f30/f60 against independent Cycles 2048-spp renders was 39.857 dB
(R11 39.823) for robot and 34.384 dB (R11 34.856) for turntable. Robot time
was 2033.5 ms (R11 1833.1), turntable 5025.1 ms (R11 5667.8).
The protected moving caustics decoded movie matched the default byte for
byte. This does **not** meet the 2x equal-quality target; repeated history
validation from too few fresh samples can accept biased radiance. No default
policy change. Keep moving transmission invalidation.

A coherent specular-chain endpoint early-stop after eight nearly identical
albedo/normal samples was likewise rejected: q01 smooth inner ROI vs
same-spp Cycles 42.860/45.696 -> 42.501/45.078 dB at 12/32 spp, with caustics
reference PSNR 42.046/43.386 -> 41.899/43.323 dB. It did not consistently
improve warm Metal time; do not infer radiance convergence from stable guides.

A shared NVIDIA/Metal adaptive-sampling implementation is still pending the
separate NVIDIA on-card validation and integration. This round does not change
CUDA, the existing adaptive criterion, scene/material IR, AgX, or sampler.

## Round 13: coincident dielectric–opaque interface acceptance

This supersedes the earlier use of exactly coincident Cycles Metal output as
the ground truth. The intended boundary condition is the **positive air-gap
limit** of two otherwise unchanged surfaces. Keep the original model at exact
contact for the engine under test; do not change exported geometry, materials,
lighting, or camera to obtain a pass.

1. Render diagnostic variants with 10 µm (0.01 mm) and 1 µm (0.001 mm)
   separation, using independent Cycles CPU and Metal. Use the same frame,
   raw linear HDR, resolution, ≥2048 spp, no denoise/adaptive sampling.
2. Confirm the CPU/Metal and gap-to-gap values converge within sampling noise
   in both linear ROI means and display images before adopting a reference.
   If not converged, report this and increase convergence or investigate
   numerics; do not choose a convenient device or gap.
3. Compare the unchanged exactly-contact scene on each backend to this
   reference. Signed linear ROI bias must be within ±1%; CPU and GPU must
   also agree. Turntable base display PSNR target ≥35 dB. Report raw linear
   means, ROI definition, display transform and component-wise/visual results.
   Retain the independent 0.1 mm gap control; no regression accepted.
4. An implementation must respect scattering through the dielectric exit
   followed by the substrate event, with appropriate incident/outgoing
   medium state, Fresnel/TIR, source primitive exclusion, and connection /
   shadow visibility. A numeric proxy gap can diagnose origins and ordering,
   not establish a physical fix. Exact contact must be independent of
   primitive traversal order. Do not port failed offset/medium experiments
   as defaults.

The revised acceptance rule applies to CPU, Metal and the independent
CUDA/OptiX backend. It does not authorize any CUDA source change in this round.

### Ordered contact-event implementation (CPU / Metal)

The shared host code `contact_pair.rs` finds opposing planes of *distinct*
objects (dielectric and opaque), using an AABB broad phase and an error
bound on the floating-point plane representation. A near but noncoincident
surface is **not** a paired event. Exact pair candidates still require a
point inside the partner triangle; a broad-phase AABB overlap is not proof
of contact. Do not translate vertices, alter `on()`, or blend material
parameters. Material IR, AgX, light sampling and geometry export are unchanged.

- If the closest-hit tie selects the substrate while crossing out of a
  dielectric, first select the validated dielectric face and evaluate its
  usual glass BSDF in the incident/outgoing geometric half-spaces.
- After scattering out of that face, visit the partner at zero distance on
  the same ray, with its own material, geometric/shading normal, and normal
  bounce/visibility rules. Reflection and TIR into the original half-space
  must **not** visit the partner. Apply the same ordering for a null alpha
  event. Exclude the source primitive; nonpaired near continuations retain
  the ordinary source exclusion. Neither the shadow-ray BSDF nor emission
  is replaced by an artificial opacity.
- If the substrate scatters back toward the coincident dielectric, the
  dielectric is the next entry event instead of skipping the air-gap limit.
- Metal stores candidate flags and compact partner indices in unused
  triangle padding (or a conservative barycentric extent for many partners).
  Only a validated coincident candidate uses the point probe; strict
  interior hits can be resolved by direct barycentric projection. Ordinary
  opaque hits retain hardware nearest intersection. The resident metadata
  cache is invalidated if modified geometry can reach a dielectric, moves
  a dielectric, or changes the origin error scale.

Scope: dielectric–opaque opposite faces, not a general nested dielectric
priority/volume solver. Guide AOVs are not yet a complete contact-aware
specular-chain estimator. No CUDA files changed. The independently rendered
10/1 µm CPU/Metal references and contact controls are in this machine's
round13 report. Port the ordering/half-space semantics, not the Metal
padding ABI or any empirical offset: validate against the same microgap
reference on the target device before enabling. The exact-contact result
must be independent of the BVH tie. Report convergence and low-spp separately.

### Adaptive sampling

The user-requested Metal port takes the shared `adaptive.rs` convergence
rule tested by the NVIDIA workstream (9300918) as the source of truth.
For still images the CPU and Metal now agree on the user parameters:
noise threshold 0.01 by default for denoised stills (internal criterion
threshold = user value × 5); the automatic minimum is
`max(4, ceil(16 / threshold^0.3))`, and checks occur on aligned 16-sample
boundaries. The first check at the default threshold is after 80 spp.
Exact raw/fixed-spp reference renders remain fixed by default.
`NB_ADAPTIVE=off` or a numeric zero (including `0.0`) disables it.
`NB_ADAPTIVE=auto` selects the automatic threshold. Positive values set
the user threshold and
`NB_ADAPTIVE_MIN` overrides the minimum. Low sample counts below the first
check are fixed sample count (including 12/32 spp).

Both backends accumulate total RGB and the half-sum of Sobol sample
indices for which `popcount(index & 0xaaaaaaaa) & 1` is nonzero.
The per-pixel error is `Σ|sum - 2*half| / n / (1e-4 + sqrt(Σsum/n))`.
A pixel can stop only if it and its available 8 neighbours converge.
A stopped pixel stays stopped; normalize all sums by that pixel's actual
sample count. Metal wavefront raygen checks the active mask before
generating rays, then compacts the live path queue; the megakernel
specializes away the half-sum buffers when disabled. Metal uses two GPU
kernels for the convergence and neighbourhood passes at the shared
checkpoints. The current implementation does **not** claim the dedicated
compacted pixel-list dispatch of the separate CUDA backend. Existing
explicit animation-variance experimentation remains opt-in; do not infer
radiance convergence from stable guide AOVs or use the still criterion
as a temporal reuse acceptance test.

R13 measured on MacBook M4 Max with Cycles 5.2.3 RC, 2048 spp raw:
across the physical/alpha plates and turntable, the 10 µm/1 µm reference
means on CPU and Metal differ by at most 0.0063% (fixed ROIs).
Against the new reference at 2048 spp, physical contact bias went
from -59.02% to -0.164%; alpha went from -49.83% to -1.039%
(8192-spp Metal vs 8192-spp microgap: -0.990%, 44.52 dB).
Turntable base improved from 23.08 to 34.92 dB (8192 spp: 37.65 dB;
residual linear bias -3.79%). The CPU prototype implementing the same
event order agrees with Metal to within 0.006% of ROI means at 2048 spp.
The 0.1 mm controls have byte-identical fixed-spp Metal AOVs to R12;
the alpha gap still has its prior -1.006% mean difference. Do not
interpret these fixed probes as full nested-media parity.

The two-stage host scan avoids near-SAT classification in Metal when
there is no exact pair. The final scan's raw and guide AOVs are byte-identical
to the pre-scan candidate across 11 contact/gap/low-spp checks. Static q01
and static/moving caustics match the R12 display outputs exactly. The
moving-caustics CPU contact/update stage dropped from 2082 to 1049 ms
across 61 frames; traversal cost on the actual paired scene remains a
shortfall. Turntable base at 12/32 spp is 31.49/33.04 dB relative to the
2048-spp microgap, below Cycles' 32.59/34.18 dB. The experimental
paired-specular auxiliary guide (31.43/33.38 dB) and alternate denoise
modes did not satisfy both thresholds, so they are not the default.

At fixed 256-spp maximum and user noise threshold 0.01 the Metal and
CPU adaptive active masks track closely (240-spp checkpoint: turntable
82.0/82.1%, q01 73.6/73.7%, caustics 70.9/70.9%, flange 80.8/80.8%).
Against independent 1024-spp fixed renders, Metal raw full-image PSNR
loss vs 256 fixed is at most 0.046 dB across these four fixtures.
CPU/Metal adaptive display parity is 51.6–69.6 dB. The Metal checkpoint
dispatch overhead can exceed the saved work in a small or cold render;
this is a rule-parity port, not a universal speed claim. Fixed 12/32 spp
and resident animation do not turn on this still sampling rule.

## Round 14 — shared light importance sampling, bounce parity, deterministic guides, and equal-quality 2× animation

These four algorithm updates are implemented on CPU and Metal (where
applicable) and define the shared contract for the separate CUDA/OptiX
branch (`feat/nvidia-gpu`). No CUDA files are modified in this round;
AgX tone mapping, material IR, and scene geometry remain unchanged.

### 1. Position-aware local irradiance light importance sampling (CPU + Metal; port to CUDA)

Previously all backends sampled lights from a single scene-wide global
power CDF (`sel_cdf`/`sel_pdf`), wasting direct-lighting samples on
distant or back-facing studio lights and leaving raw caustic noise ~1.2 dB
higher than Cycles. Both CPU (`pathtracer.rs::light_local_weight` /
`select_light` / `light_sel_pdf`) and Metal (`metal_pt.metal`) now compute
per-hit local irradiance weights in consistent `[W/m²]` units whenever
`total_lights <= MAX_LOCAL_LIGHTS` (`16`), falling back to the global
power CDF for scenes with >16 lights:

* **Rect light**: if `dot(p - c, n) <= 0` return `0`; otherwise
  `w = max(lum(Le), 1e-8) * area * max(dot(p - c, n) / sqrt(|c - p|² + 1e-12), 0.05) / max(|c - p|², 0.25 * area)`.
* **Point / Spot light**: `d² = max(|lp - p|², max(r², 1e-4))`,
  `intensity = max(lum(Le), 1e-8) * (r > 0 ? π r² : 1)`. For a spotlight,
  expand the cone angle by the disk angular radius `sin_e = min(r / d, 1)`
  (`cos_eff = min(cos_i * cos_e + sin_i * sin_e, 1)`) before evaluating
  the smoothstep/hard spot falloff `att` so nonzero-radius spotlights never
  produce zero PDF where NEE can still hit the disk. `w = intensity * att / d²`.
* **Sun light**: `w = max(lum(Le), 1e-8)`.
* **Environment**: `w = 0.25 * env_power` (matching hemisphere irradiance).
* **Mesh emitters**: `d = max(|mesh_center - p| - mesh_radius, max(mesh_radius, 0.25))`,
  `w = mesh_power / (4 π d²)`.
* **Selection PDF**: let `sum_w` be the sum of positive weights and `n_pos`
  the count of lights with `w > 0`. Mix with `LIGHT_MIX_FLOOR = 0.02`:
  `p_sel(i) = (1 - 0.02) * (w_i / sum_w) + 0.02 / n_pos` (zero if `w_i == 0`).
* **MIS consistency**: when a BSDF ray hits a rect light, mesh light, or
  environment, evaluate `light_sel_pdf(mis_origin, idx)` at the preserved
  last non-null scatter point `mis_origin = hit_pos - ray_dir * mis_distance`
  (preserving the Round 10 alpha-passthrough MIS contract).

Measured on `q02_caustics.hb` (640×480, 128 spp raw, no denoise):
R13 `35.608 dB` full / `31.374 dB` caustic ROI → R14 **`36.475 dB` full /
`32.491 dB` caustic ROI** (vs Cycles same-engine `36.257 / 32.265 dB`;
cross-engine caustic ROI vs Cycles 2048 raw improved `+1.25 dB`).
CPU/Metal 128-spp raw parity: `66.769 dB`.

### 2. Transparent bounce limit parity (`n_transp > MAX_TRANSPARENT`) (CPU + Metal; port to CUDA)

`MAX_TRANSPARENT = 8` matches Cycles' `transparent_max_bounces = 8`.
Previously both CPU and Metal terminated on `n_transp >= MAX_TRANSPARENT`
(allowing only 7 crossings). Fixing this off-by-one to `n_transp > MAX_TRANSPARENT`
on both CPU and Metal eliminates the residual `-3.79%` darkening on the
alpha-glass turntable base: at 2048 spp raw vs the Cycles 10 µm microgap
reference, turntable base ROI improves from `34.92 dB` (`-3.79%` bias) to
**`36.804 dB` (`-0.774%` bias)**, while all four `bench/contact/` probes
stay within `±1%` (`physical-contact -0.153%`, `physical-gap -0.161%`,
`alpha-gap -0.989%`, `alpha-contact -0.973%` at 8192 spp).

### 3. Contact-aware deterministic expected-value splitting `specular_guide` (CPU + Metal; port to CUDA)

Stochastic coin-flip alpha/Fresnel decisions in `specular_guide` produced
speckled denoiser guide AOVs on low-spp glass, causing OIDN/Metal-NN to blur
refracted wood grain. Both CPU (`pathtracer.rs::specular_guide`) and Metal
(`metal_pt.metal::specular_guide`) now use deterministic expected-value
splitting with a compact explicit branch stack (`stack[6]`, total ray
budget `32` per guide sample, alpha/reflection/transmission throughput
cutoffs `0.02 / 0.01 / 0.015`, max depth `12`):

* At every alpha-blended or ideal dielectric interface, push the
  alpha-passthrough or Fresnel reflection branch onto `stack` and follow
  the refracted/surface branch directly, accumulating exact probability-
  weighted albedo and normal AOVs with zero Monte Carlo branching variance.
* Use contact-aware `guide_hit` (`paired_boundary_fast` + exact source
  exclusion) so dielectric–opaque contacts see the true underlying
  substrate albedo/normal rather than dropping contact hits.
* Clamp rect-light, environment, and emissive guide contributions to `4.0`
  per branch before weighted averaging (preserving HDR Fresnel highlights
  without blowing out denoiser AOVs).
* Guide sample count: `2` for opaque mirrors and alpha-blended glass
  (using 2-lane SIMD compaction on Metal), `8` for pure opaque-alpha
  transmission (`q01`/`q02`).

Measured on turntable base ROI (640×480, default denoised, vs Cycles 10 µm
2048 raw): R13 `31.485 / 33.044 dB` → R14 **`32.655 / 34.374 dB`** at
12 / 32 spp (beating same-spp Cycles `32.591 / 34.183 dB`); `q01`
`43.712 / 45.900 dB`; `q02` `43.769 / 45.183 dB` (full).

### 4. Fast hardware contact traversal & equal-quality 2× animation (Metal default; semantic contract for CUDA)

* **Fast contact traversal**: split wavefront traversal into pure-hardware
  `wf_intersect` (zero `intersection_query` in registers) with inline
  analytical `paired_boundary_fast` reading a clean `uint` partner table
  (`b_partners`), a single hardware self-hit retry (`h.distance + 5e-7`
  for `h.distance < 1e-5`), and spill to `wf_intersect_exact` only for
  unresolvable grazing self-hits or `>255`-partner overflow triangles
  (skipped on `step == 0`). Eliminated serial prep dispatches via
  load-guarded `atomic_fetch_max`; added an 8×8×8 occupancy bitset to
  `ContactCache` (`233 ms → 13 ms` CPU update across 61 frames); VRAM-scaled
  wavefront batch up to `3.7M` paths (`batch = 12` at 640×480 on ≥16 GB
  GPUs, clamping to `1.31M` on 8 GB GPUs). Isolated traversal on turntable
  dropped `22.69 ms (R13) → 10.19 ms (R14)` (faster than R9's `11.46 ms`).
* **Stratified temporal radiance reuse + zero-copy GPU postprocess**
  (default for resident denoised animations when `moving_transmission` is
  false, no shutter substeps, no volumetrics, and untextured):
  1. Pass 1 traces coherent base samples (`2` spp opaque, `4` spp glass).
  2. Pass 2 (`history_merge`) computes 3×3 neighborhood mean/sigma and
     reprojects prior-frame **radiance only** via 4-tap geometry-aware
     bilinear filtering (`acc_a`/`acc_n` remain 100% current-frame so
     textures and edges never blur), rejecting disocclusions, normal/depth
     mismatches, high-frequency albedo gradients (`cam_moved &&
     maxc(amax - amin) > 0.03`), and linear-space variance outliers
     (`2.4 * sig + 0.05 * max(m1, 0.005) + 0.002`), compacting rejected
     pixels into an indirect refinement list.
  3. Pass 3 refines only rejected pixels in 2D parallel `(tgs, refine_spp, 1)`
     up to the full requested spp, then stores current-frame mean radiance
     for the next frame.
  4. **Double-IIR lag prevention**: when `history_merge` is active, set
     the post-denoise temporal display blend weight to `POST_HIST_WEIGHT = 0.50`
     (instead of `0.75`) to prevent stacked IIR shadow lag.
  5. **Zero-copy GPU postprocess**: `post_frame_gpu` (precompiled
     `metal_post.metallib`) chains directly onto `metal_nn`'s command
     buffer and streams `rgba8` straight to `ffmpeg` (`CPU readback = 0 ms`).
  6. **Moving caustics protection**: whenever any dirty geometry contains a
     transmissive material (`moving_transmission = true`), temporal reuse
     is disabled automatically (`q02-moving.nb` improves `37.337 → 37.752 dB`
     and runs 15% faster).

Steady-state 3-round Latin-square interleaved benchmark on MacBook M4 Max
(640×480, 12 spp, 61 frames):
- Warm Turntable single-frame: R9 `83.8 ms`, R13 `90.3 ms`, R14 **`78.3 ms`** (`-6.6%` vs R9).
- Robot 61f: R9 `2026.5 ms` (`39.823 dB`), R14 **`1015.1 ms` (`2.00×`, `39.856 dB`)**.
- Turntable 61f: R9 `5404.1 ms` (`33.243 dB`), R13 `6180.6 ms` (`34.883 dB`),
  R14 **`2399.5 ms` (`2.25×` vs R9, `34.889 dB`)**.

### R15 native bpy opaque Principled specular level

For opaque dielectric Principled inputs, `Specular IOR Level` scales the normal-incidence
reflectance by `2 * level` (default 0.5). The native bpy capture maps that reflectance
`F0 = ((ior - 1) / (ior + 1))^2 * 2 * level` to the equivalent reflective IOR
`(1 + sqrt(F0)) / (1 - sqrt(F0))` in the shared IR. This preserves the existing default
and all backends use the same IOR; the Blender material's angular behavior is approximated
by the native dielectric model. Non-default level with transmission is deliberately
unsupported (rather than changing refracted directions). Nonstandard shader graphs also
continue to fall back; only one directly linked Principled BSDF and Material Output are supported.

## Adaptive sampling (shared criterion: CPU, CUDA; Metal to port)

`crates/neoblender-render/src/adaptive.rs` is the single definition, following
Cycles (`film_adaptive_sampling_convergence_check`, `filter_x`/`filter_y`,
`AdaptiveSampling`, `sample_is_class_A`). The CPU path tracer calls it
directly; device code implements the same expressions and takes `threshold`,
`min_samples` and `step` from `Adaptive`. It replaces the earlier per-pixel
luminance-variance rule (`NB_ADAPTIVE=0.015`, minimum 4–8 samples), which
stopped glass/caustic pixels whose rare bright path had not been sampled yet
(small sample variance, then a firefly or missing caustic). The CUDA backend no
longer uses that rule; Metal still does until ported.

* Per pixel keep the full radiance sum `I`, the class-A sum `H`
  (`popcount(sample & 0xaaaaaaaa) & 1`, two of every aligned four sample
  indices, each half stratified) and the sample count `n` (`acc_a.w`).
* Error `Σ_rgb |I − 2H| / n / (1e-4 + sqrt(Σ_rgb I / n))`, scene-linear before
  exposure/display. Converged when below `threshold` = user noise threshold × 5.
* Neighbourhood rule: a pixel stops only when it and its 8 neighbours converged
  (Cycles' horizontal then vertical passes = 3×3 box). A stopped pixel never
  resumes; pixels unconverged only because of a neighbour are re-checked later.
* Parameters: noise threshold default 0.01 (Blender default; `auto` =
  `max(0.001, 1/spp)`), minimum samples `ceil(16 / threshold^0.3)` (0.1 → 32,
  0.01 → 64, 0.001 → 128) unless `NB_ADAPTIVE_MIN`, checks after
  `((min + 1) | (step − 1)) + 1` samples and then every `step` = 16. Below the
  first check nothing changes, so preview/medium sample counts render as before.
* Default: on for denoised stills, off for raw renders (`--no-denoise`
  references and parity measurements keep uniform noise). `NB_ADAPTIVE=off`
  disables, `NB_ADAPTIVE=<threshold>` sets the noise threshold. Animation
  sequences keep fixed samples (the Metal `NB_ANIM_ADAPTIVE` experiment is
  separate).
* Normalize every buffer (radiance, AOVs, depth) by the pixel's own `n`, never
  by the requested spp. A stopped pixel keeps the samples it has; its sample
  indices are the same Sobol indices a fixed-spp render uses.
* CUDA: `nb_adapt_check` (own error) and `nb_adapt_dilate` (3×3 rule + warp
  aggregated compaction of the pixels that keep sampling) run at each check;
  the next batches trace only the compacted list (path id = sample × active +
  slot) with as many samples per launch as the path buffers hold, so a nearly
  converged image does not launch idle threads. One host wait per check reads
  the active count.
* Metal port (Codex): same `acc_h`-style class-A buffer, check/dilate kernels and
  compacted active list; keep `NB_GUIDE_*` and resident-animation paths
  unchanged. CPU and CUDA parity tests compare adaptive renders by PSNR (stop
  decisions near the threshold can differ by float rounding).

## Round 16 — environment selection weight, display temporal filter (shared; CUDA inherits)

### 1. Environment local light-selection weight ×2 (CPU, Metal; CUDA via `LightSet`)

`LightSet::env_irrad`, the environment's weight in the R14 local light selection, is now
`ENV_LOCAL_WEIGHT_SCALE (2) * 0.25 * env.power()`. The global fallback CDF (>16 lights) keeps the unscaled
irradiance. Only selection probabilities change: `select_light` and `light_sel_pdf` read the same weight, so
MIS stays consistent and converged images are unchanged. Every backend that copies `ls.env_irrad` into its
constants (Metal `Params::light_irrad.x`, CUDA `env_irrad`) picks it up with no kernel change; re-run the
CPU/GPU raw parity tests on the card.

Why: the environment is also found by BSDF sampling, but with per-hit irradiance weights it lost too much
selection probability to nearby rect lights / the sun. Raw (no denoiser) PSNR against each scene's own
4096-spp image, 640x360, CPU, mean of 3 seeds, 16 / 64 spp (×1 → ×2):

| scene | 16 spp | 64 spp |
|---|---:|---:|
| 01 flange | 34.37 → 35.09 | 41.20 → 41.81 |
| 04 pavilion | 32.69 → 32.91 | 39.19 → 39.41 |
| 03 robot | 34.57 → 35.18 | 41.49 → 42.06 |
| q01 glass | 27.29 → 27.61 | 33.66 → 33.90 |
| 02 turntable | 25.49 → 25.73 | 31.46 → 31.63 |
| q02 caustics | 25.46 → 25.56 | 31.97 → 31.96 |

Seed spread ≤0.05 dB. ×4 helps the flange further but costs the pavilion 0.1 dB; ×0.5 and below lose
0.5–2 dB everywhere. For reference, Cycles Metal raw at 64 spp on the same plates (own 4096-spp
references): flange 42.47, pavilion 38.94, turntable 31.35 dB, so the flange is still ~0.7 dB behind Cycles
per sample while the pavilion and turntable are ahead.

### 2. Display temporal filter: Catmull-Rom history, tighter clamp (shared semantic reference `temporal.rs`)

Under a moving camera the reprojected history was resampled bilinearly every frame, which low-passes it a
little more each frame (soft glass edges, smeared refracted texture). Now: 4x4 Catmull-Rom resampling of the
history, clamped to the min/max of its four nearest texels (no overshoot); the neighbourhood clamp band is
`1.0 * sigma + 0.02 * |mean| + 0.004` (was `1.25 * sigma + 0.06 * |mean| + 0.008`). Same expression order in
`temporal.rs::history_catmull_rom` and `metal_post.metal::history_cr` (GPU/CPU post parity test passes).
Static-camera history is unchanged apart from the clamp band. Shimmer larger than ~2% of the mean between
frames is now treated as real change (less lag and ghosting); measured frame-to-frame flicker on q02-moving /
robot rose 3.6% / 1.5%.

Same Mac, 61 frames, 640x480, 12 spp, PSNR mean of f0/30/60 vs Cycles 2048: turntable 35.316 → 35.421 dB
(same time), q02-moving 39.453 → 40.337 dB, robot 42.233 → 42.259 dB.

### 3. Metal-only, opt-in

`NB_ANIM_REFINE_GLASS=n`: in the resident animation history pass, primary-visible transmissive pixels refine
with their own sample count (the refine queue entry carries the count in its top 8 bits). Default = the
existing count, byte-identical output. Turntable: n=3 gives +0.27 dB at +21% time; not a default.

### 4. CPU-only material features from the R16 bpy lane (GPU backends must decline)

`Material.anisotropic` (Principled anisotropy, Cycles' GGX aspect `sqrt(1 - 0.9 * a)` with the tangent from
the object-space direction Blender uses) and `Material.graph` (Noise → Map Range / Bump roughness and bump
graphs evaluated with Cycles' formulas) are implemented only in the CPU path tracer (`pathtracer.rs`). Metal
returns an error for scenes containing either, so the caller falls back to the CPU tracer (stills and
animation). The CUDA backend must do the same until it ports them: a scene with `anisotropic > 0` or
`graph.is_some()` must not render on the GPU with the features ignored. With `anisotropic == 0` and no graph,
CPU and Metal output is byte-identical to before (flange, turntable checked). `Camera.up_keys` (rolled /
straight-down animated cameras) is resolved in the shared `resolve_camera`, so every backend gets it.

## Dielectric specular layering carries the multiscatter darkening (CPU, CUDA, Metal)

Cycles' Principled BSDF (Multiscatter GGX) sets up the dielectric specular
closure with `microfacet_ggx_preserve_energy`, which multiplies the closure
weight and sample weight by the multi-bounce Fresnel darkening
`em / energy_scale`, and then layers the base under
`closure_layer_albedo = sc->weight * albedo_estimate`. The base therefore loses
`albedo * em * E`, not `albedo`:

* `E, E_avg = ggx_E(alpha0, mu)`, `Fss = fresnel_dielectric_Fss(ior)`,
  `Fms = Fss * E_avg / (1 - Fss * (1 - E_avg))`, `em = 1 + Fms * (1 - E) / E`
  (the existing energy multiplier), `layer = albedo * em * E`
  (= `albedo * (E + Fms * (1 - E))`).
* Specular lobe: eval weight `w * em` (unchanged), sample weight
  `avg(w) * layer`, AOV / guide albedo `w * layer`; base below:
  `w *= 1 - layer`. Coat keeps the bare estimate (`bsdf_coat_setup` layers with
  `bsdf_microfacet_estimate_albedo` only); metal and glass are not layered.
* Effect: rough dielectric bases no longer come out dark. Direct light on a
  white roughness-1 base vs Cycles: −2.43% → −0.09%; roughness 0.7 −1.17% →
  +0.13%. Filter glossy turns smooth surfaces rough on indirect paths, so this
  also moves smooth scenes: `bench/contact/alpha-gap` −0.98% → −0.73% (Cycles
  with `blur_glossy = 0` and NeoBlender without filter glossy agree to +0.02%
  there, so the rest is still filter-glossy related).
* Measured on RTX PRO 6000 (CPU == NVIDIA bit for bit, 0.000% bias):
  bench/contact alpha-contact −1.011% → −0.765%, alpha-gap −0.978% → −0.732%,
  physical −0.153% → −0.111%; turntable vs the 10 µm microgap reference
  49.52 → 49.81 dB, contact-region bias −0.70% → −0.39%; converged look
  difference vs Cycles 16384 spp: glass 47.3 → 49.3, caustics 45.3 → 47.8,
  robot 49.9 → 53.1, flange 51.5 → 53.3, pavilion 49.5 → 52.4 dB.
* Metal: ported (`metal_pt.metal` `build_closure` and the guide closure); the
  macOS Metal-vs-CPU parity tests pass.
* Code: `pathtracer.rs` `build_closure` (also used by the CPU guides),
  `cuda/nb_device.h` `build_closure` and `build_guide_closure`,
  `metal_pt.metal` `build_closure` and the guide closure.
* Rough glass: see the next section.

## Rough glass: Cycles' refraction eval and constant worlds (CPU, CUDA, Metal)

Rough glass came out darker than Cycles under lights (roughness 0.7: −7.7% on
`bench/contact/physical-gap`, −21% for a glass box lit by one area light) while
a lossless rough-glass box in a constant world matched. NeoBlender's GGX glass
sampling and eval are self-consistent (sampled direction histogram vs pdf,
E[f/pdf] vs ∫f), and with clamping off its light-sampling-only, BSDF-only and
MIS renders agree. The difference is in what Cycles 5.3 evaluates:

* `bsdf_microfacet_eval` neither orients H nor rejects refraction pairs no
  microfacet can produce (`cos_HI <= 0` or `cos_HO` on the wrong side; its own
  TODO), and its dielectric Fresnel takes `|cos|`. BSDF sampling never yields
  such pairs; light sampling does, and with a small light (light pdf ≫ BSDF
  pdf) the MIS weight is ~1, so they add real light. Rule: evaluate the glass
  lobe like Cycles — `H = normalize(−(eta·wo + wi))` (transmission) or
  `normalize(wi + wo)`, no flip, no validity test, `F = fresnel(|dot(H, wi)|,
  eta)`, D and Smith Λ on squared cosines, `common` with `|cos_HI·cos_HO|`.
* With a constant world, Cycles' automatic world sampling does not light-sample
  the background (setting the world's sampling method to None gives
  bit-identical renders), so those pairs get no light-sampling weight there.
  Rule: a constant world (`EnvPreset::Solid` without an HDRI) is not a
  light-selection entry; its light arrives through BSDF-sampled rays with MIS
  weight 1. Without this second rule the first adds 15–23% to rough glass in a
  constant world.
* Measured (CPU == NVIDIA): constant-world furnace, roughness 0.02 / 0.3 / 0.7
  / 1.0: +0.00 / −0.45 / −0.72 / −0.44% vs Cycles (unchanged); roughness-0.7
  glass on the plinth: −7.7% → +1.7% (lights + world), +0.4% (world only),
  +1.5% (one area light); glass box under one area light −21.4% → −1.0%;
  bench/contact alpha-contact −0.765% → +0.118%, physical-contact −0.111% →
  +0.388%, alpha-gap +0.152%, physical-gap +0.390%.
* Code: `pathtracer.rs` `eval_lobe` (Glass) and `build_lights`,
  `cuda/nb_device.h` `eval_slot` (glass branch; the light list is packed from Rust),
  `metal_pt.metal` `eval_lobe` (glass branch; Metal also takes the light list and
  `env_entry` from Rust, so the constant-world rule needs no kernel change).


## Imported assets: glTF / OBJ materials and textures (shared IR; no device code)

`load()` imports glTF (`.glb`, `.gltf`) and OBJ + MTL materials into the existing `Material` /
`MaterialMaps` IR (`crates/neoblender-export/src/gltf_import.rs`, `obj_stl.rs`), so CPU, Metal and CUDA
render them through the image-map path they already share. The conventions that matter for parity with
Blender's own importers + Cycles:

- **UVs and orientation.** glTF UVs are stored as they are (v down from the image's first row,
  `flip_y = false`); OBJ UVs are v up (`flip_y = true`). `KHR_texture_transform` becomes the column-major
  `ImageMap.transform` `T(offset) R(rotation) S(scale)`; the GLB exporter folds a `flip_y` map back into it.
- **Normal maps.** glTF's green axis points up the image. NeoBlender's tangent frame follows `+dP/dv` of the
  map UV (image down for glTF UVs), so glTF maps get `normal_scale = [s, -s]` (three.js does the same for glTF
  without tangents); OBJ maps keep `[s, s]`. Tangents are per triangle from the UVs (no MikkTSpace).
- **Occlusion** is imported (`MaterialMaps.ao_indirect_only`) and written back on export, but not applied:
  glTF occlusion scales indirect light only, which the path tracer computes, and Blender's importer leaves it
  unconnected as well. three.js captures keep the old albedo modulation.
- **Normals.** Authored vertex normals (`TriMesh::source_normals`) are the corner normals (CPU/GPU packing in
  `bvh.rs`), custom split normals in the `.blend`, and the exported glTF normals; no angle rule.
- **Image decoding.** PNG and JPEG (baseline / progressive), detected from the bytes. WebP, KTX2/Basis, DDS,
  AVIF, TGA, EXR textures are reported and fall back to the material factors.
- **MTL factors.** An explicit `Pm` or `Pr` scales its map, including zero. A valid `map_Pm` with
  no `Pm`, or `map_Pr` with neither `Pr` nor `Ns`, has a multiplier of one. Missing images fall
  back to the usual scalar defaults.
- **GLB channel packing.** A separate opacity map contributes its green channel times base alpha.
  Roughness comes from green and metallic from blue. An unbound scalar channel is white. Scalar
  factors remain in the material. An existing sRGB base map without separate opacity and a shared
  linear metallic-roughness image keep their encoded bytes. New combinations use RGBA8 PNG.
  Both inputs must share UV set, transform, wrap modes and filter. Opposite vertical flips are
  handled during packing. Different image sizes are sampled at texel centers on the larger width
  and height, with RGB converted to linear before interpolation. Interpolation of two multiplied
  opacity sources and resampling can differ between texels. The packing limit is 67,108,864 texels
  per source and output. An incompatible pair keeps the base or roughness map and reports the
  omitted channel. Native CLI and MCP read-back check packed pixels, cutoffs and blending.
- **Known difference.** Cycles interpolates 8-bit sRGB textures in sRGB and converts afterwards
  (`svm_image_texture`, `NODE_IMAGE_COMPRESS_AS_SRGB`); NeoBlender converts texels to linear first (what
  WebGL does). High-contrast texture edges are slightly brighter in NeoBlender; on the DamagedHelmet the
  low-pass bias is ≤ 8/255 at the emissive HUD lines and ~0 elsewhere.

Measured (800×600, 4096 spp, no denoiser, HDRI `studio_small_09`, Metal vs Cycles Metal): DamagedHelmet
46.5 dB (Cycles seed-to-seed 52.3 dB), Poly Haven apple `.gltf` with a 90° HDRI rotation 52.1 dB (59.7 dB).
Cycles on Blender's own glTF import vs Cycles on NeoBlender's `.blend` export: 67.3 / 78.4 dB at 1024 spp.
