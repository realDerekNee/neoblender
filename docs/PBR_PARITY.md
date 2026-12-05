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
  not yet implemented. The native image-map path is CPU-only for now, and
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
