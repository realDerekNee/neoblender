# PBR path-tracer backend parity

The IR, material interpretation, light-path rules and reference scenes are
backend-independent. CPU and Metal are implemented separately today; any future
CUDA/OptiX backend must preserve the same estimator, not just reuse scene
geometry. A backend-specific optimization must be compared against the same
scene, frame, seed, sample budget, view transform and raw (non-denoised)
linear radiance before measuring a denoiser or frame-time change.

## GGX near-delta numerical contract

The perceptual material roughness (r\) maps to GGX alpha (r^2\). For the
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
