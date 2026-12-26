# CPU and Web review of the Metal integration

The comparison starts at `9ef956ac`. The imported line ends at
`e2d23cf8` and the original integration base was `5b630723`. This is
a source audit. The acceptance check compares each candidate output to
a fresh build of its actual main base on the **same** platform.
A CPU image and a WebAssembly image need not match each other.

## Shading decisions

The GPU branch changed the CPU equations in `c7b93ae4` relative to
the fork. Main already has the same correction in `a2a34aa9` and
`36fcf8f1`. The branch calls the original squared roughness
`guide_alpha`, main calls it `intrinsic`. In both, Filter Glossy
broadens the sampling lobe and PDF. The following choices preserve
main's calculations and evaluation order.

| Affected quantity | Choice in the candidate |
| --- | --- |
| Coat exit attenuation | Use intrinsic coat roughness, retaining the shared outgoing lookup. |
| Specular exit and light trapped beneath a coat | Use the intrinsic widths of both layers in the reflection lookup and `coat::loss`. |
| Mean exit transmission | Keep `layer_mean::transmission`, keyed by intrinsic widths. Its 16 cosine-weighted directions have a scalar reference test. |
| Diffuse, specular and metal residual energy | Keep main's intrinsic cutoff and incident/outgoing energy reuse. Diffuse has no missing-energy lobe. |
| Glass reflection loss | Use the intrinsic width and the existing unit-IOR exception. |
| Glass transmission gain | Use the intrinsic width with the existing outside-direction cosine and relative IOR. |
| Isotropic metal gain | Preserve main's paired `conductor::gains` lookup in both directions at the intrinsic width. |

The regression cases are `glossy_filter_keeps_intrinsic_layer_energy`,
`packed_directions_match_scalar_lookups_bit_for_bit` and
`cycles_directional_bsdf`. The last one exercises the directional
material mode. These are internal checks. None establishes a new
Blender 5.3 image comparison. There is no competing default CPU
shading formula to select between the two tips here.

## Other shared paths

* **Startup tables.** Keep main's `lazy_table`, `microfacet`, `coat`
  and `conductor` files. The reentrant Rayon fix from `05a01bc9` is
  already present as `162dd7a6`. Main also validates persistent caches.
  The first builder publishes after the parallel calculation completes.
* **Adaptive sampling.** Extract `Adaptive::resolve` so Metal can report
  the UI target even when the cap precedes the first check. Keep main's
  handling of an explicit zero, saturated counts and region margins.
  At threshold 0.01 and automatic minimum, the minimum is 64 and the
  first check is at 80. The [Cycles policy](https://github.com/realDerekNee/neoblender/blob/bench/gpu-review-72/bench/integrated/cycles_policy.py)
  verifies the Blender 5.3 threshold and the enabled layers at runtime.
* **Contacts.** Keep CPU's ordered BVH partner search. The opaque
  same-facing overlap marker is only consumed by Metal. The optional
  `NB_STILL_NESTED_FACES=1` triangulation applies to the flattened GPU
  copy and can affect a subsequent fallback. It is off by default.
* **Denoising.** `NB_STILL_GUIDED_CHROMA=1` can change full-frame,
  non-transmissive high-quality OIDN stills, including CPU. Keep it off
  by default. The optional exact-guide cache is Metal-only and compares
  both guides. The Web OIDN stub stays unavailable. Raw variance and
  direct beam passes come from Metal only. Retain the noisy input for
  glass detail or volume refinement and add the beam before bloom.
* **Sampling requests.** Auto uses CPU for extra glass samples.
  Explicit GPU requests through the fallible film API reject extra glass
  samples and transparent/contact film. The legacy infallible API can
  still warn and trace the requested extra paths on CPU.
* **Optics.** Animation's GPU camera uses the same projection and lens
  resolution as the CPU still. The evaluated lens, focus and f-stop
  are checked in `gpu_camera_uses_the_evaluated_lens_focus_and_aperture`.

### Animation cases outside the default stills

* **Step keys.** The shared evaluator holds the left value until the
  actual right key, even when dividing the elapsed time by the interval
  rounds to 1. This can change CPU and Web poses immediately before a
  cut. At the key itself both scalar and vector tracks use the new value.
* **Visibility.** The incremental geometry path now copies the still
  path's ray mask for each object. Two boxes sharing a material can have
  different visibility. This also corrects CPU animation paths that use
  the incremental triangles. A frame with no masks keeps its original
  material table.

The six default still fixtures do not exercise either case. Their
regressions use the authored step times and the fully rebuilt triangles
as controls. These checks establish timeline and visibility semantics,
not numerical parity with a Cycles frame.

## GPU feature coverage

| Native path-traced request with explicit GPU | Behavior |
| --- | --- |
| Transparent film or contact matte | The API returns an error before tracing. Automatic selection still uses CPU coverage. |
| Glass-only sample budget | Above the base count, use CPU or auto. An equal count is uniform. This is independent of GPU adaptive sampling. |
| Fixed seed | Pass all 32 bits to native stills, regions and video. Disable video raw history substitution. Reject experimental samplers, seeded LightMix and seeded imported Three.js movies. |
| Motion blur | Allocate no more poses than paths and span the requested interval. With only endpoint cameras, interpolate optics and pose while geometry stays fixed. |
| Lens animation | Metal and CUDA interpolate focal length, aperture and focus within the shutter. Reset display history on depth-of-field cuts. |
| Temporal filtering | Keep native video stabilization. The explicit CPU reproject and centered filters reject GPU requests. |

For an evaluated timeline the GPU planner splits the shutter at
representable Step changes, including jumps of auto-framed subjects.
The grid has at most 16 equal intervals and needs a sample per interval.
When a cut cannot be represented exactly, an explicit GPU request fails
before export. Automatic selection can use the CPU. CUDA also rejects
unsupported ray visibility masks.

The device-specific behavior above describes source paths. A green build on a
host without ray-tracing hardware cannot certify device behavior. In particular,
the CUDA stub does not compile or execute the OptiX device programs.

## Acceptance criterion

Use default settings within each backend and compare decoded RGBA for
every pixel, including alpha. Require identical dimensions, scene,
sampling, denoiser and display configuration. The existing
`bench/cpu_still_ab.py` is a useful **additional** fixed-budget check.
It disables adaptation, so it cannot certify default behavior by itself.

If any default pixel differs, record the scene, changed-pixel count and
peak channel delta. Before accepting a shading difference, compare both
versions to a fresh Blender 5.3 Cycles render of the same camera,
materials and lighting with adaptive sampling and denoising enabled.
Check full-frame error and the affected region separately. Keep the main
behavior while that comparison is missing or inconclusive.

A PR with `[pixel-check]` in its title runs
[`bench/default_pixels.mjs`](../bench/default_pixels.mjs) in the Linux and
WebAssembly jobs. The harness renders six 160 x 96 scenes per backend, using
the shipping sampler and denoiser defaults. It also compares Web Studio previews.
To repeat the comparison with two existing release builds, run the following
from the candidate root.

```sh
node bench/default_pixels.mjs cpu /path/to/base
node bench/default_pixels.mjs web /path/to/base
```

For the separate, hardware-dependent three-way timing and quality test,
see [Interleaved Metal stills](https://github.com/realDerekNee/neoblender/blob/bench/gpu-review-72/scripts/gpu_review/README.md).
