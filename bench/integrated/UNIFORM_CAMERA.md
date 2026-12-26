# Uniform instanced camera comparisons

Use `paired_instance.py pair --profile scene --uniform` for the full guided
candidate. Keep a separate record for raw film comparisons. The raw entry
point preserves its existing behavior.

Run every invocation under the local GPU queue. Use a fresh work directory
per source file and build. Regenerate exports when node schemas or light controls change.
The per-light MIS switch, bounce limit and connected Depth pass require a fresh capture.
The reference and export steps are outside the frame clock.

```bash
python bench/integrated/paired_instance.py reference "$BLEND" "$WORK" --profile scene
python bench/integrated/paired_instance.py capture "$BLEND" "$WORK" --profile scene --pack-geometry
for seed in 17431 7927; do
    python bench/integrated/paired_instance.py pair "$BLEND" "$WORK" --profile scene --seed "$seed" --uniform
done
```

Each seed runs both renderers. The two 256-sample reference frames have
independent seeds, 233 and 9941. Each renderer produces a cold frame followed
by two resident frames with a single wall clock per frame. Quality is computed
on the last timed linear image. Every seed must pass separately.

For an integrated runner that supplies its own device settings and clocks,
call `release_policy.camera_plan(transport)` once for the active camera.
Forward the returned budget as `spp` and the guide flag as both `denoise`
and `guides`. Pass `uniform=True`, `live=True` and `live_shared=True` to
the existing project compositor or plain film job as appropriate.

Pass the timed Cycles `samples`, `use_adaptive_sampling`, `adaptive_threshold`,
`adaptive_min_samples` and `film_exposure` in the sampling profile. Both
camera paths use the requested cap and threshold. The raw independent
references have no adaptive stopping or denoising. A disabled adaptive
request runs to the cap.

1. Resolve a zero threshold to `max(0.001, 1 / cap)`. Resolve a zero
   minimum to `ceil(16 / threshold^0.3)` and enforce a minimum of four.
   Check every 16 samples when the zero-based last index is strictly
   greater than that minimum. At 0.01 and automatic minimum the first
   check is after 80 samples. A 32-sample request always finishes at 32.
2. For each pixel keep the linear RGB sum I and class A sum H. A sample
   belongs to A when the population count of its zero-based index masked
   with `0xaaaaaaaa` is odd. Use the actual local count n even when a
   neighbour reactivates the pixel.
3. Let s be film exposure divided by n and L be s times the sum of I's
   three channels. Normalize by `sqrt(L)` below 1 and L otherwise.
   Converge when `s * sum(abs(I - 2H)) / (0.0001 + norm) < 5 * threshold`.
   This follows the Cycles 5.x integrator and film kernels. The display
   view exposure has no role in the decision.
4. Expand the still-active mask one pixel horizontally and vertically.
   A single 3 by 3 OR of immutable decisions gives the same mask.
   Keep the sums until the end, including on pixels that skip intervals.
   Report the actual per-pixel count histogram for every frame.

Layer caps follow the original USE, BOUNDED or IGNORE settings. Keep
the same camera policy, guide mode and version for every project and seed.

Draw each destination's samples directly from the project filter's
inverse CDF. The color, guides and requested passes share an independent
sample prefix for each destination. Normalize at the actual stopping
count and keep the layer cap as the film scale for existing consumers.
The adaptive receipt includes the filter method and a pixel histogram.
The standard adaptive camera delivers the Accurate OIDN output directly
to Combined. The unfiltered measurement stays available on Noisy Image.
Do not interpolate it back into the denoised plane.

Verify the full set of layer traces with
`paired_instance.check_pair(control, post, spp, seed, guides, guides, uniform=True)`.
All guided layers must report Metal OIDN, camera albedo and normals,
`noisy_guides=false`, `guide_prefilter=accurate`, forward-positive camera Z and three denoise clocks. The network operates on the
combined image and any requested AO plane before compositing. Noisy Image,
alpha, depth, environment and mist remain independent.

The disposable Cycles control process pins only the benchmark seed if a
scene action or driver would otherwise replace it. The process reports the
number of affected channels. It checks samples, seed, view and transport
after every render. Preserve the integration host's resource limits, thread
settings, device recovery checks and admission requirements separately.

## Camera depth

A compositor link from a view layer's Depth socket records that layer's
`pass_alpha_threshold` in the capture. A uniform frame verifies the value
before starting any clocks. Capture again after changing the link or cutoff.
Missing depth metadata on a connected layer is an error. Layers without a
Depth consumer keep their previous sampling path.

On the adaptive path, the first draw uses the centre of the camera filter
for single-sample depth. Lens sampling stays active. Write the first hit's
camera-axis distance. When its surface opacity is below the layer threshold,
a transparent continuation may replace that distance with the next hit or
background depth. Keep earlier qualifying hits locked. A zero threshold
retains the first surface, including a completely transparent surface.
A background miss is represented by 1e10 in the output plane.

## Native-resolution detail gate

A uniform pair requires the full-image, time **and** detail gates. Register the
regions before measuring any new input. The checked-in `detail_regions.json`
identifies the original nine projects by source digest. Its digest is pinned
in `detail_gate.py`. The reference digests recorded in the plan describe the
files used for selection. On a different host, supply its two current
high-sample frames as usual. The helper verifies their hashes and the hash
of their linear average against the full-image target. An unknown input can
be measured but cannot pass the uniform gate without pre-registered regions.

The offline check runs after both clocks stop. Blender applies the original
view transform once to the mean of the two linear RGB frames. It uses RGB8
PNG with zero dither, as for the last timed frames. Each of four fixed
256 by 192 crops compares RGB squared error against this common target.
All four must be at most the same-seed Cycles error, independently for
17431 and 7927. The comparison uses integer sums before converting to RMSE.
The output includes `score.json`, `reference-display.png` and an unscaled
`details.png` per seed. Coordinates start at the top left. No renderer
reads the crop plan or reference frames.

The three manually selected regions are unchanged. One of them contains
a flat patch. A fourth region per project is fixed in `detail_extra.json`
before the per-pixel variance experiment. It maximizes the summed RGB
gradient dot product between the two held-out reference PNGs, considering
horizontal and vertical adjacent pairs entirely inside the rectangle.
Search on an eight-pixel raster, exclude all intersections with the three
existing boxes and resolve ties in row-major order. The coordinates are
frozen across devices. Earlier measurements of the fourth crop are
retrospective checks.

## Edge retention (R5)

For every box and seed, take adjacent signed RGB8 differences horizontally
and vertically, entirely inside the box. Let R denote the reference
difference vector, N the candidate, and C the same-ticket Cycles frame.
Report both dot(N,R)/dot(R,R) and dot(C,R)/dot(R,R). Require
Neo to retain at least the Cycles projection minus two percentage points
or reach 90% of the reference. Use the exact integer comparisons
`50 * (dot(C,R) - dot(N,R)) <= dot(R,R)` or `10 * dot(N,R) >= 9 * dot(R,R)`.
The squared-error gate still applies independently to every box and seed.
Do not divide by Cycles or clip negative gradients.
A zero reference energy has no measurable edges. Report null for both
projections and the sharpness test. Set `flat_exact` only when the Neo box
matches every reference RGB value. Only that case can pass a flat box.
Timed pixels, coordinates and image transforms stay unchanged. The unscaled sheet lists display RMSE and edge retention.

## Measured detail candidate (R5, opt-in)

Use one policy for every view layer, scene and seed. For a diagnostic
comparison against the current uniform camera, rerun the whole pair in
its own fresh work directory with the following command after capture.

```bash
NB_INSTANCED_DETAIL=1 python bench/integrated/paired_instance.py pair "$BLEND" "$WORK" --profile scene --uniform --seed 17431
```

Repeat with seed 7927. Omit the variable or set it to 0 to measure
the prior camera. The trace must say `adaptive.detail=measured_edges` on
every layer when enabled and `oidn` otherwise. Both policies
use the same adaptive target, caps, project filter and high quality Metal
OIDN with freshly prefiltered albedo and normals. Compare actual timed frames with the same reference.
Keep any crops used in diagnosis separate from full-frame acceptance.

For Combined, estimate the high frequency component of both the guided
output and its measured residual by subtracting a 5 by 5 mean in square-root
light. Limit positive outliers before computing the residual statistics.
Use an 11 by 11 neighborhood to regress residual detail on guided detail.
A non-positive correlation or a flat estimate gives no correction. Bound
the slope and per-pixel change and use a common correction across RGB. The entire operation is within
the frame and denoising clocks. No previously rendered frame, external image
or display-space processing enters this estimator. AO and Noisy Image
remain separate planes.
