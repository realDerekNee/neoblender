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
the existing project compositor or plain film job as appropriate. Forward
the same request as `sampling_profile=transport` so that the plan and the
actual tracer agree. Check the goal and ceiling on each view layer.

The uniform policy starts with four samples, rounded up to a whole GPU
group and capped by the layer budget. At each source pixel it estimates
variance of the square root of mean linear RGB before reconstruction.
The active camera request supplies the error controls before timing.

- Fixed requests use the existing 48 sample budget and 0.17 target.
- For a relative error request with threshold e, set a hard ceiling of 144
  and use `min(0.17, max(0.17 / 6, e / 2))`. This is a heuristic in
  square-root light. The small-error approximation relates the relative
  standard deviation here to half the linear relative deviation. The
  estimator cannot guarantee a post-denoising RGB error.
- `camera_precision` reads only the active adaptive switch and threshold.
  A benchmark that overrides the saved controls must pass the same
  effective request to both engines. Record the original and the override.
  Neither the comparison sample count nor the measured render enters this
  policy.

The allocator takes these steps.

1. Compute the average variance per 8 by 8 tile, using unbiased sample
   variance per pixel. Let D be the whole frame's mean pilot intensity
   times the squared target.
2. Estimate the fraction of the frame carrying signal. A tile with area A
   and pilot energy E contributes min(A, E / D) pixels. Divide the sum by
   the number of pixels. This makes the estimate continuous, including
   partial tiles. Dividing this fraction by (1 − target) and saturating
   at 1 yields f. Use D / sqrt(f) as the adjusted variance target, with
   finite lower bounds on D and f. This balances the frame mean and the
   mean over the lit area when a bright subject has a dark surround.
3. If the requested cap exceeds 48 and the goal is below 0.17, forecast
   each tile's work using its pilot variance divided by the adjusted
   target. Round up to a sample group, within the pilot and 48. Let M be
   the area-weighted mean of these costs. Limit each tile to 48 squared
   divided by M, rounded down to a sample group, clamped between 48 and
   the requested cap. This allows sparse inputs to spend unused paths.
   Counts in the receipt still reflect actual work and the requested cap.
4. For tiles between the pilot and cap, pool variance with adjacent tiles
   above the stopping floor and within a factor of four of the local
   variance. Use the unmodified pilot statistics for every neighbor. This
   reduces coupling between a tile's noisy early measurements and its
   stopping decision. Color and guides are never averaged across tiles.
5. Divide the resulting variance by the adjusted target. Round up to the
   next whole sample group and enforce both limits.

Layer caps follow the original USE, BOUNDED or IGNORE settings. Keep
the same camera policy, guide mode and version for every project and seed.

Draw each destination's samples directly from the project filter's
inverse CDF. The color, guides and requested passes share an independent
sample prefix for each destination. Normalize at the actual stopping
count and keep the layer cap as the film scale for existing consumers.
The adaptive receipt includes the filter method and a pixel histogram.
Keep the guided Combined detail correction inside the denoising clock.
For a local count n, return at most min(0.5, (n / (n + 32))²) of the
measured residual. Multiply by the ratio of guided RGB squared magnitude
to the sum of guided and residual squared magnitudes. This dampens large
outliers without changing the original AO or Noisy Image planes.

Verify the full set of layer traces with
`paired_instance.check_pair(control, post, spp, seed, guides, guides, uniform=True)`.
All guided layers must report Metal OIDN, camera albedo and normals,
`noisy_guides=true` and three denoise clocks. The network operates on the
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
every layer when enabled and `sample_confidence` otherwise. Both policies
use the same adaptive target, caps, project filter and high quality Metal
OIDN with noisy guides. Compare actual timed frames with the same reference.
Keep any crops used in diagnosis separate from full-frame acceptance.

The opt-in policy gives each tile a second, local relative-error check.
With target t, mean pilot intensity M across the film, mean tile intensity
L and unpooled tile variance V in square-root light, also request
`V / (t² max(L, M t⁴, 1e-20))` samples before group rounding and capping.
This reduces early exits for dim textured surfaces near bright sources.
Zero pilot variance adds no work. The normal guide uses forward-positive
camera Z, as in the Cycles denoising data pass.

For Combined, estimate the high frequency component of both the guided
output and its measured residual by subtracting a 5 by 5 mean in square-root
light. Limit positive outliers before computing the residual statistics.
Use an 11 by 11 neighborhood to regress residual detail on guided detail.
A non-positive correlation or a flat estimate gives no correction. Bound
the slope and per-pixel change, use a common correction across RGB, then
apply the original sample-confidence blend. The entire operation is within
the frame and denoising clocks. No previously rendered frame, external image
or display-space processing enters this estimator. AO and Noisy Image
remain separate planes.


## Unified native runner

The integration branch owns the native runner. For 141cb153, take the
camera changes from f206a694, f59db0ae and 7da8e43b in order, then apply
`bench/integrated/compat/r23-relative-camera.patch` exactly once. The
R22 adapter is for 028641c3 only. A combined patch made directly against
the integration base already includes both the camera and its adapter.

Keep the measured detail option off during native verification. Confirm
the original camera request in the three camera receipts. Verify the
independent source witness separately against both linear data and PNG
under the existing strict comparisons. A failed replay invalidates that
result even if the time and whole-frame noise look favorable.
