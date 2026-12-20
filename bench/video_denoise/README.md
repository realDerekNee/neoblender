# Offline video denoising on Metal

The [round 11 plan](round11/PLAN.md) requires parity on every frame. Historical midpoint ratios are excluded from the results.

## Sample counts on standard Metal exports

With `eval --mp4-pathtrace -s N` the renderer traces N fresh paths per
pixel on a normal frame. The CLI no longer truncates the video request
to 64. Temporal stabilization after denoising remains independent of
the raw sample budget. An export without a sample count still uses the quick
preview budget. Use `NB_ANIM_TEMPORAL_REUSE=1` to explicitly allow preview
path reduction, or `0` to disable it. In that preview the first frame uses
the requested count. Afterward, when there is transmission, a default
static-scene pass traces 3 paths and queues a fourth for selected pixels.
The history cap does not count as newly traced paths.

`requested_spp` reports the request. `full_spp_frames` counts complete
uniform Metal dispatches and `sample_reuse_frames` counts frames using
the raw history pass with a predecessor. `uniform_spp` is null unless all
output frames have a confirmed uniform dispatch. Do not infer fresh path
counts from the request in a cached, adaptive, shuttered, mixed-backend
or sparse temporal render. The opt-in temporal mode below reports its own
path counts. In diagnostic runs, `NB_ANIM_SPP_STATS=1` waits for GPU
completion and verifies every count against the requested spp before
denoising each uniform frame. This readback affects timings.

To check a small section without changing the scene, set
`NB_MP4_FRAME_RANGE=136:148` for `eval --mp4`. Positions are zero-based
and inclusive. The renderer evaluates the original full timeline before
slicing. The clip restarts the seed cycle and temporal history. For a
four-phase sequence choose a start divisible by four and leave a warm-up
before the target. Encoding and history can differ from a full export.

Run `python3 bench/video_denoise/sample_check.py BIN OUT` inside a
shared queue lease to exercise both the one-slot and forced fused paths,
an implicit preview and an explicit opt-in to budget reduction.

## Narrow specular reflections

For complete uniform animation passes at 32 spp or above, the resident
Metal NN path uses the measured second moment of path luminance. After
the network, a spatial pass fits the direction of clustered high-variance
samples and averages along the reflection in linear HDR. It rejects
isolated peaks, isotropic noise, saturated colors and depth breaks.
The pass runs before display history and video encoding. Still output,
raw history, adaptive runs and sparse temporal repairs do not use it.

For the Studio film22 regression, render F136–148 at 1920×1080 with
`NB_DENOISER=metal-nn` and 256 spp and an independent F144 still with
128 spp. Run `python3 bench/video_denoise/glints.py old.mp4 new.mp4 still.png out`.
Check the RMS and count of positive residuals above 24 code values on
each tracked 5×61 strip. Compare mean brightness and the lens contours
too. Removing the reflection would artificially lower the RMS.

## Opt-in video filters

The existing movie path remains the default. With zero shutter and path tracing,
`NB_VIDEO_DENOISE=still` renders every frame with the still renderer. It uses the
same seed and display transform as an independent image. This is the expensive
parity control. `NB_VIDEO_DENOISE=temporal` enables an offline pass on Metal for
at least 8 spp when both temporal processing and denoising are enabled.

Every observation computes unjittered primary ID, normal and depth, traces a
full-image Sobol prefix and continues selected pixels in up to four disjoint
queues. Each pixel starts its own suffix exactly at the end of the prefix.
Normalization uses the actual count. The colour network follows the still
choice, including explicit filter overrides. Reconstructed and denoised
colour never enters the raw path sums.

* For rigid motion, cuts and fixed-camera relighting the window holds up to
  two prior observations, the current time and two later observations. A
  primary hit is transformed to object space and then to each neighbour.
  Reject a bilinear footprint on ID, visibility or depth disagreement, and
  weight accepted samples by radiance similarity. The first and last frames
  use only available neighbours. A lighting guide identifies steep penumbrae
  from five-point contrast even on geometrically smooth receivers.
* With a locked camera and coarse guide, reuse unfiltered radiance, albedo,
  normal and count together. The 3×3 footprint must retain object IDs and
  depth. Moving objects always start fresh. Use a shared sample sequence for
  the guide, independent sequences at full resolution, and reduce history
  weight as the illumination changes. Bound the correction of historical
  RGB by the ratio of the two guides and shorten the exposure to old light
  on changing receivers. Clear this state on any skipped accumulation pass.
  Filter along the local tangent of curved surfaces using only neighbours
  on the same object with compatible normal, radiance and depth.
  At a 64 spp request and 1080p the stationary camera guide gets 19 spp
  at 1/6 resolution. Start the first frame at 12 spp and later observations
  at 1 spp. Trace moving silhouettes, revealed contours and detected
  planar shadow edges to 64 spp, moving interiors to 44, static curved
  detail and rapidly changing grazing reflections to 17, and other changing
  reflections to at least 6. For grazing reflections, combine neighbouring
  guide changes at similar radiance and shorten history as lighting changes.
  Newly exposed flat receivers get at least 17 paths after a history reset.
  A moving camera disables same-pixel accumulation.
  At or below 1/16 of 1080p, keep the half-resolution guide and tight history
  rejection. P8 uses 48/256 spp and a 30 spp guide.
* On a static set, camera travel places observations at most
  `NB_VIDEO_SPAN` frames apart (1–32). Reproject using the true camera.
  For slow travel, use elapsed time and normalized emitter displacement
  for monotone cubic illumination interpolation. Use camera displacement
  if the emitters are stationary. Check both adjacent slopes for missed
  glints. Trace current-time radiance probes on the same surface and fit
  the residual locally. At boundaries, match retraced edges along the
  contour. A single occluded view can trigger more paths on a bright
  receiver. For faster travel, use a wider mask and Lanczos reconstruction.
  At 1080p and 64 requested spp, slow-camera observations use a
  2-path prefix, extend regular receivers to 17 and bright surfaces
  to 42, with 168 paths at contours and 128 at bright probe sites.
  A miss or a black absorber can keep the short prefix outside a contour.
  The observation and correction share film coordinates and sample
  sequences. For external denoisers, save raw normalized radiance on
  every fifth row. At compatible probe sites, subtract the estimated
  common noise in linear light before fitting a local illumination plane.
  Resident filters have no raw sample rows and skip this subtraction.
  Intermediate repairs use 168 paths at occlusions and glints, 128 for
  lighting probes and 96 at every selected bevel pixel. On curved bright
  receivers, estimate the tangent from normal differences. Combine fresh
  measurements along that direction only where the object, predicted
  radiance and surface orientation agree. Bright probe fits exclude
  neighbours with a different sampling pattern.
  At 64 spp or more and with transmission, renderer-core uses the
  balanced albedo and normal prefilter ahead of the quality OIDN colour
  network. Explicit filter, device and guide options retain priority.
  Timing includes all extra paths and guide denoising.
* Compact Metal batches can reuse an observation pool up to 2,097,152 paths
  or one sample over all live pixels, whichever is larger. Counts and sample
  ranges are unchanged. For one to four selectable lights the temporal
  wavefront shader specializes the loop count for both sampling and the
  reverse MIS PDF. Other counts retain dynamic selection, including the
  many-panel distribution above 16 lights.

Depth of field, skeletal deformation, unsupported materials, textures and
volumes still use the independent path. The CLI exposes `temporal_keys`
(observations, including moving views), `temporal_interiors` (reconstruction),
`static_reuse_frames` (exact holds), and `temporal_motion_frames` (the subset
of observations filtered in a sliding window). `temporal_history_pixels`
counts pixels using neighbouring views conservatively. Static sets exclude
the entire repair queue and held frames. Moving views require an accepted
neighbour with non-negligible weight. `temporal_focus_pixels` counts selected
observation pixels and `temporal_repaired_pixels` counts intermediate repairs
and illumination probes. The normal prefix and maximum total per selected
pixel are `temporal_base_spp` and `temporal_detail_spp`. The guide uses
`temporal_guide_spp` at dimensions divided by `temporal_guide_divisor`.
`temporal_repair_spp` is a maximum. Use the allocated path counts
`temporal_observation_paths`, `temporal_guide_paths` and
`temporal_repair_paths` to recover the average primary paths per output
pixel, including first-frame initialization. Counts exclude visibility
queries and reused history. Check both `cpu_frames` and
`single_frame_gpu_frames` to detect fallback.

Both opt-in modes write lossless 8-bit H.264 RGB masters. Use `NB_VIDEO_RGB=0`
for the conventional delivery codec or `NB_VIDEO_RGB=1` on the existing renderer
to isolate compression. GIF encoding stays unchanged. On the normal Metal path
`NB_DENOISER=quality|oidn|a-trous` requests a synchronous HDR pass with guides,
at full sample budget instead of history reduction. `metal-nn` uses the resident
network, `off` disables spatial denoising. The temporal display stage is controlled
separately by `--no-temporal`.

## Camera stops

During a slow push, low-roughness surfaces reject reprojected radiance. When
the camera stops exactly, these surfaces become eligible for history. With
the 3+1 prefix this caused individual pixels to skip their last Sobol sample.
The normal Metal path now keeps all four on those surfaces, including at a
hold in the middle of a sequence. The change is independent of frame number,
FFmpeg and the offline route. It does not replace the last frame or trigger
on the standard 2+8 budget.

## Reproduction

Run from the worktree root on the Mac mini. Install FFmpeg with libx264rgb,
Blender 5.3, and Python with NumPy, Pillow, SciPy and scikit-image. Use a clean
scratch directory per run. Each `locked.py` command and each movie chunk
takes one ticket via the Mac mini workspace provider
`/Users/dereknee/Documents/flowith/neoblender-renderer/tools/gpu_lock.py`.
Use `gpu-lock.sh --status` in that directory to inspect the queue. The queue
owns acquisition and release. Do not wrap a queue-aware program in another
lock command. A child reaching its 550-second budget is stopped, and
`locked.py` rejects timing overlap (exit 75). Keep CPU-only analysis outside
the queue.

The original phone uses the Studio branch's lineup DSL, AgX Punchy and exposure.
`studio.py` builds a private git archive under target using Studio e23eb0c and
the current renderer. It never checks out or merges a branch. Build a baseline
CLI from f55be81 using the same Studio overlay for the new shots, or pass an
already built CLI in OLD. The archived phone movie is always the phone baseline.

```bash
export NEOBLENDER_DAEMON=0
export NEOBLENDER_BLENDER_MODE=oneshot NB_RENDER_CORE=1 NB_WAVEFRONT=1
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
F="$PWD/../../neoblender-renderer/round1/film"
D="$PWD/target/video-measurements"
O="$D/results"
B=bench/video_denoise
mkdir -p "$O"
python3 "$B/scenes.py" "$O"
BIN=$(python3 "$B/studio.py" | tail -1)
OLD=$(python3 "$B/studio.py" --baseline | tail -1)/neoblender
locked() { python3 "$B/locked.py" "$@"; }
locked python3 "$B/switches.py" "$BIN/neoblender" "$O/fast.nb" "$D/switches"
movie() {
  locked env NB_VIDEO_DENOISE="$1" "$2" eval "$3" --width 1920 --height 1080 \
    --samples 64 --mp4-pathtrace --mp4 "$D/$4.mp4" --json >"$D/$4.json" 2>"$D/$4.err"
}
movie temporal "$BIN/neoblender" "$F/film.nb" phone
for s in fast detail; do
  movie default "$OLD" "$O/$s.nb" "$s-old"
  movie temporal "$BIN/neoblender" "$O/$s.nb" "$s"
  locked "$BIN/neoblender" eval "$O/$s.nb" --blend "$D/$s.blend" --json >"$D/$s-export.json"
  locked "$BIN/examples/video_frames" "$O/$s.nb" 1920 1080 64 0 24 1 42 "$D/$s-still"
  locked env DENOISE=0 "$BIN/examples/video_frames" "$O/$s.nb" 1920 1080 512 12 12 1 587 "$D/$s-ref"
  locked blender -b "$D/$s.blend" --python-exit-code 1 -P "$B/cycles.py" -- \
    "$D/cy-$s" 12 4,16,32,64,96,r512 >"$D/cy-$s.log" 2>&1
  if [[ "$s" == fast ]]; then
    locked blender -b "$D/$s.blend" --python-exit-code 1 -P "$B/cycles.py" -- \
      "$D/cy-$s" 12 5,6,7,8,9,10,11,12,14 >>"$D/cy-$s.log" 2>&1
  else
    locked blender -b "$D/$s.blend" --python-exit-code 1 -P "$B/cycles.py" -- \
      "$D/cy-$s" 12 48,52,56,80,84,88 >>"$D/cy-$s.log" 2>&1
  fi
  python3 "$B/compare.py" "$s" "$D/$s-old.mp4" "$D/$s.mp4" "$D/$s-still" "$O"
done
for seg in 80:100 0:39 40:79 101:140 141:180; do
  locked env NB_DENOISER=quality RESIDENT=1 "$BIN/examples/video_frames" "$F/film.nb" \
    1920 1080 64 "${seg%:*}" "${seg#*:}" 1 42 "$D/anchors" agx-punchy 0.6
done
locked "$BIN/examples/video_frames" "$F/film.nb" 1920 1080 64 80 100 5 42 "$D/still" agx-punchy 0.6
locked env DENOISE=0 "$BIN/examples/video_frames" "$F/film.nb" 1920 1080 512 15 165 30 587 "$D/phone-ref" agx-punchy 0.6
locked blender -b "$F/film.blend" --python-exit-code 1 -P "$B/cycles.py" -- \
  "$D/cy-phone" 90 48,64,96,128,36,40,44 >"$D/cy-phone.log" 2>&1
python3 "$B/compare.py" phone "$F/neoblender_lineup_1080p.mp4" "$D/phone.mp4" "$D/anchors" "$O" "$D"
python3 "$B/quality.py" "$D" "$F" "$O"
# Default video path with an exact camera stop, no temporal opt-in.
movie default "$BIN/neoblender" "${F}2/film4.nb" film4
locked "$BIN/examples/video_frames" "${F}2/film4.nb" 1920 1080 64 178 180 1 42 "$D/film4-still" agx-punchy 0.6
python3 "$B/tail.py" "${F}2/film4_nb.mp4" "$D/film4.mp4" "$D/film4-still" "$O"
```

## Interpreting scores

The curve compares decoded RGB to a 64 spp image at every matching time.
For the phone, the reference sequence keeps geometry resident, turns off temporal
history, fixes the seed, and requests OIDN quality. Verify this proxy against
independent stills at frames 80, 85, 90, 95, 100. For the other sequences each
comparison image is a separate still. The residual delta is the RMS of
`(video[t] - reference[t]) - (video[t-1] - reference[t-1])` in encoded RGB code
values. True motion cancels but reference noise and subpixel alignment still
contribute. Perfect agreement with a noisy still does not imply a noise-free movie.

The calibration table uses one high-spp Cycles reference per shot for both engines. The
phone's original frame 90 uses 2048 spp. The six additional phone samples and
the central frame of each new shot use independent raw 512 spp, seed 587.
PSNR is RGB over 8-bit display values, edge PSNR uses reference luma Sobel
magnitude above 80, and SSIM uses Rec.709 luma. Cycles times are measured
render-to-PNG with persistent data and include first-use overhead. No timing
extrapolation from a single frame is a measured full-sequence speedup.

## Measured Cycles sequence times

Use the same exported .blend files as the calibration frames. The commands
below take the shared GPU lock internally. Run from the worktree root.
Each acquisition is limited to 550 seconds with a 25-second margin before
starting another frame. With `--isolated`, each group contains at most ten
frames. Discard any group with a detected concurrent renderer or encoder and
retry from its first frame. Release the ticket if the other job is still active.
Only a clean, completely encoded group advances the resume cursor. Reuse a directory only with identical settings and inputs.

```bash
python3 -B "$B/test_cycles_movie.py"
python3 -B "$B/cycles_movie.py" phone "$F/film.blend" "$O/cycles" --isolated
python3 -B "$B/cycles_movie.py" fast "$D/fast.blend" "$O/cycles" --isolated
python3 -B "$B/cycles_movie.py" detail "$D/detail.blend" "$O/cycles" --isolated
```

Keep the 96/7/88 spp presets fixed throughout each clip. The frame records
include the device, denoiser, spp, render-to-PNG time and concurrent processes.
Review overlap records and repeat affected batches in a new directory. Sum all
frame times, then add the measured lossless RGB H.264 encodes (charged once
per chunk). Report the render-only comparison too. The separate stream copy
that joins chunks, Blender process startup and lock waits are excluded.
Divide by the median NeoBlender movie time, including its own encode.
Quality correspondence is based on a single frame per clip against the
same high-spp Cycles image. Report the measured PSNR differences alongside
the times. Recompute the per-frame quality gates from the lossless sequence
reports before publishing ratios. Leave both ratio columns blank for clips
that fail a gate or have recorded overlap. The `nb_traced_spp` column is the
sum of observation, low-resolution guide and local repair camera paths divided
by output width, height and frame count. It excludes reused history, secondary
bounces and the nominal sample setting.

By default even an idle Blender process counts as overlap. If a persistent
macOS bridge is present, `VIDEO_IDLE_BRIDGE_LOG=/absolute/path/bridge.jsonl`
enables a logged exception for an idle socket listener. No PID is allowlisted.
Each sample checks the exact worker entry point, sole listening socket,
sleep state, zero CPU percentage and cumulative CPU time. Connected workers,
other Blender jobs and failed inspections still count as overlap. Archive
the log with the benchmark. Leave this variable unset for process exclusion.

After collecting `runs.csv` (scene, run, seconds, chosen_median), the selected
JSON/MP4 pairs and review images, run
`python3 -B "$B/movie_times.py" "$O" "$D" "$F"`. This verifies the stream
metadata, chunk charges, chosen median and exact RGB match of both
calibration images against the timed movies before writing `movie-times.csv`.
To use a complete clean repeat in `$O/cycles/repeat`, append `--repeat detail`
or list the other repeated scene names. The original measurements remain intact.
Use `--require-isolation` for published ratios. This rejects recorded Cycles
overlaps, including concurrent encodes. Exclude NeoBlender overlaps before
writing the three trials to `runs.csv`. On macOS, `--sheet` also draws the
calibration frames and measured full-movie times in `movie-times.png`.
Run `python3 -B "$B/cycles_review.py" "$O"` to compare all three pairs in
`cycles-review.mp4`. This CPU-only preview repeats source frames at quarter
speed with a native-resolution crop. All metrics use the lossless masters.

## Per-frame acceptance

The reference below is a separate, raw 256 spp image for **every** time step,
seed 587. Compare both the independent 64 spp sequence and the lossless video
against it. This is different from measuring agreement with the 64 spp stills.
Even the raw reference contains noise. Use the 512 spp sweep check and the
original 2048 spp frame 90 as additional comparisons. `parity.py` exits 1 on a loss in full frame or crop
PSNR, an increase in temporal residual RMS, or an increase in MAE over the
motion mask. For each pair after frame zero the mask includes all pixels
whose maximum absolute RGB difference between the two raw references exceeds
16 display levels (physics-audit P8). Empty masks have no MAE. The fast and
P8 tests require a nonempty mask on every pair. The other two tests allow
holds. Reference noise can contribute to the mask and temporal RMS.

`verify.py` applies these rules to **each** measurement and requires the
512 spp phone sweep, both full frame and band, F105 through F109. Region
coordinates in `parity.py` use exclusive upper bounds. For the three 1080p
clips it also enforces the original times. P8 has no time target. All four
require a Metal route, zero full-frame fallback and at least 1% actual
history coverage on every filtered frame in these continuous shots. This
last sanity check rejects an otherwise perfect one-pixel history counter.
`temporal_min_history_pixels` excludes raw observations and exact holds.
The fallback fraction is (CPU frames + single-frame GPU frames) / frame
count. A fresh sparse repair on an edge does not count as a frame fallback.
The red-ball trail diagnostic projects errors on newly exposed or covered
pixels onto the previous colour step. Positive values indicate residual
colour from the previous frame. Use the slow-motion comparison as well.

Run after the reproduction steps. `PREVIOUS` is the original video-denoise
results directory containing the first temporal phone master and timing.csv.
Use the same machine and encoder. The two short clips compare against the
original video path since the first temporal version rendered exact stills.

```bash
R="$O/round2"
mkdir -p "$R"
locked python3 "$B/motion_smoke.py" "$BIN/neoblender" "$O/fast.nb" "$D/motion-smoke"
for scene in fast detail; do
  locked env DENOISE=0 "$BIN/examples/video_frames" "$O/$scene.nb" 1920 1080 \
    256 0 24 1 587 "$D/gt-256-$scene"
done
for seg in 0:29 30:59 60:89 90:119 120:149 150:180; do
  locked env DENOISE=0 "$BIN/examples/video_frames" "$F/film.nb" 1920 1080 \
    256 "${seg%:*}" "${seg#*:}" 1 587 "$D/gt-256-phone" agx-punchy 0.6
done
locked env DENOISE=0 "$BIN/examples/video_frames" "$F/film.nb" 1920 1080 \
  512 106 109 1 587 "$D/gt-512-phone" agx-punchy 0.6
for s in phone fast detail; do
  before="$D/$s-old.mp4"
  still="$D/$s-still"
  if [[ $s == phone ]]; then before="$PREVIOUS/phone-rgb.mp4"; still="$D/anchors"; fi
  cp "$D/$s.json" "$R/"
  python3 "$B/review.py" "$s" "$before" "$D/$s.mp4" "$still" "$R" "$D"
  python3 "$B/parity.py" "$s" "$D/$s.mp4" "$still" "$D/gt-256-$s" "$R" || test "$?" = 1
  test -s "$R/$s-parity.csv" || exit 2
done
python3 "$B/trail.py" "$D/fast-old.mp4" "$D/fast.mp4" "$D/fast-still" "$D/gt-256-fast" "$R"
cargo build --release -p neoblender-render --example video_motion
locked env -u NB_RENDER_CORE -u NB_WAVEFRONT NB_VIDEO_DENOISE=temporal NB_VIDEO_RGB=1 \
  target/release/examples/video_motion "$D/p8"
ffmpeg -v error -y -i "$D/p8/candidate.mp4" -pix_fmt rgba -f rawvideo "$D/p8/candidate.rgba"
cp "$D/p8/p8.json" "$R/"
python3 "$B/p8.py" "$D/p8" "$D/p8" "$R"
python3 "$B/test_verify.py"
python3 "$B/regions.py" "$R"
python3 "$B/quality.py" "$D" "$F" "$R" --review
python3 "$B/verify.py" "$PREVIOUS/timing.csv" "$R"
```

To make the optional P8 comparison video, unpack only
`.audit/motion/video-denoise/*.rgba` from the R1 physics audit evidence ZIP.
Pass that folder, the new P8 folder and the report folder to
`python3 "$B/p8_review.py" "$AUDIT" "$D/p8" "$R"`. The comparison
requires matching reference and control RGB bytes.

## Comparing two runs

Use the previous lossless RGB movie as the first input to `review.py` and
append `--previous-round` to both `review.py` and `quality.py --review`
when all three clips share that baseline. After scoring both runs, use
`python3 "$B/compare_rounds.py" "$PREVIOUS_ROUND" "$R"` to create
`change.png` and `margins.csv`. The plot shows video minus still PSNR and
still minus video error. The script checks frame order, still metrics and
the number of masked pixels. Use the same source frames and references
for both runs. The release decision stays in `verify.py`.

Use `python3 "$B/loss_maps.py" "$PREVIOUS_ROUND" "$R" "$D"`
for maps of the signed local MSE difference on the 512 spp phone sweep
and selected fast frames. These diagnostics measure the same decoded RGB
values as the per-frame comparisons. The maps use fixed colour limits
so the two runs can be compared directly.

## Physics reference control

The audit port exposes `NB_PHYSICS_REFERENCE=1` as a separate transport mode.
Use new processes, a different output directory and matched references.
For this extra phone check, use independent stills throughout. The standard
product run above retains its existing resident control and timing ceiling.
To run a full check with the definitions from Reproduction:

```bash
(
  export NB_PHYSICS_REFERENCE=1 NB_VIDEO_RGB=1
  unset NB_PHYSICS_UNCLAMPED NB_DENOISER DENOISE RESIDENT
  D="$D/physics"
  R="$D/results"
  mkdir -p "$R"
  movie temporal "$BIN/neoblender" "$F/film.nb" phone
  cp "$D/phone.json" "$R/"
  for seg in 80:120 40:79 121:150 0:39 151:180; do
    locked env NB_DENOISER=quality "$BIN/examples/video_frames" "$F/film.nb" \
      1920 1080 64 "${seg%:*}" "${seg#*:}" 1 42 "$D/still" agx-punchy 0.6
    locked env DENOISE=0 "$BIN/examples/video_frames" "$F/film.nb" \
      1920 1080 256 "${seg%:*}" "${seg#*:}" 1 587 "$D/ref" agx-punchy 0.6
  done
  locked env DENOISE=0 "$BIN/examples/video_frames" "$F/film.nb" \
    1920 1080 512 105 109 1 587 "$D/band" agx-punchy 0.6
  python3 "$B/score_sweep.py" "$D/phone.mp4" "$D/still" "$D/band" "$R"
  python3 "$B/parity.py" phone "$D/phone.mp4" "$D/still" "$D/ref" "$R"
)
```

A negative margin still fails. The 45 audit checks and the 181-frame
movie measure different things. Keep the reports separate.

### Measuring a strip reflection before accepting directional cleanup

Keep the original camera and film coordinates. For film22, use the center
columns already recorded in `glints.py` for F142 through F146. Collect
20 by 72 native windows from the unfiltered linear output at each center
(left = x - 10, top = y - 36). Independently scramble the two 65536 spp
runs (seeds 8060429 and 588341). For the off control, zero only the
emission of the sweep light and trace 4096 spp with seed 5171. Check a
window against a full-frame render with identical samples before using
the rest of the windows. Average in linear space before display conversion.

The analysis consumes `native-strips.npz` containing float RGB arrays
`a`, `b`, `off`, each indexed [frame, lens, row, column, channel].
The archived data and CSVs live together in round6/lens. To regenerate
the measurements from those arrays, run

```sh
python3 bench/video_denoise/lens_truth.py "$OUT/lens"
python3 bench/video_denoise/test_lens_truth.py
```

The diagnostic compares the center three pixels against the switch-off
control **and** the two flanks three pixels away. Broad light alone cannot
establish a narrow line. Check the row-by-row contrast and the motion of
the local centroid. Near rings or crossing highlights, inspect the pixels
directly. No measurement is fed back to the renderer.

To assign failures in a scored phone movie to regions, run

```sh
python3 bench/video_denoise/region_loss.py "$PREVIOUS" "$DATA" "$OUT"
```

This requires NumPy, SciPy, Pillow and FFmpeg. The first folder supplies
phone-rgb.mp4 and phone-parity.csv. The second supplies the matching
anchors and gt-256-phone. Each independent partition allocates all signed
squared errors, including local improvements. The sum must reproduce the
original gate. Screen boxes are fixed in film space, so their names do
not imply exact object segmentation.

### Resuming a timed comparison

Keep all Cycles JSONL records, key images and completed movies in the same
checkpoint directory. The renderer sample counts and frame rates still
come from `cycles_movie.PROFILES`. With three trials per clip, the original
median selection and validation remain the default. If only one isolated
trial is available for each clip, label it explicitly. Use the ticket
holder's log in `$OUT/log.txt` and a `runs.csv` with columns `scene`, `run`
(1), `record` (exact job name in the log), `seconds`, `chosen_median` (False).

```sh
python3 bench/video_denoise/movie_times.py "$OUT" "$DATA" "$FILM" \
  --cycles-root "$CHECKPOINTS" --single-trial --require-isolation --sheet
```

The single-trial mode rejects missing logs, overlap, abnormal termination,
and implausible durations. It also validates all Cycles segment timings,
decoded frame counts, midpoints and renderer metadata. It does not relax
the quality gates. Use `--samples detail 29` to check a measured alternative
level against every checkpoint. The two midpoint PSNRs must round to
the same hundredth of a dB and differ by less than 0.005 dB before the
report can print a ratio. For the phone, the legacy release columns
`full_ratio` and `render_only_ratio` also require `--baseline timing.csv`
and passing the original speed limit. No interpolation between levels.
The separate `common_reference_ratio` column measures the cost of
matching midpoint PSNR. It requires `--reference-root` for both engines,
three isolated NeoBlender timings and a complete isolated Cycles movie.
It is independent of the original deadline. Continue using `verify.py`
with the original limits to determine whether to change the default.
These checks only establish midpoint agreement against the same Cycles
reference. Use `--reference-root DIR` for a complete set of unfiltered
Cycles images in `DIR/SCENE/r2048/NNN.png` (090 for phone, 012 for fast
and detail). Without this flag the archived phone reference is 2048 spp
and the other two are 512 spp. Both scores include the full signed RGB
offset. Mean channel errors and centered RMSE in display levels are
diagnostics only. The per-frame still regression uses its own independent
controls and cannot establish cross-renderer equivalence.

### Higher-fidelity temporal experiment

Enable both `NB_VIDEO_DENOISE=temporal` and `NB_VIDEO_TEMPORAL_QUALITY=1`.
Leave the second variable unset to use the original temporal budget.
The ordinary video path remains the default. The extra mode trades a
substantial number of camera paths for accuracy and is not a speed preset.

* Slow camera moves with static geometry keep the existing classification.
  The observation spacing is then capped at six frames. At a request of
  64 spp, observation queues target 222/215/117/27 paths. Disocclusions,
  sparse lighting probes, bevels and high-risk receivers get
  350/160/155/310 paths respectively. Bright rounded shoulders share
  the last queue with nearby receivers. Other glints retain 350 paths.
  Use the two one-sided slopes and the phase of the view interval to
  choose between interleaved and dense measurements. On dim receivers
  check for agreement between the projected footprints, with a tighter
  curvature bound than on bright surfaces. Run the heavy observation and
  repair queues serially, targeting 786432 paths per compact batch or one
  complete sample if larger. Keep the forecast
  if there is no local support for an untraced site. Fit a local
  linear model on the tangent, using only traced samples of the same
  object. Confidence falls with one-sided coverage. On dark diffuse
  receivers, a bounded filter uses forecast contrast to reduce highlight
  bleed. Check shadow bias against the independent high-sample windows.
  If a slow-view repair assigns the entire image to its highest tier,
  confirm that classification once before tracing. A command error
  propagates immediately. A second complete rejection still records
  zero history. With sample logging enabled, path_audit.py checks the
  NB_VIDEO_VISIBILITY line against the final repair counts, charges
  those paths once, and reconciles minimum and total history coverage.
  Near an endpoint, dilated foreground motion must agree with the
  visible hit after a round trip. With simple lens settings the display
  stage also buffers a centered window of three distinct images to
  suppress changes at sharp edges. Identical holds retain their length.
* For a stationary camera with object motion at 1080p, use 153/87/108/27
  paths for moving silhouettes, moving interiors, curves or changing
  grazing reflections, and other changing receivers. The first observation
  also uses the moving interior budget on front-facing flat surfaces, so
  long-lived history starts from a well-sampled estimate. Each 6 × 6 block
  has a 25-path lighting guide. Check the full 3 × 3 primary footprint,
  peak and coherent changes in the paired guides, and drift from the
  last refresh. A stable pixel can reuse its raw sums. Initialization,
  uncovered backgrounds and empty queues retain a one-path prefix.
  With complete coverage, launch just the changed pixels. The gather
  restores the skipped lanes from history before normalization and
  denoising. A guide with zero prefix still counts as an observation.
  The five-frame filter still validates and reprojects history.
* In a dense camera move around an unchanged subject and fixed target,
  try evenly spaced intervals of up to 12 frames. Require at least two
  intervals, fewer observations overall, an allowed span of at least 12
  and cumulative travel within 5% of subject depth per interval. Check
  forward and up alignment at each time. At 64 requested spp use a 9-path
  prefix, 101 paths on interior detail, 93 on endpoint detail and 64
  on rejected pixels. Reduce blending across the wider baseline, keeping
  the fine-detail visibility tests. Faster orbits, moving lights, moving
  cameras with object motion and small moving scenes keep their usual
  path selection. No movie IDs, reference
  data, screen coordinates or frame numbers are supplied to the estimator.
  The frame and crop coordinates used by the analysis are scoring inputs
  only.

### Temporal error attribution

After the full phone parity run, execute

```sh
python3 bench/video_denoise/temporal_probe.py "$OUT" "$DATA"
```

The probe decodes the timed clip, checks it against every score in
`phone-parity.csv`, and allocates excess temporal squared error on failed
transitions to independent motion, gradient and screen-space partitions.
Each must sum back to the original measured penalty. The display-space
triplet experiment is diagnostic only. Neither its output nor its metrics
can enter the official timing, movie or acceptance files. A synthetic
short flash tests the risk of attenuating real highlights.

### Path costs and edge transitions

Set `NB_VIDEO_SAMPLE_LOG=1` on the render process to record a per-frame
`NB_VIDEO_PLAN` on stderr, after classification and before dispatch. The
diagnostic reads back queue indices, so keep it off for normal delivery.
The tile size is 64 × 64. Counts refer to pixels and `extra0..3` to
additional paths beyond the common prefix. Guide paths are separate.
Include nominally empty tiles when averaging a region across frames.
The spatial map excludes prefix and guide paths. The frame totals
include both and are checked against the movie counters.

```sh
python3 bench/video_denoise/path_audit.py phone phone.err "$OUT/phone.json" "$OUT"
# Repeat for fast, detail and p8 before drawing the four-shot audit.
python3 bench/video_denoise/path_sheet.py "$OUT"
python3 bench/video_denoise/path_savings.py "$OLD_AUDIT" "$OUT" "$OUT"
python3 bench/video_denoise/edge_recheck.py "$OLD_MOVIES" "$OUT" "$DATA"
```

The edge check decodes the current lossless movie. It scores the union
of old and new failing transitions and checks the final two exposures
for exact equality. Run the ordinary parity and sweep gates first.

### Local shoulder check on the phone movie

Run `python3 bench/video_denoise/shoulder.py PREVIOUS CURRENT DATA TRUTH DEST`.
PREVIOUS and CURRENT contain the lossless 181-frame phone masters. DATA
contains the unchanged full-frame stills and 256 spp references. TRUTH
holds independently rendered, unfiltered 120 × 420 native windows at
(1000, 340), using the full 1920 × 1080 projection. Use `roi117_8192.png`,
`roi116_4096.png` and `roi118_4096.png`. A 256 spp control (seed 587) must
match the corresponding full-frame crop within rare one-code rounding
differences. Additional `roiNNN_4096.png` windows are included in the CSV.

The affected column was located on the previous movie. Average RGB across
rows 550–579 at x=1063, then compare its depression relative to the two
adjacent columns with the depression in the high-sample image. Also report
the worst discrepancy over x=1055–1071, and RGB PSNR over x=1030–1099 for
the full height of the window. No ground truth, absolute shot coordinates
or frame numbers enter the renderer. Use the regular parity and motion
checks for acceptance across the complete sequence.

### Keep both sides on the same transport model

Before running parity on a new renderer revision, check the frozen controls
against the full Git revision used to build the still renderer.

```sh
python3 bench/video_denoise/references.py "$DATA" "$OUT/controls.csv" "$REF_REVISION"
```

The manifest records scene, spp, frame, seed, denoiser, revision, path and
sha256 for 248 independent 64 spp stills, 248 raw 256 spp images, the three
512 spp calibration images and the five 512 spp sweep images. Use render
logs for the metadata and save hashes at capture. Hash each PNG as stored.
For the two P8 streams under DATA/p8 hash each 192 × 128 RGBA slice. Control
hashes detect later substitutions. Keep the build log and executable hash
as separate evidence of the revision used to produce the manifest.

When using the median with `movie_times.py --require-isolation`, keep the
FIFO batch log in the result directory. The three rows in runs.csv must
name distinct records from the completed leases in log.txt. An overlap,
invalid wall time or missing release invalidates the comparison even when
it affects only the fastest or the slowest of the three trials.

For raw controls only, the `video_frames` example accepts
`NB_REFERENCE_ROWS=270` together with `DENOISE=0`. Leave `RESIDENT`
unset. The camera and the seed use full-frame coordinates for every band.
Avoid this setting with filters that mix adjacent pixels across a band
boundary. Check a full-frame render against one produced in bands before
continuing. Report any measured rounding differences.

For a new comparison with the prior build, keep the three clean movies
and their original JSON files on *each* side. Capture identical input
scenes and flags, and keep a shared log. Run

```sh
python3 bench/video_denoise/timing_pair.py phone "$PRIOR" "$OUT" "$OUT/log.txt"
```

Each root contains trials/phone-times.csv with the fields scene, run,
record, seconds, chosen_median, spp, binary_sha256 and sha256. Save the
movies and logs as trials/RECORD/phone-rgb.mp4 and trials/RECORD/phone.json.
Publish the selected pair at the root as well. The comparison checks six
lease records, build consistency within each set, sample counts, output
settings and file identities. It measures runtime changes only. Evaluate
the selected movies against independent controls before claiming quality.

### Fixed and adaptive Cycles calibration

To search between integer Cycles levels without changing the NeoBlender
estimator, pass e.g. `24@0.03` to `cycles.py`. This is a *cap* of 24 spp
with the native adaptive stopping threshold 0.03, four minimum samples,
seed 0 and the same OIDN output. Bare integers remain nonadaptive. The
`rN` control is always fixed-rate, unfiltered and uses seed 587. Select a
setting on the calibration image, then run the entire movie with
`cycles_movie.py --samples 24 --threshold 0.03 --isolated`. Give
`movie_times.py` the same setting (`--samples fast 24 --threshold fast 0.03`
for the fast shot). The example numbers are illustrative. A checkpoint
with a different threshold or minimum is rejected. Always score the actual
timed, decoded midpoint again. A search result or a value interpolated
between two measured levels cannot certify a ratio.

### Temporal observation cost

`NB_VIDEO_SAMPLE_LOG=1` writes the session's transport, layer cache status,
per-observation GPU time and path plans. `path_audit.py` reconciles the plans
and writes `SCENE-observations.csv` for logs with GPU timestamps. Compute
ms per full-resolution sample as the sum of those times divided by the
sum of **observation** paths over width times height. The GPU timer excludes
low-resolution guides, the interior repair calls and host postprocessing.
For host costs, divide `timing.trace_call_ms` by the full-screen equivalent
of observation **plus guide** paths. Never divide by requested spp or
charge the interior repairs to the observations.

When a compact plan is present, the log also lists `NB_VIDEO_STAGES`.
The `SCENE-stages.csv` columns cover the uniform prefix, tiers 0 through 3,
then any trailing commands such as the temporal gather. They use completed
Metal command buffers in submission order, clipping overlaps just like
`trace_gpu_ms`. They add no synchronization points. For each planned key
the script checks coverage, nonempty queues and agreement with the GPU
total to 0.0001 ms. Tier meanings depend on scene motion and pass type.
Join on `frame` with `SCENE-paths.csv` and keep keys and repairs separate.
Run `python observation_cost.py DIRECTORY` to validate all four streams
and write `stage-cost.csv` and `observation-cost.csv`. The inclusive trace
timer also covers visibility, classification, reprojection, lighting
correction and the optional low-resolution guide. Their aggregate is
`other_gpu_ms`, outside the full-resolution observation and repair clocks.

The temporal session precomputes direction-independent integrals for
reciprocal material layers once. `NB_VIDEO_LAYER_CACHE=0` forces the
per-hit evaluation for a diagnostic run. Directional Cycles materials
bypass this prepass. A change to either interface's effective roughness
takes the original evaluation path for the affected sum.

### Matching the Studio lineup display

The original `film.blend` saves plain AgX at EV 0. The Studio lineup in
`film.nb` selects its own AgX Punchy implementation, EV +0.6 and a 0.1
vignette. Blender's similarly named look has a different transform.
Use the same Studio crate build for the movie and for `film_display.rs`.
For the Studio release build with panic abort, supply the exact three
rlib paths from that build (render, IR, Rayon) and its dependency directory.

```sh
rustc --edition 2021 -C opt-level=3 -C panic=abort -L dependency="$DEPS" \
  --extern neoblender_render="$RENDER" --extern neoblender_ir="$IR" \
  --extern rayon="$RAYON" "$B/film_display.rs" -o "$D/film_display"
locked blender -b "$F/film.blend" --python-exit-code 1 \
  -P "$B/film_display.py" -- "$D/film_display" "$F/q/cycref_chunks" \
  "$REFS/phone/r2048/090.png"
NB_CYCLES_STUDIO_DISPLAY="$D/film_display" python3 -B "$B/cycles_movie.py" \
  phone "$F/film.blend" "$O/cycles" --isolated --samples "$CAP"
```

Average four non-overlapping 512-sample Cycles chunks in scene-linear
space. The resulting PNG sidecar records the preset, total sample count,
input and output digests. The same predetermined display is applied to
every Cycles movie frame directly from linear HDR. The render time
includes the EXR handoff, display conversion and PNG write. Use a fresh
directory for each profile and pass `--reference-root "$REFS"` for
scoring. Never set this variable on a red ball or metal disc job.

To inspect the common-reference calibration visually, run
`python shared_sheet.py RESULTS REFERENCE_ROOT` after `movie_times.py`.
The sheet takes the native crops from the decoded, verified movies and
checks the reference digest again. The score labels cover the full image.
The same midpoint can have different edge errors or different signed
channel errors even when it passes the PSNR check.

### Check isolated retries

If a Cycles movie had to replace complete chunks with individually timed
frames after process overlap, retain the initial acquisition in
`first-pass/capture.jsonl`, the final `capture.jsonl`, the clean
`SCENE.jsonl` and the per-frame retry directories. Run the following
on the original results volume. The verifier checks hard links between
the retry cache and published chunks, the clocks, fixed settings and all
previously isolated measurements.

```sh
python3 -B "$B/replay_audit.py" phone "$O/ct10p96" "$O/phone-replays.csv"
```

The first render in a fresh process may cost more. Each replacement
includes the whole first render, image write and lossless encode. Compare
the replacement count alongside the total cost.

### Independent frames

`python3 -B "$B/held_frames.py" "$O"` checks the full-frame scores in
`other-frames.csv` against the decoded images and a separate Cycles 512
spp reference. It shows native crops with full-image and edge PSNR.
These extra frames do not participate in the fit or change a preset.
