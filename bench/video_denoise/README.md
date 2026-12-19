# Offline video denoising on Metal

The existing movie path remains the default. With zero shutter and path tracing,
`NB_VIDEO_DENOISE=still` renders every frame with the still renderer. It uses the
same seed and display transform as an independent image. This is the expensive
parity control. `NB_VIDEO_DENOISE=temporal` enables an offline pass on Metal for
at least 8 spp when both temporal processing and denoising are enabled.

The pass renders full-budget observations on a camera trajectory, with a maximum
gap of `NB_VIDEO_SPAN` frames (1–32). It projects those HDR buffers to a fresh
primary visibility field at each intermediate time. Occluders in the filter
footprint invalidate a source. Two outer observations estimate the rate of
illumination change with monotone cubic interpolation. The wavefront queue
re-traces silhouettes and disocclusions without spatial denoising. It uses
three times the requested sample count up to 192, or the request itself when
higher. No reconstructed colour feeds a later frame. This is intended for a slow dolly and static subjects. A moving
light card behind the eye is allowed, so rapidly changing reflected illumination
can still be interpolated incorrectly. Visible motion, fast pans, cuts, DOF,
material maps and volumes use the still path. See the returned video details
for the actual route. `temporal_keys` and `temporal_interiors` count full and
reconstructed frames, `temporal_repaired_pixels` sums the sparse queue lengths,
and `temporal_repair_spp` reports the local sample count. Exact matches with
the next independent observation count as `static_reuse_frames`.
`single_frame_gpu_frames` counts independent GPU frames. A zero count for
`cpu_frames` is required for GPU benchmarks.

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
scratch directory per run. `locked.py` acquires the shared flock/PID lease in
`bench/core/quiet.py` and rejects timing overlap (exit 75). The default lock path
is relative to this worktree. Set `NB_BENCH_LOCK` explicitly for another layout.

The original phone uses the Studio branch's lineup DSL, AgX Punchy and exposure.
`studio.py` builds a private git archive under target using Studio e23eb0c and
the current renderer. It never checks out or merges a branch. Build a baseline
CLI from f55be81 using the same Studio overlay for the new shots, or pass an
already built CLI in OLD. The archived phone movie is always the phone baseline.

```bash
export NB_BENCH_LOCK="$PWD/../../.gpu-bench.lock" NEOBLENDER_DAEMON=0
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
  if [[ "$s" == detail ]]; then
    locked blender -b "$D/$s.blend" --python-exit-code 1 -P "$B/cycles.py" -- \
      "$D/cy-$s" 12 48,52,56 >>"$D/cy-$s.log" 2>&1
  fi
  locked python3 "$B/compare.py" "$s" "$D/$s-old.mp4" "$D/$s.mp4" "$D/$s-still" "$O"
done
for seg in 80:100 0:39 40:79 101:140 141:180; do
  locked env NB_DENOISER=quality RESIDENT=1 "$BIN/examples/video_frames" "$F/film.nb" \
    1920 1080 64 "${seg%:*}" "${seg#*:}" 1 42 "$D/anchors" agx-punchy 0.6
done
locked "$BIN/examples/video_frames" "$F/film.nb" 1920 1080 64 80 100 5 42 "$D/still" agx-punchy 0.6
locked env DENOISE=0 "$BIN/examples/video_frames" "$F/film.nb" 1920 1080 512 15 165 30 587 "$D/phone-ref" agx-punchy 0.6
locked blender -b "$F/film.blend" --python-exit-code 1 -P "$B/cycles.py" -- \
  "$D/cy-phone" 90 48,64,96,128,36,40,44 >"$D/cy-phone.log" 2>&1
locked python3 "$B/compare.py" phone "$F/neoblender_lineup_1080p.mp4" "$D/phone.mp4" "$D/anchors" "$O" "$D"
python3 "$B/quality.py" "$D" "$F" "$O"
# Default video path with an exact camera stop, no temporal opt-in.
movie default "$BIN/neoblender" "${F}2/film4.nb" film4
locked "$BIN/examples/video_frames" "${F}2/film4.nb" 1920 1080 64 178 180 1 42 "$D/film4-still" agx-punchy 0.6
locked python3 "$B/tail.py" "${F}2/film4_nb.mp4" "$D/film4.mp4" "$D/film4-still" "$O"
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

The separate quality table uses renderer-specific high-spp references. The
phone's original frame 90 uses 2048 spp. The six additional phone samples and
the central frame of each new shot use independent raw 512 spp, seed 587.
PSNR is RGB over 8-bit display values, edge PSNR uses reference luma Sobel
magnitude above 80, and SSIM uses Rec.709 luma. Cycles times are measured
render-to-PNG with persistent data and include first-use overhead. No timing
extrapolation from a single frame is a measured full-sequence speedup.
