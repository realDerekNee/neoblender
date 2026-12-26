# Eight-frame camera checks

Run on the Studio with the guarded CI artifacts. Both worker directories
must contain an executable `neoblender`. Use the Python environment from
[the stills procedure](README.md), with FFmpeg and libx264rgb installed.
Use fresh paths under an existing directory. The unit tests only exercise
synthetic CLI receipts and pixel arrays.

```sh
python -B scripts/gpu_review/motion_test.py
python -B scripts/gpu_review/motion.py --artifacts "$ARTIFACTS" --scene zoom --out "$BATCH/zoom"
python -B scripts/gpu_review/motion.py --artifacts "$ARTIFACTS" --scene focus --out "$BATCH/focus"
```

Each shot takes three separate Studio FIFO tickets. The main CPU control
runs first. Zoom then runs main and candidate, focus reverses the GPU
order. Even the CPU worker initializes the Metal device guard. The FIFO
watchdog limits each ticket to 570 seconds, including encoding and decoding.
The disk monitor requires 4 GiB free and polls the volume during worker
execution. The first failure ends that shot. Keep its output and skip it.
Never repeat a failed GPU shot.

Both clips use 224 × 128 pixels, 8 fps, a half-frame shutter and the normal
movie seed sequence. Each Metal worker uses 8 spp across two intervals and
Metal NN denoising. The CLI and command receipts must show the same RT
device registry ID, all submitted commands complete below 100 ms, positive
trace and denoise/post GPU durations, no CPU or still fallback, and eight
full-film shutter count checks. The denoiser name and timings describe the
whole clip. Only the sample audit is per frame. Review the worker logs and
lease records under `tickets/` for the raw evidence.

The control uses main CPU, 64 spp, eight midpoint poses and guided denoising.
This is a motion diagnostic. The control has its own sampling and filter
error. It cannot establish Cycles parity, an absolute flicker score or a
speedup. No comparison uses archived images. RGB H.264 with CRF 0 keeps
display bytes through the video path. The three `shot.mp4` files and their
losslessly decoded `00.png` through `07.png` frames are retained for review.

## Read the contact sheet

In `review.png`, each row shows CPU, main, candidate, then the two magnified
temporal errors. On each Metal sequence let `E[t] = GPU[t] - CPU[t]` in
display RGB byte units. The last two columns show
`min(255, 4 * abs(E[t] - E[t-1]))` per channel. Frame 0 has no preceding
frame. In `result.json`, `frame_rmse` covers eight frames and
`temporal_rmse` and `temporal_mae` cover seven signed differences before
magnification. `worst_transition_end` identifies the second frame of the
largest temporal RMSE. Inspect both adjacent frames at 200% nearest-neighbor.

- [Zoom](motion_zoom.nb) moves the camera back 12 cm while the lens changes
  from 37 mm to 58 mm. Both charts should enlarge smoothly. Inspect the
  vertical stripes and ring for trails, discontinuities and doubled edges.
- [Focus](motion_focus.nb) keeps the 50 mm camera fixed at f/1.1 and racks
  focus from 0.83 m to 1.775 m. The teal stripes should soften and the
  orange card's stripes should sharpen. Look for a sharp afterimage or a
  sudden exposure jump. `bar_contrast` records the mean absolute adjacent
  horizontal luma difference in fixed 40 × 18 patches at (43,48) and
  (137,63) for each frame. Noise can inflate it. Check the PNGs directly.

A complete run ends in `needs_manual_review`. Record any visible failure
with the affected frames. A low mean can hide a one-frame trail.
