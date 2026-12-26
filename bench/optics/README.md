# CPU traversal and focus-pull fixtures

The three films under [examples/optics](../../examples/optics/) are editable
NeoBlender scripts. The benchmark freezes a camera pose for each one, adds
the [README interior](../../docs/images/readme/scenes/interior.nb), and
generates Orange Court, a courtyard with dense foliage. All five are rendered
at 1920 × 1200. Orange Court uses a fixed PRNG seed and no external assets.

## Measure traversal first

Use two checkouts with the same Rust toolchain, target flags and features.
The first counted version before the traversal changes is `73ee4983`.
Run these commands in **each** checkout, keeping the two binaries separate.

```sh
cargo build --release --locked -p neoblender-render --example walk_bvh4 --features bench-traversal
cargo build --release --locked -p neoblender-cli --bin neoblender
```

Then run the driver from the checkout containing these scripts. Set
`BASE` and `NEW` to the two **release output directories**. Use fresh
output paths and Python 3.9 or newer. No Python packages are required.

```sh
python3 bench/optics/trials.py --counts --same-work --threads 2 --spp 2 \
    "$BASE/examples/walk_bvh4" "$NEW/examples/walk_bvh4" .bench-counts
python3 bench/optics/trials.py --rounds 6 --threads 3 --spp 4 \
    "$BASE/neoblender" "$NEW/neoblender" .bench-times
```

* `counts.json` records closest-hit and shadow-ray totals separately. Divide
  nodes, triangle tests and leaf visits by **rays of that kind**, not by
  pixels. The five mask bins count node visits with 0 through 4 matching
  children. `--same-work` requires all counters to match. Omit it to evaluate
  a change intended to alter the number of visits.
* `times.json` records every pair and the median of the baseline/candidate
  ratios. The order alternates by round and by scene. Trace time isolates
  tracing, render time includes preparation, and wall time includes CLI
  startup and image output. Only the uninstrumented build is timed.
* Both passes use CPU, frame 0, seed 120, AgX Punchy, +0.35 EV, fixed samples
  and no denoising. This isolates traversal work and permits exact comparison.
  The driver checks **every complete PNG** against the first one for that
  scene. Hashes of both executables and every input are saved. Results here
  do not compare different render engines.
* Keep the machine otherwise quiet. For small timing differences, inspect
  individual pairs and repeat before interpreting a median.

## Check a focus pull

Generate the five stills and three films without running the benchmark.

```sh
python3 bench/optics/prepare.py .bench-scenes
for frame in 30 31; do
    NB_DENOISER=guided "$NEW/neoblender" eval .bench-scenes/relay-motion.nb \
        --device cpu -W 960 -H 600 -s 16 --seed 120 --frame "$frame" \
        --look agx-punchy --exposure 0.35 --pathtrace "relay-$frame.png"
done
```

Repeat at 96 spp. Inspect the copper strip across the top, the two coloured
knobs, the graduations, and the in-focus pointer on the silver dial. For
a quantitative comparison use an independently seeded high-sample reference
**per frame**. Subtract its frame-to-frame change before measuring flicker
so the motion of the camera does not count against the filter. Compare the
PNGs before any video compression. To render a movie, use the command at
the top of each motion script with FFmpeg available.

Amber has a saddle-leather wrap, visible stitching and a floor tangent to
the body. Zephyr rotates the blade assembly around the spindle at 80 rpm.
At 24 fps the angle changes by 20 degrees per frame. The wire, grille and
housing stay fixed. The static Zephyr pose samples the rotation at frame
15.25, so the still and the animation share the same geometry.

The Zephyr command renders frames 0–59 with a 180° shutter. Each exposure
starts at the frame time and lasts 1/48 s, so a blade sweeps 10°. The CPU
renderer divides **16 total samples** among 16 midpoint poses, averages
linear colour and both guides, then denoises once. Four poses at the same
sample budget leave four visible edges on a fast blade. Keep key 60 for
the end of the final exposure. Rendering that key itself would hold the
rotor still.

For an uncompressed comparison use `NB_VIDEO_RGB=1` with the command at
the top of `zephyr-motion.nb` and decode the RGB frames. Repeat with
`--shutter 0` for a motion-free control. Check the tips behind the grille
at frames 20 and 21, the fixed gold wires and the plinth dial. A still
render at an integer frame has no shutter interval.

## Inspect fine highlights at fixed sample count

Run the commands on the first line of the three example files with
`NB_VIDEO_RGB=1`. These specify `NB_DENOISER=guided` to match the Web
preview. Keep each frame's exposure, seed, shutter, view and dimensions
identical between revisions. Extract RGB PNGs before compression to
4:2:0. Compare Zephyr and Amber at frames 20 and 21, Relay at 30 and 31.
Use a separate high-sample render of **each exposure**, including the
moving blades, as a reference. A shutter-off reference cannot measure
noise in a shutter-on image.

The residual at each pixel is the displayed Rec.709 luma minus the
reference luma. Subtract a Gaussian blur of that residual (sigma 1 px,
radius 3 px) and report its RMS and the fraction of absolute values above
10 on the 0–255 scale. Include a halo when filtering a crop. Report edge
response separately by projecting the candidate gradient onto the
reference gradient where the latter has magnitude at least 8. This keeps
isolated spikes from counting as resolved detail. For adjacent exposures
measure the difference of their reference-subtracted residuals. Also
inspect the original frames as fine motion and denoising in the reference
can bias all three measures.

## Inspect fine ridges and slow changes in the same focus pull

For Relay at 960 × 600, inspect two different scales on both frames.
Coordinates below are half-open, measured from the top left.

* Average luma down the fluted side of the teal control, x 642–725,
  y 196–229. Take the difference of 0.7 and 3 px Gaussian blurs of
  the resulting one-dimensional profile. Report its dot product with
  the reference profile divided by the latter's squared norm. Check
  their correlation as well. Randomly raising local contrast can
  increase the profile energy without bringing the grooves back.
* On the copper strip, x 140–794, y 79–92, take the difference of 2
  and 12 px Gaussian blurs of the luma residual (truncate at 3 sigma).
  Use a 36 px halo or more. Report RMS over the strip. Difference the
  filtered residuals of frames 30 and 31 before taking RMS to measure
  how the patches move. This metric has different units of comparison
  from a direct frame difference on a compressed movie.

Keep a separate comparison against a high-sample image without
denoising. The high-sample reference can still contain path noise.
