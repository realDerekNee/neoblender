# First PNG on a new file, round 6

Use the [round 5 setup and cold control](ROUND5.md). The installed Metal
libraries are unchanged. On the shared M4 Pro, acquire the workspace FIFO
for all GPU work and timing. Keep each lease to about five minutes and
allow at least 30 seconds before rejoining. Stop on a reset. The 360-line
runs use a serial queue and the fine band cap of 16,384 paths. The previous
ErrorHang experiment remains excluded.

## Reproduce the paired requests

Start each invocation with a fresh destination. The main clock covers
reading a new file through return from the PNG write. Empty Blender hosts
are ready beforehand. The Metal process starts inside the interval. Use
the same seed, resolution and camera for both engines. Repeat three times
with a fresh process pool each time. These commands illustrate individual
leases. They can also share a single bounded lease.

```sh
export NB_BENCH_STOP_ON_RESET=1
lock=../../neoblender-renderer/tools/gpu-lock.sh
pack=target/installed-still
trial=target/r6-trial
"$lock" --run python3 bench/first_frame/new_scene.py classroom neo "$trial/open1/classroom" \
  --still-only --pipeline-pack "$pack" --bulk-mesh --render-graph-only \
  --short-pacing --shared-upload --early-bvh --fine-bands --overlap-geometry \
  --chart-workers 3 --mip 144 --spp 10 --camera-only-bakes
# Leave the cooldown before the next lease.
"$lock" --run python3 bench/first_frame/new_scene.py monster neo "$trial/open1/monster" \
  --still-only --pipeline-pack "$pack" --bulk-mesh --render-graph-only \
  --short-pacing --shared-upload --early-bvh --fine-bands --overlap-geometry \
  --chart-workers 3 --mip 160 --spp 12 --camera-only-bakes \
  --material-workers --share-source --split-collection BAT
# Repeat the Cycles command for each scene.
scene=classroom
"$lock" --run python3 bench/first_frame/new_scene.py "$scene" cycles "$trial/open-cycle1/$scene"
```

For the first render after opening the file, add `--barrier` to **both**
engines and use the `press` and `press-cycle` prefixes. In this trial
the main host has opened the file, without a viewport evaluation.
The Classroom chart hosts also open the entire file and then stop.
Monster's auxiliary readers begin only at the render request. No host
computes an atlas or a render graph before that request. A separate cold
control uses the regular full-host launcher, forced shader compilation
and process startup as in round 5. This control does not use the new
request-local fanout.

## What runs concurrently

- Three CPU workers use four bake threads each. Classroom uses all three
  for UVs. The third handles the sky first. Ordered guesses for instance
  color intervals are bake hints only. An exact evaluated manifest
  including domains and material sockets must match before promotion.
- The Monster source is a single, self-contained gzip file. Expansion,
  stream validation and writing a request-local uncompressed copy all
  count towards file time. No mesh, chart or opened scene survives the
  request. Files with external dependencies cannot use this path.
- A separate Blender library reader evaluates the selected, flat mesh
  collection in RENDER mode. The Skin modifiers stay together on one
  thread. The main graph excludes this collection, reconstructs its draw
  order and reserves material slots. The renderer reads the two streams
  at their logical offsets without copying the auxiliary file into the
  primary file. Validation covers order, material IDs, lengths and
  completion from both hosts. Unsupported dependencies fail the trial.
- After GEOMETRY_READY the renderer loads corners, validates ranges,
  submits the opaque acceleration build and prepares shared buffers
  while the chart workers finish. Reuse requires immutable ordered
  triangles and matching final material classes. Edits invalidate pending
  data. CPU encoding of the next band can overlap the current band.
  Submission still waits for successful completion and the pacing break.
  There is no change to sample order, transport or denoiser weights.

## Inspect one request or recheck all images

```sh
python3 bench/first_frame/timeline.py "$DATA/main/open1/classroom"
python3 bench/first_frame/timeline.py "$DATA/main/cold/monster" --tag raw1
python3 bench/first_frame/verify_round.py "$DATA/main" \
  --edits "$DATA/edits" --full "$DATA/full"
```

In a timeline the disjoint `phases` sum to `png - capture`. The separate
geometry, build, upload and wait durations can overlap. The inter-command
gap is time outside this renderer's trace commands, after deducting
deliberate pauses between submissions. It cannot establish device-wide
idleness. The first-frame clock excludes file hashing and the subsequent
384-pixel material refinement.

The offline verifier checks three independent opens, three render-button
requests and three uncached launches per scene. Each preview and each
refinement is graded against both independent 512-sample Cycles images.
Each RGB PSNR, SSIM and detail PSNR must meet the best corresponding
measured 4-sample MetalRT + OIDN score. It also checks exact RGBA for
the separate 180-line edit trials, including undo and structural edits.
