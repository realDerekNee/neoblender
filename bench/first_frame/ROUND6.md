# First PNG on a new file, round 6

Use the [round 5 setup](ROUND5.md) with a fresh Metal archive built
from the R6 product shaders. The new product default uses no radiance
clamp, no glossy filter and a glossy depth limit of eight. The physics
profile and custom settings that change shader code bypass the archive.
On the shared M4 Pro, acquire the workspace FIFO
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
pack=target/installed-still-r6
trial=target/r6-trial
"$lock" --run python3 bench/first_frame/pack.py "$pack"
# Leave the cooldown before the next lease.
"$lock" --run python3 bench/first_frame/new_scene.py classroom neo "$trial/open1/classroom" \
  --still-only --pipeline-pack "$pack" --bulk-mesh --render-graph-only \
  --short-pacing --shared-upload --early-bvh --fine-bands --overlap-geometry \
  --chart-workers 3 --mip 160 --spp 12 --camera-only-bakes
# Leave the cooldown before the next lease.
# The Monster 360-line group is stopped. Run the separate 180-line diagnostic.
"$lock" --run python3 bench/first_frame/new_scene.py monster neo "$trial/diagnostic/open1/monster" \
  --height 180 \
  --still-only --pipeline-pack "$pack" --bulk-mesh --render-graph-only \
  --short-pacing --shared-upload --early-bvh --fine-bands --overlap-geometry \
  --chart-workers 3 --mip 160 --spp 12 --camera-only-bakes \
  --material-workers --share-source --split-collection BAT
scene=classroom
"$lock" --run python3 bench/first_frame/new_scene.py "$scene" cycles "$trial/open-cycle1/$scene"
# Use the same 180-line diagnostic for the paired Monster control.
"$lock" --run python3 bench/first_frame/new_scene.py monster cycles \
  "$trial/diagnostic/open-cycle1/monster" --height 180
```

For the first render after opening the file, add `--barrier` to **both**
engines and use the `press` and `press-cycle` prefixes. In this trial
the main host has opened the file, without a viewport evaluation.
The Classroom chart hosts also open the entire file and then stop.
Monster's auxiliary readers begin only at the render request. No host
computes an atlas or a render graph before that request. A separate cold
control uses the regular full-host launcher, forced shader compilation
and process startup as in round 5. This control does not use the new
request-local fanout. Use a new tag and no archive, with 12 samples and
160-pixel parameter tiles on both scenes. The recorded Monster cold
control omitted the separate sky worker. Replay it offline only.
The following is the Classroom cold control.

```sh
"$lock" --run python3 bench/first_frame/run.py classroom fast "$trial/cold/classroom" \
  --tag raw1 --height 360 --spp 12 --still-only --uncached-shaders \
  --short-pacing --early-materials --eager-shaders --parallel-geometry \
  --stream-charts --chart-workers 3 --world-worker 4 --bake-threads 4 \
  --mip-size 160 --bulk-mesh --render-graph-only --shared-upload --early-bvh --fine-bands
```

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
  Overlapping this work preserves sample order and denoiser weights.

## Shared vertices and partial updates

A direct opaque upload uses the completed shared vertex buffer as the
reference for the next local edit. Resizing an isolated block creates a
new AS, retaining the old capacity and splicing the affected range where
possible. Neither operation creates a hash table for the entire scene.

For a position edit, each moved old coordinate must map to one new
coordinate. Count all instances of those old coordinates across the
unchanged buffer before writing. A greater count than the number of
moved slots means an unmoved copy would split a shared corner. This
requires a rebuild. The scan uses an 8 KiB negative filter and compares
full keys for hits. Signed zero is canonicalized. Changed vertex slots
must be ordered and unique. Scanning also protects vertices first merged
during a previous refit. The indexed fallback still checks both opacity
classes in their original acceleration structure order. A new snapshot
without a verified predecessor cannot reuse a direct AS by count alone.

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

The 180-line edit groups use 8 samples for Classroom and 12 for Monster,
plus a 4-sample tier for both. The 360-line first-frame comparison uses
12 samples for both. Do not combine timings across these resolutions.
The full references use ordinary Blender exports without shared uploads.

## Measurements after the R6 physics port

The initial 10-sample, 144-pixel Classroom preset missed both quality
gates under the new transport. The report retains those results. The
qualified 360-line comparison uses 12 samples and 160-pixel tiles. The
Monster files come from the complete post-port run on `f5064358`. A
subsequent render-button trial hit ErrorHang during refinement. Its
batch was discarded and the 360-line Monster group was stopped.

In the evidence archive, `main/revisions.json` identifies the measured
code for each scene. The `control` folder holds both 360-line scenes
on `f5064358`. The Monster data and paired Cycles trials are shared
between the folders. The Classroom 360-line trials are independent.
The complete 96-edit series and the ordinary full exports are from
`f5064358`. For `31cfa27e`, only the 24 Classroom high-tier basic edits
completed. An ErrorHang in the subsequent structural group stopped
the real-scene GPU work. No timing or pixel claim is made for those
unfinished trials.

The optional `--height 180` on both engines and on `compare_new.py`
requires matching native 180-line references. This diagnostic was
not run. It cannot qualify for the 360-line 500 ms target. Leave the
stopped configurations off on the shared machine. Use the archive
for offline checks.

```sh
python3 "$DATA/recheck.py" "$DATA"
python3 bench/first_frame/verify_round.py "$DATA/control" \
  --edits "$DATA/edits" --full "$DATA/full"
python3 "$DATA/physics/harness/port_check.py" --out "$DATA/port/physics/metal"
python3 "$DATA/physics/harness/port_check.py" --out "$DATA/physics/metal"
```

## Recorded medians on M4 Pro

All entries are milliseconds through the PNG write. The preinstalled
groups exclude an empty Blender process startup. The forced build includes
startup. Neo uses the passing 12-sample settings for these comparisons.

| Scene and revision | New file | Cycles | Render after open | Cycles | Forced build |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classroom f5064358 | 927.3 | 1444.8 | 788.3 | 1479.3 | 2802.6 |
| Classroom 31cfa27e | 727.2 | 1444.8 | 724.4 | 1479.3 | 2829.2 |
| Monster f5064358 | 1253.1 | 2214.2 | 769.2 | 1987.1 | 2263.1 |

The port passed 36/36 image checks and produced zero differing RGBA
pixels for 96/96 edits. Only 78 edits took less than 100 ms. Classroom
on the revised validation also passed 18/18 images and matched all
24 completed edits, 23 below 100 ms. Its slowest move fell from 181.95
to 102.08 ms. Across six moves and undos the median rose from 52.54
to 66.70 ms as guarding newly coincident positions required two more
rebuilds. Both revisions passed the two CPU and Metal transport profiles
with 45/45 common and 6/6 small-light checks. The separate fixed-budget
spatial test passed 7/9 in both profiles. The two port scenes exceeded
the spatial limit.
