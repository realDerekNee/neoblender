# First render with Blender running

This measures the experimental bridge on an M4 Pro using Blender 5.3. Start in
the worktree root. See [the setup](README.md) for the two original demo files
and [the pack builder](pack.py) for the two installed Metal specializations.
Build the optional native helper with `sh bench/first_frame/build_mesh.sh`.
Use the same matching pack throughout a comparison.

## Clock boundaries

* One invocation starts a fresh background Blender host with an empty factory
  file. For Neo it also starts idle processes for CPU parameter baking. Every
  process acknowledges readiness before it receives the first filename. All
  hosts are closed at the end. The report includes the preparation interval.
* In the ordinary trial the common clock starts at the file request. It
  includes the original .blend read, graph evaluation, all exports, the new
  renderer process and GPU work through a complete AgX PNG. Each trial has a
  new scratch directory. The GPU pipeline must hit the read-only binary
  distribution. No cached geometry, prepared scene, accumulation, chart,
  guide or image is an input.
* A separate `--barrier` trial opens a fresh file in each full-scene host and
  waits for all of them before submitting the first render command. Any
  material-only hosts remain empty until that command. The timer starts
  before any authoring graph extraction, texture baking or renderer startup.
  Compare `first_command_ms` across these trials. For Cycles the narrower
  `button_to_png_ms` starts immediately before Blender's render operator.
  The complete file-to-PNG value is retained in both cases.
* Launching a new Blender process with `--uncached-shaders` in the original
  driver is a third experiment. It forces a new pipeline and denoiser build
  with unique variants and disables app caches. OS pages and private driver
  caches are left in place.

## Reproduction

Run every timed or GPU job through the workspace FIFO. Keep leases short
and leave at least 30 seconds before rejoining. Use one output directory
per request. Never overlap a performance measurement with a build.

```sh
cargo build --release --offline -p neoblender-render --example production
sh bench/first_frame/build_mesh.sh
python3 -m unittest discover -s bench/first_frame
python3 -m unittest discover -s bench/production
```

Example for a single pair on the shared Mac. Set `pack` to an unpacked
read-only pack. Use independent names for all repeats. Run the same commands
with `--barrier` on both sides in new folders for the command-only trial.
For Monster use 12 spp and 160-pixel tiles. Replace `--world-worker 4`
with `--material-workers`, retaining the three chart workers. Set the scene
name on both sides.

```sh
lock=../../neoblender-renderer/tools/gpu-lock.sh
pack=target/installed-still
trial=target/first-open/1
"$lock" --run python3 bench/first_frame/new_scene.py classroom neo "$trial/neo" \
  --still-only --pipeline-pack "$pack" --bulk-mesh --render-graph-only \
  --short-pacing --shared-upload --early-bvh --fine-bands \
  --chart-workers 3 --world-worker 4 --mip 144 --spp 10 --camera-only-bakes
# Rejoin after the cooldown, or put both commands in one bounded lease.
"$lock" --run python3 bench/first_frame/new_scene.py classroom cycles "$trial/cycles"
```

For the compiler-cold group, use a new folder, `--uncached-shaders` and
no pipeline pack. Repeat three times with a unique tag per run. For Monster
omit `--world-worker 4` and set 12 spp and 160-pixel tiles. This group uses
the regular process launcher, which opens the full scene in each host.

```sh
"$lock" --run python3 bench/first_frame/run.py classroom fast target/cold/classroom \
  --tag raw1 --height 360 --spp 10 --still-only --uncached-shaders \
  --short-pacing --early-materials --eager-shaders --parallel-geometry \
  --stream-charts --chart-workers 3 --world-worker 4 --bake-threads 4 \
  --mip-size 144 --bulk-mesh --render-graph-only --shared-upload --early-bvh --fine-bands
```

## Geometry, parameter pages and verification

Only the Blender render callback accesses RNA. It keeps the evaluated
graph alive, borrows contiguous arrays on the tested layout, and validates
shape, endpoint values and stride. Other layouts use owned arrays via
`foreach_get`. One native batch scatters triangle ranges in source order.
Four lanes operate on disjoint output spans. The final partial four-row
matrix tile uses Blender's original NumPy operation to preserve each bit.
Per-instance transforms, material variants, UV seams, mirrored winding
and corner color overlays remain distinct. Non-mesh conversion retains
the portable path. The render graph must report successful completion
even if the renderer has already consumed the closed geometry files.

The independent CPU pool predicts whole UV pages. Each predicted manifest
has to match the evaluated one before publication. An optional dedicated
panorama host never receives UV work. A complete preview starts tracing
with lower-resolution parameter pages. After the first PNG, full 384-pixel
tiles replace them in the same order and the renderer traces the full
frame again. There is no temporal accumulation across the two images.

Two additional switches apply to `new_scene.py` only.

* `--camera-only-bakes` skips emission sampling tables for unlit parameter
  planes and disables world importance sampling in the empty panorama scene.
  All changes apply to temporary data. The traced scene keeps its lighting.
* `--material-workers` allows a single full-scene host and loads local
  material IDs and their dependencies via Blender library append in the UV
  hosts. The main host owns the environment. This option requires
  `--render-graph-only` and excludes a dedicated world worker. Use it only
  for self-contained static scenes such as Monster. The path rejects external
  libraries, portal cards, animated material trees, noninitial frames and
  render texture limits. For Classroom retain full-scene workers to preserve
  linked library names. A material-only host is used for one request.

On a fresh single-AS request, `--shared-upload` fills new shared Metal
buffers directly from disjoint ranges. `--early-bvh` can issue one opaque
AS build during material and light preparation. Before the first trace,
the driver waits for successful completion, checks opacity, layout and
capacity, and compares all vertex bytes against the final prepared input.
A layout or geometry mismatch takes the ordinary path. GPU errors end the
trial. `--fine-bands` limits a preview or refinement command to 16,384 paths
at these resolutions with one command in flight.

Use the two independent 512-sample Cycles references and three real 4-sample
Cycles MetalRT + OIDN outputs for each timing group. The verifier takes the
strongest observed value per metric and reference. It checks RGB PSNR, SSIM
and detail PSNR for both preview and refinement. Missing pipeline hits,
mixed settings, repeated requests and changed output pixels invalidate a
comparison. Compare edits separately with [verify.py](verify.py), including
undo steps, against fresh ordinary Blender exports.

Put the corresponding `refA` and `refB` PNG and JSON files beside the
first Cycles result. The offline comparison does not use Metal.

```sh
python3 bench/first_frame/compare_new.py \
  --neo target/first-open/{1,2,3}/neo --cycles target/first-open/{1,2,3}/cycles
```

To check the whole round, extract the evidence archive into `$DATA`. This
also validates both independent command trials, all six cold launches,
and edited and undone frames against the 28 ordinary full exports. The
verifier requires the exported PNGs and JSON logs. It uses no scene cache,
Blender executable or GPU.

```sh
python3 bench/first_frame/verify_round.py "$DATA/main" \
  --edits "$DATA/edits" --full "$DATA/full"
```

In `main/`, Neo and Cycles groups use the prefixes `open`, `open-cycle`,
`press` and `press-cycle`, each followed by a trial number 1–3 and a scene
subdirectory. `cold/<scene>/` stores independent `raw1` to `raw3` files.
Checks fail if a material-only worker reads ahead of a command, a preinstalled
pipeline misses, a forced compilation was reused, or a fresh image changes.

## Measurements

Median milliseconds across three independent trials, Apple M4 Pro, Blender
5.3.0. Seed 42. Classroom is 640 × 360 and Monster is 360 × 360. New-file
and command groups used `d93ea761`. Cold compiles used `1316aa26`, with the
same rendering core and the original standalone Blender launcher.

| Interval | Classroom | Monster |
|---|---:|---:|
| New .blend to preview, Neo | 703.0 | 1077.9 |
| New .blend to PNG, Cycles | 1514.5 | 2134.5 |
| New .blend to full tiles and second PNG, Neo | 1901.1 | 1911.9 |
| First command to PNG, Neo | 771.0 | 736.3 |
| First command to PNG, Cycles | 1981.9 | 1907.2 |
| Blender startup alone in the cold group | 698.4 | 700.8 |
| Forced compilation including startup, Neo | 2177.7 | 1893.4 |

Both scenes missed the 500 ms target. The corresponding main-host read
times were 65.6 and 318.6 ms. Geometry was ready at 336.8 and 802.5 ms.
An additional 64.8 and 5.9 ms elapsed before handoff. The first render,
denoising and output after handoff took 301.4 and 267.9 ms. Individual
medians can come from different trials. Idle host preparation was 726.0
and 939.7 ms for Neo, 584.2 and 595.7 ms for Cycles.

At `1316aa26` the full-scene worker groups took 874.2 and 1405.7 ms to open
and render. Their command-only times were 1071.4 and 664.7 ms. Loading
Monster's materials on demand moves that work into the command interval.
Its command-only time rose 71.6 ms. CPU load varied between groups.
All 12 new-file and command requests produced the same geometry, overlays,
parameter pages, panorama where applicable, preview and final PNG hashes as
their full-worker counterparts. All 36 Neo images across the three groups
passed both reference comparisons.

For live edits use the normal 180-line dispatch with `--short-pacing` and
`--shared-upload` on a validated snapshot. Classroom used 8 spp and Monster
used 12 spp. Both also ran a 4 spp sweep. Across 96 edits and undo steps,
the 48 main-tier basic edits had a 37.85 ms median and a 49.57 ms maximum.
The 24 main-tier topology and node edits peaked at 81.19 ms. The same 96
edits using `--fine-bands` peaked at 99.51 ms. Both sweeps were identical
to the 28 independent ordinary exports at every RGBA display pixel.

Physics ports from `audit/port-r5-first-frame` were applied in order
(`cea0c5e`, `733274e`, `7860928`, `82ae494`). CPU and Metal both passed
45/45 physics and 6/6 small-light checks in reference mode. Product defaults
passed 36/45 and 3/6. The separate fixed-budget Metal comparison passed
9/9 means and 7/9 spatial checks.

A separate exploratory Monster run with ten graph threads failed during
full-tile refinement with Metal ErrorHang. The trial was discarded and
stopped without retry. Formal 360-line trials used six Monster graph
threads and serial fine bands. The cause of that failure remains unknown.
