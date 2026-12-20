# R8 · First PNG and resident edits

This experiment uses the two [production inputs](../production/scenes.sha256)
on an M4 Pro with Blender 5.3. The timed revision is `dd2279a8`.
The report and offline verification package are in the workspace under
`neoblender-renderer/first-frame/r8/`.

## Results

| Scene | New file, ms | Cycles, ms | Render button, ms | Cycles, ms |
| --- | ---: | ---: | ---: | ---: |
| Classroom | 536.80 | 1425.51 | 483.01 | 1375.61 |
| Monster | 706.85 | 1985.58 | 558.21 | 1705.27 |

All values are medians of three fresh requests. Classroom missed
500 ms by 36.80 ms. Monster finished below 800 ms on all three
requests. The paired suite passed 24/24 images. Classroom's
median-latency request had 24 trace commands, 26.23 ms of gaps and
46.10 ms from geometry handoff to renderer entry. Its final preview
page arrived at 296.55 ms. The next 227.22 ms of rendering through
PNG alone would put it past 500 ms even with zero further setup.

The independent cold diagnostic stopped on the first Monster trace
with ErrorHang. There is one completed Classroom run at 2359.81 ms,
including startup. Both its PNGs passed. There is no cold median for
this revision. The failing combination was disabled without a retry.
The last two complete comparison suites at `71fd4303` each passed
36/36. Its resident campaign matched 96/96 independent full exports,
all below 100 ms, median 56.01 ms and maximum 91.08 ms. The next
campaign was scheduled after the interrupted diagnostic and did not run.
The later renderer change affects the streamed world hint and 640 × 360
pre-encoded commands. The measured 180-line live schedule is unchanged.

Both engines start the primary clock when an empty, already running
Blender host is given the path. There is no loaded scene, texture, or
geometry cache. The installed pack holds two Metal pipeline variants.
The button trial starts at a separate barrier after opening the file.
The cold group launches Blender and forces a unique compilation per
request through the single-launch driver. All three measurements end
at the first completed PNG write. The refinement follows separately.

The 360-line acceptance test compares RGB PSNR, 7 × 7 SSIM and detail
PSNR to two independent Cycles 512 spp anchors. For each reference and
metric, every first and refined PNG must reach the best result from
three matched Cycles 4 spp + OIDN controls. Source Cycles bounce limits,
clamps, glossy filtering, caustics and pixel filter settings are recorded
on both sides. Both engines use seed 42.

## Reproduction

Use a fresh output directory per request. Build the native helper and
the production example together. The workspace pack below was verified
on the test Mac. To build for another device, see [R5](ROUND5.md).
Run only through the shared GPU FIFO, with a single ticket and about
five minutes per lease. Stop at the first device error, release the
lock, and leave that configuration disabled. The R6 exclusions still apply. Also
skip the R8 Monster 360-line 11 spp fast streamed forced compile with bounded grouped bands.
The driver rejects it before starting Blender.

```sh
set -e
cargo build --release --locked -p neoblender-render --example production
sh bench/first_frame/build_mesh.sh
PY=../.nb-venv/bin/python
LOCK=../../neoblender-renderer/tools/gpu-lock.sh
DIR=$(mktemp -d target/r8-demo.XXXXXX)
PACK=../../neoblender-renderer/first-frame/r8/metal-still-m4pro.zip
unzip -q "$PACK" -d "$DIR/pack"
export NB_BENCH_STOP_ON_RESET=1
"$LOCK" --run "$PY" bench/first_frame/new_scene.py classroom neo "$DIR/classroom" \
  --still-only --pipeline-pack "$DIR/pack" --spp 12 --mip 160 --chart-workers 3 \
  --bulk-mesh --render-graph-only --shared-upload --camera-only-bakes --early-bvh \
  --overlap-geometry --stream-mesh --defer-full --short-pacing --fine-bands \
  --group-bands --native-stream --subdivision-host 2 --worker-plan \
  --preview-pages 96,96,96,96,144,160,160 --page-route 0,1,2,2,1,0,2
sleep 35
"$LOCK" --run "$PY" bench/first_frame/new_scene.py monster neo "$DIR/monster" \
  --still-only --pipeline-pack "$DIR/pack" --spp 11 --mip 160 --chart-workers 3 \
  --bulk-mesh --render-graph-only --shared-upload --camera-only-bakes --early-bvh \
  --overlap-geometry --stream-mesh --defer-full --short-pacing --bounded-bands \
  --group-bands --material-workers --share-source --split-collection BAT \
  --static-mesh --scene-only --residual
sleep 35
"$LOCK" --run "$PY" bench/first_frame/new_scene.py classroom cycles "$DIR/classroom-control"
sleep 35
"$LOCK" --run "$PY" bench/first_frame/new_scene.py monster cycles "$DIR/monster-control"
```

Add `--barrier` on both sides for button trials. The full suite alternates
order and repeats each case on new hosts. The archive records
the attempted cold schedule for audit purposes only. Use the commands
above for the installed-pipeline requests. Check the first command and its refinement separately.

## Concurrency and safety

* Classroom reads ordinary meshes on the primary render graph. Two
  independent serial helpers realize subdivision meshes. The main graph
  owns object order, instance IDs, visibility, materials and transforms.
  Parallel Blender subdivision changed exported geometry bytes on this input.
  Validation checks source identity, draw order, material slots, attributes
  and byte ranges before consuming the auxiliary data.
* Four native lanes transform numerical buffers and write disjoint ranges.
  No background thread calls Blender RNA. A ticket advances the readable
  prefix only after all preceding position and corner writes finish.
  The renderer decodes closed ranges, preserving original face indices
  through degenerate-face rejection. Final object, material and overlay
  bindings use the evaluated manifest. The first available world hint
  starts environment preparation while geometry is still arriving.
* The first chart worker predicts material pages. The final graph must
  confirm each manifest exactly. Mismatches force a fresh bake. The sizes
  and routes above belong to the seven-page Classroom layout. Do not
  apply that tuple to other scenes. Full 384-pixel tiles start after the
  first PNG and are traced from sample zero.
* Monster validates a shared expansion of the compressed source before
  publishing it. Its primary reader appends a single self-contained local
  scene to a fresh factory host. Unsupported external references and
  conflicting names are rejected. The original file is opened for a
  button trial. Material readers and an auxiliary collection reader
  run beside the main graph. Reading the original compressed file twice
  cost more time and remains a separate experiment.
* The provisional opaque BLAS is accepted only on a byte match against
  the final vertex stream. Grouping keeps individual trace grids bounded.
  Classroom uses fifteen 24-row grids per sample in two serial commands.
  Monster and the 180-line edit tests cap dispatches at 12,288 paths and
  use up to four grids per command. Only one command is in flight. The
  preview pacing policy and device-error checks remain active.
* Resident `warm` and `live` use `--shared-upload --local-edits --bounded-bands
  --group-bands --short-pacing`. Dense updates bypass mapped files.
  A move that separates coincident corners invalidates the refit. If the
  opaque, direct, ordered layout is still valid, repack only changed
  vertices and rebuild the BLAS. A topology splice can overlap its GPU
  build with CPU updates. Keep at most one predecessor for a verified
  inverse edit, with identical range, count and XYZ bytes. This retains
  no previous rendered samples. All six edit types and their reversals
  are checked against ordinary independent exports at native 180 lines.

## Offline checks

```sh
"$PY" -m unittest discover -s bench/first_frame
"$PY" -m unittest discover -s bench/production
cargo test --release --locked -p neoblender-render --example production
"$PY" bench/first_frame/timeline.py "$DIR/classroom" --critical
unzip -q ../../neoblender-renderer/first-frame/r8/evidence.zip -d "$DIR/proof"
"$PY" "$DIR/proof/check_r8.py"
"$PY" bench/first_frame/verify_round.py "$DIR/proof/main" --paired-only
"$PY" bench/first_frame/verify_round.py "$DIR/proof/four" \
  --edits "$DIR/proof/main-edits" --full "$DIR/proof/full7"
```

The default verifier requires three cold runs per scene. The explicit
`--paired-only` mode checks both paired groups and reports its limited scope.

`--critical` partitions one request from the selected start through PNG.
`overlap` is the interval between the last geometry handoff and the first
of the collector or the renderer reaching the chart barrier. The later
side owns the remaining time. Only pauses inside the trace span count
toward the gaps between commands. Per-stage medians are never added to
estimate a request.
