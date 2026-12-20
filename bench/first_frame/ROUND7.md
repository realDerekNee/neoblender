# R7 · Streaming the first production PNG

Use this experimental path on Classroom and Monster Under The Bed with the
source hashes from [production](../production/scenes.sha256). Run from the
repository root. There is one independent request per output directory.
Blender 5.3 factory hosts start empty, with Python autorun disabled. The
Metal pack contains no scene data. Build or install a pack for this shader
revision and this Mac as described in [R5](ROUND5.md). The native mesh
library must also match this revision.

## Results on the shared M4 Pro

The first PNG in d9865b9c includes all file handling, evaluated geometry,
texture previews, GPU work, denoising and the PNG write. The primary mode
starts at the file request on empty Blender hosts with a shipped pipeline
pack. The button mode starts after opening. All values are medians of
three new requests in ms. The cold diagnostic includes process startup and
a new Metal compilation.

| Scene | First file request | Cycles | Render button | Cycles | Forced cold |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classroom | 698.29 | 1356.44 | 661.40 | 1375.74 | 2392.69 |
| Monster | 774.49 | 1957.76 | 601.98 | 1702.79 | 2139.03 |

Monster passed the 800 ms target on all three opens. Classroom missed
500 ms. At the median request, its AS submission led the final corner
handoff by 11.03 ms, with a further 55.59 ms to the renderer entry
marker. One of the three submissions was 80.96 ms late. Monster led by
6.85 ms on its median request, with a further 65.06 ms to renderer entry.
Both scenes waited about 0.01 ms on the provisional AS. Corner conversion,
texture readiness and still setup remain on the critical path.

All 36 preview and full-resolution texture images passed. In 53 screening
pairs, both scenes first passed at 11 spp. This required a 224 px tile for
Classroom. The measured preset uses 12 spp and a faster 160 px tile.
Monster uses 11 spp and a 160 px tile. Its 10 spp / 192 px candidate
missed the SSIM threshold by 0.000044.

The 72 outstanding edits in 31cfa27e all matched the independent full
exports and 67 were below 100 ms. The separate efeff78e resident check
matched all 96 full exports with 87 below 100 ms. The 61.86 ms median
includes the PNG write. Three Classroom moves and six Monster topology
operations exceeded 100 ms. The file reader added in d9865b9c runs only
on the empty-host source path and leaves those resident edits unchanged.
No new GPU hangs were observed. Keep the old combinations disabled.
Monster uses serial 12,288-path bands without pre-encoding. The live
edit checks use this same schedule.

## Reproduction

Use fresh directories for each trial. All GPU calls on the shared Mac go
through the workspace FIFO. Cancel the group at the first GPU fault. Never
retry a failed configuration. Leave at least 30 seconds after releasing the
lease. Keep each group to about five minutes.

```sh
cargo build --release --locked -p neoblender-render --example production
sh bench/first_frame/build_mesh.sh
PY=../.nb-venv/bin/python
LOCK=../../neoblender-renderer/tools/gpu-lock.sh
DIR=$(mktemp -d target/r7.XXXXXX)
PACK=../../neoblender-renderer/first-frame/r7/metal-still-m4pro.zip
unzip -q "$PACK" -d "$DIR/pack"
export NB_BENCH_STOP_ON_RESET=1
set -e
"$LOCK" --run "$PY" bench/first_frame/new_scene.py classroom neo "$DIR/classroom" \
  --still-only --pipeline-pack "$DIR/pack" --spp 12 --mip 160 --chart-workers 3 \
  --bulk-mesh --render-graph-only --shared-upload --camera-only-bakes --early-bvh \
  --overlap-geometry --stream-mesh --defer-full --short-pacing --fine-bands
sleep 35
"$LOCK" --run "$PY" bench/first_frame/new_scene.py monster neo "$DIR/monster" \
  --still-only --pipeline-pack "$DIR/pack" --spp 11 --mip 160 --chart-workers 3 \
  --bulk-mesh --render-graph-only --shared-upload --camera-only-bakes --early-bvh \
  --overlap-geometry --stream-mesh --defer-full --short-pacing --bounded-bands \
  --material-workers --share-source --split-collection BAT --static-mesh --residual
sleep 35
"$LOCK" --run "$PY" bench/first_frame/new_scene.py monster cycles "$DIR/monster-control"
```

Repeat for the other control. Add `--barrier` on both sides to time the
first render command after opening. Each mode uses three independent
requests and a fresh Cycles control for each. The cold diagnostic launches
Blender and requests fresh shader variants each time. The first readable
PNG and the 384-pixel-per-tile refinement have separate clocks. See
`neoblender-renderer/first-frame/r7/VERIFY.md` in the workspace for the
complete layout, pack and evidence.

## What overlaps

* Blender owns the live graph on its main thread. A four-worker pool
  transforms read-only numerical spans and writes disjoint ranges.
  Workers join before graph teardown, including on error. Subdivision
  stays serial for Classroom to reproduce the original vertex bits. On
  unsplit graphs the source is traversed once. Workers split large indexed
  meshes into disjoint 32,768-triangle ranges and retain pointer owners
  through the join. Task totals overlap and do not add up to wall time.
* The shared Monster input uses one zlib decoder and one file writer.
  Only one write can be pending at a time. The hosts see the output after
  gzip trailer checks, size and signature checks, and exclusive publication.
  The new-file clock includes the entire operation.
* Monster drops eligible objects from the main render graph. An isolated
  factory host reads immutable local mesh data and evaluates the BAT
  collection separately. The primary validates dependencies, order,
  matrices, material slots and counts. The reader addresses the three
  physical inputs by logical draw range. The splice excludes instancing,
  external dependencies and unsupported modifiers.
* POSITIONS_READY supplies canonical triangle endpoints, with the same
  degeneracy test and edge rounding as the final reader. The renderer
  submits a provisional opaque Metal acceleration structure and checks the
  complete vertex bytes before using it. GEOMETRY_READY supplies shading
  corners and a material manifest. The engine only traces after all
  required attributes, lights, atlas data and bindings have been validated.
  `timeline.py` reports the submission lead and the actual wait separately.
* A 160-pixel preview tile is replaced by its full tile. With
  `--defer-full` the expensive bake starts on the first PNG event. Without
  it the bake can run during the preview render. Each image restarts at
  sample zero. `--residual` applies a small bilateral pass to the denoised
  display output on both progressive images. It leaves alpha unchanged.
* The production bridge reads the source Cycles settings including
  transparent depth. The paired verifier compares the limits actually
  captured on both sides. The renderer still owns its own integrator and
  uses Metal NN denoising. Cycles uses 4 spp and OIDN. Both images must
  clear RGB PSNR, SSIM and detail PSNR on each of two independent 512 spp
  references. The 180-line fixed-seed edit test separately requires every
  decoded RGBA byte to match an independent ordinary full export.

## Checks

```sh
"$PY" -m unittest discover -s bench/first_frame
"$PY" -m unittest discover -s bench/production
cargo test --release --locked -p neoblender-render --example production
"$PY" bench/first_frame/timeline.py "$DIR/classroom"
```
