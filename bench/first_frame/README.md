# First frame and live changes on Apple Silicon

[Round 1 measurements](RESULTS.md) · [Round 2 measurements](ROUND2.md) · [Round 5 first-open protocol](ROUND5.md) · [Round 6](ROUND6.md) · [Round 7 streaming and source overlap](ROUND7.md)

This is an experimental bridge for the two production demos. The public CLI,
MCP and the normal path tracer keep their defaults. Use a trusted local work
directory, one writer and one renderer per scene. Source .blend files are
opened with factory settings and script execution disabled. Changes are to
the in-memory Blender scene only.

Follow [the production setup](../production/README.md) for Classroom by
Christophe Seux and Monster Under The Bed by Metin Seven, based on Blake
Stevenson's concept. Match the source hashes in ../production/scenes.sha256.
The driver needs Python 3.12 with NumPy, SciPy and Pillow, release Rust and Blender
5.3. Run in the worktree root. On the shared Mac prefix **every** measurement
with the GPU lease. Check for competing jobs under that lease.

```sh
cargo build --release -p neoblender-render --example production
cargo test --release -p neoblender-render --lib --example production
python3 -m unittest discover -s bench/first_frame
python3 -m unittest discover -s bench/production

measure_frame() {
  ../../neoblender-renderer/tools/gpu-lock.sh python3 bench/first_frame/run.py "$@"
}
scene=classroom  # repeat with monster
run=target/first/$scene
ref=target/check/$scene
measure_frame "$scene" cold "$run" --uncached-shaders
measure_frame "$scene" cycles "$run"
measure_frame "$scene" warm "$run"
measure_frame "$scene" live "$run" --repeat 3
for n in 1 2 3 4; do
  measure_frame "$scene" cold "$ref" --through "$n" --tag "full$n"
done
python3 bench/first_frame/verify.py "$scene" "$run" "$ref" target/report
measure_frame "$scene" fast "target/fresh/$scene" --uncached-shaders
measure_frame "$scene" fast "target/shader-hot/$scene"
measure_frame "$scene" fast "target/stream/$scene" --stream-charts --uncached-shaders --tag cold0
measure_frame "$scene" fast "target/stream/$scene" --stream-charts --tag hot0
measure_frame "$scene" fast "target/dual/$scene" --stream-charts --chart-workers 2 --bake-threads 5 --uncached-shaders
measure_frame "$scene" fast "target/dual/$scene" --stream-charts --chart-workers 2 --bake-threads 5 --tag hot
```

Use one height, sample budget and seed for every command in a comparison
(defaults 360 high, 4 spp and 42). These are fixed-sample AgX previews. They
do not measure the production quality gate. The full Cycles comparison uses
the unmodified source scene and Cycles' own OIDN. It is a latency comparison
at matching dimensions and samples. The two engines have different BSDFs,
sampling and denoising.

## What is timed

* `cold` opens Blender, runs the production exporter and tile splitting, then
  takes the ordinary IR path in a separate renderer. `--through N` reapplies
  the first N RNA changes from edits.json before evaluating the render graph.
  Always use a separate reference directory. No incremental state enters
  that process.
* `fast` opens the original source again. Metal library and denoiser
  initialization overlap Blender. As soon as the exporter closes the
  geometry files the renderer reads authored world corners directly and
  requests a likely pipeline specialization while the atlas renders. The
  actual dispatch selects its own specialization. A second handoff loads
  lossless TGA charts into memory after the last file closes.
  This does not change atlas resolution, shader inputs or samples.
* `fast --stream-charts` opens a second CPU-only Blender in parallel.
  It evaluates the world in parallel with geometry, then processes pages
  as they fill, using eight threads by default (`--bake-threads`).
  With `--chart-workers 2 --bake-threads 5`, two CPU Blender workers
  split alternating pages. The second also evaluates the environment.
  Both read the source afresh. The geometry process uses `-t 1` to avoid a one-ULP Blender subdivision
  UV difference between exports, with no quantization. This setting
  also limits in-process serial baking for cold and non-streaming fast
  controls. Cycles uses five host threads. The worker preserves 4×4 page order
  and geometry-specific mappings. It rejects a changed plane or hair grid,
  edited sources and simplified scenes using a render texture limit. Use
  serial baking for those cases. Cold launches also get an early shader
  hint from the source graph. The timing includes both process launches.
* `--uncached-shaders` gives the main render kernel a unique entry name
  and adds a numeric comment to the denoiser's source. This exercises
  the source compiler without
  deleting system caches. The driver may still share compiled functions.
  File pages, Blender and OS caches are never flushed. Without this flag
  the usual driver shader caches are allowed.
* `warm` starts a new Metal process. Its additional cache contains evaluated
  **inputs only**, never rendered colors, guides or samples. The local
  manifest tracks the source, Blender binary, bridge, resolution, external
  dependencies, missing files and exported assets by resolved path, device,
  inode, size, mtime and ctime. This relies on trustworthy local metadata.
  Re-export after changing preferences, color configuration or runtime.
  A miss reopens Blender. Check `cache_hit` before quoting results.
  `direct` and `neo` are low-level replays of a supplied directory and
  exclude source validation. Do not report those as a .blend startup.
* `file_to_png_ms` starts at the driver's request before cache lookup or
  child launch, and ends after PNG writing. It excludes lock waiting, starting
  the Python driver and process teardown after the PNG. Stage values include
  nested and parallel work. Do not sum them. `upload` times data-backed Metal
  shared buffer allocation and copying. `build`, `refit` and `trace_gpu`
  are command-buffer GPU times, while library and pipeline are host API
  times. The reported render trace statistic also includes setup.
  Archive capture.json after each fresh request before reusing the same
  directory. In stream mode material_ms sums CPU bake calls across workers.
  Use charts_done_ms minus first_chart_ms for wall time including stalls.
  World time includes portal preparation and the panorama in the worker.
  Both can overlap geometry in the first Blender.

## Agent loop

Use `live --interactive` with the same scene and input folder. Wait for
`LIVE_READY`, then send one JSON object per line on stdin, for example the
four entries in edits.json in order. Each `EDIT` line returns the zero-based
index of the new `edit<index>.png` and the change-to-file time. EOF ends
both processes. On the shared computer use a finite batch and release the
lock between sessions.

The benchmark sends the four edits sequentially, then undoes them in reverse
order through the same API. The demos each have a single camera. Both
the reference and the bridge stage an independent second camera with
different position and optics. The timed command switches the active
camera. The driver times the Blender RNA change, delta creation,
transport, renderer update, fresh tracing, denoise, display transform, PNG
and reply. Initial Blender/renderer loading is excluded. Verify compares
every decoded RGBA byte and rejects no-op edits. A second key check protects
the GPU from an unrelated intervening render. Refits update the affected
opacity group. After eight refits the existing renderer rebuilds its tree.

Supported changes are constant base color or Principled roughness, pose
changes of independent non-sun lamps, evaluated perspective cameras and
translations of independent, unmodified, non-emitting meshes with stable
materials and UVs. This is a controlled edit protocol, not a general
depsgraph observer. No external drivers, indirect dependencies, linked
shader edits, instance propagation or topology changes are inferred. For
unsupported changes end the session and recapture the edited source.

## Progressive charts, geometry workers and structural edits

Use the same `measure_frame` wrapper and variables as above. The comparison
requires SciPy as well as Pillow and NumPy. Retain the original unedited
ordinary capture in `$run`. Use separate fresh directories for this sweep.

```sh
fast=target/progressive/$scene
anchors=target/anchors/$scene
changes=target/structural/$scene
for tag in cycles refA refB; do
    ../../neoblender-renderer/tools/gpu-lock.sh python3 bench/first_frame/reference.py "$scene" "$anchors" --tag "$tag"
done
measure_frame "$scene" fast "$fast" --stream-charts --chart-workers 2 --bake-threads 5 --parallel-geometry --mip-size 96 --eager-shaders --tag cold0 --uncached-shaders
cp "$fast/capture.json" "$fast/cold0-capture.json"
measure_frame "$scene" live "$fast" --structural --repeat 3
for n in 1 2; do
    measure_frame "$scene" cold "$changes" --structural --through "$n" --tag "full$n"
done
python3 bench/first_frame/verify.py "$scene" "$fast" "$changes" target/report2 --original "$run"
for n in 8 16 32; do
    measure_frame "$scene" direct "$fast" --spp "$n" --tag "sweep$n"
done
python3 bench/first_frame/gate.py "$anchors" "$fast" cold0 sweep8 sweep16 sweep32
```

* With `--mip-size 48|96|192`, the workers evaluate each chart directly at
  the specified resolution. They never bake a 384² tile before the preview.
  The driver prints `PREVIEW` when `<tag>.png` is closed. Only then does it
  resubmit the same chart sources at 384². The renderer replaces each page as
  it arrives and renders `<tag>-full.png` when all pages have arrived. This
  is a coarse resampling of the source shader, not a box reduction of an
  already available fine image. Camera, film, seed and sample count stay
  fixed. Warm/live input reuse always reads the completed 384² pages.
* `file_to_png_ms` is the preview time. `refinement.file_to_full_ms` is
  cumulative from the same request. `refinement.page_ms` is relative to
  preview delivery. Use `first_stages` for preview-only costs and
  `refinement_stages` for the rest. `stages` covers both frames. During
  refinement the Metal atlas grows once for these demos. Existing descriptors
  retain filtering and UV metadata. Only chart bytes and dimensions change.
* `--parallel-geometry` allows six threads for the Monster render graph.
  Classroom keeps serial subdivision for stable face-varying UVs. Three
  workers transform private NumPy arrays and write disjoint file ranges
  in Blender's traversal order. All RNA access remains on the main thread.
  Aggregate worker write times overlap.
* `--eager-shaders` checks up to the last 8 MiB of an uncompressed .blend
  for glass/refraction node strings. Compressed and unknown files predict
  the opaque variant. This is a scheduling hint. The actual launch still
  uses the evaluated scene. A wrong guess costs an extra compilation.
* `--structural` selects structural.json. The `topology` operation copies
  a local mesh, applies a BMesh inset or planar cut and exports its changed
  corners only. Equal primitive counts can use a refit with updated UVs.
  A count change requires a new AS. For opaque geometry with no dielectric
  contacts, splice the shared planes and start building the AS as soon as
  the vertex buffer is ready. Other layouts use the regular GPU builder.
  A live session reserves buffer bytes for up to 4,096 additional triangles.
  The AS never includes padding. A single non-emitting material, no corner overlays, no linked dependencies and a
  stable single slot of at most 65,536 triangles are required. The `node`
  operation inserts a hue/saturation node and a multiply node on a linked
  BSDF color socket. During resident startup an empty CPU render initializes
  Cycles, the Standard transform and the TGA writer on an empty 8×8 film.
  The staging scene keeps viewport updates off the edit path.
  Only the affected chart is evaluated, cropped at its original atlas
  position. Undoing a rewire restores that chart from the immutable page.
  The two operations have matching `"undo": true` commands.
  This covers final color branches including diffuse under Mix Shader.
  Arbitrary graph or shader model changes and dependent meshes remain
  outside the protocol. Unsupported edits terminate the experimental session.
* For a fixed measured Cycles 4 spp OpenImageDenoise tier, `gate.py` measures
  **both** engines against each of two independent 512 spp Cycles references
  without denoising. It uses production/score.py on display RGB at native
  size. All three coordinates must reach the Cycles scores on each reference.
  Only a cold fresh request can meet the 500 ms target. The direct sweep
  diagnoses sample sensitivity and cannot claim a startup time. Direct
  replay accepts up to 128 spp on a film up to 360 pixels high. The fresh
  and resident paths retain the 32 spp ceiling.
* Repeat the fresh command with `--spp 12 --mip-size 192` and `--spp 16
  --mip-size 96` for the Monster quality comparison. Use separate tags and
  pass all tags to gate.py. To verify edits at 12 spp, add `--spp 12` to
  the original cold, live and both full export commands. Use a new output
  directory per sample budget to retain all frames.

### Round 3 · reusable Blender and Metal sessions

Every command which renders or measures a scene needs the shared GPU lease.
Split batches at eight minutes and wait at least 30 seconds after release.
On this Mac, three 640×360 classroom runs produced a Metal command failure.
Do not stress-test or automatically repeat a failed job. Use the short
180-line trials below on this machine. The first-frame runner now opts
into paced submission with one sample per command, small row bands and
no retry on a command failure. These are work limits, **not** a driver fix.

Run from the worktree root with the release build and the benchmark
Python environment. Use one owner per output root. The examples below are
individual commands to run under the lease. Use a fresh directory if you
want to preserve previous measurements.

```sh
p=target/first-frame
python3 bench/first_frame/run.py classroom fast "$p/classroom" --tag fresh --height 180 --spp 8 --parallel-geometry --stream-charts --chart-workers 2 --bake-threads 5 --eager-shaders --mip-size 192 --still-only --uncached-shaders
python3 bench/first_frame/run.py classroom warm "$p/classroom" --tag populate --height 180 --spp 8 --still-only --shader-cache "$p/metal"
python3 bench/first_frame/run.py classroom warm "$p/classroom" --tag reopen --height 180 --spp 8 --still-only --shader-cache "$p/metal"
```

* `--still-only` excludes animation history and wavefront kernels from the
  source library. Use with prepared, fused stills only. It leaves the
  integrator and sample sequence intact.
* `--shader-cache` enables an explicit Metal binary archive for each
  specialized render pipeline. The path depends on the source and library
  bytes, math options, device and all nine function constants. Metal's
  fail-on-archive-miss option verifies the specialization. The first miss
  includes building the archive. Missing, rejected or unwritable archives
  fall back to compilation. `archive_hit` and `archive_miss` in `stages`
  are counts. `archive_write` is included in `pipeline` time. The source
  library and denoiser still use their own system caches. A unique cold
  variant cannot use this archive.
* `fast` always starts Blender and regenerates the inputs. `warm` starts
  a new renderer and checks the evaluated scene on disk before reuse.
  The controlled cold measurement uses `fast --uncached-shaders`, with
  all scene preparation and PNG output included. This does not purge
  shared macOS caches. The command-line marker separates startup before
  the file argument, file open to script entry, and script initialization.
* `pool.py` keeps Blender processes initialized but opens a new Main database
  and captures the entire source for every input line. It reuses neither
  an evaluated scene nor a PNG. The two chart workers can serve both
  demos. Graph workers are keyed by Blender's thread count. An initial
  `host_start` includes loading the required workers. The timed request
  starts before preparation. Each capture starts its own Metal process.
* `resident.py` owns a Metal process on stdin/stdout. An empty input cache
  invokes Blender to populate it. A scene switch releases the previous
  prepared scene, keeping the device and PSOs. On a repeated open the
  service checks the entire generation before and after rendering. It
  can then reuse geometry, the BVH and textures. The first request
  includes starting the renderer. All requests trace from sample zero
  including when only the seed changes. EOF closes the process.

```sh
printf '%s\n' '{"name":"classroom","tag":"import1","height":180,"spp":8}' '{"name":"classroom","tag":"import2","height":180,"spp":8}' | python3 bench/first_frame/pool.py "$p" --still-only --shader-cache "$p/metal"
printf '%s\n' '{"name":"classroom","tag":"open1","height":180,"spp":8}' '{"name":"classroom","tag":"draw2","height":180,"spp":8,"seed":99}' '{"name":"monster","tag":"switch","height":180,"spp":12}' | python3 bench/first_frame/resident.py "$p" --still-only --shader-cache "$p/metal"
```

The lamp, object, chart and BSDF controls were adapted from
`explore/production-scenes` through `3a92765`. The first-frame jobs enable
the file's quadratic falloff smoothing. A static Diffuse/Glossy mixture
uses the captured tint and weight. Mixed Beckmann is still approximated
by GGX. Isotropic standalone Beckmann uses its own distribution. Gamma
is applied to monochrome point or corner attributes before interpolation.
When no alpha surface exists, a shadow exclusion can share the primary
BVH. A shadow ray hitting such a face must still check for blockers behind
it. Genuine alpha and curve scenes retain their original restrictions.

For native-resolution references use `reference.py --height 180` with
each of `--tag cycles`, `--tag refA` and `--tag refB`. Run `gate.py` as
in round 2. Run `disagreement.py path/to/cycles candidate.png ...` for
per-cell cross-products and signed RGB biases. These values help locate
errors and never enter rendering or the acceptance test.

Use `resident.py --stream-misses` for the combined path. It starts Blender
workers lazily, keeps a single Metal renderer and sends a streaming request
when inputs are missing or invalid. The first PNG uses the requested
`mip_size` (default 192). The `PREVIEW` record marks that file. The same
renderer receives the full-resolution pages, writes the refined PNG and
retains its buffers. The next request can render at full resolution immediately
after validation. A scene switch preserves only the device and pipeline
states. EOF stops both services. Example under the shared lock:

```sh
printf '%s\n' '{"name":"classroom","tag":"first","height":180,"spp":8}' '{"name":"classroom","tag":"again","height":180,"spp":8}' | python3 bench/first_frame/resident.py target/stream --stream-misses --still-only --shader-cache target/stream/metal
```

Each `RESULT` contains the time to the first PNG (`file_to_png_ms`) and the
time to validation after the entire request (`request_complete_ms`).
For a streaming miss, `refinement.file_to_full_ms` also includes the initial
preview and the full chart pass. For a disk hit or a resident redraw there
is one PNG and the timing includes the final manifest check. Only accept
a completed request with a stable source. The first PNG of a failed
refinement does not qualify for timings.

For the strictest quality gate, pass an extra `--repeat-baseline <folder>`
for each additional Cycles run. All must have the same camera frame,
Blender version, device, exposure, size, sample budget and seed. Each of
the six thresholds is the maximum measured score and the reported Cycles
time is the median. For example, with three measured runs:

```sh
python3 bench/first_frame/gate.py path/to/cycles path/to/results cold1 combo0 combo1 combo3 --repeat-baseline path/to/rep2 --repeat-baseline path/to/rep3
```

To verify the streaming handoff, collect a cold progressive frame, a
`--stream-misses` request on an empty scene directory and three redraws in
that session. Use the original seed, another seed and the original seed
again. Keep dimensions, exposure, sample count and mip size fixed. Copy
their uniquely tagged PNG and JSON files to the same results folder. An
optional separate warm process can provide the other seed's control image.

```sh
python3 bench/first_frame/verify_resident.py path/to/results cold1 combo0 combo1 combo2 combo3 --alternate seed99
```

The classroom light operation now moves the blackboard fixture. Moving the
exterior fill light along Y changed zero display pixels in the 180-line
test after restoring the source light flags. Any edit that changes no
pixels is excluded from the benchmark even if it matches the full export.

## Round 4 · precompiled pipelines, verified material scheduling and shorter redraws

[Measured opens, physical regression and redraws](ROUND4.md)

On a shared Mac use the workspace FIFO wrapper for **every** GPU job and
measurement. Keep each lease below ten minutes, leave at least 30 seconds
between leases and stop on any Metal failure. Commands below are payloads
for an existing lease. Queue time is excluded. The standalone scorer uses
only saved CPU data.

### Shipping a still pipeline pack

```sh
python3 bench/first_frame/pack.py target/first-pack
```

The builder needs a new output directory, a Metal device and the release
production example. It builds opaque-AS textured solid and glass pipeline
states without loading Blender, a scene or a rendered image. It moves both
archives into a fresh directory and requires two Metal
`FailOnBinaryArchiveMiss` hits in a separate process before publishing.
Copy the entire directory, including the manifest, to a compatible machine.
The file hashes are for release verification. Use trusted binaries. The
application treats the directory as read-only.

A consumer derives the shader flags from the actual scene. The search
key includes shader and library contents, math options, still mode and
all nine function constants. Metal checks the device-specific binary.
A missing or rejected specialization records `bundle_miss`, falls through
to a separate optional `--shader-cache`, then to normal compilation.
`bundle_hit` counts only accepted pipelines. The library and denoiser
can still benefit from system caches. Driver or GPU compatibility on
another machine must be measured there. Both physical audit variants
bypass product archives.

### Comparing opens

For each scene set `scene` to `classroom` or `monster`. Supply a writable
per-scene output directory and the relocated pack. Run three independent
requests per route with tags numbered 1 to 3. Rotate the order of the
fresh routes across the three trials, ending each trial with a cached
reopen. An example trial under a lease follows.

```bash
scene=classroom
n=9
hd=8
# For monster use n=12 and hd=12.
out=target/opens/$scene
pack=target/first-pack
i=1
base=(--height 360 --still-only --short-pacing)
fresh=(--spp "$n" --parallel-geometry --stream-charts --chart-workers 2 --bake-threads 5 --mip-size 192 --eager-shaders)
python3 bench/first_frame/run.py "$scene" fast "$out" "${base[@]}" "${fresh[@]}" --early-materials --uncached-shaders --tag "raw$i"
python3 bench/first_frame/run.py "$scene" fast "$out" "${base[@]}" "${fresh[@]}" --early-materials --pipeline-pack "$pack" --tag "packed$i"
python3 bench/first_frame/run.py "$scene" fast "$out" "${base[@]}" "${fresh[@]}" --pipeline-pack "$pack" --tag "prior$i"
python3 bench/first_frame/run.py "$scene" warm "$out" "${base[@]}" --spp "$hd" --pipeline-pack "$pack" --tag "warm$i"
python3 bench/first_frame/reference.py "$scene" "target/cycles$i/$scene" --tag cycles
```

Use the two 512 spp anchors from the same Blender version, device,
source, frame and dimensions. Generate them with `reference.py` under
the lease if needed, using tags `refA` and `refB` in the first Cycles
directory. After all three trials, verify the four routes together.

```sh
python3 bench/first_frame/compare_opens.py "$out" "target/cycles1/$scene" "target/cycles2/$scene" "target/cycles3/$scene"
```

The comparison rejects reused cold variants, duplicate captures,
unconfirmed pack hits, changed budgets and differing RGBA pixels at
the same sample count and chart resolution. Every preview and upgrade
must pass all three metrics against both references. Only fresh
`--uncached-shaders` requests count toward the cold target.

### Scheduling and edits

* `--early-materials` needs fresh streamed mip charts. Before rendering,
  the capture process predicts up to eight pages in a separate material
  table. Instance randomness can defer a tail to the evaluated graph.
  Guesses are baked to scratch TARGAs. Each evaluated page must match
  exactly, including source, socket, order, plane bounds, hair and bump
  inputs. Only then can it replace a preview page. Mismatches are baked
  again. The full-resolution pass receives only authoritative pages.
  Check `early_pages`, `reused_pages` and `plan_ms` in the capture log.
  For a pooled or resident streamed miss use JSON `"early_materials":true`.
* The direct reader uses bounded positional reads and preserves the
  original 65,536-triangle object slots across reads and rejected faces.
  Each worker reads at most 8192 triangles (768 KiB) at a time.
* `--short-pacing` applies only to serial prepared stills up to 230,400
  pixels and 12 samples. It allows one sample per command, one outstanding
  command, and a 1 ms idle interval after 10 ms of work. Above 180 lines
  the shared runner also uses bands targeting 32,768 paths per command.
  The diagnostic retry policy and other renderer entry points are unchanged.
* Use the live and full-export commands above at native 180 lines, with
  `--still-only --pipeline-pack "$pack" --short-pacing` for live draws.
  Repeat both the basic and structural sweeps three times at 8/12 spp
  and once at 4 spp. Keep each suite's fresh references and replay files
  separate. Use `verify.py` to check every forward and undo operation.
  The end-to-end edit timer includes the Blender change and PNG write.
