# First frame and live changes on Apple Silicon

[Round 1 measurements](RESULTS.md)

This is an experimental bridge for the two production demos. The public CLI,
MCP and the normal path tracer keep their defaults. Use a trusted local work
directory, one writer and one renderer per scene. Source .blend files are
opened with factory settings and script execution disabled. Changes are to
the in-memory Blender scene only.

Follow [the production setup](../production/README.md) for Classroom by
Christophe Seux and Monster Under The Bed by Metin Seven, based on Blake
Stevenson's concept. Match the source hashes in ../production/scenes.sha256.
The driver needs Python 3.12 with NumPy and Pillow, release Rust and Blender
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
