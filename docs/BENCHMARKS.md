# NeoBlender Benchmarks (Round 4 — Apple M4 Max)

All Round 4 numbers below were measured on the same machine (**Apple M4 Max**, 14 CPU cores, 32-core Metal 4 GPU, 36 GB RAM, Blender 5.2.3 LTS RC Metal Cycles reference).

## Reproducing Benchmarks

```bash
# Build release binaries
cargo build --release -p neoblender-cli --bin neoblender --example warm_render

# 1. Persistent warm path-tracing speed (640x480, 4 / 12 / 32 spp)
GAPS=0 SPP=4,12,32 python3 bench/persistent_bench.py bench_persistent.json

# 2. Render quality vs Cycles 1024 spp reference (PSNR / SSIM + side-by-side PNGs)
python3 bench/quality_compare.py --out /tmp/hb_quality --hb-spp 12 --hb-high-spp 512 --cyc-spp 32 --ref-spp 1024

# 3. 61-frame path-traced animation sequence with incremental updates, motion blur, and temporal stability
./target/release/neoblender eval examples/02_studio_product_turntable.nb \
  --mp4 /tmp/anim.mp4 --mp4-pathtrace --shutter 0.5 --motion-steps 4 -W 640 -H 480 -s 12

# 4. Pure-Rust modeling evaluation & watertightness
for s in examples/*.nb; do ./target/release/neoblender eval "$s" --lint; done
```

---

## 1. Render Quality Parity vs Blender Cycles

Measured against Cycles 1024 spp (showcase scenes) and Cycles 512 spp (dedicated feature suite) rendered from identical exported `.blend` files on Apple M4 Max.

### Showcase Suite (512 spp Raw Convergence & 12 spp Default + Metal NN Denoise)

| Scene | Baseline 512 spp Raw | Round 4 512 spp Raw | Delta | Baseline 12 spp | Round 4 12 spp | Cycles 32 spp (Ref) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_precision_flange` | 41.60 dB | **49.92 dB** | **+8.32 dB** | 42.72 dB | **44.90 dB** | 50.05 dB |
| `02_studio_product_turntable` | 37.38 dB | **39.10 dB** | **+1.72 dB** | 36.56 dB | **37.28 dB** | 41.54 dB |
| `03_robot_arm_ik` | 41.74 dB | **49.01 dB** | **+7.27 dB** | 41.37 dB | **44.62 dB** | 50.88 dB |
| `04_architectural_pavilion` | 42.68 dB | **47.00 dB** | **+4.32 dB** | 41.91 dB | **43.71 dB** | 48.61 dB |

### Feature Quality Suite (Glass, Caustics, Rough Metals, DoF, Volumetrics vs Cycles 512 spp)

| Feature Scene | Baseline 256 spp Raw | Round 4 256 spp Raw | Round 4 32 spp + Denoise | SSIM (32 spp) |
| :--- | :---: | :---: | :---: | :---: |
| `q01_glass_transmission` | 38.52 dB | **40.24 dB** (+1.72 dB) | **44.96 dB** | 0.9911 |
| `q02_caustics` | 36.74 dB | **37.43 dB** (+0.69 dB) | **42.99 dB** | 0.9920 |
| `q03_rough_metals` | 40.58 dB | **46.49 dB** (+5.91 dB) | **46.88 dB** | 0.9941 |
| `q04_depth_of_field` | 44.72 dB | **45.61 dB** (+0.89 dB) | **45.98 dB** | 0.9922 |
| `q05_volumetrics_fog` | 11.18 dB *(unsupported)* | **32.65 dB** (+21.47 dB) | **39.32 dB** *(143 ms vs 29,065 ms Cycles)* | 0.9833 |

---

## 2. Metal GPU Path Tracing & Denoising Speed (Alternating A/B, 640×480)

Persistent warm renders (`warm_render`, median / min across 6 runs, alternating baseline vs Round 4 to control thermal cadence):

| Scene | 4 spp Base -> R4 | 12 spp Base -> R4 | 32 spp Base -> R4 | 12 spp Speedup |
| :--- | :---: | :---: | :---: | :---: |
| `01_precision_flange` | 24.8 -> **16.9 ms** | 31.4 -> **20.9 ms** | 80.1 -> **52.2 ms** | **1.50×** |
| `02_studio_product_turntable` | 39.7 -> **21.2 ms** | 110.3 -> **46.5 ms** | 456.8 -> **347.2 ms** *(min 138.3 ms)* | **2.37×** |
| `03_robot_arm_ik` | 22.4 -> **17.2 ms** | 37.0 -> **21.9 ms** | 79.0 -> **63.5 ms** | **1.69×** |
| `04_architectural_pavilion` | 24.1 -> **22.9 ms** | 143.2 -> **55.7 ms** | 323.2 -> **192.6 ms** | **2.57×** |

Metal NN UNet denoiser (`800×600` GPU kernel time): **7.58 ms** (`NSG=1`) -> **6.01 ms** (`NSG=2`, `MTLMathMode::Fast`, **1.26× faster**).

---

## 3. Animation Engine (61 Frames, 640×480, 12 spp Path-Traced MP4)

| Scene | Baseline (Full Rebuild + Unfiltered) | Round 4 (Incremental Refit + Temporal) | Round 4 + Motion Blur (`shutter=0.5`, 4 sub-steps) | Incremental Update Cost (61 frames total) |
| :--- | :---: | :---: | :---: | :---: |
| `02_studio_product_turntable` | 13,451 ms *(220.5 ms/f)* · Flicker RMS 8.59 | **8,815 ms** *(144.5 ms/f, **1.53×**)* · RMS 7.96 | **9,492 ms** *(155.6 ms/f, **1.42×**)* · RMS **7.30** (-15.0%) | **13.5 ms** *(0.22 ms/f, 29.5% tris updated)* |
| `03_robot_arm_ik` | 5,036 ms *(82.6 ms/f)* · Flicker p95 2.00 | **4,380 ms** *(71.8 ms/f, **1.15×**)* · p95 **1.00** (-50%) | **3,814 ms** *(62.5 ms/f, **1.32×**)* · RMS **4.79** (-10.9%) | **16.5 ms** *(0.27 ms/f)* |

---

## 4. Modeling Kernel (Medians of 7 Runs, 100% Watertight)

| Benchmark Case | Baseline (`8eec28d`) | Round 4 | Speedup | Topology |
| :--- | :---: | :---: | :---: | :---: |
| `csg_sphere_union_diff` *(3-op sphere/cube/2×cyl)* | 47.34 ms | **34.35 ms** | **1.38×** | Watertight (nm=0) |
| `csg_multi_hole_64` *(5 high-seg CSG holes)* | 21.51 ms | **19.26 ms** | **1.12×** | Watertight (nm=0) |
| `subsurf_lvl3` *(6,912 tris)* | 2.65 ms | **1.27 ms** | **2.09×** | Watertight (nm=0) |
| `subsurf_lvl4` *(27,648 tris)* | 10.18 ms | **4.80 ms** | **2.12×** | Watertight (nm=0) |
| `shell_and_array` *(64-seg cup + 24× array, 24,576 tris)* | 5.24 ms | **3.46 ms** | **1.51×** | Watertight (nm=0) |
| `bevel_after_csg` *(3-seg fillet on CSG-holed plate)* | 1.86 ms *(fallback, no fillet)* | **2.35 ms** *(native multi-loop fillet)* | Native support | Watertight (nm=0) |

### Check a CPU studio movie

Use `--mp4-range 40:51` with `--mp4` to render those 12 scene frames,
including both endpoints. CPU seeds and film grain use the same indices
as the full timeline. To check pixels, use `NB_VIDEO_RGB=1` on both CPU
path-traced renders and compare their decoded RGB. Independent lossy
encodes can change pixels. Hardware sessions start a new history.

Use `NB_MP4_FRAME_RANGE=40:51 neoblender eval scene.nb --mp4 cut.mp4 --device cpu --json`
to deliver 12 frames. Both endpoints are inclusive offsets from the timeline
start. The range keeps absolute key times and starts a new encoder and sampling
history. It applies to the CLI's MP4 and GIF output. CPU path tracing reads the first two or three poses for cache selection
and streams the remaining poses. Hardware sessions keep the selected
trajectory for temporal processing.

A studio export consumes up to 16 poses per batch. Frame size, object count
and triangle count can lower this limit. It estimates 384 MiB of concurrent
work and always permits at least one frame. Clipping, tile bins, the scene,
the previous image and FFmpeg can require additional memory. The encoder's
GIF palette pass may buffer frames of its own.

Compare the decoded frame count with `details.frames` in CLI JSON. For studio
movies `cpu_frames` includes held frames. `studio_rasterized_frames` counts
fresh images, and `static_reuse_frames` counts exact holds, including across
batch boundaries. A change in camera roll invalidates a held image. Measure
`details.ms` for the movie as a whole. `timing.render_cpu_ms` measures work
on studio images, excluding scene evaluation and FFmpeg waits.

For CPU path tracing, `cpu_frames` also includes exact holds.
`cpu_traced_frames` counts newly rendered frames on an all-CPU path-traced
export and is null for other modes. `static_reuse_frames` counts replays of
matching sample seeds at a stationary pose. Compare the same command with
`NB_ANIM_STATIC_REUSE=0` to disable replays while preserving the seed cycle.

For a lossless Studio or sampled Three.js comparison, also set
`NB_VIDEO_RGB=1`. The default MP4 encoder uses YUV 4:2:0. Compare decoded
RGB at identical timestamps. File hashes can change with container
metadata or fast-start layout.

## 5. Metal animation

Explicit `eval --mp4-pathtrace -s N` uses the full count in the standard
Metal path, with denoising and temporal display stabilization still enabled.
For earlier reduced-budget measurements, explicitly set
`NB_ANIM_TEMPORAL_REUSE=1` on both sides. Check `uniform_spp` and
`sample_reuse_frames` alongside `requested_spp`. See
[video sample accounting](../bench/video_denoise/README.md) for the
counter check, preview defaults and the separate temporal renderer.

Use identical frame ranges, camera tracks, samples, dimensions and encoding options. Capture the MP4 artifact's `details` from `eval --json` and verify the frame count. Report elapsed export time separately from DSL evaluation and process startup.

- Path-traced MP4 exports longer than eight frames budget one quarter of the movie for x264 rate-control lookahead, rounded up and clamped to 8–16 frames. They disable the extra synchronous lookahead queue so more encoding overlaps rendering. CRF 18, the fast preset, frame order and sampling stay unchanged. Packet sizes and decoded pixels can change with rate control. Set `NB_ANIM_BOUNDED_LOOKAHEAD=0` to use the previous encoder defaults for a matched comparison. Studio previews and GIFs keep the existing settings.
- The default `NB_ANIM_GPU_PIPELINE=auto` compares one and two geometry slots on eligible Metal shots. Both modes share one sampling history in presentation order. Geometry, contact updates and acceleration structures remain slot-local. The probe requires a sharp shutter, GPU denoising, at least 24 frames and eight requested samples, 65,536 to 1,048,576 pixels, and at most 250,000 triangles. It covers continuously moving refractors and animated opaque geometry. Skinned meshes, static runs and two-frame glass oscillations skip calibration.
- Calibration uses output frames once, skips two warm-ups per mode and measures consecutive pairs of completion intervals at the encoder pipe. This captures alternating fast and slow frames. At 24–32 frames, two pair means within 4% of their average finish the measurement early. A short two-slot trial can also stop after two pairs if even the faster pair plus the measured single-slot jitter misses the selection threshold. A third pair cannot lower the median below that faster pair. Otherwise use the median of three pair means. Estimate jitter as the median absolute deviation of those pairs (half the gap for two pairs).
- Two slots must save more than 4% of single-slot time plus the larger jitter estimate. The first comparison reserves at least four subsequent frames. A recheck needs two consecutive windows more than 22% slower after discounting jitter, at least 32 frames since selection and room for 12 frames after the probe. At most two rechecks run. Varying scene complexity and system load can skew the estimates. Use forced modes as controls.
- `details.schedule` is null outside calibration-enabled exports or if the incremental Metal session fails mid-shot. Check `single_frames`, `dual_frames`, `selected_slots`, `comparisons` and `switches`. The last throughput estimates `single_ms` and `dual_ms` are per completed frame and include encoder backpressure. The top-level `gpu_pipeline_slots` reports the allocated capacity. A probe still allocates the second slot when one slot wins.
- `NB_ANIM_GPU_PIPELINE=0` forces a single geometry slot. `fused` requests two with GPU postprocessing, subject to memory, shutter and static-run checks. `batch` uses two slots and the readback path. `overlap` also dispatches denoising on another queue with an event dependency. `NB_ANIM_GPU_POST=0` disables direct GPU postprocessing. Check the actual `gpu_pipeline_slots` and frame counters.
- `NB_ANIM_MOVING_GLASS=strict` restores full sampling when a refractor moves. When sample reuse is enabled, guarded mode is eligible at 12–128 requested samples on compatible temporal renders. It tests up to 16 fully visible swept bounds. Bounds wider than 20% of the shorter image dimension, a padded union above 62.5% of the screen (rounded outward on a 32 by 32 grid), depth of field, unsupported materials or missing history trigger full sampling. By default the pilot uses a power-of-two Sobol prefix between one third and half the budget (rounded up), subject to an eight-sample minimum. When no such prefix fits, it falls back to half rounded up. Use `NB_ANIM_MOVING_GLASS=guarded` to keep the half-budget pilot with the same eight-sample minimum. At 24 SPP the two pilots use eight and twelve fresh samples respectively. Risky pixels, including specular surfaces, edges and disocclusions, receive the rest. The moving-glass estimator uses only current-frame radiance. The separate display filter can still mix reprojected colors. Check strict mode on scenes with indirect caustics.
- For opt-in Metal sample history (untextured, denoised, at least 8 spp), later frames start with at least 8 fresh samples and at least three quarters of the budget. A rejected surface can spend the rest. Default accepted history contributes at most one fifth of radiance before denoising. Moving glass has a separate guarded budget. See [the sampling regression](https://github.com/realDerekNee/neoblender/blob/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/metal-spp/README.md).
- `NB_ANIM_STATIC_REUSE=0` disables the four-phase cache for unchanged scenes and cameras. `NB_ANIM_TEMPORAL_REUSE=0` disables sample history. Keep `NB_HISTORY_STATS` unset for timing because its readback synchronizes the GPU.
- `NB_ANIM_REFINE_SIMD=0` disables the Metal reduction for queues with exactly eight additional samples per pixel in the non-wavefront kernel. Compare with the same sample budget and inspect aggregate image errors because floating-point addition order changes.
- When temporal filtering has a previous frame, CPU and Metal use the current 3 by 3 neighborhood and valid reprojected history to distinguish a narrow wire from an isolated highlight. Large brightness changes reduce the influence of the brighter sample. A peak above the strongest neighbor with weak historical support can lose up to 24% of RGB intensity, including on newly visible surfaces. This can also attenuate legitimate moving point lights. Border pixels skip this limit. Report both contrast loss and overshoot alongside frame differences.
- To inspect fine detail without H.264 compression, set `NB_ANIM_STAGE_DIR` to a fresh directory and `NB_ANIM_STAGE_FRAMES` to comma-separated zero-based indices (default 0). The direct Metal post path writes AgX display PNGs for trace, denoise and temporal output before the optional scene look. This adds work only for selected frames. Run it separately from timed trials.

```bash
NB_ANIM_STAGE_DIR="$(mktemp -d)" NB_ANIM_STAGE_FRAMES=0,6 \
  ./target/release/neoblender eval examples/03_robot_arm_ik.nb \
  --mp4 /tmp/robot.mp4 --mp4-pathtrace -W 640 -H 480 -s 12 --shutter 0 --json
```

### Reading the JSON

`details.ms` and `details.timing.wall_ms` measure the export including encoder flush. Legacy `trace_ms` is host call time. GPU timestamps are available under `timing.trace_gpu_ms`, `denoise_post_gpu_ms`, `as_build_gpu_ms` and `as_refit_gpu_ms` for profiled sessions. Unavailable backend timings are null. A fused command reports denoising and display post together. `geometry_update_ms` excludes the wait for the previous trace in that geometry slot. `slot_wait_ms` and `deferred_wait_ms` run on different host threads. `ffmpeg_pipe_ms` includes backpressure, and `ffmpeg_flush_ms` measures encoder shutdown. These intervals may overlap. Adding them overcounts elapsed time.

`moving_glass_adaptive_frames` and `moving_glass_full_frames` count refractor changes relative to the previous submitted frame. The initial frame normally belongs to neither counter. Check `cpu_frames`, `single_frame_gpu_frames` and `static_reuse_frames` for fallback or cached output. Compare at the requested SPP budget and record the actual adaptive policy.

### Reproduce the HELIOS shot

`bench/helios.py` generates an eight-second mechanical orrery with 425 visible objects, five area lights, three moving glass beads and a moving camera. Python 3.10+ and the standard library are sufficient for generation. Use the same generated file for every binary, including older revisions. Keep the daemon and diagnostic readbacks disabled. Alternate run order to expose changes in system load.

```bash
run_dir=$(mktemp -d)
python3 bench/helios.py "$run_dir/helios.nb"
python3 bench/helios.py --compact "$run_dir/named.nb"
python3 bench/helios.py --segment "$run_dir/segment.nb"
NEOBLENDER_DAEMON=0 ./target/release/neoblender eval "$run_dir/helios.nb" \
    --mp4 "$run_dir/helios.mp4" --mp4-pathtrace --device gpu \
    -W 1280 -H 720 -s 24 --shutter 0 --json > "$run_dir/run.json"
```

Use `--compact` for a separate resource-sharing check. It retains the component IDs, replaces hidden placeholder cubes with empty parents and uses named instances for repeated parts. For a quick quality check, `--segment` regenerates frames 78–102 with a fresh temporal history. For the full shot, inspect the outer ring at frame 63 and thin meridians at frame 90 with `NB_ANIM_STAGE_DIR="$run_dir/stages" NB_ANIM_STAGE_FRAMES=63,90`. Compare the same processing stage and codec settings across runs.

### Additional animation shots

Use the same export settings for each binary and collect timings before extracting images. Orbit exercises interlocking gears and thin metallic arcs, Wave has nine moving glass pendulums, and Spire has three rotating towers. Each shot has 32 frames at 24 fps.

```bash
python3 bench/animation_detail.py "$run_dir"
for shot in orbit wave spire; do
  NEOBLENDER_DAEMON=0 ./target/release/neoblender eval "$run_dir/$shot.nb" \
    --mp4 "$run_dir/$shot.mp4" --mp4-pathtrace --device gpu \
    -W 768 -H 432 -s 24 --shutter 0 --json > "$run_dir/$shot.json"
done
```
